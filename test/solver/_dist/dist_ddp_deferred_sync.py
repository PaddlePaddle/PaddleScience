# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""End-to-end 2-GPU DDP verification for deferred `EagerReducer` sync."""

import sys
from pathlib import Path

import numpy as np
import paddle
import paddle.distributed as dist
from omegaconf import OmegaConf
from paddle.distributed.fleet.utils import recompute

import ppsci
from ppsci.autodiff import clear as clear_ad
from ppsci.autodiff import hessian
from ppsci.autodiff import jacobian
from ppsci.solver import train as train_module
from ppsci.utils.config import EvalConfig
from ppsci.utils.config import InferConfig
from ppsci.utils.config import SolverConfig
from ppsci.utils.config import TrainConfig


class _RecomputeMLP(ppsci.arch.Arch):
    """Small MLP wrapping hidden blocks in `fleet.utils.recompute`."""

    def __init__(self, use_reentrant: bool):
        super().__init__()
        self.input_keys = ("x", "y")
        self.output_keys = ("u",)
        self.use_reentrant = use_reentrant
        self.fc1 = paddle.nn.Linear(2, 16)
        self.fc2 = paddle.nn.Linear(16, 16)
        self.fc3 = paddle.nn.Linear(16, 1)

    def forward(self, x):
        h = paddle.concat([x["x"], x["y"]], axis=-1)
        h = recompute(
            lambda t: paddle.tanh(self.fc1(t)),
            h,
            use_reentrant=self.use_reentrant,
        )
        h = recompute(
            lambda t: paddle.tanh(self.fc2(t)),
            h,
            use_reentrant=self.use_reentrant,
        )
        return {"u": self.fc3(h)}


class _StepSwitchMLP(ppsci.arch.Arch):
    """Dynamic-graph MLP switching active output heads across steps."""

    def __init__(self):
        super().__init__()
        self.input_keys = ("x", "y")
        self.output_keys = ("u",)
        self.stem = paddle.nn.Linear(2, 16)
        self.head0 = paddle.nn.Linear(16, 1)
        self.head1 = paddle.nn.Linear(16, 1)
        self._step = 0

    def forward(self, x):
        h = paddle.tanh(self.stem(paddle.concat([x["x"], x["y"]], axis=-1)))
        branch = self._step % 3
        self._step += 1
        if branch == 0:
            out = self.head0(h)
        elif branch == 1:
            out = self.head1(h)
        else:
            out = self.head0(h) + self.head1(h)
        return {"u": out}


def _rank_data(seed: int, rank: int, n_samples: int = 48):
    """Build deterministic per-rank input and target arrays."""
    rng = np.random.default_rng(seed + 1000 * rank)
    x = rng.standard_normal((n_samples, 1)).astype("float32")
    y = rng.standard_normal((n_samples, 1)).astype("float32")
    target = rng.standard_normal((n_samples, 1)).astype("float32")
    return {"x": x, "y": y}, {"u": target}


def _make_sup_constraint(
    seed: int,
    output_expr,
    label_key: str = "u",
    batch_size: int = 8,
    n_samples: int = 48,
    name: str = "C",
    places=None,
):
    """Build a SupervisedConstraint whose batches differ across ranks.

    Using identical rank-0/rank-1 data would not catch unsynced gradients, so
    each rank builds its dataset with its own RNG seed.
    """
    inputs, labels = _rank_data(seed, dist.get_rank(), n_samples=n_samples)
    if label_key != "u":
        labels = {label_key: labels["u"]}
    loader_cfg = {
        "dataset": {
            "name": "NamedArrayDataset",
            "input": inputs,
            "label": labels,
        },
        "batch_size": batch_size,
        "sampler": {
            "name": "BatchSampler",
            "drop_last": False,
            "shuffle": False,
        },
    }
    if places is not None:
        loader_cfg["places"] = places
    return ppsci.constraint.SupervisedConstraint(
        loader_cfg,
        ppsci.loss.MSELoss("mean"),
        output_expr,
        name=name,
    )


def _train_global_batch_oracle(
    model,
    constraint_specs,
    epochs: int = 1,
    iters_per_epoch: int = 3,
    update_freq: int = 1,
    lbfgs: bool = False,
    lbfgs_line_search=None,
    use_amp: bool = False,
):
    """Run an implementation-independent single-device reference loop.

    Each step concatenates the exact slices yielded for rank 0 and rank 1 by
    `DistributedBatchSampler`. The mean MSE over the combined global batch has
    the exact mathematical gradient of the 2-rank DDP average, without touching
    any private `ppsci.solver.train` internals.
    """
    opt = (
        ppsci.optimizer.LBFGS(max_iter=2, line_search_fn=lbfgs_line_search)(model)
        if lbfgs
        else ppsci.optimizer.Adam(1e-3)(model)
    )
    scaler = paddle.amp.GradScaler(True) if use_amp else None

    # Precompute the exact per-rank batch streams seen by DistributedBatchSampler.
    streams = []
    for seed, output_expr, label_key, batch_size, n_samples in constraint_specs:
        r0_in, r0_lbl = _rank_data(seed, 0, n_samples=n_samples)
        r1_in, r1_lbl = _rank_data(seed, 1, n_samples=n_samples)
        r0_batches = list(
            paddle.io.DistributedBatchSampler(
                list(range(n_samples)),
                batch_size=batch_size,
                shuffle=False,
                drop_last=False,
                num_replicas=2,
                rank=0,
            )
        )
        r1_batches = list(
            paddle.io.DistributedBatchSampler(
                list(range(n_samples)),
                batch_size=batch_size,
                shuffle=False,
                drop_last=False,
                num_replicas=2,
                rank=1,
            )
        )
        batches = []
        for s0, s1 in zip(r0_batches, r1_batches):
            inp = {
                k: np.concatenate([r0_in[k][s0], r1_in[k][s1]], axis=0) for k in r0_in
            }
            lbl = np.concatenate([r0_lbl["u"][s0], r1_lbl["u"][s1]], axis=0)
            batches.append((inp, lbl))
        streams.append((output_expr, label_key, batches))

    def _compute_loss(step_idx: int):
        total = None
        for output_expr, label_key, batches in streams:
            inp_np, lbl_np = batches[step_idx % len(batches)]
            inp = {
                k: paddle.to_tensor(v, stop_gradient=False) for k, v in inp_np.items()
            }
            lbl = paddle.to_tensor(lbl_np)
            out = model(inp)
            data = {**inp, **out}
            for name, expr in output_expr.items():
                out[name] = expr(data)
            clear_ad()
            loss = paddle.nn.functional.mse_loss(out[label_key], lbl, reduction="mean")
            total = loss if total is None else total + loss
        if update_freq > 1:
            total = total / update_freq
        return total

    step_idx = 0
    for _ in range(epochs):
        for iter_id in range(1, iters_per_epoch + 1):
            if lbfgs:

                def closure():
                    opt.clear_grad()
                    loss = _compute_loss(step_idx)
                    loss.backward()
                    return loss

                opt.step(closure)
            else:
                if use_amp:
                    with paddle.amp.auto_cast(level="O1"):
                        loss = _compute_loss(step_idx)
                    scaled = scaler.scale(loss)
                    scaled.backward()
                else:
                    loss = _compute_loss(step_idx)
                    loss.backward()
                if iter_id % update_freq == 0 or iter_id == iters_per_epoch:
                    if use_amp:
                        scaler.minimize(opt, scaled)
                    else:
                        opt.step()
                    opt.clear_grad()
            step_idx += 1


def _assert_ranks_equal(model, tag: str):
    """Verify both ranks hold identical parameter values."""
    rank = dist.get_rank()
    for name, param in model.named_parameters():
        ref = param.detach().clone()
        dist.broadcast(ref, src=0)
        if rank != 0:
            np.testing.assert_allclose(
                param.numpy(),
                ref.numpy(),
                rtol=1e-5,
                atol=1e-5,
                err_msg=f"{tag}: rank {rank} diverged from rank 0 on {name}",
            )


def _assert_models_close(model_a, model_b, tag: str, rtol=1e-4, atol=1e-4):
    for (name, pa), (_, pb) in zip(
        model_a.named_parameters(), model_b.named_parameters()
    ):
        np.testing.assert_allclose(
            pa.numpy(),
            pb.numpy(),
            rtol=rtol,
            atol=atol,
            err_msg=f"{tag}: mismatch on {name}",
        )


def _run_with_fallback_spy(fn):
    """Run `fn()` and return how many times `hpu.fused_allreduce_gradients` ran."""
    calls = 0
    orig = train_module.hpu.fused_allreduce_gradients

    def _spy(params, hcg):
        nonlocal calls
        calls += 1
        return orig(params, hcg)

    train_module.hpu.fused_allreduce_gradients = _spy
    try:
        fn()
    finally:
        train_module.hpu.fused_allreduce_gradients = orig
    return calls


def _unwrap_model(model):
    if isinstance(model, paddle.DataParallel):
        return model._layers
    return model


def _run_sync_case(
    tag: str,
    seed: int,
    model_factory,
    constraint_specs,
    out_dir: Path,
    expected_fallbacks: int,
    epochs: int = 1,
    iters_per_epoch: int = 3,
    update_freq: int = 1,
    lbfgs: bool = False,
    lbfgs_line_search=None,
    use_amp: bool = False,
    cuda_graph: bool = False,
    find_unused_parameters: bool = False,
    places=None,
    rtol: float = 1e-4,
    atol: float = 1e-4,
):
    """Train both a global-batch oracle and a 2-GPU Solver and compare weights."""
    paddle.seed(seed)
    m_ref = model_factory()
    m_ddp = model_factory()
    m_ddp.set_state_dict(m_ref.state_dict())

    constraints = {
        f"C{i}": _make_sup_constraint(
            c_seed,
            expr,
            label_key=lbl_key,
            batch_size=bs,
            n_samples=n_s,
            name=f"C{i}",
            places=places,
        )
        for i, (c_seed, expr, lbl_key, bs, n_s) in enumerate(constraint_specs)
    }
    opt = (
        ppsci.optimizer.LBFGS(max_iter=2, line_search_fn=lbfgs_line_search)(m_ddp)
        if lbfgs
        else ppsci.optimizer.Adam(1e-3)(m_ddp)
    )
    if find_unused_parameters:
        cfg = OmegaConf.create(
            SolverConfig(
                mode="train",
                output_dir=str(out_dir),
                log_freq=100,
                device="gpu",
                use_amp=use_amp,
                amp_level="O1",
                TRAIN=TrainConfig(
                    epochs=epochs,
                    iters_per_epoch=iters_per_epoch,
                    update_freq=update_freq,
                    find_unused_parameters=True,
                    ema={"use_ema": False},
                    swa={"use_swa": False},
                ),
                EVAL=EvalConfig(),
                INFER=InferConfig(),
            ).model_dump()
        )
        solver = ppsci.solver.Solver(
            m_ddp,
            constraints,
            optimizer=opt,
            cfg=cfg,
        )
    else:
        solver = ppsci.solver.Solver(
            m_ddp,
            constraints,
            output_dir=str(out_dir),
            optimizer=opt,
            epochs=epochs,
            iters_per_epoch=iters_per_epoch,
            update_freq=update_freq,
            use_amp=use_amp,
            amp_level="O1",
            log_freq=100,
            device="gpu",
        )
    if cuda_graph:
        solver.cuda_graph = True
    if lbfgs:
        assert solver.optimizer is opt, f"{tag}: Solver must keep LBFGS unwrapped"

    _train_global_batch_oracle(
        m_ref,
        constraint_specs,
        epochs=epochs,
        iters_per_epoch=iters_per_epoch,
        update_freq=update_freq,
        lbfgs=lbfgs,
        lbfgs_line_search=lbfgs_line_search,
        use_amp=use_amp,
    )
    fallback_calls = _run_with_fallback_spy(solver.train)
    assert (
        fallback_calls == expected_fallbacks
    ), f"{tag}: expected {expected_fallbacks} fallback calls, got {fallback_calls}"
    _assert_ranks_equal(solver.model, tag)
    _assert_models_close(m_ref, _unwrap_model(solver.model), tag, rtol=rtol, atol=atol)
    return solver


def _case_pinn_2nd_order_multibucket(base_dir: Path):
    """Multi-constraint 2nd-order PINN with multiple EagerReducer buckets."""
    specs = [
        (
            101,
            {
                "pde": lambda out: hessian(out["u"], out["x"])
                + jacobian(out["u"], out["y"])
            },
            "pde",
            8,
            48,
        ),
        (102, {"u": lambda out: out["u"]}, "u", 8, 48),
    ]
    # 3x512 MLP is ~2.1 MB -> splits across >1 bucket under 1 MB last_comm_buffer_size.
    solver = _run_sync_case(
        "pinn_2nd_order_multibucket",
        seed=11,
        model_factory=lambda: ppsci.arch.MLP(("x", "y"), ("u",), 3, 512),
        constraint_specs=specs,
        out_dir=base_dir / "pinn2",
        expected_fallbacks=0,
    )
    assert (
        len(solver.model.group_indices) > 1
    ), f"expected multi-bucket reducer, got {len(solver.model.group_indices)} bucket"


def _case_pure_derivative_unused_bias(base_dir: Path):
    """Pure-derivative PINN where output layer bias vanishes from the loss graph."""
    specs = [(103, {"du": lambda out: jacobian(out["u"], out["x"])}, "du", 8, 48)]
    _run_sync_case(
        "pure_derivative",
        seed=12,
        model_factory=lambda: ppsci.arch.MLP(("x", "y"), ("u",), 3, 16),
        constraint_specs=specs,
        out_dir=base_dir / "pure_deriv",
        expected_fallbacks=0,
    )


def _case_grad_accumulation(base_dir: Path):
    """update_freq=2 over 2 epochs x 3 iters (covers regular, tail, and multi-epoch)."""
    specs = [(201, {"du": lambda out: jacobian(out["u"], out["x"])}, "du", 8, 48)]
    _run_sync_case(
        "grad_accum",
        seed=21,
        model_factory=lambda: ppsci.arch.MLP(("x", "y"), ("u",), 3, 16),
        constraint_specs=specs,
        out_dir=base_dir / "accum",
        expected_fallbacks=0,
        epochs=2,
        iters_per_epoch=3,
        update_freq=2,
    )


def _case_amp_o1_pinn(base_dir: Path):
    """AMP O1 + GradScaler with PINN jacobian uses EagerReducer."""
    specs = [
        (
            251,
            {"u": lambda out: out["u"] + jacobian(out["u"], out["x"])},
            "u",
            8,
            48,
        )
    ]
    _run_sync_case(
        "amp_o1_pinn",
        seed=25,
        model_factory=lambda: ppsci.arch.MLP(("x", "y"), ("u",), 3, 16),
        constraint_specs=specs,
        out_dir=base_dir / "amp_o1",
        expected_fallbacks=0,
        use_amp=True,
        rtol=5e-3,
        atol=5e-3,
    )


def _case_model_list_fallback(base_dir: Path):
    """ModelList falls back to `hpu.fused_allreduce_gradients` and matches oracle."""
    specs = [
        (302, {"u": lambda out: out["u"] + jacobian(out["u"], out["x"])}, "u", 8, 48),
        (303, {"v": lambda out: out["v"]}, "v", 8, 48),
    ]
    _run_sync_case(
        "model_list_fallback",
        seed=32,
        model_factory=lambda: ppsci.arch.ModelList(
            (
                ppsci.arch.MLP(("x", "y"), ("u",), 2, 16),
                ppsci.arch.MLP(("x", "y"), ("v",), 2, 16),
            )
        ),
        constraint_specs=specs,
        out_dir=base_dir / "ml_fallback",
        expected_fallbacks=3,
    )


def _case_mtl_pcgrad_and_gradnorm(base_dir: Path):
    """PCGrad falls back; GradNorm (calling paddle.grad on params) uses EagerReducer."""
    # PCGrad
    paddle.seed(41)
    model_pc = ppsci.arch.MLP(("x", "y"), ("u",), 2, 16)
    init_w = model_pc.state_dict()["linears.0.weight"].numpy().copy()
    c1 = _make_sup_constraint(
        401, {"u": lambda out: out["u"]}, label_key="u", name="C1"
    )
    c2 = _make_sup_constraint(
        402,
        {"du": lambda out: out["u"] + jacobian(out["u"], out["x"])},
        label_key="du",
        name="C2",
    )
    solver_pc = ppsci.solver.Solver(
        model_pc,
        {"C1": c1, "C2": c2},
        output_dir=str(base_dir / "pcgrad"),
        optimizer=ppsci.optimizer.Adam(1e-2)(model_pc),
        loss_aggregator=ppsci.loss.mtl.PCGrad(model_pc),
        epochs=1,
        iters_per_epoch=2,
        log_freq=100,
        device="gpu",
    )
    fallback_calls = _run_with_fallback_spy(solver_pc.train)
    assert fallback_calls == 2, f"pcgrad: expected 2 fallbacks, got {fallback_calls}"
    _assert_ranks_equal(solver_pc.model, "pcgrad")
    assert not np.allclose(
        solver_pc.model._layers.state_dict()["linears.0.weight"].numpy(), init_w
    )

    # GradNorm (calls paddle.grad(loss_i, params, retain_graph=True) before backward)
    paddle.seed(42)
    model_gn = ppsci.arch.MLP(("x", "y"), ("u",), 2, 16)
    c1_gn = _make_sup_constraint(
        403, {"u": lambda out: out["u"]}, label_key="u", name="C1"
    )
    c2_gn = _make_sup_constraint(
        404,
        {"du": lambda out: jacobian(out["u"], out["x"])},
        label_key="du",
        name="C2",
    )
    solver_gn = ppsci.solver.Solver(
        model_gn,
        {"C1": c1_gn, "C2": c2_gn},
        output_dir=str(base_dir / "gradnorm"),
        optimizer=ppsci.optimizer.Adam(1e-2)(model_gn),
        loss_aggregator=ppsci.loss.mtl.GradNorm(model_gn, num_losses=2, update_freq=1),
        epochs=1,
        iters_per_epoch=2,
        log_freq=100,
        device="gpu",
    )
    fallback_calls = _run_with_fallback_spy(solver_gn.train)
    assert fallback_calls == 0, f"gradnorm: expected 0 fallbacks, got {fallback_calls}"
    _assert_ranks_equal(solver_gn.model, "gradnorm")


def _case_recompute_reentrant_and_non_reentrant(base_dir: Path):
    """Reentrant recompute falls back; non-reentrant recompute uses EagerReducer."""
    specs = [(501, {"u": lambda out: out["u"]}, "u", 8, 48)]
    for use_reentrant in (True, False):
        _run_sync_case(
            f"recompute_reentrant_{use_reentrant}",
            seed=51,
            model_factory=lambda flag=use_reentrant: _RecomputeMLP(use_reentrant=flag),
            constraint_specs=specs,
            out_dir=base_dir / f"recomp_{use_reentrant}",
            expected_fallbacks=3 if use_reentrant else 0,
        )


def _case_stopped_loss_does_not_corrupt_reducer(base_dir: Path):
    """A loss with `stop_gradient=True` must not arm or poison `EagerReducer`."""

    class _StopFirstStepSum(ppsci.loss.mtl.Sum):
        def __call__(self, losses, step=0):
            total = super().__call__(losses, step)
            if step == 0:
                assert total.grad_fn is not None
                total.stop_gradient = True
            return total

    paddle.seed(58)
    model = ppsci.arch.MLP(("x", "y"), ("u",), 2, 16)
    solver = ppsci.solver.Solver(
        model,
        {"U": _make_sup_constraint(581, {"u": lambda out: out["u"]}, name="U")},
        output_dir=str(base_dir / "stopped_loss"),
        optimizer=ppsci.optimizer.Adam(1e-2)(model),
        loss_aggregator=_StopFirstStepSum(),
        epochs=1,
        iters_per_epoch=2,
        log_freq=100,
        device="gpu",
    )
    # Step 0 has stop_gradient=True (falls back cleanly); step 1 uses EagerReducer.
    fallback_calls = _run_with_fallback_spy(solver.train)
    assert (
        fallback_calls == 1
    ), f"stopped_loss recovery: expected 1 fallback on step 0, got {fallback_calls}"
    _assert_ranks_equal(solver.model, "stopped_loss_recovery")


def _case_lbfgs_pinn(base_dir: Path):
    """L-BFGS closure syncs via EagerReducer with and without strong_wolfe."""
    specs = [
        (601, {"u": lambda out: out["u"] + jacobian(out["u"], out["x"])}, "u", 8, 48)
    ]
    for line_search in (None, "strong_wolfe"):
        tag = f"lbfgs_pinn_{line_search or 'fixed'}"
        _run_sync_case(
            tag,
            seed=61,
            model_factory=lambda: ppsci.arch.MLP(("x", "y"), ("u",), 2, 16),
            constraint_specs=specs,
            out_dir=base_dir / tag,
            expected_fallbacks=0,
            iters_per_epoch=2,
            lbfgs=True,
            lbfgs_line_search=line_search,
        )


def _case_find_unused_parameters_dynamic_graph(base_dir: Path):
    """Dynamic-graph model works with `find_unused_parameters=True` without leaking."""
    specs = [(651, {"u": lambda out: out["u"]}, "u", 8, 48)]
    solver_dyn = _run_sync_case(
        "dynamic_graph_find_unused",
        seed=65,
        model_factory=_StepSwitchMLP,
        constraint_specs=specs,
        out_dir=base_dir / "dyn_find_unused",
        expected_fallbacks=0,
        iters_per_epoch=3,
        find_unused_parameters=True,
    )
    assert solver_dyn.model.find_unused_parameters is True, (
        "find_unused_parameters=True must propagate to DataParallel, "
        f"got {solver_dyn.model.find_unused_parameters}"
    )

    # Verify cfg.TRAIN.find_unused_parameters=True propagates to DataParallel.
    cfg = OmegaConf.create(
        SolverConfig(
            mode="train",
            output_dir=str(base_dir / "dyn_cfg"),
            log_freq=100,
            device="gpu",
            TRAIN=TrainConfig(
                epochs=1,
                iters_per_epoch=3,
                find_unused_parameters=True,
                ema={"use_ema": False},
                swa={"use_swa": False},
            ),
            EVAL=EvalConfig(),
            INFER=InferConfig(),
        ).model_dump()
    )
    solver_cfg = ppsci.solver.Solver(_StepSwitchMLP(), cfg=cfg)
    assert solver_cfg.model.find_unused_parameters is True, (
        "cfg.TRAIN.find_unused_parameters=True must propagate to DataParallel, "
        f"got {solver_cfg.model.find_unused_parameters}"
    )

    # Subsequent default Solver must not inherit find_unused_parameters=True.
    solver_default = ppsci.solver.Solver(
        ppsci.arch.MLP(("x", "y"), ("u",), 2, 16),
        output_dir=str(base_dir / "dyn_default"),
        device="gpu",
    )
    assert solver_default.model.find_unused_parameters is False, (
        "default Solver must not inherit find_unused_parameters=True, "
        f"got {solver_default.model.find_unused_parameters}"
    )


def _case_cuda_graph_multibucket_fallback(base_dir: Path):
    """CUDA Graph keeps allreduce outside the captured graph on multi-bucket DDP."""
    specs = [
        (701, {"u": lambda out: out["u"] + jacobian(out["u"], out["x"])}, "u", 8, 48)
    ]
    solver = _run_sync_case(
        "cuda_graph_multibucket",
        seed=71,
        model_factory=lambda: ppsci.arch.MLP(("x", "y"), ("u",), 3, 512),
        constraint_specs=specs,
        out_dir=base_dir / "cg",
        expected_fallbacks=4,
        iters_per_epoch=4,
        cuda_graph=True,
        places=paddle.CPUPlace(),
    )
    assert (
        len(solver.model.group_indices) > 1
    ), f"expected multi-bucket reducer, got {len(solver.model.group_indices)} bucket"


def main():
    base_dir = Path(sys.argv[1])
    _case_pinn_2nd_order_multibucket(base_dir)
    _case_pure_derivative_unused_bias(base_dir)
    _case_grad_accumulation(base_dir)
    _case_amp_o1_pinn(base_dir)
    _case_model_list_fallback(base_dir)
    _case_mtl_pcgrad_and_gradnorm(base_dir)
    _case_recompute_reentrant_and_non_reentrant(base_dir)
    _case_stopped_loss_does_not_corrupt_reducer(base_dir)
    _case_lbfgs_pinn(base_dir)
    _case_find_unused_parameters_dynamic_graph(base_dir)
    _case_cuda_graph_multibucket_fallback(base_dir)
    print(f"RANK{dist.get_rank()}_DEFERRED_SYNC_OK", flush=True)
    dist.barrier()


if __name__ == "__main__":
    main()
