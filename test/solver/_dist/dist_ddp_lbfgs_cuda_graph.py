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

"""Real 2-GPU DDP tests for L-BFGS + CUDA Graph.

Launched via `paddle.distributed.launch --devices ...` from
`test/solver/test_solver_distributed.py`.
"""

import sys
from pathlib import Path

import numpy as np
import paddle
import paddle.distributed as dist
from paddle.distributed.fleet.utils import hybrid_parallel_util as hpu

import ppsci
from ppsci.autodiff import jacobian


def _make_dataset_arrays(seed: int, n_samples: int):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, size=(n_samples, 1)).astype("float32")
    y = rng.uniform(-1.0, 1.0, size=(n_samples, 1)).astype("float32")
    target = (np.sin(x) + 0.5 * y).astype("float32")
    return x, y, target


def _unwrap_model(model):
    return model._layers if isinstance(model, paddle.DataParallel) else model


def _make_sup_constraint(
    seed: int,
    expr,
    label_key: str,
    batch_size: int,
    n_samples: int,
    name: str,
    drop_last: bool = True,
    stage_on_host: bool = True,
):
    x, y, target = _make_dataset_arrays(seed, n_samples)
    prev_flag = ppsci.constraint.Constraint.USE_CUDA_GRAPH
    ppsci.constraint.Constraint.USE_CUDA_GRAPH = stage_on_host
    try:
        return ppsci.constraint.SupervisedConstraint(
            {
                "dataset": {
                    "name": "NamedArrayDataset",
                    "input": {"x": x, "y": y},
                    "label": {label_key: target},
                },
                "batch_size": batch_size,
                "sampler": {
                    "name": "BatchSampler",
                    "drop_last": drop_last,
                    "shuffle": False,
                },
                "num_workers": 0,
            },
            ppsci.loss.MSELoss("mean"),
            output_expr=expr,
            name=name,
        )
    finally:
        ppsci.constraint.Constraint.USE_CUDA_GRAPH = prev_flag


def _train_global_oracle(
    model,
    seed: int,
    expr,
    label_key: str,
    per_rank_bs: int,
    n_samples: int,
    iters_per_epoch: int,
    line_search_fn,
):
    """Run single-process global-batch L-BFGS on identical sharded batches."""
    x_all, y_all, t_all = _make_dataset_arrays(seed, n_samples)
    world_size = dist.get_world_size()
    global_bs = per_rank_bs * world_size
    opt = paddle.optimizer.LBFGS(
        learning_rate=1.0,
        max_iter=2,
        line_search_fn=line_search_fn,
        parameters=list(model.parameters()),
    )
    loss_fn = ppsci.loss.MSELoss("mean")

    for step in range(iters_per_epoch):
        start = step * global_bs
        end = start + global_bs
        bx = paddle.to_tensor(x_all[start:end])
        by = paddle.to_tensor(y_all[start:end])
        bt = paddle.to_tensor(t_all[start:end])
        bx.stop_gradient = False
        by.stop_gradient = False

        def closure():
            opt.clear_grad()
            out = model({"x": bx, "y": by})
            data = {"x": bx, "y": by, **out}
            pred = {k: fn(data) for k, fn in expr.items()}
            ppsci.autodiff.clear()
            losses = loss_fn(pred, {label_key: bt}, None)
            total = sum(losses.values())
            total.backward()
            return total.detach()

        opt.step(closure)


def _assert_ranks_equal(tensors, tag: str):
    for idx, tensor in enumerate(tensors):
        local = tensor.detach().clone()
        gathered = []
        dist.all_gather(gathered, local)
        ref = gathered[0].numpy()
        for rank_idx in range(1, len(gathered)):
            np.testing.assert_allclose(
                ref,
                gathered[rank_idx].numpy(),
                rtol=0.0,
                atol=0.0,
                err_msg=f"{tag}: rank 0 vs rank {rank_idx} divergence on tensor #{idx}",
            )


def _run_with_allreduce_spy(fn):
    calls = 0
    orig = hpu.fused_allreduce_gradients

    def _spy(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig(*args, **kwargs)

    hpu.fused_allreduce_gradients = _spy
    try:
        fn()
    finally:
        hpu.fused_allreduce_gradients = orig
    return calls


def _case_lbfgs_cuda_graph_ddp(base_dir: Path):
    """5-layer PINN MLP (>= 10 params -> SplitFunctor) matches global oracle."""
    expr = {"u": lambda out: out["u"] + jacobian(out["u"], out["x"])}
    n_samples = 3 * 8 * dist.get_world_size()
    for line_search in (None, "strong_wolfe"):
        tag = f"lbfgs_cg_ddp_{line_search or 'fixed'}"
        paddle.seed(73)
        m_ref = ppsci.arch.MLP(("x", "y"), ("u",), 5, 16)
        m_ddp = ppsci.arch.MLP(("x", "y"), ("u",), 5, 16)
        m_ddp.set_state_dict(m_ref.state_dict())

        cst = _make_sup_constraint(
            711, expr, "u", batch_size=8, n_samples=n_samples, name="C0"
        )
        opt = ppsci.optimizer.LBFGS(max_iter=2, line_search_fn=line_search)(m_ddp)
        solver = ppsci.solver.Solver(
            m_ddp,
            {"C0": cst},
            output_dir=str(base_dir / tag),
            optimizer=opt,
            epochs=1,
            iters_per_epoch=2,
            log_freq=100,
            device="gpu",
        )
        solver.cuda_graph = True

        _train_global_oracle(
            m_ref,
            seed=711,
            expr=expr,
            label_key="u",
            per_rank_bs=8,
            n_samples=n_samples,
            iters_per_epoch=2,
            line_search_fn=line_search,
        )

        allreduce_calls = _run_with_allreduce_spy(solver.train)
        func_evals = solver.optimizer.state_dict()["state"]["func_evals"]
        assert func_evals >= 3, f"{tag}: expected >= 3 closure evals, got {func_evals}"
        assert (
            allreduce_calls == func_evals
        ), f"{tag}: expected {func_evals} allreduce calls, got {allreduce_calls}"

        runner = getattr(solver, "_cuda_graph_runner", None)
        assert (
            runner is not None and runner.graph is not None
        ), f"{tag}: expected captured CUDA Graph"
        assert (
            runner.gradient_handles_valid()
        ), f"{tag}: gradient handles became invalid after fused_allreduce_gradients"

        unwrapped = _unwrap_model(solver.model)
        _assert_ranks_equal(list(unwrapped.parameters()), tag)
        for name, ref_w in m_ref.state_dict().items():
            np.testing.assert_allclose(
                unwrapped.state_dict()[name].numpy(),
                ref_w.numpy(),
                rtol=1e-5,
                atol=1e-6,
                err_msg=f"{tag}: mismatch vs global oracle on {name}",
            )


def _case_drop_last_false_ddp(base_dir: Path):
    """Multi-GPU DDP with drop_last=False (per-rank [8, 8, 2] tail) matches eager."""
    expr = {"u": lambda out: out["u"] + jacobian(out["u"], out["x"])}
    world_size = dist.get_world_size()
    # Non-multiple of world_size -> ceil(n_samples / world_size) == 18 -> [8, 8, 2]
    n_samples = 2 * 8 * world_size + world_size + 1
    for use_lbfgs, update_freq in ((False, 1), (False, 2), (True, 1)):
        tag = f"drop_last_false_{'lbfgs' if use_lbfgs else f'adam_uf{update_freq}'}"

        def _run_ddp(use_cg: bool):
            paddle.seed(97)
            model = ppsci.arch.MLP(("x", "y"), ("u",), 3, 16)
            cst = _make_sup_constraint(
                911,
                expr,
                "u",
                batch_size=8,
                n_samples=n_samples,
                name="C0",
                drop_last=False,
            )
            opt = (
                ppsci.optimizer.LBFGS(max_iter=2, line_search_fn="strong_wolfe")(model)
                if use_lbfgs
                else ppsci.optimizer.Adam(1e-2)(model)
            )
            solver = ppsci.solver.Solver(
                model,
                {"C0": cst},
                output_dir=str(base_dir / f"{tag}_{use_cg}"),
                optimizer=opt,
                epochs=2,
                iters_per_epoch=3,
                update_freq=update_freq,
                log_freq=100,
                device="gpu",
            )
            if use_cg:
                solver.cuda_graph = True
            solver.train()
            return solver

        ref = _run_ddp(False)
        got = _run_ddp(True)
        runner = got._cuda_graph_runner
        assert (
            runner is not None and runner.graph is not None
        ), f"{tag}: expected captured CUDA Graph"
        assert (
            runner.gradient_handles_valid()
        ), f"{tag}: gradient handles became invalid after drop_last=False tail batch"

        got_m = _unwrap_model(got.model)
        ref_m = _unwrap_model(ref.model)
        _assert_ranks_equal(list(got_m.parameters()), tag)
        for name, ref_w in ref_m.state_dict().items():
            np.testing.assert_allclose(
                got_m.state_dict()[name].numpy(),
                ref_w.numpy(),
                rtol=0.0,
                atol=0.0,
                err_msg=f"{tag}: mismatch vs eager DDP on {name}",
            )


def _case_mtl_cuda_graph_ddp(base_dir: Path):
    """Multi-GPU DDP with NTK/GradNorm + drop_last=False + update_freq matches eager."""
    expr_u = {"u": lambda out: out["u"]}
    expr_pde = {"pde": lambda out: out["u"] + jacobian(out["u"], out["x"])}
    world_size = dist.get_world_size()
    # Non-multiple of world_size -> ceil(n_samples / world_size) == 18 -> [8, 8, 2]
    n_samples = 2 * 8 * world_size + world_size + 1
    for agg_name, grad_accum_freq in (("NTK", 1), ("GradNorm", 2)):
        tag = f"mtl_{agg_name}_uf{grad_accum_freq}"

        def _run_ddp(use_cg: bool):
            paddle.seed(181)
            model = ppsci.arch.MLP(("x", "y"), ("u",), 3, 16)
            c0 = _make_sup_constraint(
                921,
                expr_u,
                "u",
                batch_size=8,
                n_samples=n_samples,
                name="C0",
                drop_last=False,
                stage_on_host=use_cg,
            )
            c1 = _make_sup_constraint(
                922,
                expr_pde,
                "pde",
                batch_size=8,
                n_samples=n_samples,
                name="C1",
                drop_last=False,
                stage_on_host=use_cg,
            )
            agg = (
                ppsci.loss.mtl.NTK(model, num_losses=2, update_freq=2)
                if agg_name == "NTK"
                else ppsci.loss.mtl.GradNorm(
                    model, num_losses=2, update_freq=2, momentum=0.5
                )
            )
            opt = ppsci.optimizer.Adam(1e-2)(model)
            solver = ppsci.solver.Solver(
                model,
                {"C0": c0, "C1": c1},
                output_dir=str(base_dir / f"{tag}_{use_cg}"),
                optimizer=opt,
                loss_aggregator=agg,
                epochs=2,
                iters_per_epoch=3,
                update_freq=grad_accum_freq,
                log_freq=100,
                device="gpu",
            )
            if use_cg:
                solver.cuda_graph = True
            solver.train()
            return solver

        ref = _run_ddp(False)
        got = _run_ddp(True)
        runner = got._cuda_graph_runner
        assert (
            runner is not None and runner.graph is not None
        ), f"{tag}: expected captured CUDA Graph"
        assert (
            runner.gradient_handles_valid()
        ), f"{tag}: gradient handles became invalid after MTL update step"

        got_m = _unwrap_model(got.model)
        ref_m = _unwrap_model(ref.model)
        _assert_ranks_equal(list(got_m.parameters()), tag)
        for name, ref_w in ref_m.state_dict().items():
            np.testing.assert_allclose(
                got_m.state_dict()[name].numpy(),
                ref_w.numpy(),
                rtol=0.0,
                atol=0.0,
                err_msg=f"{tag}: mismatch vs eager DDP on {name}",
            )
        np.testing.assert_allclose(
            got.loss_aggregator.weight.numpy(),
            ref.loss_aggregator.weight.numpy(),
            rtol=0.0,
            atol=0.0,
            err_msg=f"{tag}: mismatch vs eager DDP on aggregator weight",
        )


def _case_amp_cuda_graph_ddp(base_dir: Path):
    """Multi-GPU DDP with AMP O1/O2, dynamic scale growth, and asymmetric rank-0 inf."""
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    # Non-multiple of world_size -> ceil(n_samples / world_size) == 18 -> [8, 8, 2]
    n_samples = 2 * 8 * world_size + world_size + 1
    x_base, y_base, target_base = _make_dataset_arrays(931, n_samples)

    # Inject inf overflow ONLY on rank 0's 2nd batch (samples 8..15 on rank 0)
    # so rank 0 produces inf while other ranks produce finite gradients;
    # allreduce before scaler.minimize must propagate inf and back off in lockstep.
    target_asym = target_base.copy()
    if rank == 0:
        for idx in range(8 * world_size, min(16 * world_size, n_samples), world_size):
            target_asym[idx] = 1e20

    class _MixedNormMLP(ppsci.arch.Arch):
        def __init__(self):
            super().__init__()
            self.input_keys = ("x", "y")
            self.output_keys = ("u",)
            self.fc1 = paddle.nn.Linear(2, 16)
            self.norm = paddle.nn.LayerNorm(16)
            self.fc2 = paddle.nn.Linear(16, 1)

        def forward(self, inp):
            h = paddle.concat([inp["x"], inp["y"]], axis=-1)
            h = paddle.nn.functional.tanh(self.norm(self.fc1(h)))
            return {"u": self.fc2(h)}

    for amp_level, grad_accum_freq in (("O1", 1), ("O1", 2), ("O2", 1), ("O2", 2)):
        tag = f"amp_{amp_level}_uf{grad_accum_freq}"

        def _run_ddp(use_cg: bool):
            paddle.seed(197)
            model = _MixedNormMLP()
            prev_flag = ppsci.constraint.Constraint.USE_CUDA_GRAPH
            ppsci.constraint.Constraint.USE_CUDA_GRAPH = use_cg
            try:
                cst = ppsci.constraint.SupervisedConstraint(
                    {
                        "dataset": {
                            "name": "NamedArrayDataset",
                            "input": {"x": x_base, "y": y_base},
                            "label": {"u": target_asym},
                        },
                        "batch_size": 8,
                        "sampler": {
                            "name": "BatchSampler",
                            "drop_last": False,
                            "shuffle": False,
                        },
                        "num_workers": 0,
                    },
                    ppsci.loss.MSELoss("mean"),
                    output_expr={"u": lambda out: out["u"]},
                    name="C0",
                )
            finally:
                ppsci.constraint.Constraint.USE_CUDA_GRAPH = prev_flag

            opt = ppsci.optimizer.Adam(1e-2)(model)
            solver = ppsci.solver.Solver(
                model,
                {"C0": cst},
                output_dir=str(base_dir / f"{tag}_{use_cg}"),
                optimizer=opt,
                epochs=2,
                iters_per_epoch=3,
                update_freq=grad_accum_freq,
                use_amp=True,
                amp_level=amp_level,
                log_freq=100,
                device="gpu",
            )
            if use_cg:
                solver.cuda_graph = True
            solver.scaler.set_init_loss_scaling(1024.0)
            solver.scaler.set_incr_every_n_steps(2)
            solver.train()
            return solver

        ref = _run_ddp(False)
        got = _run_ddp(True)
        runner = got._cuda_graph_runner
        assert (
            runner is not None and runner.graph is not None
        ), f"{tag}: expected captured CUDA Graph"
        assert (
            runner.gradient_handles_valid()
        ), f"{tag}: gradient handles became invalid under AMP DDP"

        got_m = _unwrap_model(got.model)
        ref_m = _unwrap_model(ref.model)
        _assert_ranks_equal(list(got_m.parameters()), tag)
        _assert_ranks_equal([got.scaler._scale], f"{tag}_scale")
        assert got.scaler.get_scale() == ref.scaler.get_scale(), (
            f"{tag}: scale mismatch cg={got.scaler.get_scale()} "
            f"vs eager={ref.scaler.get_scale()}"
        )
        assert got.scaler.get_scale() < 1024.0, (
            f"{tag}: expected asymmetric rank-0 inf backoff below 1024.0, "
            f"got {got.scaler.get_scale()}"
        )

        # On 4+ GPUs with AMP O2, EagerReducer (25MB reverse buckets) and
        # hpu.fused_allreduce_gradients (128MB forward buckets) pack FP16 grads
        # at different NCCL ring offsets, causing a 1-ULP FP16 reduction-order
        # difference (~6e-5 to 1.2e-4 after unscaling); 2-GPU O1/O2 and 4-GPU O1
        # remain bit-exact (rtol=0.0, atol=0.0).
        if amp_level == "O2" and world_size > 2:
            rtol, atol = 1e-3, 2e-4
        else:
            rtol, atol = 0.0, 0.0
        for name, ref_w in ref_m.state_dict().items():
            np.testing.assert_allclose(
                got_m.state_dict()[name].numpy(),
                ref_w.numpy(),
                rtol=rtol,
                atol=atol,
                err_msg=f"{tag}: mismatch vs eager DDP on {name}",
            )


def main():
    base_dir = Path(sys.argv[1])
    _case_lbfgs_cuda_graph_ddp(base_dir)
    _case_drop_last_false_ddp(base_dir)
    _case_mtl_cuda_graph_ddp(base_dir)
    _case_amp_cuda_graph_ddp(base_dir)
    print(f"RANK{dist.get_rank()}_LBFGS_CG_DDP_OK", flush=True)
    dist.barrier()


if __name__ == "__main__":
    main()
