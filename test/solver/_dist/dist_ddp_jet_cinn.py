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

"""End-to-end 2-GPU DDP tests for `jet` and `cinn` integration."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any
from typing import Dict
from typing import List
from typing import Tuple

import numpy as np
import paddle
import paddle.distributed as dist
from omegaconf import DictConfig

import ppsci
from ppsci.loss import mtl
from ppsci.utils import config as config_module
from ppsci.utils import misc
from ppsci.utils import symbolic


class _Order3ODE(ppsci.equation.PDE):
    """3rd-order PDE (`u_xxx + u`) that works in both reverse mode and jet."""

    def __init__(self):
        super().__init__()
        x = self.create_symbols("x")
        u = self.create_function("u", (x,))
        self.add_equation("ode3", u.diff(x, 3) + u)


class _CoupledOrder3ODE(ppsci.equation.PDE):
    """Coupled 3rd-order PDE (`u_xxx + u + v`) for `ModelList` with jet/cinn."""

    def __init__(self):
        super().__init__()
        x = self.create_symbols("x")
        u = self.create_function("u", (x,))
        v = self.create_function("v", (x,))
        self.add_equation("coupled3", u.diff(x, 3) + u + v)


def _make_cfg(
    output_dir: Path,
    *,
    epochs: int = 1,
    iters_per_epoch: int = 5,
    cinn: bool = False,
    cuda_graph: bool = False,
    jet: bool = False,
) -> DictConfig:
    cfg = config_module.SolverConfig(
        output_dir=str(output_dir),
        log_freq=100,
        device="gpu",
        cinn=cinn,
        to_static=cinn,
        full_graph=cinn,
        cuda_graph=cuda_graph,
        jet=jet,
        TRAIN=config_module.TrainConfig(
            epochs=epochs,
            iters_per_epoch=iters_per_epoch,
            save_freq=0,
            save_latest=False,
            eval_during_train=False,
            eval_freq=0,
            ema=config_module.EMAConfig(use_ema=False),
            swa=config_module.SWAConfig(use_swa=False),
        ),
        EVAL=config_module.EvalConfig(eval_with_no_grad=False),
    )
    return DictConfig(cfg.model_dump())


def _find_jet_nodes(expr_dict: Dict[str, Any]) -> List[symbolic.JetNode]:
    nodes = []
    for expr in expr_dict.values():
        if isinstance(expr, symbolic.ComposedNode):
            for node in expr.callable_nodes:
                if isinstance(node, symbolic.JetNode):
                    nodes.append(node)
    return nodes


def _assert_arrays_ranks_equal(arrays: Dict[str, np.ndarray], tag: str) -> None:
    rank = dist.get_rank()
    for name, arr in arrays.items():
        ref = paddle.to_tensor(arr)
        dist.broadcast(ref, src=0)
        if rank != 0:
            np.testing.assert_allclose(
                arr,
                ref.numpy(),
                rtol=1e-5,
                atol=1e-5,
                err_msg=f"{tag}: rank {rank} diverged from rank 0 on {name}",
            )


def _train_and_capture(
    solver: ppsci.solver.Solver,
    raw_model: paddle.nn.Layer,
    snapshot_steps: Tuple[int, ...],
    tag: str,
) -> Tuple[List[float], Dict[int, Dict[str, np.ndarray]], Dict[str, np.ndarray]]:
    grads_by_step: Dict[int, Dict[str, np.ndarray]] = {}
    step_idx = 0
    orig_step = solver.optimizer.step

    def hooked_step(*args, **kwargs):
        nonlocal step_idx
        step_idx += 1
        if step_idx in snapshot_steps:
            snap: Dict[str, np.ndarray] = {}
            for pname, param in raw_model.named_parameters():
                if param.stop_gradient:
                    continue
                assert (
                    param.grad is not None
                ), f"{tag}: step {step_idx} missing grad for {pname}"
                g_np = param.grad.numpy().copy()
                assert np.all(
                    np.isfinite(g_np)
                ), f"{tag}: step {step_idx} non-finite grad for {pname}"
                snap[pname] = g_np
            grads_by_step[step_idx] = snap
        return orig_step(*args, **kwargs)

    solver.optimizer.step = hooked_step
    solver.train()
    paddle.device.cuda.synchronize()

    for s in snapshot_steps:
        _assert_arrays_ranks_equal(grads_by_step[s], f"{tag}_grad_step{s}")
    final_params = {
        pname: param.numpy().copy() for pname, param in raw_model.named_parameters()
    }
    _assert_arrays_ranks_equal(final_params, f"{tag}_final_params")

    losses = [float(v) for v in solver.train_loss_info["loss"].history]
    return losses, grads_by_step, final_params


def _assert_parity(
    ref: Tuple[List[float], Dict[int, Dict[str, np.ndarray]], Dict[str, np.ndarray]],
    cand: Tuple[List[float], Dict[int, Dict[str, np.ndarray]], Dict[str, np.ndarray]],
    tag: str,
    *,
    rtol: float = 1e-3,
    atol: float = 1e-4,
) -> None:
    ref_losses, ref_grads, ref_params = ref
    cand_losses, cand_grads, cand_params = cand
    np.testing.assert_allclose(
        cand_losses,
        ref_losses,
        rtol=rtol,
        atol=atol,
        err_msg=f"{tag}: loss mismatch",
    )
    for step_idx, ref_snap in ref_grads.items():
        for pname, ref_g in ref_snap.items():
            np.testing.assert_allclose(
                cand_grads[step_idx][pname],
                ref_g,
                rtol=rtol,
                atol=atol,
                err_msg=f"{tag}: step {step_idx} grad mismatch on {pname}",
            )
    for pname, ref_p in ref_params.items():
        np.testing.assert_allclose(
            cand_params[pname],
            ref_p,
            rtol=rtol,
            atol=atol,
            err_msg=f"{tag}: final weight mismatch on {pname}",
        )


def _case_jet_and_cinn_ddp(base_dir: Path) -> None:
    """Verify `jet`, `jet+cinn`, and `jet+cinn+cuda_graph` vs reverse DDP."""
    steps = 5

    def _run_mode(name: str, *, jet: bool, cinn: bool, cuda_graph: bool):
        misc.set_random_seed(42)
        ppsci.constraint.Constraint.USE_CUDA_GRAPH = cuda_graph
        try:
            raw_model = ppsci.arch.MLP(("x",), ("u",), 2, 16, activation="tanh")
            equation = {"ode3": _Order3ODE()}

            x_np = np.linspace(-1.0, 1.0, 64, dtype=np.float32).reshape([-1, 1])
            y_np = np.sin(x_np).astype(np.float32)
            pde = ppsci.constraint.SupervisedConstraint(
                {
                    "dataset": {
                        "name": "IterableNamedArrayDataset",
                        "input": {"x": x_np},
                        "label": {"ode3": y_np},
                    },
                },
                output_expr=dict(equation["ode3"].equations),
                loss=ppsci.loss.MSELoss("mean"),
                name="PDE",
            )
            val = ppsci.validate.SupervisedValidator(
                {
                    "dataset": {
                        "name": "IterableNamedArrayDataset",
                        "input": {"x": x_np},
                        "label": {"ode3": y_np},
                    },
                },
                ppsci.loss.MSELoss("mean"),
                dict(equation["ode3"].equations),
                metric={"MSE": ppsci.metric.MSE()},
                name="VAL",
            )
            optimizer = ppsci.optimizer.Adam(learning_rate=1e-3)(raw_model)
            cfg = _make_cfg(
                base_dir / f"ode3_{name}",
                epochs=1,
                iters_per_epoch=steps,
                cinn=cinn,
                cuda_graph=cuda_graph,
                jet=jet,
            )
            solver = ppsci.solver.Solver(
                raw_model,
                {"PDE": pde},
                optimizer=optimizer,
                equation=equation,
                validator={"VAL": val},
                loss_aggregator=mtl.Sum(),
                cfg=cfg,
            )

            pde_jets = _find_jet_nodes(solver.constraint["PDE"].output_expr)
            val_jets = _find_jet_nodes(solver.validator["VAL"].output_expr)
            if jet:
                assert (
                    len(pde_jets) == 1
                ), f"{name}: expected 1 JetNode on PDE, got {len(pde_jets)}"
                assert (
                    len(val_jets) == 1
                ), f"{name}: expected 1 JetNode on VAL, got {len(val_jets)}"
            else:
                assert (
                    len(pde_jets) == 0
                ), f"{name}: expected 0 JetNodes when jet=False, got {len(pde_jets)}"

            captured = _train_and_capture(solver, raw_model, (1, steps), f"ode3_{name}")

            if cinn:
                cache_len = len(solver.forward_helper.train_forward.program_cache)
                assert (
                    cache_len >= 1
                ), f"{name}: expected compiled CINN program, got cache_len={cache_len}"

            # Verify eval_forward with DataParallel finds JetNode and skips plain forward.
            plain_calls = []
            handle = raw_model.register_forward_pre_hook(
                lambda *args: plain_calls.append(1)
            )
            try:
                eval_metric, _ = solver.eval()
            finally:
                handle.remove()

            if jet:
                assert len(plain_calls) == 0, (
                    f"{name}: eval_forward ran plain forward {len(plain_calls)} times "
                    "instead of using JetNode"
                )
            else:
                assert (
                    len(plain_calls) > 0
                ), f"{name}: expected plain forward calls when jet=False, got 0"

            return captured, float(eval_metric)
        finally:
            ppsci.constraint.Constraint.USE_CUDA_GRAPH = False

    ref, ref_eval = _run_mode("rev", jet=False, cinn=False, cuda_graph=False)
    res_jet, jet_eval = _run_mode("jet", jet=True, cinn=False, cuda_graph=False)
    res_jet_cinn, jet_cinn_eval = _run_mode(
        "jet_cinn", jet=True, cinn=True, cuda_graph=False
    )
    res_jet_cinn_cg, jet_cinn_cg_eval = _run_mode(
        "jet_cinn_cg", jet=True, cinn=True, cuda_graph=True
    )

    for tag, cand, cand_eval in (
        ("ode3_jet_vs_rev", res_jet, jet_eval),
        ("ode3_jet_cinn_vs_rev", res_jet_cinn, jet_cinn_eval),
        ("ode3_jet_cinn_cg_vs_rev", res_jet_cinn_cg, jet_cinn_cg_eval),
    ):
        _assert_parity(ref, cand, tag)
        np.testing.assert_allclose(
            cand_eval,
            ref_eval,
            rtol=1e-3,
            atol=1e-4,
            err_msg=f"{tag}: eval metric mismatch ({cand_eval} vs {ref_eval})",
        )


def _case_laplace2d_cinn_ddp(base_dir: Path) -> None:
    """Verify `cinn=True` on multi-constraint Laplace2D under 2-GPU DDP."""
    steps = 5

    def _run_mode(name: str, *, cinn: bool):
        misc.set_random_seed(2024)
        ppsci.constraint.Constraint.USE_CUDA_GRAPH = False
        raw_model = ppsci.arch.MLP(("x", "y"), ("u",), 3, 16)
        equation = {"laplace": ppsci.equation.Laplace(dim=2)}
        geom = {"rect": ppsci.geometry.Rectangle([0.0, 0.0], [1.0, 1.0])}

        def u_sol(out):
            return np.cos(out["x"]) * np.cosh(out["y"])

        dl_cfg = {"dataset": "IterableNamedArrayDataset", "iters_per_epoch": 1}
        eq = ppsci.constraint.InteriorConstraint(
            dict(equation["laplace"].equations),
            {"laplace": 0},
            geom["rect"],
            {**dl_cfg, "batch_size": 256},
            ppsci.loss.MSELoss("sum"),
            evenly=True,
            name="EQ",
        )
        bc = ppsci.constraint.BoundaryConstraint(
            {"u": lambda out: out["u"]},
            {"u": u_sol},
            geom["rect"],
            {**dl_cfg, "batch_size": 64},
            ppsci.loss.MSELoss("sum"),
            name="BC",
        )
        optimizer = ppsci.optimizer.Adam(learning_rate=1e-3)(raw_model)
        cfg = _make_cfg(
            base_dir / f"lap2d_{name}",
            epochs=steps,
            iters_per_epoch=1,
            cinn=cinn,
        )
        solver = ppsci.solver.Solver(
            raw_model,
            {"EQ": eq, "BC": bc},
            optimizer=optimizer,
            equation=equation,
            geom=geom,
            cfg=cfg,
        )
        captured = _train_and_capture(solver, raw_model, (1, steps), f"lap2d_{name}")
        if cinn:
            cache_len = len(solver.forward_helper.train_forward.program_cache)
            assert (
                cache_len >= 1
            ), f"lap2d_{name}: expected compiled CINN program, got cache_len={cache_len}"
        return captured

    ref = _run_mode("eager", cinn=False)
    res_cinn = _run_mode("cinn", cinn=True)
    _assert_parity(ref, res_cinn, "lap2d_cinn_vs_eager")


def _case_model_list_cinn_and_jet_ddp(base_dir: Path) -> None:
    """Verify `ModelList` works with both `cinn=True` and `jet=True` under 2-GPU DDP."""
    steps = 5

    def _run_mode(name: str, *, cinn: bool, jet: bool):
        misc.set_random_seed(42)
        ppsci.constraint.Constraint.USE_CUDA_GRAPH = False
        m1 = ppsci.arch.MLP(("x",), ("u",), 2, 16, activation="tanh")
        m2 = ppsci.arch.MLP(("x",), ("v",), 2, 16, activation="tanh")
        model = ppsci.arch.ModelList((m1, m2))
        equation = {"coupled3": _CoupledOrder3ODE()}

        x_np = np.linspace(-1.0, 1.0, 64, dtype=np.float32).reshape([-1, 1])
        y_np = np.cos(x_np).astype(np.float32)
        pde = ppsci.constraint.SupervisedConstraint(
            {
                "dataset": {
                    "name": "IterableNamedArrayDataset",
                    "input": {"x": x_np},
                    "label": {"coupled3": y_np},
                },
            },
            output_expr=dict(equation["coupled3"].equations),
            loss=ppsci.loss.MSELoss("mean"),
            name="PDE",
        )
        optimizer = ppsci.optimizer.Adam(learning_rate=1e-3)(model)
        cfg = _make_cfg(
            base_dir / f"ml_{name}",
            epochs=1,
            iters_per_epoch=steps,
            cinn=cinn,
            jet=jet,
        )
        solver = ppsci.solver.Solver(
            model,
            {"PDE": pde},
            optimizer=optimizer,
            equation=equation,
            loss_aggregator=mtl.Sum(),
            cfg=cfg,
        )
        jets = _find_jet_nodes(solver.constraint["PDE"].output_expr)
        if jet:
            assert (
                len(jets) == 1
            ), f"ml_{name}: expected 1 JetNode on ModelList PDE, got {len(jets)}"
        else:
            assert (
                len(jets) == 0
            ), f"ml_{name}: expected 0 JetNodes when jet=False, got {len(jets)}"

        captured = _train_and_capture(solver, model, (1, steps), f"ml_{name}")
        if cinn:
            cache_len = len(solver.forward_helper.train_forward.program_cache)
            assert (
                cache_len >= 1
            ), f"ml_{name}: expected compiled CINN program, got cache_len={cache_len}"
        return captured

    ref = _run_mode("eager", cinn=False, jet=False)
    res = _run_mode("cinn_jet", cinn=True, jet=True)
    _assert_parity(ref, res, "ml_cinn_jet_vs_eager")


def main() -> None:
    base_dir = Path(sys.argv[1])
    _case_jet_and_cinn_ddp(base_dir)
    _case_laplace2d_cinn_ddp(base_dir)
    _case_model_list_cinn_and_jet_ddp(base_dir)
    print(f"RANK{dist.get_rank()}_DDP_JET_CINN_OK", flush=True)
    dist.barrier()


if __name__ == "__main__":
    main()
