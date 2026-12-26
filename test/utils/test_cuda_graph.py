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

"""Tests for the CUDA Graph helpers and `_CudaGraphStepRunner`.

These require a CUDA device; on CPU-only builds the whole module is skipped.
"""

import contextlib
import os
from types import SimpleNamespace

import numpy as np
import paddle
import pytest
from omegaconf import OmegaConf

import ppsci
from ppsci.autodiff import jacobian
from ppsci.utils import cuda_graph as cg
from ppsci.utils.config import EvalConfig
from ppsci.utils.config import InferConfig
from ppsci.utils.config import SolverConfig
from ppsci.utils.config import TrainConfig

pytestmark = [
    pytest.mark.skipif(
        not paddle.device.is_compiled_with_cuda()
        or paddle.device.cuda.device_count() == 0,
        reason="CUDA Graph requires a CUDA device",
    ),
    pytest.mark.skipif(
        os.environ.get("PPSSCI_TEST_GPU_SHARED") == "1",
        reason="two xdist workers share this GPU; concurrent capture is unsafe",
    ),
]


@pytest.fixture(autouse=True)
def _gpu():
    prev = paddle.device.get_device()
    paddle.device.set_device("gpu:0")
    paddle.seed(0)
    yield
    paddle.device.set_device(prev)


# --------------------------------------------------------------------------- #
# pure helpers (no graph capture)
# --------------------------------------------------------------------------- #
def test_move_batch_to_device_none_and_cpu_tensors():
    device = paddle.CUDAPlace(0)
    # None mapping is a no-op
    assert cg._move_batch_to_device(None, device) is None

    with paddle.device_guard("cpu"):
        data = {"x": paddle.ones([2, 3]), "n": 3}
    cg._move_batch_to_device(data, device)
    assert data["x"].place.is_gpu_place()
    assert data["n"] == 3


def test_move_batch_to_device_keeps_already_placed_tensors():
    device = paddle.CUDAPlace(0)
    tensor = paddle.ones([2]).to(device)
    data = {"x": tensor}
    cg._move_batch_to_device(data, device)
    assert data["x"] is tensor


def test_clone_and_copy_cuda_mapping():
    assert cg._clone_cuda_mapping(None) is None

    source = {
        "t": paddle.to_tensor([1.0, 2.0]),
        "a": np.array([3.0, 4.0]),
        "s": {"k": [1]},
    }
    static = cg._clone_cuda_mapping(source)
    # deep copies: later mutations of the source must not leak in
    source["a"][0] = -1.0
    source["s"]["k"].append(2)
    np.testing.assert_allclose(static["a"], [3.0, 4.0])
    assert static["s"] == {"k": [1]}

    # copy_ into static storage preserves the tensor object identity
    tensor_before = static["t"]
    cg._copy_cuda_mapping(
        static, {"t": paddle.to_tensor([9.0, 9.0]), "a": np.array([8.0, 8.0]), "s": 5}
    )
    assert static["t"] is tensor_before
    np.testing.assert_allclose(static["t"].numpy(), [9.0, 9.0])
    np.testing.assert_allclose(static["a"], [8.0, 8.0])
    assert static["s"] == 5


def test_copy_cuda_mapping_validations():
    cg._copy_cuda_mapping(None, {"x": 1})  # None static is a no-op

    static = {"x": paddle.zeros([2])}
    with pytest.raises(ValueError, match="keys changed"):
        cg._copy_cuda_mapping(static, {"y": paddle.zeros([2])})
    with pytest.raises(ValueError, match="fixed batch shape"):
        cg._copy_cuda_mapping(static, {"x": paddle.zeros([3])})

    static_np = {"x": np.zeros((2,), "float32")}
    with pytest.raises(ValueError, match="fixed batch shape"):
        cg._copy_cuda_mapping(static_np, {"x": np.zeros((3,), "float32")})


def test_zero_grads_inplace_keeps_buffers():
    model = paddle.nn.Linear(2, 1)
    out = model(paddle.randn([4, 2]))
    (out.sum()).backward()
    grad_ref = [p.grad for p in model.parameters()]

    cg._zero_grads_inplace(SimpleNamespace(model=model, equation=None))

    for param, old in zip(model.parameters(), grad_ref):
        assert param.grad is not None  # buffer kept alive
        assert param.grad.data_ptr() == old.data_ptr()  # same storage
        assert float(param.grad.abs().max()) == 0.0


def test_move_batch_to_device_preserves_stop_gradient_and_handles_pinned():
    device = paddle.CUDAPlace(0)
    with paddle.device_guard("cpu"):
        x_cpu = paddle.ones([4, 2], dtype="float32")
        x_cpu.stop_gradient = False
    x_pinned = paddle.to_tensor(
        np.full((4, 2), 2.0, dtype="float32"), place=paddle.CUDAPinnedPlace()
    )
    x_pinned.stop_gradient = False

    data = {"cpu": x_cpu, "pinned": x_pinned}
    cg._move_batch_to_device(data, device)

    for key, expected in (("cpu", 1.0), ("pinned", 2.0)):
        assert data[key].place.is_gpu_place()
        assert data[key].is_leaf is True
        assert data[key].stop_gradient is False
        np.testing.assert_allclose(data[key].numpy(), expected, rtol=0.0, atol=0.0)


def test_copy_cuda_mapping_from_cpu_and_pinned_host_buffers():
    static = {"cpu": paddle.zeros([4, 2]), "pinned": paddle.zeros([4, 2])}
    cpu_ref = static["cpu"]
    pinned_ref = static["pinned"]

    src_cpu = paddle.to_tensor(
        np.full((4, 2), 3.0, dtype="float32"), place=paddle.CPUPlace()
    )
    src_pinned = paddle.to_tensor(
        np.full((4, 2), 5.0, dtype="float32"), place=paddle.CUDAPinnedPlace()
    )
    cg._copy_cuda_mapping(static, {"cpu": src_cpu, "pinned": src_pinned})

    assert static["cpu"] is cpu_ref
    assert static["pinned"] is pinned_ref
    np.testing.assert_allclose(static["cpu"].numpy(), 3.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(static["pinned"].numpy(), 5.0, rtol=0.0, atol=0.0)


# --------------------------------------------------------------------------- #
# _CudaGraphStepRunner: warmup -> capture -> replay
# --------------------------------------------------------------------------- #
def _make_solver():
    model = ppsci.arch.MLP(("x",), ("u",), 2, 8)
    optimizer = paddle.optimizer.Adam(1e-3, parameters=model.parameters())
    solver = SimpleNamespace(
        model=model,
        optimizer=optimizer,
        constraint={"EQ": object()},
        equation=None,
    )
    return solver


def _null_timer():
    return SimpleNamespace(range=lambda *a, **k: contextlib.nullcontext())


def _forward_backward(
    solver,
    expr_dicts,
    input_dicts,
    label_dicts,
    weight_dicts,
    timer,
    retain_graph=False,
):
    x = input_dicts[0]["x"]
    target = label_dicts[0]["u"]
    pred = solver.model({"x": x})["u"]
    loss = paddle.mean((pred - target) ** 2)
    loss.backward(retain_graph=retain_graph)
    return loss, {"EQ": loss.detach()}, None


def _batch(seed):
    paddle.seed(seed)
    # MLP(("x",), ("u",)) expects a single scalar feature per sample
    return (
        [{"x": paddle.rand([8, 1])}],
        [{"u": paddle.rand([8, 1])}],
        [None],
    )


def test_cuda_graph_runner_warmup_capture_replay():
    solver = _make_solver()
    runner = cg._CudaGraphStepRunner(_forward_backward, update_freq=1)
    timer = _null_timer()

    # 1) warmup: eager, and static handles allocated
    i, l, w = _batch(0)
    loss, losses, scaled = runner.run(solver, (None,), i, l, w, timer)
    assert runner.static_inputs is not None
    assert runner.graph is None
    assert scaled is None

    # 2) capture + immediate replay
    solver.optimizer.clear_grad()
    i, l, w = _batch(1)
    loss, losses, _ = runner.run(solver, (None,), i, l, w, timer)
    assert runner.graph is not None
    assert runner.gradient_handles_valid()

    # 3) replay with a new batch
    solver.optimizer.clear_grad()
    i, l, w = _batch(2)
    loss3, _, _ = runner.run(solver, (None,), i, l, w, timer)
    assert float(loss3) >= 0.0
    assert "CUDA_GRAPH_CAPTURE_SECONDS" in os.environ


def test_cuda_graph_runner_host_staged_direct_copy_and_fallbacks():
    """Capture and replay copy host batches straight into static GPU buffers; eager paths move them."""
    layer = paddle.nn.Linear(2, 1)
    opt = paddle.optimizer.SGD(learning_rate=0.0, parameters=layer.parameters())
    solver = SimpleNamespace(
        model=layer,
        optimizer=opt,
        constraint={"EQ": None},
        equation={},
        device=paddle.CUDAPlace(0),
        to_static=False,
        use_amp=False,
        scaler=None,
    )

    def _fwd_bwd(
        _solver,
        _expr_dicts,
        input_dicts,
        label_dicts,
        _weight_dicts,
        _timer,
        retain_graph=False,
    ):
        x = input_dicts[0]["x"]
        y = label_dicts[0]["y"]
        assert x.place.is_gpu_place()
        assert y.place.is_gpu_place()
        assert x.stop_gradient is False
        u = layer(x)
        du_dx = paddle.grad([u.sum()], [x], create_graph=True)[0]
        loss = paddle.mean((u + du_dx[:, :1] - y) ** 2)
        loss.backward(retain_graph=retain_graph)
        return loss, {"EQ": loss.detach()}, None

    def _expected_loss(val: float, n: int = 8) -> np.ndarray:
        x_ref = paddle.full([n, 2], val, dtype="float32")
        x_ref.stop_gradient = False
        u_ref = layer(x_ref)
        du_ref = paddle.grad([u_ref.sum()], [x_ref], create_graph=True)[0]
        return paddle.mean((u_ref + du_ref[:, :1] - (val + 1.0)) ** 2).numpy()

    def _host_batch(val: float, n: int = 8):
        x = paddle.to_tensor(
            np.full((n, 2), val, dtype="float32"), place=paddle.CPUPlace()
        )
        x.stop_gradient = False
        y = paddle.to_tensor(
            np.full((n, 1), val + 1.0, dtype="float32"), place=paddle.CPUPlace()
        )
        return [{"x": x}], [{"y": y}], [None]

    runner = cg._CudaGraphStepRunner(forward_backward=_fwd_bwd, update_freq=1)
    timer = _null_timer()

    # Step 1: warmup moves host batch onto GPU and allocates static GPU buffers
    w_in, w_lbl, w_wgt = _host_batch(1.0)
    warmup_loss, _, _ = runner.run(solver, [{}], w_in, w_lbl, w_wgt, timer)
    assert runner.static_inputs["EQ"]["x"].place.is_gpu_place()
    assert w_in[0]["x"].place.is_gpu_place()
    np.testing.assert_allclose(
        warmup_loss.numpy(), _expected_loss(1.0), rtol=0.0, atol=0.0
    )
    opt.clear_grad()

    # Step 2 (capture) and Step 3 (replay): direct CPU -> static GPU copy; caller batch stays on CPU
    c_in, c_lbl, c_wgt = _host_batch(2.0)
    capture_loss, _, _ = runner.run(solver, [{}], c_in, c_lbl, c_wgt, timer)
    assert runner.graph is not None
    assert c_in[0]["x"].place.is_cpu_place()
    assert c_lbl[0]["y"].place.is_cpu_place()
    np.testing.assert_allclose(
        capture_loss.numpy(), _expected_loss(2.0), rtol=0.0, atol=0.0
    )

    r_in, r_lbl, r_wgt = _host_batch(3.0)
    replay_loss, _, _ = runner.run(solver, [{}], r_in, r_lbl, r_wgt, timer)
    assert r_in[0]["x"].place.is_cpu_place()
    assert r_lbl[0]["y"].place.is_cpu_place()
    np.testing.assert_allclose(
        replay_loss.numpy(), _expected_loss(3.0), rtol=0.0, atol=0.0
    )

    # Tail shape_mismatch fallback and force_eager fallback move host batches onto GPU cleanly
    t_in, t_lbl, t_wgt = _host_batch(4.0, n=5)
    tail_loss, _, _ = runner.run(solver, [{}], t_in, t_lbl, t_wgt, timer)
    assert t_in[0]["x"].place.is_gpu_place()
    np.testing.assert_allclose(
        tail_loss.numpy(), _expected_loss(4.0, n=5), rtol=0.0, atol=0.0
    )

    e_in, e_lbl, e_wgt = _host_batch(5.0, n=8)
    eager_loss, _, _ = runner.run(
        solver, [{}], e_in, e_lbl, e_wgt, timer, force_eager=True
    )
    assert e_in[0]["x"].place.is_gpu_place()
    np.testing.assert_allclose(
        eager_loss.numpy(), _expected_loss(5.0, n=8), rtol=0.0, atol=0.0
    )


def test_cuda_graph_runner_gradient_accumulation_branch():
    solver = _make_solver()
    runner = cg._CudaGraphStepRunner(_forward_backward, update_freq=2)
    timer = _null_timer()

    for seed in range(3):
        i, l, w = _batch(seed)
        runner.run(solver, (None,), i, l, w, timer)
        # emulate the training loop's in-place zeroing between micro-batches
        cg._zero_grads_inplace(solver)

    assert runner.graph is not None


def test_cuda_graph_runner_invalidate_then_recapture():
    solver = _make_solver()
    runner = cg._CudaGraphStepRunner(_forward_backward)
    timer = _null_timer()

    for seed in range(2):
        i, l, w = _batch(seed)
        runner.run(solver, (None,), i, l, w, timer)
    assert runner.graph is not None

    runner.invalidate()
    assert runner.graph is None
    assert runner.losses is None
    assert runner._gradient_handles == ()
    # static handles are retained so a recapture can reuse the buffers
    assert runner.static_inputs is not None

    i, l, w = _batch(5)
    runner.run(solver, (None,), i, l, w, timer)
    assert runner.graph is not None


def test_gradient_handles_invalid_after_clear_grad():
    solver = _make_solver()
    runner = cg._CudaGraphStepRunner(_forward_backward)
    timer = _null_timer()

    for seed in range(2):
        i, l, w = _batch(seed)
        runner.run(solver, (None,), i, l, w, timer)
    assert runner.gradient_handles_valid()

    # releasing gradients must invalidate the captured handles
    solver.optimizer.clear_grad(set_to_zero=False)
    assert not runner.gradient_handles_valid()


def test_clone_cuda_mapping_detaches_leaf_inputs():
    """Static batch inputs must be leaf tensors without AssignGradNode."""
    x = paddle.rand([4, 1])
    x.stop_gradient = False
    with paddle.enable_grad():
        static = cg._clone_cuda_mapping({"x": x})
    assert static is not None
    assert static["x"].is_leaf
    assert static["x"].grad_fn.name() == "GradNodeAccumulation"
    assert static["x"].stop_gradient is False


# --------------------------------------------------------------------------- #
# L-BFGS + CUDA Graph integration tests
# --------------------------------------------------------------------------- #
@contextlib.contextmanager
def _host_staging_enabled(enabled: bool):
    prev = ppsci.constraint.Constraint.USE_CUDA_GRAPH
    ppsci.constraint.Constraint.USE_CUDA_GRAPH = enabled
    try:
        yield
    finally:
        ppsci.constraint.Constraint.USE_CUDA_GRAPH = prev


def _make_sup_constraint(
    inputs,
    labels,
    output_expr,
    batch_size: int = 16,
    name: str = "SUP",
    stage_on_host: bool = False,
    drop_last: bool = True,
):
    with _host_staging_enabled(stage_on_host):
        return ppsci.constraint.SupervisedConstraint(
            {
                "dataset": {
                    "name": "NamedArrayDataset",
                    "input": inputs,
                    "label": labels,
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
            output_expr=output_expr,
            name=name,
        )


def _make_pinn_constraints(
    n_samples: int = 32,
    batch_size: int = 16,
    stage_on_host: bool = False,
    drop_last: bool = True,
):
    rng = np.random.default_rng(7)
    x = rng.uniform(-1.0, 1.0, size=(n_samples, 1)).astype("float32")
    y = rng.uniform(-1.0, 1.0, size=(n_samples, 1)).astype("float32")
    u_target = np.sin(x) + 0.5 * y
    du_target = np.cos(x)

    sup_u = _make_sup_constraint(
        {"x": x, "y": y},
        {"u": u_target},
        output_expr={"u": lambda out: out["u"]},
        batch_size=batch_size,
        name="SUP_U",
        stage_on_host=stage_on_host,
        drop_last=drop_last,
    )
    sup_pde = _make_sup_constraint(
        {"x": x, "y": y},
        {"du": du_target},
        output_expr={"du": lambda out: jacobian(out["u"], out["x"])},
        batch_size=batch_size,
        name="SUP_PDE",
        stage_on_host=stage_on_host,
        drop_last=drop_last,
    )
    return {"SUP_U": sup_u, "SUP_PDE": sup_pde}


def _assert_state_dicts_close(ref_sd, got_sd, rtol=0.0, atol=0.0):
    assert ref_sd.keys() == got_sd.keys()
    for key in ref_sd:
        np.testing.assert_allclose(
            got_sd[key].numpy(),
            ref_sd[key].numpy(),
            rtol=rtol,
            atol=atol,
            err_msg=f"parameter mismatch on {key}",
        )


class _SingleScale(ppsci.arch.Arch):
    def __init__(self):
        super().__init__()
        self.input_keys = ("x",)
        self.output_keys = ("u",)
        self.scale = self.create_parameter(
            [1], default_initializer=paddle.nn.initializer.Constant(0.2)
        )

    def forward(self, x):
        return {"u": x["x"] * self.scale}


@pytest.mark.parametrize("line_search_fn", ["strong_wolfe", None])
@pytest.mark.parametrize("max_iter", [1, 2])
def test_lbfgs_cuda_graph_matches_eager(tmp_path, line_search_fn, max_iter):
    def _run(use_cg: bool):
        paddle.seed(42)
        model = ppsci.arch.MLP(("x", "y"), ("u",), 2, 16)
        opt = ppsci.optimizer.LBFGS(
            learning_rate=0.5,
            max_iter=max_iter,
            line_search_fn=line_search_fn,
        )(model)
        solver = ppsci.solver.Solver(
            model,
            _make_pinn_constraints(stage_on_host=use_cg),
            output_dir=str(tmp_path / f"cg_{use_cg}"),
            optimizer=opt,
            epochs=2,
            iters_per_epoch=2,
            log_freq=100,
            device="gpu",
        )
        if use_cg:
            solver.cuda_graph = True
        ptrs_before = [p.data_ptr() for p in model.parameters()]
        solver.train()
        ptrs_after = [p.data_ptr() for p in model.parameters()]
        assert ptrs_before == ptrs_after
        return solver

    ref = _run(False)
    got = _run(True)

    runner = getattr(got, "_cuda_graph_runner", None)
    assert runner is not None
    assert runner.graph is not None
    assert runner.gradient_handles_valid()
    _assert_state_dicts_close(ref.model.state_dict(), got.model.state_dict())


def test_lbfgs_cuda_graph_skips_redundant_input_copies(tmp_path, monkeypatch):
    """Within one outer L-BFGS step, static batch buffers are copied at most once."""
    paddle.seed(11)
    model = ppsci.arch.MLP(("x", "y"), ("u",), 2, 16)
    opt = ppsci.optimizer.LBFGS(
        learning_rate=0.5, max_iter=2, line_search_fn="strong_wolfe"
    )(model)
    solver = ppsci.solver.Solver(
        model,
        _make_pinn_constraints(stage_on_host=True),
        output_dir=str(tmp_path / "copy_spy"),
        optimizer=opt,
        epochs=1,
        iters_per_epoch=2,
        log_freq=100,
        device="gpu",
    )
    solver.cuda_graph = True

    copy_calls = 0
    orig_copy = cg._CudaGraphStepRunner._copy_handles

    def _spy_copy(self, *args, **kwargs):
        nonlocal copy_calls
        copy_calls += 1
        return orig_copy(self, *args, **kwargs)

    monkeypatch.setattr(cg._CudaGraphStepRunner, "_copy_handles", _spy_copy)
    solver.train()

    func_evals = solver.optimizer.state_dict()["state"]["func_evals"]
    assert func_evals >= 4
    # Iter 1 clones static buffers; iter 2 copies once regardless of line-search evals.
    assert copy_calls == 1


def test_lbfgs_cuda_graph_single_param_no_grad_aliasing(tmp_path):
    """Single-parameter model under strong_wolfe matches eager without grad aliasing."""
    rng = np.random.default_rng(19)
    x_np = rng.uniform(-1.0, 1.0, size=(16, 1)).astype("float32")
    u_np = 2.5 * x_np

    def _run(use_cg: bool):
        paddle.seed(19)
        model = _SingleScale()
        cst = _make_sup_constraint(
            {"x": x_np},
            {"u": u_np},
            output_expr={"u": lambda out: out["u"]},
            stage_on_host=use_cg,
        )
        opt = ppsci.optimizer.LBFGS(max_iter=3, line_search_fn="strong_wolfe")(model)
        solver = ppsci.solver.Solver(
            model,
            {"SUP": cst},
            output_dir=str(tmp_path / f"single_{use_cg}"),
            optimizer=opt,
            epochs=1,
            iters_per_epoch=2,
            log_freq=100,
            device="gpu",
        )
        if use_cg:
            solver.cuda_graph = True
        solver.train()
        return solver

    ref = _run(False)
    got = _run(True)
    assert got._cuda_graph_runner.graph is not None
    _assert_state_dicts_close(ref.model.state_dict(), got.model.state_dict())


def test_adam_to_lbfgs_two_stage_cuda_graph_matches_eager(tmp_path):
    """Two-stage Adam -> L-BFGS sharing one model must not accumulate stale Adam grads."""

    def _run_two_stage(use_cg: bool):
        paddle.seed(31)
        model = ppsci.arch.MLP(("x", "y"), ("u",), 2, 16)
        csts = _make_pinn_constraints(stage_on_host=use_cg)

        opt_adam = ppsci.optimizer.Adam(1e-2)(model)
        solver_adam = ppsci.solver.Solver(
            model,
            csts,
            output_dir=str(tmp_path / f"stage1_{use_cg}"),
            optimizer=opt_adam,
            epochs=1,
            iters_per_epoch=3,
            log_freq=100,
            device="gpu",
        )
        if use_cg:
            solver_adam.cuda_graph = True
        solver_adam.train()

        # Deliberately keep Adam's leftover non-zero grads alive when Stage 2 starts
        opt_lbfgs = ppsci.optimizer.LBFGS(
            learning_rate=0.5, max_iter=2, line_search_fn="strong_wolfe"
        )(model)
        solver_lbfgs = ppsci.solver.Solver(
            model,
            csts,
            output_dir=str(tmp_path / f"stage2_{use_cg}"),
            optimizer=opt_lbfgs,
            epochs=1,
            iters_per_epoch=2,
            log_freq=100,
            device="gpu",
        )
        if use_cg:
            solver_lbfgs.cuda_graph = True
        solver_lbfgs.train()
        return solver_adam, solver_lbfgs

    _, ref_lbfgs = _run_two_stage(False)
    got_adam, got_lbfgs = _run_two_stage(True)
    assert got_adam._cuda_graph_runner.graph is not None
    assert got_lbfgs._cuda_graph_runner.graph is not None
    _assert_state_dicts_close(
        ref_lbfgs.model.state_dict(), got_lbfgs.model.state_dict()
    )


def test_lbfgs_cuda_graph_eval_invalidation_recaptures(tmp_path):
    """Mid-training eval invalidation triggers recapture on the next epoch."""
    rng = np.random.default_rng(53)
    x_v = rng.uniform(-1.0, 1.0, size=(16, 1)).astype("float32")
    y_v = rng.uniform(-1.0, 1.0, size=(16, 1)).astype("float32")
    u_v = np.sin(x_v) + 0.5 * y_v

    def _run(use_cg: bool):
        paddle.seed(53)
        model = ppsci.arch.MLP(("x", "y"), ("u",), 2, 16)
        opt = ppsci.optimizer.LBFGS(
            learning_rate=0.5, max_iter=2, line_search_fn="strong_wolfe"
        )(model)
        val = ppsci.validate.SupervisedValidator(
            {
                "dataset": {
                    "name": "NamedArrayDataset",
                    "input": {"x": x_v, "y": y_v},
                    "label": {"u": u_v},
                },
                "batch_size": 16,
                "num_workers": 0,
            },
            ppsci.loss.MSELoss("mean"),
            output_expr={"u": lambda out: out["u"]},
            metric={"MSE": ppsci.metric.MSE()},
            name="VAL",
        )
        solver = ppsci.solver.Solver(
            model,
            _make_pinn_constraints(stage_on_host=use_cg),
            output_dir=str(tmp_path / f"eval_{use_cg}"),
            optimizer=opt,
            validator={"VAL": val},
            epochs=2,
            iters_per_epoch=2,
            eval_during_train=True,
            eval_freq=1,
            log_freq=100,
            device="gpu",
        )
        captured_graphs = []
        if use_cg:
            solver.cuda_graph = True

            def _clear_after_epoch_1(s):
                captured_graphs.append(s._cuda_graph_runner.graph)
                if s.global_step == 2:
                    s.optimizer.clear_grad(set_to_zero=False)

            solver.register_callback_on_epoch_end(_clear_after_epoch_1)
        solver.train()
        return solver, captured_graphs

    ref, _ = _run(False)
    got, captured_graphs = _run(True)
    assert got._cuda_graph_runner.graph is not None
    assert len(captured_graphs) == 2
    assert captured_graphs[0] is not None and captured_graphs[1] is not None
    assert captured_graphs[1] is not captured_graphs[0]
    assert got._cuda_graph_runner.gradient_handles_valid()
    _assert_state_dicts_close(ref.model.state_dict(), got.model.state_dict())


def test_lbfgs_cuda_graph_early_stop_on_warmup(tmp_path):
    """Immediate convergence on Call-1 warmup stops early without capturing a graph."""
    paddle.seed(59)
    model = ppsci.arch.MLP(("x", "y"), ("u",), 2, 8)
    init_sd = {k: v.clone() for k, v in model.state_dict().items()}
    opt = ppsci.optimizer.LBFGS(
        max_iter=2, tolerance_grad=1e9, line_search_fn="strong_wolfe"
    )(model)
    solver = ppsci.solver.Solver(
        model,
        _make_pinn_constraints(stage_on_host=True),
        output_dir=str(tmp_path / "early_stop"),
        optimizer=opt,
        epochs=2,
        iters_per_epoch=2,
        log_freq=100,
        device="gpu",
    )
    solver.cuda_graph = True
    solver.train()
    assert solver.global_step == 1
    assert solver._cuda_graph_runner.graph is None
    _assert_state_dicts_close(init_sd, model.state_dict())


@contextlib.contextmanager
def _restore_prim_and_static_state():
    """Restore process-global Paddle prim and to_static flags after CINN tests."""
    from paddle.framework import core
    from paddle.jit.dy2static.program_translator import ProgramTranslator

    prev_prim_all = core._is_all_prim_enabled()
    prev_prim_eager = (
        core._is_eager_prim_enabled()
        if hasattr(core, "_is_eager_prim_enabled")
        else prev_prim_all
    )
    prev_to_static = ProgramTranslator().enable_to_static
    try:
        yield
    finally:
        core._set_prim_all_enabled(prev_prim_all)
        if hasattr(core, "set_prim_eager_enabled"):
            core.set_prim_eager_enabled(prev_prim_eager)
        paddle.jit.enable_to_static(prev_to_static)


def test_lbfgs_cuda_graph_with_cinn_matches_eager(tmp_path):
    """Real cinn=1 (to_static + full_graph) + L-BFGS + CUDA Graph matches eager."""

    def _run(use_cinn_cg: bool):
        paddle.seed(71)
        model = ppsci.arch.MLP(("x", "y"), ("u",), 2, 16)
        opt = ppsci.optimizer.LBFGS(
            learning_rate=0.5, max_iter=2, line_search_fn="strong_wolfe"
        )(model)
        cfg = OmegaConf.create(
            SolverConfig(
                mode="train",
                output_dir=str(tmp_path / f"cinn_{use_cinn_cg}"),
                log_freq=100,
                device="gpu",
                cinn=use_cinn_cg,
                to_static=use_cinn_cg,
                full_graph=use_cinn_cg,
                cuda_graph=use_cinn_cg,
                TRAIN=TrainConfig(
                    epochs=2,
                    iters_per_epoch=2,
                    ema={"use_ema": False},
                    swa={"use_swa": False},
                ),
                EVAL=EvalConfig(),
                INFER=InferConfig(),
            ).model_dump()
        )
        prev_pinned = getattr(paddle.io.reader, "_use_pinned_memory", True)
        if use_cinn_cg:
            paddle.io.reader.use_pinned_memory(False)
        try:
            solver = ppsci.solver.Solver(
                model,
                _make_pinn_constraints(stage_on_host=use_cinn_cg),
                optimizer=opt,
                cfg=cfg,
            )
            solver.train()
        finally:
            if isinstance(prev_pinned, bool):
                paddle.io.reader.use_pinned_memory(prev_pinned)
        return solver

    with _restore_prim_and_static_state():
        ref = _run(False)
        got = _run(True)
    assert got._cuda_graph_runner.graph is not None
    assert got._cuda_graph_runner.gradient_handles_valid()
    assert len(got.forward_helper.train_forward.program_cache) >= 1
    _assert_state_dicts_close(
        ref.model.state_dict(), got.model.state_dict(), rtol=1e-5, atol=1e-6
    )


# --------------------------------------------------------------------------- #
# Per-step eager fallback on shape change (drop_last=False)
# --------------------------------------------------------------------------- #
def test_mapping_shapes_match_checks_keys_and_optional_mappings():
    """Key or optional-mapping presence mismatches raise ValueError."""
    assert cg._mapping_shapes_match(None, None) is True
    with pytest.raises(ValueError, match="keys changed"):
        cg._mapping_shapes_match(None, {"w": paddle.ones([4, 1])})
    with pytest.raises(ValueError, match="keys changed"):
        cg._mapping_shapes_match({"w": paddle.ones([4, 1])}, None)
    with pytest.raises(ValueError, match="keys changed"):
        cg._mapping_shapes_match({"x": paddle.ones([4, 1])}, {"y": paddle.ones([4, 1])})
    assert (
        cg._mapping_shapes_match({"x": paddle.ones([4, 1])}, {"x": paddle.ones([2, 1])})
        is False
    )
    assert (
        cg._mapping_shapes_match(
            {"a": np.ones((4,), "float32")}, {"a": np.ones((2,), "float32")}
        )
        is False
    )


@pytest.mark.parametrize(
    "n_samples,iters_per_epoch",
    [
        (36, 3),  # [16, 16, 4] -> tail after capture
        (20, 2),  # [16, 4] -> tail before capture, capture on epoch 2 iter 1
    ],
)
def test_adam_drop_last_false_tail_fallback_matches_eager(
    tmp_path, monkeypatch, n_samples, iters_per_epoch
):
    """Adam with drop_last=False falls back on tail batches and keeps graph valid."""
    warn_msgs = []
    orig_warn = cg.logger.warning
    monkeypatch.setattr(
        cg.logger,
        "warning",
        lambda msg, *a, **k: (warn_msgs.append(msg), orig_warn(msg, *a, **k)),
    )

    def _run(use_cg: bool):
        paddle.seed(101)
        model = ppsci.arch.MLP(("x", "y"), ("u",), 2, 16)
        opt = ppsci.optimizer.Adam(1e-2)(model)
        solver = ppsci.solver.Solver(
            model,
            _make_pinn_constraints(
                n_samples=n_samples,
                batch_size=16,
                stage_on_host=use_cg,
                drop_last=False,
            ),
            output_dir=str(tmp_path / f"adam_tail_{use_cg}"),
            optimizer=opt,
            epochs=3,
            iters_per_epoch=iters_per_epoch,
            log_freq=100,
            device="gpu",
        )
        if use_cg:
            solver.cuda_graph = True
        graphs_seen = []
        if use_cg:
            solver.register_callback_on_epoch_end(
                lambda s: graphs_seen.append(s._cuda_graph_runner.graph)
            )
        solver.train()
        return solver, graphs_seen

    ref, _ = _run(False)
    got, graphs_seen = _run(True)

    runner = got._cuda_graph_runner
    assert runner.graph is not None
    assert runner.gradient_handles_valid()
    # Once captured, tail batches must not invalidate or recreate the graph
    non_none_graphs = [g for g in graphs_seen if g is not None]
    assert len(non_none_graphs) >= 2
    assert all(g is non_none_graphs[0] for g in non_none_graphs)
    # Warning emitted exactly once despite multiple tail batches across 3 epochs
    assert sum("Batch shape changed" in m for m in warn_msgs) == 1
    _assert_state_dicts_close(ref.model.state_dict(), got.model.state_dict())


@pytest.mark.parametrize("iters_per_epoch", [3, 4])
def test_grad_accum_drop_last_false_matches_eager(tmp_path, iters_per_epoch):
    """update_freq=2 accumulates accurately across (N, T) and (T, N) tail cycles."""

    def _run(use_cg: bool):
        paddle.seed(113)
        model = ppsci.arch.MLP(("x", "y"), ("u",), 2, 16)
        opt = ppsci.optimizer.Adam(1e-2)(model)
        solver = ppsci.solver.Solver(
            model,
            _make_pinn_constraints(
                n_samples=36,
                batch_size=16,
                stage_on_host=use_cg,
                drop_last=False,
            ),
            output_dir=str(tmp_path / f"accum_{iters_per_epoch}_{use_cg}"),
            optimizer=opt,
            epochs=2,
            iters_per_epoch=iters_per_epoch,
            update_freq=2,
            log_freq=100,
            device="gpu",
        )
        if use_cg:
            solver.cuda_graph = True
        solver.train()
        return solver

    ref = _run(False)
    got = _run(True)
    assert got._cuda_graph_runner.graph is not None
    assert got._cuda_graph_runner.gradient_handles_valid()
    _assert_state_dicts_close(ref.model.state_dict(), got.model.state_dict())


def test_grad_accum_eval_invalidation_recapture_preserves_addition(tmp_path):
    """After eval() releases grads, update_freq=2 recapture still accumulates +=."""
    rng = np.random.default_rng(117)
    x_v = rng.uniform(-1.0, 1.0, size=(16, 1)).astype("float32")
    y_v = rng.uniform(-1.0, 1.0, size=(16, 1)).astype("float32")
    u_v = np.sin(x_v) + 0.5 * y_v

    def _run(use_cg: bool):
        paddle.seed(117)
        model = ppsci.arch.MLP(("x", "y"), ("u",), 2, 16)
        opt = ppsci.optimizer.Adam(1e-2)(model)
        val = ppsci.validate.SupervisedValidator(
            {
                "dataset": {
                    "name": "NamedArrayDataset",
                    "input": {"x": x_v, "y": y_v},
                    "label": {"u": u_v},
                },
                "batch_size": 16,
                "num_workers": 0,
            },
            ppsci.loss.MSELoss("mean"),
            output_expr={"u": lambda out: out["u"]},
            metric={"MSE": ppsci.metric.MSE()},
            name="VAL",
        )
        solver = ppsci.solver.Solver(
            model,
            _make_pinn_constraints(stage_on_host=use_cg),
            output_dir=str(tmp_path / f"accum_eval_{use_cg}"),
            optimizer=opt,
            validator={"VAL": val},
            epochs=3,
            iters_per_epoch=2,
            update_freq=2,
            eval_during_train=True,
            eval_freq=1,
            log_freq=100,
            device="gpu",
        )
        if use_cg:
            solver.cuda_graph = True

            def _clear_after_epoch_1(s):
                if s.global_step == 2:
                    s.optimizer.clear_grad(set_to_zero=False)

            solver.register_callback_on_epoch_end(_clear_after_epoch_1)
        solver.train()
        return solver

    ref = _run(False)
    got = _run(True)
    assert got._cuda_graph_runner.graph is not None
    assert got._cuda_graph_runner.gradient_handles_valid()
    _assert_state_dicts_close(ref.model.state_dict(), got.model.state_dict())


@pytest.mark.parametrize(
    "n_samples,iters_per_epoch",
    [
        (36, 3),  # [16, 16, 4] -> normal, normal, tail
        (20, 2),  # [16, 4] -> alternating normal/tail every step
    ],
)
def test_lbfgs_drop_last_false_tail_fallback_matches_eager(
    tmp_path, n_samples, iters_per_epoch
):
    """L-BFGS strong_wolfe evaluates every inner closure eagerly on tail batches."""

    def _run(use_cg: bool):
        paddle.seed(127)
        model = ppsci.arch.MLP(("x", "y"), ("u",), 2, 16)
        opt = ppsci.optimizer.LBFGS(
            learning_rate=0.5, max_iter=2, line_search_fn="strong_wolfe"
        )(model)
        solver = ppsci.solver.Solver(
            model,
            _make_pinn_constraints(
                n_samples=n_samples,
                batch_size=16,
                stage_on_host=use_cg,
                drop_last=False,
            ),
            output_dir=str(tmp_path / f"lbfgs_tail_{n_samples}_{use_cg}"),
            optimizer=opt,
            epochs=2,
            iters_per_epoch=iters_per_epoch,
            log_freq=100,
            device="gpu",
        )
        if use_cg:
            solver.cuda_graph = True
        solver.train()
        return solver

    ref = _run(False)
    got = _run(True)
    assert got._cuda_graph_runner.graph is not None
    assert got._cuda_graph_runner.gradient_handles_valid()
    _assert_state_dicts_close(ref.model.state_dict(), got.model.state_dict())


@pytest.mark.parametrize("update_freq", [1, 2])
def test_cinn_cuda_graph_drop_last_false_matches_eager(tmp_path, update_freq):
    """Real cinn=1 (to_static + full_graph) + drop_last=False survives _set_grad_type."""

    def _run(use_cinn_cg: bool):
        paddle.seed(139)
        model = ppsci.arch.MLP(("x", "y"), ("u",), 2, 16)
        opt = ppsci.optimizer.Adam(1e-2)(model)
        cfg = OmegaConf.create(
            SolverConfig(
                mode="train",
                output_dir=str(tmp_path / f"cinn_tail_{update_freq}_{use_cinn_cg}"),
                log_freq=100,
                device="gpu",
                cinn=use_cinn_cg,
                to_static=use_cinn_cg,
                full_graph=use_cinn_cg,
                cuda_graph=use_cinn_cg,
                TRAIN=TrainConfig(
                    epochs=3,
                    iters_per_epoch=4,
                    update_freq=update_freq,
                    eval_during_train=False,
                    ema={"use_ema": False},
                    swa={"use_swa": False},
                ),
                EVAL=EvalConfig(),
                INFER=InferConfig(),
            ).model_dump()
        )
        prev_pinned = getattr(paddle.io.reader, "_use_pinned_memory", True)
        if use_cinn_cg:
            paddle.io.reader.use_pinned_memory(False)
        try:
            solver = ppsci.solver.Solver(
                model,
                _make_pinn_constraints(
                    n_samples=52,
                    batch_size=16,
                    stage_on_host=use_cinn_cg,
                    drop_last=False,
                ),
                optimizer=opt,
                cfg=cfg,
            )
            solver.train()
        finally:
            if isinstance(prev_pinned, bool):
                paddle.io.reader.use_pinned_memory(prev_pinned)
        return solver

    with _restore_prim_and_static_state():
        ref = _run(False)
        got = _run(True)
    assert got._cuda_graph_runner.graph is not None
    assert got._cuda_graph_runner.gradient_handles_valid()
    assert len(got.forward_helper.train_forward.program_cache) == 2
    _assert_state_dicts_close(
        ref.model.state_dict(), got.model.state_dict(), rtol=1e-5, atol=1e-6
    )


# --------------------------------------------------------------------------- #
# Dynamic loss aggregators (NTK / GradNorm) under CUDA Graph
# --------------------------------------------------------------------------- #
def _capture_warnings(monkeypatch, target_logger):
    messages = []
    orig_warn = target_logger.warning

    def _spy(msg, *args, **kwargs):
        messages.append(msg)
        return orig_warn(msg, *args, **kwargs)

    monkeypatch.setattr(target_logger, "warning", _spy)
    return messages


def _make_mtl_aggregator(agg_name: str, model, update_freq: int):
    if agg_name == "NTK":
        return ppsci.loss.mtl.NTK(model, num_losses=2, update_freq=update_freq)
    return ppsci.loss.mtl.GradNorm(
        model,
        num_losses=2,
        update_freq=update_freq,
        momentum=0.5,
        init_weights=[1.0, 2.0],
    )


def test_cuda_graph_runner_force_eager_before_and_after_capture(monkeypatch):
    """force_eager runs eagerly without capturing, invalidating, or warning on shape."""
    warn_msgs = _capture_warnings(monkeypatch, cg.logger)

    solver = _make_solver()
    runner = cg._CudaGraphStepRunner(_forward_backward, update_freq=1)
    timer = _null_timer()

    # 1) warmup
    runner.run(solver, (None,), *_batch(0), timer, force_eager=True)
    assert runner.static_inputs is not None
    assert runner.graph is None

    # 2) force_eager before capture keeps graph uncaptured
    runner.run(solver, (None,), *_batch(1), timer, force_eager=True)
    assert runner.graph is None

    # 3) normal step captures graph
    runner.run(solver, (None,), *_batch(2), timer, force_eager=False)
    captured = runner.graph
    assert captured is not None
    assert runner.gradient_handles_valid()

    # 4) force_eager after capture preserves captured graph and gradient handles
    runner.run(solver, (None,), *_batch(3), timer, force_eager=True)
    assert runner.graph is captured
    assert runner.gradient_handles_valid()
    assert not any("Batch shape changed" in m for m in warn_msgs)


@pytest.mark.parametrize("agg_name", ["NTK", "GradNorm"])
def test_mtl_cuda_graph_matches_eager_and_keeps_single_graph(
    tmp_path, monkeypatch, agg_name
):
    """NTK and GradNorm replay one graph across weight updates and match eager exactly."""
    warn_msgs = _capture_warnings(monkeypatch, cg.logger)

    def _run(use_cg: bool):
        paddle.seed(151)
        model = ppsci.arch.MLP(("x", "y"), ("u",), 2, 16)
        opt = ppsci.optimizer.Adam(1e-2)(model)
        agg = _make_mtl_aggregator(agg_name, model, update_freq=3)
        weight_ptr_init = agg.weight.data_ptr()
        init_weight = agg.weight.numpy().copy()

        solver = ppsci.solver.Solver(
            model,
            _make_pinn_constraints(stage_on_host=use_cg),
            output_dir=str(tmp_path / f"mtl_{agg_name}_{use_cg}"),
            optimizer=opt,
            loss_aggregator=agg,
            epochs=2,
            iters_per_epoch=4,
            log_freq=100,
            device="gpu",
        )
        if use_cg:
            solver.cuda_graph = True

        steps_seen = []
        graphs_seen = []

        def _on_iter_end(s):
            steps_seen.append(s.loss_aggregator.step)
            assert s.loss_aggregator.weight.data_ptr() == weight_ptr_init
            if use_cg and s._cuda_graph_runner is not None:
                graphs_seen.append(s._cuda_graph_runner.graph)

        solver.register_callback_on_iter_end(_on_iter_end)
        solver.train()
        return solver, init_weight, steps_seen, graphs_seen

    ref, init_w, ref_steps, _ = _run(False)
    got, _, got_steps, graphs_seen = _run(True)

    runner = got._cuda_graph_runner
    assert runner.graph is not None
    assert runner.gradient_handles_valid()
    # Captured at step 1, kept unchanged across weight updates at steps 3 and 6
    assert graphs_seen[0] is None
    assert all(g is graphs_seen[1] for g in graphs_seen[1:])
    assert got_steps == ref_steps == list(range(8))
    assert not np.allclose(got.loss_aggregator.weight.numpy(), init_w)
    assert not any("Batch shape changed" in m for m in warn_msgs)
    _assert_state_dicts_close(ref.model.state_dict(), got.model.state_dict())
    np.testing.assert_allclose(
        got.loss_aggregator.weight.numpy(),
        ref.loss_aggregator.weight.numpy(),
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.parametrize("agg_name", ["NTK", "GradNorm"])
def test_mtl_grad_accum_and_drop_last_false_matches_eager(tmp_path, agg_name):
    """Combined update_freq=2 + drop_last=False + NTK/GradNorm matches eager exactly."""

    def _run(use_cg: bool):
        paddle.seed(157)
        model = ppsci.arch.MLP(("x", "y"), ("u",), 2, 16)
        opt = ppsci.optimizer.Adam(1e-2)(model)
        agg = _make_mtl_aggregator(agg_name, model, update_freq=2)
        solver = ppsci.solver.Solver(
            model,
            _make_pinn_constraints(
                n_samples=36,
                batch_size=16,
                stage_on_host=use_cg,
                drop_last=False,
            ),
            output_dir=str(tmp_path / f"mtl_tail_{agg_name}_{use_cg}"),
            optimizer=opt,
            loss_aggregator=agg,
            epochs=2,
            iters_per_epoch=3,
            update_freq=2,
            log_freq=100,
            device="gpu",
        )
        if use_cg:
            solver.cuda_graph = True
        solver.train()
        return solver

    ref = _run(False)
    got = _run(True)
    assert got._cuda_graph_runner.graph is not None
    assert got._cuda_graph_runner.gradient_handles_valid()
    _assert_state_dicts_close(ref.model.state_dict(), got.model.state_dict())
    np.testing.assert_allclose(
        got.loss_aggregator.weight.numpy(),
        ref.loss_aggregator.weight.numpy(),
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.parametrize("agg_name", ["NTK", "GradNorm"])
def test_mtl_eval_invalidation_before_update_step_matches_eager(tmp_path, agg_name):
    """eval() invalidation right before an update step (iters_per_epoch == agg.update_freq)."""
    rng = np.random.default_rng(163)
    x_v = rng.uniform(-1.0, 1.0, size=(16, 1)).astype("float32")
    y_v = rng.uniform(-1.0, 1.0, size=(16, 1)).astype("float32")
    u_v = np.sin(x_v) + 0.5 * y_v

    def _run(use_cg: bool):
        paddle.seed(163)
        model = ppsci.arch.MLP(("x", "y"), ("u",), 2, 16)
        opt = ppsci.optimizer.Adam(1e-2)(model)
        agg = _make_mtl_aggregator(agg_name, model, update_freq=3)
        val = ppsci.validate.SupervisedValidator(
            {
                "dataset": {
                    "name": "NamedArrayDataset",
                    "input": {"x": x_v, "y": y_v},
                    "label": {"u": u_v},
                },
                "batch_size": 16,
                "num_workers": 0,
            },
            ppsci.loss.MSELoss("mean"),
            output_expr={"u": lambda out: out["u"]},
            metric={"MSE": ppsci.metric.MSE()},
            name="VAL",
        )
        solver = ppsci.solver.Solver(
            model,
            _make_pinn_constraints(stage_on_host=use_cg),
            output_dir=str(tmp_path / f"mtl_eval_{agg_name}_{use_cg}"),
            optimizer=opt,
            loss_aggregator=agg,
            validator={"VAL": val},
            epochs=2,
            iters_per_epoch=3,
            update_freq=2,
            eval_during_train=True,
            eval_freq=1,
            log_freq=100,
            device="gpu",
        )
        graphs_seen = []
        if use_cg:
            solver.cuda_graph = True
            solver.register_callback_on_iter_end(
                lambda s: graphs_seen.append(s._cuda_graph_runner.graph)
            )

            def _clear_after_epoch_1(s):
                if s.global_step == 3:
                    s.optimizer.clear_grad(set_to_zero=False)

            solver.register_callback_on_epoch_end(_clear_after_epoch_1)
        solver.train()
        return solver, graphs_seen

    ref, _ = _run(False)
    got, graphs_seen = _run(True)
    # Epoch 1: step 0 warmup (None), step 1 capture (g1), step 2 replay (g1).
    # eval() + clear_grad invalidates g1 before Epoch 2.
    # Epoch 2: step 3 update (None), step 4 recapture (g2 != g1), step 5 replay (g2).
    assert graphs_seen[0] is None
    assert graphs_seen[1] is not None and graphs_seen[2] is graphs_seen[1]
    assert graphs_seen[3] is None
    assert graphs_seen[4] is not None and graphs_seen[4] is not graphs_seen[1]
    assert graphs_seen[5] is graphs_seen[4]
    assert got._cuda_graph_runner.gradient_handles_valid()
    _assert_state_dicts_close(ref.model.state_dict(), got.model.state_dict())
    np.testing.assert_allclose(
        got.loss_aggregator.weight.numpy(),
        ref.loss_aggregator.weight.numpy(),
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.parametrize("agg_name", ["NTK", "GradNorm"])
def test_mtl_update_freq_1_runs_eager_with_warning(tmp_path, monkeypatch, agg_name):
    """update_freq=1 warns at Solver init, skips capture, and matches eager exactly."""
    warn_msgs = _capture_warnings(monkeypatch, ppsci.solver.solver.logger)

    def _run(use_cg: bool):
        paddle.seed(167)
        model = ppsci.arch.MLP(("x", "y"), ("u",), 2, 16)
        opt = ppsci.optimizer.Adam(1e-2)(model)
        agg = _make_mtl_aggregator(agg_name, model, update_freq=1)
        cfg = OmegaConf.create(
            SolverConfig(
                mode="train",
                output_dir=str(tmp_path / f"mtl_uf1_{agg_name}_{use_cg}"),
                log_freq=100,
                device="gpu",
                cuda_graph=use_cg,
                TRAIN=TrainConfig(
                    epochs=1,
                    iters_per_epoch=3,
                    eval_during_train=False,
                    ema={"use_ema": False},
                    swa={"use_swa": False},
                ),
                EVAL=EvalConfig(),
                INFER=InferConfig(),
            ).model_dump()
        )
        solver = ppsci.solver.Solver(
            model,
            _make_pinn_constraints(stage_on_host=use_cg),
            optimizer=opt,
            loss_aggregator=agg,
            cfg=cfg,
        )
        solver.train()
        return solver

    ref = _run(False)
    got = _run(True)
    assert got._cuda_graph_runner.graph is None
    assert any("update_freq=1" in m for m in warn_msgs)
    _assert_state_dicts_close(ref.model.state_dict(), got.model.state_dict())
    np.testing.assert_allclose(
        got.loss_aggregator.weight.numpy(),
        ref.loss_aggregator.weight.numpy(),
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.parametrize("agg_name", ["NTK", "GradNorm"])
def test_mtl_checkpoint_resume_before_update_step_matches_eager(tmp_path, agg_name):
    """Resuming right before a weight-update step skips capture on that step."""
    ckpt_dir = tmp_path / f"ckpt_{agg_name}"
    paddle.seed(179)
    with paddle.utils.unique_name.guard("resume_mtl_"):
        model0 = ppsci.arch.MLP(("x", "y"), ("u",), 2, 16)
        opt0 = ppsci.optimizer.Adam(1e-2)(model0)
        agg0 = _make_mtl_aggregator(agg_name, model0, update_freq=3)
        solver0 = ppsci.solver.Solver(
            model0,
            _make_pinn_constraints(stage_on_host=False),
            output_dir=str(ckpt_dir),
            optimizer=opt0,
            loss_aggregator=agg0,
            epochs=1,
            iters_per_epoch=2,
            log_freq=100,
            device="gpu",
        )
        solver0.train()
    ckpt_prefix = str(ckpt_dir / "checkpoints" / "latest")

    def _resume(use_cg: bool):
        paddle.seed(179)
        with paddle.utils.unique_name.guard("resume_mtl_"):
            model = ppsci.arch.MLP(("x", "y"), ("u",), 2, 16)
            opt = ppsci.optimizer.Adam(1e-2)(model)
            agg = _make_mtl_aggregator(agg_name, model, update_freq=3)
            solver = ppsci.solver.Solver(
                model,
                _make_pinn_constraints(stage_on_host=use_cg),
                output_dir=str(tmp_path / f"resume_{agg_name}_{use_cg}"),
                optimizer=opt,
                loss_aggregator=agg,
                checkpoint_path=ckpt_prefix,
                epochs=3,
                iters_per_epoch=2,
                log_freq=100,
                device="gpu",
            )
            if use_cg:
                solver.cuda_graph = True
            graphs_seen = []
            if use_cg:
                solver.register_callback_on_iter_end(
                    lambda s: graphs_seen.append(s._cuda_graph_runner.graph)
                )
            solver.train()
        return solver, graphs_seen

    ref, _ = _resume(False)
    got, graphs_seen = _resume(True)
    # Resumed at global_step=2 (warmup) -> 3 (update, graph stays None) -> 4 (capture) -> 5 (replay)
    assert graphs_seen[0] is None
    assert graphs_seen[1] is None
    assert graphs_seen[2] is not None
    assert graphs_seen[3] is graphs_seen[2]
    assert got._cuda_graph_runner.gradient_handles_valid()
    _assert_state_dicts_close(ref.model.state_dict(), got.model.state_dict())
    np.testing.assert_allclose(
        got.loss_aggregator.weight.numpy(),
        ref.loss_aggregator.weight.numpy(),
        rtol=0.0,
        atol=0.0,
    )


# --------------------------------------------------------------------------- #
# Automatic Mixed Precision (use_amp=True) under CUDA Graph
# --------------------------------------------------------------------------- #
class _MixedNormMLP(ppsci.arch.Arch):
    """MLP with LayerNorm so AMP O2 exercises both FP16 and kept-FP32 params."""

    def __init__(self):
        super().__init__()
        self.input_keys = ("x", "y")
        self.output_keys = ("u",)
        self.fc1 = paddle.nn.Linear(2, 16)
        self.norm = paddle.nn.LayerNorm(16)
        self.fc2 = paddle.nn.Linear(16, 1)

    def forward(self, x):
        h = paddle.concat([x["x"], x["y"]], axis=-1)
        h = paddle.nn.functional.tanh(self.norm(self.fc1(h)))
        return {"u": self.fc2(h)}


def _make_amp_cfg(
    output_dir,
    *,
    amp_level: str,
    use_cg: bool,
    epochs: int = 2,
    iters_per_epoch: int = 3,
    update_freq: int = 1,
    eval_during_train: bool = False,
    eval_freq: int = 1,
    save_freq: int = 0,
    checkpoint_path=None,
    ema=None,
    cinn: bool = False,
):
    return OmegaConf.create(
        SolverConfig(
            mode="train",
            output_dir=str(output_dir),
            log_freq=100,
            device="gpu",
            cinn=cinn,
            to_static=cinn,
            full_graph=cinn,
            use_amp=True,
            amp_level=amp_level,
            cuda_graph=use_cg,
            TRAIN=TrainConfig(
                epochs=epochs,
                iters_per_epoch=iters_per_epoch,
                update_freq=update_freq,
                eval_during_train=eval_during_train,
                eval_freq=eval_freq,
                save_freq=save_freq,
                checkpoint_path=checkpoint_path,
                ema=ema or {"use_ema": False},
                swa={"use_swa": False},
            ),
            EVAL=EvalConfig(),
            INFER=InferConfig(),
        ).model_dump()
    )


def test_cuda_graph_runner_syncs_amp_scale_handle():
    """Out-of-place GradScaler scale updates sync into the captured graph without recapture."""
    paddle.seed(191)
    model = ppsci.arch.MLP(("x",), ("u",), 2, 8)
    optimizer = paddle.optimizer.Adam(1e-3, parameters=model.parameters())
    scaler = paddle.amp.GradScaler(
        enable=True,
        init_loss_scaling=1024.0,
        incr_ratio=2.0,
        decr_ratio=0.5,
        incr_every_n_steps=1,
        decr_every_n_nan_or_inf=1,
    )
    solver = SimpleNamespace(
        model=model,
        optimizer=optimizer,
        constraint={"EQ": object()},
        equation=None,
        use_amp=True,
        scaler=scaler,
    )

    def _amp_fb(
        s, expr_dicts, input_dicts, label_dicts, weight_dicts, timer, retain_graph=False
    ):
        with paddle.amp.auto_cast(level="O1"):
            pred = s.model({"x": input_dicts[0]["x"]})["u"]
            loss = paddle.mean((pred - label_dicts[0]["u"]) ** 2)
        scaled = s.scaler.scale(loss)
        scaled.backward(retain_graph=retain_graph)
        return loss, {"EQ": loss.detach()}, scaled

    runner = cg._CudaGraphStepRunner(_amp_fb, update_freq=1)
    timer = _null_timer()

    # Warmup + capture
    _, _, scaled0 = runner.run(solver, (None,), *_batch(0), timer)
    scaler.minimize(optimizer, scaled0)
    _, _, scaled1 = runner.run(solver, (None,), *_batch(1), timer)
    captured_graph = runner.graph
    assert captured_graph is not None

    # minimize() triggers dynamic scale growth (out-of-place new tensor)
    scaler.minimize(optimizer, scaled1)
    assert scaler.get_scale() == 4096.0

    # Replay syncs new scale back into captured buffer without recapturing
    loss2, _, scaled2 = runner.run(solver, (None,), *_batch(2), timer)
    assert runner.graph is captured_graph
    np.testing.assert_allclose(
        scaled2.numpy(), (loss2 * 4096.0).numpy(), rtol=0.0, atol=0.0
    )

    # Explicit GradScaler.update(new_scale=...) also syncs without recapture
    scaler.update(new_scale=256.0)
    loss3, _, scaled3 = runner.run(solver, (None,), *_batch(3), timer)
    assert runner.graph is captured_graph
    np.testing.assert_allclose(
        scaled3.numpy(), (loss3 * 256.0).numpy(), rtol=0.0, atol=0.0
    )

    # Switching to a disabled scaler mid-training invalidates and cleanly recaptures
    solver.scaler = paddle.amp.GradScaler(enable=False)
    loss4, _, scaled4 = runner.run(solver, (None,), *_batch(4), timer)
    assert runner.graph is not None and runner.graph is not captured_graph
    np.testing.assert_allclose(scaled4.numpy(), loss4.numpy(), rtol=0.0, atol=0.0)


@pytest.mark.parametrize("amp_level", ["O1", "O2"])
@pytest.mark.parametrize("update_freq", [1, 2])
def test_amp_cuda_graph_dynamic_scale_overflow_and_tail_matches_eager(
    tmp_path, amp_level, update_freq
):
    """AMP O1/O2 with dynamic growth, inf overflow backoff, update_freq, and drop_last=False."""
    rng = np.random.default_rng(193)
    # 84 samples, bs=16 -> [16, 16, 16, 16, 16, 4] (6 iters/epoch).
    # Batch 4 (samples 64..79) overflows to inf so both update_freq=1 and 2
    # trigger dynamic scale growth (2 consecutive good steps) AND backoff.
    x_np = rng.uniform(-1.0, 1.0, size=(84, 1)).astype("float32")
    y_np = rng.uniform(-1.0, 1.0, size=(84, 1)).astype("float32")
    u_np = (np.sin(x_np) + 0.5 * y_np).astype("float32")
    u_overflow = u_np.copy()
    u_overflow[64:80] = 1e20  # overflows (pred - u)^2 to inf in both FP16 and FP32

    def _run(use_cg: bool):
        paddle.seed(193)
        model = _MixedNormMLP()
        opt = ppsci.optimizer.Adam(1e-2)(model)
        cst = _make_sup_constraint(
            {"x": x_np, "y": y_np},
            {"u": u_overflow},
            output_expr={"u": lambda out: out["u"]},
            batch_size=16,
            name="SUP",
            stage_on_host=use_cg,
            drop_last=False,
        )
        cfg = _make_amp_cfg(
            tmp_path / f"amp_{amp_level}_uf{update_freq}_{use_cg}",
            amp_level=amp_level,
            use_cg=use_cg,
            epochs=2,
            iters_per_epoch=6,
            update_freq=update_freq,
        )
        solver = ppsci.solver.Solver(model, {"SUP": cst}, optimizer=opt, cfg=cfg)
        solver.scaler.set_init_loss_scaling(1024.0)
        solver.scaler.set_incr_every_n_steps(2)

        scales_seen = []
        graphs_seen = []

        def _on_iter_end(s):
            scales_seen.append(s.scaler.get_scale())
            if use_cg and s._cuda_graph_runner is not None:
                graphs_seen.append(s._cuda_graph_runner.graph)

        solver.register_callback_on_iter_end(_on_iter_end)
        solver.train()
        return solver, scales_seen, graphs_seen

    ref, ref_scales, _ = _run(False)
    got, got_scales, graphs_seen = _run(True)

    assert got_scales == ref_scales
    # Verify both dynamic backoff and dynamic growth occurred
    assert any(got_scales[i] < got_scales[i - 1] for i in range(1, len(got_scales)))
    assert any(got_scales[i] > got_scales[i - 1] for i in range(1, len(got_scales)))
    # Single graph retained across dynamic scale changes, overflow, and tail batches
    assert graphs_seen[0] is None
    assert graphs_seen[1] is not None
    assert all(g is graphs_seen[1] for g in graphs_seen[1:])
    assert got._cuda_graph_runner.gradient_handles_valid()
    _assert_state_dicts_close(ref.model.state_dict(), got.model.state_dict())


@pytest.mark.parametrize("amp_level", ["O1", "O2"])
def test_amp_cuda_graph_ema_eval_clip_and_checkpoint_resume_matches_eager(
    tmp_path, amp_level
):
    """AMP O1/O2 with ClipGradByGlobalNorm, EMA, eval_during_train, and ckpt resume."""
    rng = np.random.default_rng(197)
    x_v = rng.uniform(-1.0, 1.0, size=(16, 1)).astype("float32")
    y_v = rng.uniform(-1.0, 1.0, size=(16, 1)).astype("float32")
    u_v = (np.sin(x_v) + 0.5 * y_v).astype("float32")

    def _make_val():
        return ppsci.validate.SupervisedValidator(
            {
                "dataset": {
                    "name": "NamedArrayDataset",
                    "input": {"x": x_v, "y": y_v},
                    "label": {"u": u_v},
                },
                "batch_size": 16,
                "num_workers": 0,
            },
            ppsci.loss.MSELoss("mean"),
            output_expr={"u": lambda out: out["u"]},
            metric={"MSE": ppsci.metric.MSE()},
            name="VAL",
        )

    def _build_solver(out_dir, use_cg: bool, epochs: int, ckpt_path=None):
        model = ppsci.arch.MLP(("x", "y"), ("u",), 2, 16)
        opt = ppsci.optimizer.Adam(1e-2, grad_clip=paddle.nn.ClipGradByGlobalNorm(0.5))(
            model
        )
        cfg = _make_amp_cfg(
            out_dir,
            amp_level=amp_level,
            use_cg=use_cg,
            epochs=epochs,
            iters_per_epoch=3,
            eval_during_train=True,
            eval_freq=1,
            save_freq=1,
            checkpoint_path=ckpt_path,
            ema={"use_ema": True, "decay": 0.9, "avg_freq": 1},
        )
        solver = ppsci.solver.Solver(
            model,
            _make_pinn_constraints(stage_on_host=use_cg),
            optimizer=opt,
            validator={"VAL": _make_val()},
            cfg=cfg,
        )
        if ckpt_path is None:
            solver.scaler.set_init_loss_scaling(1024.0)
            solver.scaler.set_incr_every_n_steps(2)
        return solver

    # Stage 1: train 1 epoch and save checkpoint (with scale growth during epoch 1)
    ckpt_dir = tmp_path / f"amp_ckpt_{amp_level}"
    paddle.seed(197)
    with paddle.utils.unique_name.guard(f"resume_amp_{amp_level}_"):
        s0 = _build_solver(ckpt_dir, use_cg=False, epochs=1)
        s0.train()
    ckpt_prefix = str(ckpt_dir / "checkpoints" / "latest")

    # Stage 2: resume to epoch 3 with eager vs CUDA Graph
    def _resume(use_cg: bool):
        paddle.seed(197)
        with paddle.utils.unique_name.guard(f"resume_amp_{amp_level}_"):
            s = _build_solver(
                tmp_path / f"amp_resume_{amp_level}_{use_cg}",
                use_cg=use_cg,
                epochs=3,
                ckpt_path=ckpt_prefix,
            )
            s.train()
        return s

    ref = _resume(False)
    got = _resume(True)
    assert got._cuda_graph_runner.graph is not None
    assert got._cuda_graph_runner.gradient_handles_valid()
    assert got.scaler.get_scale() == ref.scaler.get_scale()
    _assert_state_dicts_close(ref.model.state_dict(), got.model.state_dict())
    _assert_state_dicts_close(ref.ema_model.state_dict(), got.ema_model.state_dict())


@pytest.mark.parametrize(
    "agg_name,amp_level",
    [("NTK", "O1"), ("GradNorm", "O1"), ("GradNorm", "O2")],
)
def test_amp_cuda_graph_with_mtl_matches_eager(tmp_path, agg_name, amp_level):
    """NTK (O1) and GradNorm (O1/O2) with AMP + CUDA Graph match eager exactly."""

    def _run(use_cg: bool):
        paddle.seed(199)
        model = ppsci.arch.MLP(("x", "y"), ("u",), 2, 16)
        opt = ppsci.optimizer.Adam(1e-2)(model)
        agg = _make_mtl_aggregator(agg_name, model, update_freq=2)
        cfg = _make_amp_cfg(
            tmp_path / f"amp_mtl_{agg_name}_{amp_level}_{use_cg}",
            amp_level=amp_level,
            use_cg=use_cg,
        )
        solver = ppsci.solver.Solver(
            model,
            _make_pinn_constraints(stage_on_host=use_cg),
            optimizer=opt,
            loss_aggregator=agg,
            cfg=cfg,
        )
        solver.scaler.set_init_loss_scaling(1024.0)
        solver.scaler.set_incr_every_n_steps(2)
        solver.train()
        return solver

    ref = _run(False)
    got = _run(True)
    assert got._cuda_graph_runner.graph is not None
    assert got._cuda_graph_runner.gradient_handles_valid()
    assert got.scaler.get_scale() == ref.scaler.get_scale()
    _assert_state_dicts_close(ref.model.state_dict(), got.model.state_dict())
    np.testing.assert_allclose(
        got.loss_aggregator.weight.numpy(),
        ref.loss_aggregator.weight.numpy(),
        rtol=0.0,
        atol=0.0,
    )


@pytest.mark.parametrize("amp_level", ["O1", "O2"])
def test_amp_cuda_graph_with_disabled_scaler_matches_eager(tmp_path, amp_level):
    """AMP O1/O2 with GradScaler(enable=False) matches eager exactly."""

    def _run(use_cg: bool):
        paddle.seed(211)
        model = ppsci.arch.MLP(("x", "y"), ("u",), 2, 16)
        opt = ppsci.optimizer.Adam(1e-2)(model)
        cfg = _make_amp_cfg(
            tmp_path / f"amp_noscaler_{amp_level}_{use_cg}",
            amp_level=amp_level,
            use_cg=use_cg,
        )
        solver = ppsci.solver.Solver(
            model,
            _make_pinn_constraints(stage_on_host=use_cg),
            optimizer=opt,
            cfg=cfg,
        )
        solver.scaler = paddle.amp.GradScaler(enable=False)
        solver.train()
        return solver

    ref = _run(False)
    got = _run(True)
    assert got._cuda_graph_runner.graph is not None
    assert got.scaler.is_enable() is False
    assert got._cuda_graph_runner.gradient_handles_valid()
    _assert_state_dicts_close(ref.model.state_dict(), got.model.state_dict())


@pytest.mark.parametrize("amp_level", ["O1", "O2"])
def test_amp_cuda_graph_with_cinn_matches_cinn_eager(tmp_path, amp_level):
    """cinn=1 (to_static + full_graph) + AMP O1/O2 + CUDA Graph matches cinn=1 eager."""

    def _run(use_cg: bool):
        paddle.seed(223)
        model = ppsci.arch.MLP(("x", "y"), ("u",), 2, 16)
        opt = ppsci.optimizer.Adam(1e-2)(model)
        cfg = _make_amp_cfg(
            tmp_path / f"amp_cinn_{amp_level}_{use_cg}",
            amp_level=amp_level,
            use_cg=use_cg,
            cinn=True,
        )
        prev_pinned = getattr(paddle.io.reader, "_use_pinned_memory", True)
        if use_cg:
            paddle.io.reader.use_pinned_memory(False)
        try:
            solver = ppsci.solver.Solver(
                model,
                _make_pinn_constraints(stage_on_host=use_cg),
                optimizer=opt,
                cfg=cfg,
            )
            solver.scaler.set_init_loss_scaling(1024.0)
            solver.scaler.set_incr_every_n_steps(2)
            solver.train()
        finally:
            if isinstance(prev_pinned, bool):
                paddle.io.reader.use_pinned_memory(prev_pinned)
        return solver

    with _restore_prim_and_static_state():
        ref = _run(False)
        got = _run(True)

    assert got._cuda_graph_runner.graph is not None
    assert got._cuda_graph_runner.gradient_handles_valid()
    assert len(got.forward_helper.train_forward.program_cache) >= 1
    assert got.scaler.get_scale() == ref.scaler.get_scale()
    _assert_state_dicts_close(ref.model.state_dict(), got.model.state_dict())


# --------------------------------------------------------------------------- #
# Arch sync cleanup: MoFlowNet and FNO1d under CUDA Graph
# --------------------------------------------------------------------------- #
def test_moflow_net_cuda_graph_capture_and_replay(tmp_path):
    """MoFlowNet (ActNorm, ActNorm2D, rescale_adj, log_prob_loss) captures cleanly."""
    from ppsci.arch.moflow_net import MoFlowNet

    hparams = SimpleNamespace(
        b_n_type=4,
        b_n_flow=1,
        b_n_block=1,
        b_n_squeeze=2,
        b_hidden_ch=[8],
        b_affine=True,
        b_conv_lu=1,
        a_n_node=4,
        a_n_type=3,
        a_hidden_gnn=[8],
        a_hidden_lin=[8],
        a_n_flow=1,
        a_n_block=1,
        mask_row_size_list=[1],
        mask_row_stride_list=[1],
        a_affine=True,
        noise_scale=0.6,
        learn_dist=True,
    )
    rng = np.random.default_rng(227)
    nodes_np = rng.uniform(0.0, 1.0, size=(16, 4, 3)).astype("float32")
    edges_np = rng.uniform(0.0, 1.0, size=(16, 4, 4, 4)).astype("float32")
    # Include a zero-degree node to exercise rescale_adj inf -> 0 inside graph
    edges_np[:, :, 0, :] = 0.0
    edges_np[:, :, :, 0] = 0.0

    def _run_moflow(use_cg: bool, eval_mode: bool):
        np.random.seed(227)
        paddle.seed(227)
        model = MoFlowNet(("nodes", "edges"), ("output", "sum_log_det"), hparams)
        cst = _make_sup_constraint(
            {"nodes": nodes_np, "edges": edges_np},
            {},
            output_expr={},
            batch_size=4,
            name="MOFLOW",
            stage_on_host=use_cg,
        )
        cst.loss = ppsci.loss.FunctionalLoss(model.log_prob_loss)
        opt = ppsci.optimizer.Adam(1e-3)(model)
        solver = ppsci.solver.Solver(
            model,
            {"MOFLOW": cst},
            output_dir=str(tmp_path / f"moflow_{eval_mode}_{use_cg}"),
            optimizer=opt,
            epochs=1,
            iters_per_epoch=4,
            log_freq=100,
            device="gpu",
        )
        if use_cg:
            solver.cuda_graph = True
        if eval_mode:
            # eval() disables paddle.rand dequantization noise so CUDA Graph vs
            # eager is deterministic (Paddle 3.5 uniform_kernel does not advance
            # Philox RNG across CUDAGraph replays). Keep eval() across
            # Solver.train()'s initial model.train().
            solver.register_callback_on_iter_begin(lambda s: s.model.eval())
        solver.train()
        return solver

    # Deterministic eval-mode path: bit-exact match (rtol=0.0, atol=0.0)
    ref_det = _run_moflow(use_cg=False, eval_mode=True)
    got_det = _run_moflow(use_cg=True, eval_mode=True)
    assert got_det._cuda_graph_runner.graph is not None
    assert got_det._cuda_graph_runner.gradient_handles_valid()
    _assert_state_dicts_close(ref_det.model.state_dict(), got_det.model.state_dict())

    # Standard train() mode: captures and replays cleanly with finite parameters
    got_train = _run_moflow(use_cg=True, eval_mode=False)
    assert got_train._cuda_graph_runner.graph is not None
    assert got_train._cuda_graph_runner.gradient_handles_valid()
    for tensor in got_train.model.state_dict().values():
        assert np.all(np.isfinite(tensor.numpy()))


@pytest.mark.parametrize("padding", [8, 0])
def test_fno1d_cuda_graph_matches_eager(tmp_path, padding):
    """FNO1d (rfft/irfft + F.pad) matches eager bit-for-bit under CUDA Graph."""
    from ppsci.arch.geofno import FNO1d

    rng = np.random.default_rng(229)
    x_np = rng.uniform(-1.0, 1.0, size=(16, 64, 2)).astype("float32")
    y_np = np.sin(x_np[..., :1]).astype("float32")

    def _run(use_cg: bool):
        paddle.seed(229)
        model = FNO1d(
            input_key=("input",),
            output_key=("output",),
            modes=8,
            width=16,
            padding=padding,
            input_channel=2,
            output_np=64,
        )
        cst = _make_sup_constraint(
            {"input": x_np},
            {"output": y_np},
            output_expr={"output": lambda out: out["output"]},
            batch_size=4,
            name="FNO",
            stage_on_host=use_cg,
        )
        opt = ppsci.optimizer.Adam(1e-3)(model)
        solver = ppsci.solver.Solver(
            model,
            {"FNO": cst},
            output_dir=str(tmp_path / f"fno1d_pad{padding}_{use_cg}"),
            optimizer=opt,
            epochs=2,
            iters_per_epoch=3,
            log_freq=100,
            device="gpu",
        )
        if use_cg:
            solver.cuda_graph = True
        solver.train()
        return solver

    ref = _run(False)
    got = _run(True)
    assert got._cuda_graph_runner.graph is not None
    assert got._cuda_graph_runner.gradient_handles_valid()
    _assert_state_dicts_close(ref.model.state_dict(), got.model.state_dict())


def test_cuda_graph_equation_learnable_params_matches_eager(tmp_path):
    """Inverse-problem equation learnable_parameters match eager under grad accum, tail batch, and gradient invalidation."""

    class _InverseDecayPDE(ppsci.equation.PDE):
        def __init__(self):
            super().__init__()
            self.alpha = paddle.create_parameter(
                shape=[1],
                dtype="float32",
                default_initializer=paddle.nn.initializer.Constant(0.5),
            )
            self.learnable_parameters.append(self.alpha)

    def _run(use_cg: bool):
        paddle.seed(233)
        model = ppsci.arch.MLP(("x", "y"), ("u",), 2, 16)
        pde = _InverseDecayPDE()
        opt = ppsci.optimizer.Adam(1e-2)((model, pde))
        rng = np.random.default_rng(233)
        x_np = rng.uniform(-1.0, 1.0, size=(36, 1)).astype("float32")
        y_np = rng.uniform(-1.0, 1.0, size=(36, 1)).astype("float32")
        u_np = np.sin(x_np) + 0.5 * y_np
        cst = _make_sup_constraint(
            {"x": x_np, "y": y_np},
            {"u": u_np},
            output_expr={"u": lambda out: out["u"] + pde.alpha * out["x"]},
            batch_size=16,
            drop_last=False,
            stage_on_host=use_cg,
            name="INV",
        )
        solver = ppsci.solver.Solver(
            model,
            {"INV": cst},
            output_dir=str(tmp_path / f"inv_eq_{use_cg}"),
            optimizer=opt,
            equation={"pde": pde},
            epochs=2,
            iters_per_epoch=3,
            update_freq=2,
            log_freq=100,
            device="gpu",
        )
        if use_cg:
            solver.cuda_graph = True
        solver.train()
        return solver, pde

    ref_solver, ref_pde = _run(False)
    got_solver, got_pde = _run(True)

    runner = got_solver._cuda_graph_runner
    assert runner.graph is not None
    assert runner.gradient_handles_valid()
    assert any(param is got_pde.alpha for param, _, _ in runner._gradient_handles)
    assert not np.allclose(got_pde.alpha.numpy(), [0.5])
    np.testing.assert_allclose(
        got_pde.alpha.numpy(), ref_pde.alpha.numpy(), rtol=0.0, atol=0.0
    )
    _assert_state_dicts_close(
        ref_solver.model.state_dict(), got_solver.model.state_dict()
    )

    # Dropping only the equation parameter's gradient must invalidate the captured handles.
    got_pde.alpha.grad = None
    assert got_pde.alpha.grad is None
    assert not runner.gradient_handles_valid()


def test_cuda_graph_optimizer_list_matches_eager(tmp_path):
    """OptimizerList supports CUDA Graph capture and matches eager bit-for-bit."""
    rng = np.random.default_rng(241)
    x_np = rng.uniform(-1.0, 1.0, size=(32, 1)).astype("float32")
    y_np = rng.uniform(-1.0, 1.0, size=(32, 1)).astype("float32")
    u_np = np.sin(x_np) + 0.5 * y_np

    def _run(use_cg: bool):
        paddle.seed(241)
        m1 = ppsci.arch.MLP(("x",), ("u1",), 1, 8)
        m2 = ppsci.arch.MLP(("y",), ("u2",), 1, 8)
        model = ppsci.arch.ModelList((m1, m2))
        opt = ppsci.optimizer.OptimizerList(
            [
                ppsci.optimizer.Adam(1e-2)(m1),
                ppsci.optimizer.Adam(5e-3)(m2),
            ]
        )
        cst = _make_sup_constraint(
            {"x": x_np, "y": y_np},
            {"u": u_np},
            output_expr={"u": lambda out: out["u1"] + out["u2"]},
            batch_size=16,
            stage_on_host=use_cg,
            name="SUP",
        )
        solver = ppsci.solver.Solver(
            model,
            {"SUP": cst},
            output_dir=str(tmp_path / f"optlist_{use_cg}"),
            optimizer=opt,
            epochs=2,
            iters_per_epoch=2,
            log_freq=100,
            device="gpu",
        )
        if use_cg:
            solver.cuda_graph = True
        solver.train()
        return solver

    ref = _run(False)
    got = _run(True)
    assert got._cuda_graph_runner.graph is not None
    assert got._cuda_graph_runner.gradient_handles_valid()
    _assert_state_dicts_close(ref.model.state_dict(), got.model.state_dict())


def test_cuda_graph_runner_warmup_releases_autograd_graph():
    """Warmup step detaches returned losses and runs with retain_graph=False before capture."""
    layer = paddle.nn.Linear(4, 2)
    opt = paddle.optimizer.SGD(learning_rate=0.01, parameters=layer.parameters())
    solver = SimpleNamespace(
        model=layer,
        optimizer=opt,
        constraint={"SUP": None},
        equation={},
        device=paddle.CUDAPlace(0),
        to_static=False,
        use_amp=False,
        scaler=None,
    )
    retain_flags = []

    def _fwd_bwd(
        _solver,
        _expr_dicts,
        input_dicts,
        label_dicts,
        _weight_dicts,
        _timer,
        retain_graph=False,
    ):
        retain_flags.append(retain_graph)
        x = input_dicts[0]["x"]
        target = label_dicts[0]["y"]
        loss = paddle.mean((layer(x) - target) ** 2)
        scaled = loss * 2.0
        scaled.backward(retain_graph=retain_graph)
        return loss, {"SUP": loss.detach()}, scaled

    runner = cg._CudaGraphStepRunner(forward_backward=_fwd_bwd, update_freq=1)
    timer = SimpleNamespace()
    inp = [{"x": paddle.randn([8, 4])}]
    lbl = [{"y": paddle.randn([8, 2])}]
    wgt = [None]

    warmup_loss, _, warmup_scaled = runner.run(solver, [{}], inp, lbl, wgt, timer)
    assert runner.graph is None
    assert retain_flags == [False]
    assert warmup_loss.stop_gradient is True
    assert warmup_scaled is not None and warmup_scaled.stop_gradient is True

    opt.step()
    opt.clear_grad()

    runner.run(solver, [{}], inp, lbl, wgt, timer)
    assert runner.graph is not None
    assert retain_flags == [False, True]
    assert runner.gradient_handles_valid()


if __name__ == "__main__":
    pytest.main()
