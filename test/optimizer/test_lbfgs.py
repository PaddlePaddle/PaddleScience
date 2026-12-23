# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for PyTorch-aligned LBFGS optimizer."""

import warnings

import numpy as np
import paddle
import pytest

from ppsci.optimizer import LBFGS as LBFGSWrapper
from ppsci.optimizer import lbfgs as lbfgs_mod
from ppsci.optimizer.lbfgs import LBFGS


def _make_param(values, dtype="float64"):
    arr = np.asarray(values, dtype=dtype)
    t = paddle.to_tensor(arr)
    return paddle.create_parameter(
        shape=t.shape,
        dtype=t.dtype,
        default_initializer=paddle.nn.initializer.Assign(t),
    )


def _rosenbrock(x):
    return paddle.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2)


@pytest.mark.parametrize("line_search_fn", [None, "strong_wolfe"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_lbfgs_minimizes_convex_quadratic(device, line_search_fn, dtype):
    rng = np.random.default_rng(7)
    Q, _ = np.linalg.qr(rng.standard_normal((8, 8)))
    A_np = (Q * np.geomspace(1.0, 20.0, 8)) @ Q.T
    A_np = (0.5 * (A_np + A_np.T)).astype(dtype)
    b_np = rng.standard_normal(8).astype(dtype)
    A = paddle.to_tensor(A_np)
    b = paddle.to_tensor(b_np)
    x = _make_param(rng.standard_normal(8), dtype=dtype)

    tol_grad = 1e-6 if dtype == "float32" else 1e-11
    tol_change = 1e-12 if dtype == "float32" else 1e-16
    opt = LBFGS(
        learning_rate=0.5 if line_search_fn is None else 1.0,
        max_iter=30,
        max_eval=100,
        tolerance_grad=tol_grad,
        tolerance_change=tol_change,
        line_search_fn=line_search_fn,
        parameters=[x],
    )

    def closure():
        opt.clear_grad()
        loss = 0.5 * paddle.sum(x * paddle.matmul(A, x)) - paddle.sum(b * x)
        loss.backward()
        return loss

    loss0 = float(closure())
    for _ in range(3):
        opt.step(closure)
    loss_end = float(closure())

    assert loss_end < loss0
    x_star = np.linalg.solve(A_np.astype(np.float64), b_np.astype(np.float64))
    # Strong-Wolfe checks scalar loss values, whose float32 ULP (~1.2e-7) limits
    # quadratic minimizer accuracy to O(sqrt(eps_fp32)) ~= 3.5e-4.
    if dtype == "float64":
        tol = 1e-8
    elif line_search_fn == "strong_wolfe":
        tol = 1e-3
    else:
        tol = 1e-5
    np.testing.assert_allclose(x.numpy(), x_star, rtol=tol, atol=tol)


def test_lbfgs_max_ls_respects_max_eval_budget(device):
    """Direct LBFGS strictly caps strong_wolfe with max_ls=max_eval - current_evals."""
    x = _make_param([-1.2, 1.0, -0.8, 0.5], dtype="float64")
    opt = LBFGS(
        learning_rate=1.0,
        max_iter=1,
        max_eval=None,  # defaults to 1 * 5 // 4 == 1
        line_search_fn="strong_wolfe",
        parameters=[x],
    )
    assert opt.max_eval == 1

    calls = 0

    def closure():
        nonlocal calls
        calls += 1
        opt.clear_grad()
        loss = _rosenbrock(x)
        loss.backward()
        return loss

    opt.step(closure)
    # 1 initial eval + 1 trial eval in _strong_wolfe (max_ls = 1 - 1 = 0 => no zoom).
    assert calls == 2
    assert opt.state["func_evals"] == 2

    # Non-positive max_eval with strong_wolfe must not raise UnboundLocalError.
    x0 = _make_param([-1.2, 1.0], dtype="float64")
    opt0 = LBFGS(
        learning_rate=1.0,
        max_iter=1,
        max_eval=0,
        line_search_fn="strong_wolfe",
        parameters=[x0],
    )

    def closure0():
        opt0.clear_grad()
        loss = _rosenbrock(x0)
        loss.backward()
        return loss

    opt0.step(closure0)
    assert opt0.state["func_evals"] == 2


def test_lbfgs_wrapper_matches_pytorch_max_eval(device):
    """ppsci.optimizer.LBFGS uses PyTorch's max_eval = max_iter * 5 // 4 default."""
    model = paddle.nn.Linear(4, 2)

    opt_default = LBFGSWrapper(max_iter=1)(model)
    assert isinstance(opt_default, LBFGS)
    assert opt_default.max_eval == 1

    opt_twenty = LBFGSWrapper(max_iter=20)(model)
    assert opt_twenty.max_eval == 25

    opt_explicit = LBFGSWrapper(max_iter=1, max_eval=26)(model)
    assert opt_explicit.max_eval == 26

    opt_nols = LBFGSWrapper(max_iter=1, line_search_fn=None)(model)
    assert opt_nols.max_eval == 1

    # Multiple models passed as a tuple
    model_b = paddle.nn.Linear(2, 1)
    opt_tuple = LBFGSWrapper(max_iter=2)((model, model_b))
    assert len(opt_tuple._params) == 4


def test_lbfgs_maximize(device):
    x = _make_param([-2.0, 5.0], dtype="float64")
    target = paddle.to_tensor(np.array([3.0, -1.5], dtype=np.float64))
    opt = LBFGS(
        learning_rate=1.0,
        max_iter=20,
        max_eval=100,
        line_search_fn="strong_wolfe",
        parameters=[x],
        maximize=True,
    )

    expected_init_loss = float(-0.5 * ((x - target) ** 2).sum())

    def closure():
        opt.clear_grad()
        loss = -0.5 * ((x - target) ** 2).sum()
        loss.backward()
        return loss

    returned_loss = opt.step(closure)
    # step() returns the un-negated initial objective value.
    assert float(returned_loss) == pytest.approx(expected_init_loss, rel=0.0, abs=1e-12)
    np.testing.assert_allclose(x.numpy(), target.numpy(), rtol=1e-12, atol=1e-12)


def test_lbfgs_lr_get_set_and_scheduler(device):
    x = _make_param([2.0, -3.0], dtype="float64")
    opt = LBFGS(
        learning_rate=0.25,
        max_iter=1,
        line_search_fn=None,
        parameters=[x],
    )
    assert opt.get_lr() == pytest.approx(0.25)

    opt.set_lr(0.1)
    assert opt.get_lr() == pytest.approx(0.1)

    # Verify step() actually applies the updated lr=0.1 instead of initial 0.25.
    x0 = x.numpy().copy()

    def closure():
        opt.clear_grad()
        loss = 0.5 * (x**2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    # First iter scales step by min(1.0, 1.0 / sum(|grad|)) * lr = (1/5) * 0.1 = 0.02.
    expected = x0 - 0.02 * x0
    np.testing.assert_allclose(x.numpy(), expected, rtol=1e-12, atol=1e-12)

    # LRScheduler support and state_dict round-trip
    sched = paddle.optimizer.lr.StepDecay(learning_rate=0.5, step_size=1, gamma=0.5)
    opt_sched = LBFGS(learning_rate=sched, max_iter=1, parameters=[x])
    assert opt_sched.get_lr() == pytest.approx(0.5)
    sched.step()
    assert opt_sched.get_lr() == pytest.approx(0.25)

    sd = opt_sched.state_dict()
    sched2 = paddle.optimizer.lr.StepDecay(learning_rate=0.5, step_size=1, gamma=0.5)
    opt_sched2 = LBFGS(learning_rate=sched2, max_iter=1, parameters=[x])
    opt_sched2.load_state_dict(sd)
    assert opt_sched2.get_lr() == pytest.approx(0.25)


@pytest.mark.parametrize("loader_method", ["set_state_dict", "load_state_dict"])
def test_lbfgs_state_dict_save_load_resumes_bit_exact(device, tmp_path, loader_method):
    """Saving and reloading state_dict produces bit-exact continuation."""
    init = np.array([-1.2, 1.0, -0.5, 0.8, -0.3, 0.4], dtype="float64")

    # Reference uninterrupted run: 6 outer steps
    x_ref = _make_param(init, dtype="float64")
    opt_ref = LBFGS(
        learning_rate=1.0,
        max_iter=5,
        max_eval=50,
        history_size=4,
        line_search_fn="strong_wolfe",
        parameters=[x_ref],
    )

    def closure_ref():
        opt_ref.clear_grad()
        loss = _rosenbrock(x_ref)
        loss.backward()
        return loss

    for _ in range(6):
        opt_ref.step(closure_ref)

    # Split run: 3 steps -> save -> load into fresh optimizer -> 3 steps
    x_res = _make_param(init, dtype="float64")
    opt_a = LBFGS(
        learning_rate=1.0,
        max_iter=5,
        max_eval=50,
        history_size=4,
        line_search_fn="strong_wolfe",
        parameters=[x_res],
    )

    def closure_a():
        opt_a.clear_grad()
        loss = _rosenbrock(x_res)
        loss.backward()
        return loss

    for _ in range(3):
        opt_a.step(closure_a)

    ckpt_path = str(tmp_path / f"lbfgs_{loader_method}.pdopt")
    paddle.save(opt_a.state_dict(), ckpt_path)
    saved_n_iter = opt_a.state["n_iter"]
    x_b = _make_param(x_res.numpy().copy(), dtype="float64")

    # Load from disk on CPU first to also exercise cross-device restore without warnings.
    with paddle.device.device_guard("cpu"):
        loaded_sd = paddle.load(ckpt_path)

    opt_b = LBFGS(
        learning_rate=1.0,
        max_iter=5,
        max_eval=50,
        history_size=4,
        line_search_fn="strong_wolfe",
        parameters=[x_b],
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        getattr(opt_b, loader_method)(loaded_sd)
    assert len(caught) == 0
    assert opt_b.state["n_iter"] == saved_n_iter

    def closure_b():
        opt_b.clear_grad()
        loss = _rosenbrock(x_b)
        loss.backward()
        return loss

    for _ in range(3):
        opt_b.step(closure_b)

    np.testing.assert_allclose(x_b.numpy(), x_ref.numpy(), rtol=0.0, atol=0.0)
    assert opt_b.state["n_iter"] == opt_ref.state["n_iter"]
    assert opt_b.state["func_evals"] == opt_ref.state["func_evals"]


def test_lbfgs_multishape_0d_unused_and_history_eviction(device):
    p0 = _make_param(1.5, dtype="float64")  # 0-D scalar
    p2 = _make_param([[1.0, -2.0], [0.5, 1.5]], dtype="float64")
    p_unused = _make_param([3.0, -4.0], dtype="float64")
    ptr0, ptr2 = p0.data_ptr(), p2.data_ptr()

    opt = LBFGS(
        learning_rate=1.0,
        max_iter=10,
        max_eval=100,
        history_size=2,
        line_search_fn="strong_wolfe",
        parameters=[p0, p2, p_unused],
    )

    def closure():
        opt.clear_grad()
        loss = (p0 + 0.5) ** 2 + ((p2 - 1.0) ** 2).sum() + 0.1 * (p2**4).sum()
        loss.backward()
        return loss

    opt.step(closure)
    # In-place updates must keep static parameter data_ptr (required for CUDA Graph).
    assert p0.data_ptr() == ptr0
    assert p2.data_ptr() == ptr2
    assert len(opt.state["old_yk"]) <= 2
    np.testing.assert_allclose(p_unused.numpy(), [3.0, -4.0], rtol=0.0, atol=0.0)
    assert float(p0.numpy()) == pytest.approx(-0.5, abs=1e-5)


def test_lbfgs_complex_parameter(device):
    z = paddle.to_tensor(np.array([2.0 - 3.0j, -1.0 + 4.0j], dtype=np.complex64))
    z.stop_gradient = False
    target = paddle.to_tensor(np.array([1.0 + 2.0j, -0.5 - 1.5j], dtype=np.complex64))
    ptr_before = z.data_ptr()

    opt = LBFGS(
        learning_rate=1.0,
        max_iter=10,
        max_eval=50,
        line_search_fn="strong_wolfe",
        parameters=[z],
    )

    def closure():
        opt.clear_grad()
        diff = z - target
        loss = (diff.real() ** 2 + diff.imag() ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    assert z.data_ptr() == ptr_before
    np.testing.assert_allclose(z.numpy(), target.numpy(), rtol=1e-6, atol=1e-6)


def test_lbfgs_empty_and_zero_numel_parameters(device):
    # Empty parameter list (including clear_grad / zero_grad)
    opt_empty = LBFGS(parameters=[])
    called = 0

    def closure_empty():
        nonlocal called
        called += 1
        opt_empty.clear_grad()
        return paddle.to_tensor(1.23)

    opt_empty.zero_grad()
    loss = opt_empty.step(closure_empty)
    assert called == 1
    assert float(loss) == pytest.approx(1.23)

    # 0-numel tensor parameter
    p_zero = paddle.to_tensor(np.array([], dtype=np.float32))
    p_zero.stop_gradient = False
    opt_zero = LBFGS(parameters=[p_zero])

    def closure_zero():
        opt_zero.clear_grad()
        return paddle.to_tensor(2.5)

    loss_zero = opt_zero.step(closure_zero)
    assert float(loss_zero) == pytest.approx(2.5)
    assert opt_zero.state["n_iter"] == 0


def test_lbfgs_validation_errors(device):
    p1 = _make_param([1.0], dtype="float32")
    p2 = _make_param([2.0], dtype="float32")

    with pytest.raises(ValueError, match="Invalid learning rate"):
        LBFGS(learning_rate=-0.1, parameters=[p1])

    with pytest.raises(ValueError, match="Invalid learning rate"):
        LBFGS(learning_rate=float("nan"), parameters=[p1])

    with pytest.raises(TypeError, match="iterable of paddle Tensors"):
        LBFGS(parameters=p1)

    with pytest.raises(TypeError, match="dict type"):
        LBFGS(parameters={"params": [p1]})

    with pytest.raises(ValueError, match="parameter groups"):
        LBFGS(parameters=[{"params": [p1]}, {"params": [p2]}])

    # Single param-group dict with extra options must fail without mutating p1.
    with pytest.raises(ValueError, match="parameter groups"):
        LBFGS(parameters=[{"params": [p1], "weight_decay": 0.5}])
    assert p1.regularizer is None

    # Single param-group dict with only "params" is allowed.
    opt_1g = LBFGS(parameters=[{"params": [p1]}])
    assert len(opt_1g._params) == 1

    # Unsupported line_search_fn
    opt_bad_ls = LBFGS(line_search_fn="backtracking", parameters=[p1])

    def closure():
        opt_bad_ls.clear_grad()
        loss = (p1**2).sum()
        loss.backward()
        return loss

    with pytest.raises(RuntimeError, match="only 'strong_wolfe' is supported"):
        opt_bad_ls.step(closure)

    with pytest.raises(NotImplementedError):
        opt_1g.minimize(paddle.to_tensor(0.0))

    # SelectedRows sparse gradient fails cleanly instead of segfaulting.
    emb = paddle.nn.Embedding(4, 3, sparse=True)
    opt_sp = LBFGS(parameters=emb.parameters())

    def closure_sp():
        opt_sp.clear_grad()
        loss = (emb(paddle.to_tensor([0, 2])) ** 2).sum()
        loss.backward()
        return loss

    with pytest.raises(TypeError, match="SelectedRows"):
        opt_sp.step(closure_sp)


def test_lbfgs_single_param_inplace_grad_overwrite_matches_standard(device):
    """Single-parameter strong-Wolfe matches standard closure when p.grad is overwritten in place."""
    init = np.array([-1.2, 1.0, -0.5, 0.8], dtype="float64")

    p_ref = _make_param(init, dtype="float64")
    opt_ref = LBFGS(
        learning_rate=1.0,
        max_iter=5,
        max_eval=50,
        line_search_fn="strong_wolfe",
        parameters=[p_ref],
    )

    def closure_ref():
        opt_ref.clear_grad()
        loss = _rosenbrock(p_ref)
        loss.backward()
        return loss

    opt_ref.step(closure_ref)

    # Simulate CUDA Graph replay overwriting the same p.grad buffer in place.
    p_cg = _make_param(init, dtype="float64")
    opt_cg = LBFGS(
        learning_rate=1.0,
        max_iter=5,
        max_eval=50,
        line_search_fn="strong_wolfe",
        parameters=[p_cg],
    )
    static_grad = paddle.zeros_like(p_cg)

    def closure_cg():
        loss = _rosenbrock(p_cg)
        (g,) = paddle.grad(loss, p_cg)
        with paddle.no_grad():
            paddle.assign(g, static_grad)
            p_cg.grad = static_grad
        return loss

    opt_cg.step(closure_cg)
    np.testing.assert_allclose(p_cg.numpy(), p_ref.numpy(), rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    ("ver", "expected"),
    [
        ("3.2.2", False),
        ("3.3.0.dev20251012", False),
        ("3.3.0.dev20251014", True),
        ("3.3.0", True),
        ("0.0.0", False),
    ],
)
def test_has_cublas_dot_version_gate(monkeypatch, ver, expected):
    monkeypatch.setattr(paddle, "__version__", ver)
    assert lbfgs_mod._has_cublas_dot() is expected


def test_dot_fallback_matches_sum_and_cublas_dot(device, monkeypatch):
    x = paddle.randn([128], dtype="float64")
    y = paddle.randn([128], dtype="float64")

    monkeypatch.setattr(lbfgs_mod, "_USE_PADDLE_DOT", False)
    val_sum = lbfgs_mod._dot(x, y)
    np.testing.assert_allclose(
        val_sum.numpy(), (x * y).sum(axis=-1).numpy(), rtol=0.0, atol=0.0
    )

    monkeypatch.setattr(lbfgs_mod, "_USE_PADDLE_DOT", True)
    val_dot = lbfgs_mod._dot(x, y)
    np.testing.assert_allclose(
        val_dot.numpy(), paddle.dot(x, y).numpy(), rtol=0.0, atol=0.0
    )
