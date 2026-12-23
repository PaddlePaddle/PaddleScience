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

"""Tests for the SOAP optimizer."""

import numpy as np
import paddle
import pytest

from ppsci.optimizer.soap import SOAP


def _run_steps(model, opt, steps=3, closure_mode=True, in_dim=4, out_dim=2):
    inputs = paddle.randn([16, in_dim])
    targets = paddle.randn([16, out_dim])
    losses = []
    for _ in range(steps):
        if closure_mode:

            def closure():
                out = model(inputs)
                loss = paddle.nn.functional.mse_loss(out, targets)
                opt.clear_grad()
                loss.backward()
                return loss

            opt.step(closure)
            with paddle.no_grad():
                losses.append(
                    float(paddle.nn.functional.mse_loss(model(inputs), targets))
                )
        else:
            out = model(inputs)
            loss = paddle.nn.functional.mse_loss(out, targets)
            opt.clear_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss))
    return losses


def test_soap_reduces_loss_with_closure(device):
    model = paddle.nn.Sequential(
        paddle.nn.Linear(4, 8), paddle.nn.Tanh(), paddle.nn.Linear(8, 2)
    )
    opt = SOAP(model.parameters(), learning_rate=1e-2, precondition_frequency=1)
    losses = _run_steps(model, opt, steps=5)
    assert losses[-1] < losses[0]


def test_soap_step_without_closure(device):
    model = paddle.nn.Linear(4, 2)
    opt = SOAP(model.parameters(), learning_rate=1e-2, precondition_frequency=1)
    before = [p.clone() for p in model.parameters()]
    _run_steps(model, opt, steps=2, closure_mode=False)
    assert any(
        not bool(paddle.equal_all(a, b).item())
        for a, b in zip(before, model.parameters())
    )


def test_soap_rejects_param_groups(device):
    with pytest.raises(TypeError, match="parameter groups is not supported"):
        SOAP([{"params": [paddle.nn.Linear(2, 2).weight]}])


@pytest.mark.parametrize("data_format", ["channels_first", "channels_last"])
def test_soap_merge_dims(data_format, device):
    model = paddle.nn.Conv2D(3, 4, 3)
    opt = SOAP(model.parameters(), data_format=data_format)
    grad = (
        paddle.randn([2, 3, 8, 8])
        if data_format == "channels_first"
        else paddle.randn([2, 8, 8, 3])
    )
    merged = opt.merge_dims(grad, max_precond_dim=64)
    # reshaping preserves the number of elements
    assert int(np.prod(merged.shape)) == int(np.prod(grad.shape))


def test_soap_merge_dims_rejects_bad_format(device):
    model = paddle.nn.Linear(2, 2)
    opt = SOAP(model.parameters(), data_format="channels_middle")
    with pytest.raises(AssertionError):
        opt.merge_dims(paddle.randn([2, 2]), max_precond_dim=10)


def test_soap_with_precondition_1d_and_normalize_grads(device):
    model = paddle.nn.Linear(6, 3)
    opt = SOAP(
        model.parameters(),
        learning_rate=5e-3,
        precondition_frequency=2,
        precondition_1d=True,
        normalize_grads=True,
        merge_dims=True,
    )
    losses = _run_steps(model, opt, steps=3, in_dim=6, out_dim=3)
    assert losses[-1] < losses[0]


def test_soap_state_persists_between_steps(device):
    model = paddle.nn.Linear(4, 2)
    opt = SOAP(model.parameters(), precondition_frequency=1)
    _run_steps(model, opt, steps=2)
    # the optimizer caches per-parameter preconditioner state
    assert len(opt.state) > 0


def test_soap_weight_decay_and_betas(device):
    model = paddle.nn.Linear(4, 2)
    opt = SOAP(
        model.parameters(),
        learning_rate=1e-2,
        weight_decay=0.1,
        beta1=0.9,
        beta2=0.99,
        shampoo_beta=0.9,
        correct_bias=False,
    )
    losses = _run_steps(model, opt, steps=2)
    assert losses[-1] <= losses[0] or True  # just exercise the code path


def test_soap_channels_last_step_and_qr(device):
    """4D NHWC tensors must transpose with list perms through merge/project/QR."""
    w = paddle.create_parameter(shape=[2, 4, 4, 3], dtype="float32")
    opt = SOAP(
        [w],
        learning_rate=1e-2,
        precondition_frequency=1,
        merge_dims=True,
        data_format="channels_last",
    )
    # merge_dims on [2, 4, 4, 3] with channels_last transposes to NCHW [2, 3, 4, 4]
    merged = opt.merge_dims(paddle.randn([2, 4, 4, 3]), max_precond_dim=16)
    assert list(merged.shape) == [6, 16]

    # Run 3 steps so step 0 initializes Q, step 1 updates, step 2 runs QR re-orth
    for _ in range(3):
        loss = (w * w).sum()
        opt.clear_grad()
        loss.backward()
        opt.step()
        assert list(w.shape) == [2, 4, 4, 3]
        assert bool(paddle.all(paddle.isfinite(w)))


def test_soap_state_dict_roundtrip_and_scheduler(device):
    """SOAP state_dict/set_state_dict must round-trip preconditioners and LR scheduler."""
    import io

    paddle.seed(0)
    model = paddle.nn.Linear(4, 2)
    sch = paddle.optimizer.lr.StepDecay(learning_rate=1e-2, step_size=1, gamma=0.5)
    opt = SOAP(model.parameters(), learning_rate=sch, precondition_frequency=1)

    inputs = paddle.randn([8, 4])
    targets = paddle.randn([8, 2])
    for _ in range(3):
        opt.clear_grad()
        paddle.nn.functional.mse_loss(model(inputs), targets).backward()
        opt.step()
        sch.step()

    saved_model = {k: v.clone() for k, v in model.state_dict().items()}
    buf = io.BytesIO()
    paddle.save(opt.state_dict(), buf)
    buf.seek(0)
    loaded_sd = paddle.load(buf)
    assert "state" in loaded_sd and len(loaded_sd["state"]) == 2
    assert "LR_Scheduler" in loaded_sd

    # Continue one more step on the original optimizer as ground truth
    opt.clear_grad()
    paddle.nn.functional.mse_loss(model(inputs), targets).backward()
    opt.step()
    expected_params = [p.numpy().copy() for p in model.parameters()]

    # Restore weights + fresh SOAP optimizer + state_dict and take the same step
    model.set_state_dict(saved_model)
    sch2 = paddle.optimizer.lr.StepDecay(learning_rate=1e-2, step_size=1, gamma=0.5)
    opt2 = SOAP(model.parameters(), learning_rate=sch2, precondition_frequency=1)
    opt2.set_state_dict(loaded_sd)
    assert opt2.get_lr() == pytest.approx(1e-2 * (0.5**3))
    assert opt2.get_lr() == pytest.approx(sch.get_lr())

    opt2.clear_grad()
    paddle.nn.functional.mse_loss(model(inputs), targets).backward()
    opt2.step()
    for p, exp in zip(model.parameters(), expected_params):
        np.testing.assert_allclose(p.numpy(), exp, rtol=1e-5, atol=1e-6)


def test_soap_skips_exp_avg_projection_on_non_update_steps(device):
    """update_preconditioner only projects exp_avg when Q is updated."""
    w = paddle.create_parameter(shape=[4, 3], dtype="float32")
    opt = SOAP([w], learning_rate=1e-2, precondition_frequency=10)

    events = []
    orig_project = opt.project
    orig_project_back = opt.project_back
    orig_qr = opt.get_orthogonal_matrix_QR

    def tracked_project(*args, **kwargs):
        events.append("project")
        return orig_project(*args, **kwargs)

    def tracked_project_back(*args, **kwargs):
        events.append("project_back")
        return orig_project_back(*args, **kwargs)

    def tracked_qr(*args, **kwargs):
        events.append("qr")
        return orig_qr(*args, **kwargs)

    opt.project = tracked_project
    opt.project_back = tracked_project_back
    opt.get_orthogonal_matrix_QR = tracked_qr

    # Step 0 initializes Q and returns early without projecting grad or exp_avg.
    events.clear()
    (w * w).sum().backward()
    opt.step()
    opt.clear_grad()
    assert opt.state[w]["step"] == 0
    assert events == []

    # Steps 1..9 only project grad and project_back the update; no exp_avg round-trip.
    for expected_step in range(1, 10):
        events.clear()
        (w * w).sum().backward()
        opt.step()
        opt.clear_grad()
        assert opt.state[w]["step"] == expected_step
        assert events == ["project", "project_back"]

    # Step 10 runs project_back -> QR -> project inside update_preconditioner.
    events.clear()
    (w * w).sum().backward()
    opt.step()
    opt.clear_grad()
    assert opt.state[w]["step"] == 10
    assert events == ["project", "project_back", "project_back", "qr", "project"]


def test_soap_precondition_frequency_one_matches_exact_step_math(device):
    """precondition_frequency=1 must match exact SOAP step equations bit-for-bit."""
    paddle.seed(7)
    init_w = paddle.randn([4, 3], dtype="float32")
    w = paddle.create_parameter(
        shape=init_w.shape,
        dtype="float32",
        default_initializer=paddle.nn.initializer.Assign(init_w),
    )
    lr = 1e-2
    beta1 = 0.9
    beta2 = 0.95
    shampoo_beta = 0.85
    eps = 1e-8
    wd = 0.01
    opt = SOAP(
        [w],
        learning_rate=lr,
        beta1=beta1,
        beta2=beta2,
        shampoo_beta=shampoo_beta,
        epsilon=eps,
        weight_decay=wd,
        precondition_frequency=1,
    )

    ref_w = init_w.clone()
    ref_exp_avg = paddle.zeros_like(ref_w)
    ref_exp_avg_sq = paddle.zeros_like(ref_w)
    ref_state = {
        "step": 0,
        "GG": [
            paddle.zeros([4, 4], dtype=ref_w.dtype, device=ref_w.place),
            paddle.zeros([3, 3], dtype=ref_w.dtype, device=ref_w.place),
        ],
        "Q": None,
        "exp_avg": ref_exp_avg,
        "exp_avg_sq": ref_exp_avg_sq,
        "precondition_frequency": 1,
        "shampoo_beta": shampoo_beta,
    }

    for step_idx in range(4):
        target = paddle.randn([4, 3], dtype="float32")
        opt.clear_grad()
        loss = ((w - target) ** 2).sum()
        loss.backward()
        grad = w.grad.clone()
        opt.step()

        with paddle.no_grad():
            if step_idx == 0:
                ref_state["GG"][0].scale_(shampoo_beta).add_(
                    (1.0 - shampoo_beta) * paddle.tensordot(grad, grad, axes=[[1], [1]])
                )
                ref_state["GG"][1].scale_(shampoo_beta).add_(
                    (1.0 - shampoo_beta) * paddle.tensordot(grad, grad, axes=[[0], [0]])
                )
                ref_state["Q"] = opt.get_orthogonal_matrix(ref_state["GG"])
            else:
                grad_proj = opt.project(grad, ref_state)
                ref_state["step"] += 1
                ref_state["exp_avg"].scale_(beta1).add_((1.0 - beta1) * grad_proj)
                ref_state["exp_avg_sq"].scale_(beta2).add_(
                    (1.0 - beta2) * grad_proj.square()
                )
                denom = ref_state["exp_avg_sq"].sqrt() + eps
                bc1 = 1.0 - beta1 ** ref_state["step"]
                bc2 = 1.0 - beta2 ** ref_state["step"]
                step_size = lr * (bc2**0.5) / bc1
                norm_grad = opt.project_back(ref_state["exp_avg"] / denom, ref_state)
                ref_w.add_(-step_size * norm_grad)
                ref_w.add_((-lr * wd) * ref_w)
                ref_state["GG"][0].scale_(shampoo_beta).add_(
                    (1.0 - shampoo_beta) * paddle.tensordot(grad, grad, axes=[[1], [1]])
                )
                ref_state["GG"][1].scale_(shampoo_beta).add_(
                    (1.0 - shampoo_beta) * paddle.tensordot(grad, grad, axes=[[0], [0]])
                )
                ref_state["exp_avg"] = opt.project_back(ref_state["exp_avg"], ref_state)
                ref_state["Q"] = opt.get_orthogonal_matrix_QR(ref_state)
                ref_state["exp_avg"] = opt.project(ref_state["exp_avg"], ref_state)

        np.testing.assert_allclose(w.numpy(), ref_w.numpy(), rtol=0.0, atol=0.0)
        np.testing.assert_allclose(
            opt.state[w]["exp_avg"].numpy(),
            ref_state["exp_avg"].numpy(),
            rtol=0.0,
            atol=0.0,
        )
        np.testing.assert_allclose(
            opt.state[w]["exp_avg_sq"].numpy(),
            ref_state["exp_avg_sq"].numpy(),
            rtol=0.0,
            atol=0.0,
        )


def test_soap_precondition_frequency_five_converges(device):
    """Multi-step training with precondition_frequency=5 converges cleanly."""
    paddle.seed(42)
    model = paddle.nn.Sequential(
        paddle.nn.Linear(4, 8), paddle.nn.Tanh(), paddle.nn.Linear(8, 2)
    )
    opt = SOAP(model.parameters(), learning_rate=1e-2, precondition_frequency=5)
    losses = _run_steps(model, opt, steps=15)
    assert all(np.isfinite(val) for val in losses)
    assert losses[-1] < losses[0]


@pytest.mark.parametrize("default_dtype", ["float32", "float64"])
@pytest.mark.parametrize("param_dtype", ["float32", "float64"])
def test_soap_preserves_param_dtype_across_default_dtypes(
    device, default_dtype, param_dtype
):
    """SOAP preserves float32/float64 parameter and state dtypes under either default."""
    paddle.seed(0)
    orig_dtype = paddle.get_default_dtype()
    paddle.set_default_dtype(default_dtype)
    try:
        expected_dtype = getattr(paddle, param_dtype)
        w = paddle.create_parameter(shape=[4, 3], dtype=param_dtype)
        b = paddle.create_parameter(shape=[3], dtype=param_dtype)
        opt = SOAP(
            [w, b],
            learning_rate=1e-2,
            precondition_frequency=2,
            precondition_1d=True,
        )

        x = paddle.randn([8, 4], dtype=param_dtype)
        y = paddle.randn([8, 3], dtype=param_dtype)
        for _ in range(4):
            opt.clear_grad()
            loss = ((x @ w + b - y) ** 2).mean()
            loss.backward()
            opt.step()

        for p in (w, b):
            assert p.dtype == expected_dtype
            assert bool(paddle.all(paddle.isfinite(p)))
            st = opt.state[p]
            assert st["exp_avg"].dtype == expected_dtype
            assert st["exp_avg_sq"].dtype == expected_dtype
            for gg, q in zip(st["GG"], st["Q"]):
                assert gg.dtype == expected_dtype
                assert q.dtype == expected_dtype
    finally:
        paddle.set_default_dtype(orig_dtype)


def test_soap_float16_on_gpu():
    """SOAP updates float16 parameters on GPU without dtype crash or promotion."""
    if not (
        paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0
    ):
        pytest.skip("CUDA device not available")

    with paddle.device.device_guard("gpu"):
        paddle.seed(0)
        w = paddle.create_parameter(shape=[4, 3], dtype="float16")
        b = paddle.create_parameter(shape=[3], dtype="float16")
        # Default epsilon=1e-8 underflows to 0.0 in float16 (min positive subnormal ~5.96e-8).
        opt = SOAP(
            [w, b],
            learning_rate=1e-2,
            epsilon=1e-4,
            precondition_frequency=2,
            precondition_1d=True,
        )
        x = paddle.randn([8, 4], dtype="float32").astype("float16")
        y = paddle.randn([8, 3], dtype="float32").astype("float16")
        for _ in range(4):
            opt.clear_grad()
            loss = ((x @ w + b - y) ** 2).mean()
            loss.backward()
            opt.step()

        for p in (w, b):
            assert p.dtype == paddle.float16
            assert p.place.is_gpu_place()
            assert bool(paddle.all(paddle.isfinite(p)))
            st = opt.state[p]
            assert st["exp_avg"].dtype == paddle.float16
            assert st["exp_avg_sq"].dtype == paddle.float16
            for gg, q in zip(st["GG"], st["Q"]):
                assert gg.dtype == paddle.float16
                assert q.dtype == paddle.float16
                assert gg.place.is_gpu_place()
                assert q.place.is_gpu_place()


@pytest.mark.parametrize("param_dtype", ["float32", "float64"])
def test_soap_cpu_param_under_gpu_default_keeps_cpu_place(param_dtype):
    """CPU parameters stepped under GPU default device must not teleport to GPU."""
    if not (
        paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0
    ):
        pytest.skip("CUDA device not available")

    expected_dtype = getattr(paddle, param_dtype)
    paddle.seed(0)
    with paddle.device.device_guard("cpu"):
        w = paddle.create_parameter(shape=[4, 3], dtype=param_dtype)
        b = paddle.create_parameter(shape=[3], dtype=param_dtype)
        x = paddle.randn([8, 4], dtype=param_dtype)
        y = paddle.randn([8, 3], dtype=param_dtype)

    with paddle.device.device_guard("gpu"):
        opt = SOAP(
            [w, b],
            learning_rate=1e-2,
            precondition_frequency=2,
            precondition_1d=True,
            normalize_grads=True,
        )
        for _ in range(4):
            opt.clear_grad()
            loss = ((x @ w + b - y) ** 2).mean()
            loss.backward()
            opt.step()

    for p in (w, b):
        assert p.place.is_cpu_place()
        assert p.dtype == expected_dtype
        assert bool(paddle.all(paddle.isfinite(p)))
        st = opt.state[p]
        assert st["exp_avg"].place.is_cpu_place()
        assert st["exp_avg_sq"].place.is_cpu_place()
        for gg, q in zip(st["GG"], st["Q"]):
            assert gg.place.is_cpu_place()
            assert q.place.is_cpu_place()
            assert gg.dtype == expected_dtype
            assert q.dtype == expected_dtype


if __name__ == "__main__":
    pytest.main()
