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

import os
from types import SimpleNamespace

import numpy as np
import paddle
import pytest

from ppsci.utils import cuda_graph as cg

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

    cg._zero_grads_inplace(SimpleNamespace(model=model))

    for param, old in zip(model.parameters(), grad_ref):
        assert param.grad is not None  # buffer kept alive
        assert param.grad.data_ptr() == old.data_ptr()  # same storage
        assert float(param.grad.abs().max()) == 0.0


# --------------------------------------------------------------------------- #
# _CudaGraphStepRunner: warmup -> capture -> replay
# --------------------------------------------------------------------------- #
def _make_solver():
    import ppsci

    model = ppsci.arch.MLP(("x",), ("u",), 2, 8)
    optimizer = paddle.optimizer.Adam(1e-3, parameters=model.parameters())
    solver = SimpleNamespace(
        model=model,
        optimizer=optimizer,
        constraint={"EQ": object()},
    )
    return solver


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
    timer = SimpleNamespace(
        range=lambda *a, **k: __import__("contextlib").nullcontext()
    )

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


def test_cuda_graph_runner_gradient_accumulation_branch():
    solver = _make_solver()
    runner = cg._CudaGraphStepRunner(_forward_backward, update_freq=2)
    timer = SimpleNamespace(
        range=lambda *a, **k: __import__("contextlib").nullcontext()
    )

    for seed in range(3):
        i, l, w = _batch(seed)
        runner.run(solver, (None,), i, l, w, timer)
        # emulate the training loop's in-place zeroing between micro-batches
        cg._zero_grads_inplace(solver)

    assert runner.graph is not None


def test_cuda_graph_runner_invalidate_then_recapture():
    solver = _make_solver()
    runner = cg._CudaGraphStepRunner(_forward_backward)
    timer = SimpleNamespace(
        range=lambda *a, **k: __import__("contextlib").nullcontext()
    )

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
    timer = SimpleNamespace(
        range=lambda *a, **k: __import__("contextlib").nullcontext()
    )

    for seed in range(2):
        i, l, w = _batch(seed)
        runner.run(solver, (None,), i, l, w, timer)
    assert runner.gradient_handles_valid()

    # releasing gradients must invalidate the captured handles
    solver.optimizer.clear_grad(set_to_zero=False)
    assert not runner.gradient_handles_valid()


if __name__ == "__main__":
    pytest.main()
