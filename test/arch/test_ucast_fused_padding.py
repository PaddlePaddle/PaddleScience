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

"""Numerical boundaries and fallback behavior for optional inference CUDA padding."""
import shutil
import sys
from pathlib import Path

import numpy as np
import paddle
import pytest
from paddle.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples/ucast"))
from ucast_cuda import disable_fused_padding  # noqa: E402
from ucast_cuda import enable_fused_padding  # noqa: E402
from ucast_cuda import load_padding as _load_padding  # noqa: E402

from ppsci.arch.ucast import _UCastConv2D  # noqa: E402

pytestmark = pytest.mark.skipif(
    not paddle.is_compiled_with_cuda()
    or not paddle.device.cuda.device_count()
    or shutil.which("nvcc") is None,
    reason="CUDA toolkit required",
)


@pytest.fixture(autouse=True)
def restore_device():
    previous = paddle.get_device()
    try:
        yield
    finally:
        paddle.set_device(previous)


class Model(paddle.nn.Layer):
    def __init__(self):
        super().__init__()
        self.conv = _UCastConv2D(3, 4, 3)

    def forward(self, x):
        return self.conv(x)


@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize("padding", [0, 1, 2])
def test_copy_boundaries(dtype, padding):
    paddle.set_device("gpu")
    x = (
        paddle.arange(2 * 3 * 5 * 7, dtype="float32")
        .reshape([2, 3, 5, 7])
        .astype(dtype)
    )
    ref = (
        x
        if not padding
        else F.pad(
            F.pad(x, [0, 0, padding, padding], mode="circular"),
            [padding, padding, 0, 0],
        )
    )
    out = _load_padding()(x, padding)
    np.testing.assert_array_equal(
        out.astype("float32").numpy(), ref.astype("float16").astype("float32").numpy()
    )


def test_amp_output_state_and_disable():
    paddle.set_device("gpu")
    paddle.seed(77)
    model = Model()
    model = paddle.amp.decorate(models=model, level="O2")
    model.eval()
    x = paddle.randn([1, 3, 5, 7])
    keys = list(model.state_dict())
    with paddle.no_grad(), paddle.amp.auto_cast(level="O2"):
        ref = model(x)
        assert enable_fused_padding(model) == 1
        kernel = model.conv._inference_padding
        calls = []

        def counted(*args):
            calls.append(1)
            return kernel(*args)

        model.conv._inference_padding = counted
        out = model(x)
        assert len(calls) == 1
        np.testing.assert_array_equal(
            out.astype("float32").numpy(), ref.astype("float32").numpy()
        )
        disable_fused_padding(model)
        again = model(x)
        np.testing.assert_array_equal(
            again.astype("float32").numpy(), ref.astype("float32").numpy()
        )
    assert list(model.state_dict()) == keys


def test_training_and_autograd_fall_back():
    paddle.set_device("gpu")
    model = Model()
    model = paddle.amp.decorate(models=model, level="O2")
    model.eval()
    enable_fused_padding(model)

    def unexpected(*args):
        raise AssertionError("CUDA inference kernel called in autograd/training")

    model.conv._inference_padding = unexpected
    x = paddle.randn([1, 3, 5, 7])
    x.stop_gradient = False
    with paddle.amp.auto_cast(level="O2"):
        out = model(x)
        out.astype("float32").square().mean().backward()
    assert x.grad is not None and bool(paddle.isfinite(x.grad).all())
    model.train()
    with paddle.no_grad(), paddle.amp.auto_cast(level="O2"):
        assert bool(paddle.isfinite(model(x)).all())


def test_preconditions():
    paddle.set_device("gpu")
    model = Model()
    with pytest.raises(ValueError, match="prepare_for_inference_amp"):
        enable_fused_padding(model)


def test_other_precision_and_noncontiguous_fall_back():
    paddle.set_device("gpu")
    model = Model()
    model = paddle.amp.decorate(models=model, level="O2")
    model.eval()
    enable_fused_padding(model)

    def unexpected(*args):
        raise AssertionError(
            "CUDA inference kernel called outside supported layout/dtype"
        )

    model.conv._inference_padding = unexpected
    with paddle.no_grad(), paddle.amp.auto_cast(level="O2", dtype="bfloat16"):
        assert bool(paddle.isfinite(model(paddle.randn([1, 3, 5, 7]))).all())
    x = paddle.randn([1, 3, 7, 5]).transpose([0, 1, 3, 2])
    assert not x.is_contiguous()
    with paddle.no_grad(), paddle.amp.auto_cast(level="O2"):
        assert bool(paddle.isfinite(model(x)).all())
