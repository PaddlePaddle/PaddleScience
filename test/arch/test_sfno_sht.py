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

"""Focused tests for RealSHT, RealVectorSHT, and SFNO SHT lazy cache under to_static/CINN."""

import numpy as np
import paddle
import pytest

from ppsci.arch.paddle_harmonics.sht import InverseRealSHT
from ppsci.arch.paddle_harmonics.sht import InverseRealVectorSHT
from ppsci.arch.paddle_harmonics.sht import RealSHT
from ppsci.arch.paddle_harmonics.sht import RealVectorSHT
from ppsci.arch.sfnonet import SHT

_HAS_CUDA = paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0
_HAS_CINN = _HAS_CUDA and paddle.is_compiled_with_cinn()


def test_real_sht_and_vector_sht_forward_backward_parity():
    """RealSHT and RealVectorSHT match eager values and grads under to_static."""
    rng = np.random.default_rng(2026)

    # Scalar SHT + InverseRealSHT
    sht = RealSHT(nlat=8, nlon=16, lmax=6, mmax=6, grid="equiangular")
    isht = InverseRealSHT(nlat=8, nlon=16, lmax=6, mmax=6, grid="equiangular")
    x_np = rng.standard_normal((2, 3, 8, 16)).astype("float32")

    x_e = paddle.to_tensor(x_np)
    x_e.stop_gradient = False
    y_e = isht(sht(x_e))
    (y_e**2).sum().backward()

    def _scalar_fn(inp):
        return isht(sht(inp))

    static_scalar = paddle.jit.to_static(_scalar_fn, full_graph=True)
    x_s = paddle.to_tensor(x_np)
    x_s.stop_gradient = False
    y_s = static_scalar(x_s)
    (y_s**2).sum().backward()

    np.testing.assert_allclose(y_s.numpy(), y_e.numpy(), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(
        x_s.grad.numpy(), x_e.grad.numpy(), rtol=0.0, atol=0.0
    )

    # Vector SHT + InverseRealVectorSHT
    vsht = RealVectorSHT(nlat=8, nlon=16, lmax=6, mmax=6, grid="equiangular")
    ivsht = InverseRealVectorSHT(nlat=8, nlon=16, lmax=6, mmax=6, grid="equiangular")
    v_np = rng.standard_normal((2, 2, 8, 16)).astype("float32")

    v_e = paddle.to_tensor(v_np)
    v_e.stop_gradient = False
    vy_e = ivsht(vsht(v_e))
    (vy_e**2).sum().backward()

    def _vec_fn(inp):
        return ivsht(vsht(inp))

    static_vec = paddle.jit.to_static(_vec_fn, full_graph=True)
    v_s = paddle.to_tensor(v_np)
    v_s.stop_gradient = False
    vy_s = static_vec(v_s)
    (vy_s**2).sum().backward()

    np.testing.assert_allclose(vy_s.numpy(), vy_e.numpy(), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(
        v_s.grad.numpy(), v_e.grad.numpy(), rtol=0.0, atol=0.0
    )


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CINN, reason="CUDA + CINN required")
def test_sfno_sht_cinn_compilation_and_subsequent_eager_eval():
    """SHT lazy cache and RealVectorSHT work under CINN and remain valid in eager eval."""
    prev_device = paddle.device.get_device()
    paddle.device.set_device("gpu")
    try:
        sht_handle = SHT(dtype=paddle.float32)
        rng = np.random.default_rng(7)
        x_np = rng.standard_normal((2, 4, 16, 32)).astype("float32")
        x = paddle.to_tensor(x_np)

        def _roundtrip(inp):
            freq = sht_handle.sht(inp, s=(8, 8), norm="ortho", grid="equiangular")
            return sht_handle.isht(freq, s=(16, 32), norm="ortho", grid="equiangular")

        cinn_fn = paddle.jit.to_static(_roundtrip, backend="CINN", full_graph=True)
        y_cinn = cinn_fn(x).numpy()

        # Subsequent eager call must hit the cached RealSHT/InverseRealSHT with eager Tensors.
        y_eager = _roundtrip(x).numpy()
        np.testing.assert_allclose(y_cinn, y_eager, rtol=0.0, atol=0.0)

        # RealVectorSHT also avoids mixed decrease_axis != slice_axis under CINN.
        vsht = RealVectorSHT(nlat=8, nlon=16, lmax=6, mmax=6, grid="equiangular")
        ivsht = InverseRealVectorSHT(nlat=8, nlon=16, lmax=6, mmax=6, grid="equiangular")
        v = paddle.to_tensor(rng.standard_normal((2, 2, 8, 16)).astype("float32"))

        def _vec_roundtrip(inp):
            return ivsht(vsht(inp))

        cinn_vec = paddle.jit.to_static(_vec_roundtrip, backend="CINN", full_graph=True)
        np.testing.assert_allclose(
            cinn_vec(v).numpy(), _vec_roundtrip(v).numpy(), rtol=0.0, atol=0.0
        )
    finally:
        paddle.device.set_device(prev_device)


def test_sfno_sht_pure_static_mode():
    """SHT lazy cache stays compatible with pure static mode (paddle.enable_static)."""
    paddle.enable_static()
    try:
        prog = paddle.static.Program()
        startup = paddle.static.Program()
        with paddle.static.program_guard(prog, startup):
            x = paddle.static.data(name="x", shape=[2, 3, 8, 16], dtype="float32")
            sht_handle = SHT(dtype=paddle.float32)
            freq = sht_handle.sht(x, s=(6, 6), norm="ortho", grid="equiangular")
            out = sht_handle.isht(freq, s=(8, 16), norm="ortho", grid="equiangular")
            assert list(out.shape) == [2, 3, 8, 16]
    finally:
        paddle.disable_static()
