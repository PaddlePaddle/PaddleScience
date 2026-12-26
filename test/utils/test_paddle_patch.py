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

"""Observable-behavior tests for ppsci.utils.paddle_patch."""

from __future__ import annotations

import gc
import importlib
import os
import subprocess
import sys
from typing import Tuple

import numpy as np
import paddle
import paddle.nn as nn
import paddle.nn.functional as F
import pytest

import ppsci  # noqa: F401 - triggers lazy/eager paddle patch installation
from ppsci.utils import paddle_patch

_HAS_CUDA = (
    paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0
)
_HAS_CINN = _HAS_CUDA and paddle.is_compiled_with_cinn()

_EXTREME_VALUES = [
    -1000.0,
    -100.0,
    -88.0,
    -20.0,
    0.0,
    20.0,
    88.0,
    100.0,
    400.0,
    1000.0,
]


class _PyTorchOrderSigmoid(paddle.autograd.PyLayer):
    """Sigmoid whose backward matches PyTorch's `(grad_out * (1 - out)) * out`."""

    @staticmethod
    def forward(ctx, x):
        s = F.sigmoid(x)
        ctx.save_for_backward(s)
        return s

    @staticmethod
    def backward(ctx, grad_out):
        (s,) = ctx.saved_tensor()
        return (grad_out * (1.0 - s)) * s


class _PyTorchOrderSilu(paddle.autograd.PyLayer):
    """Reference SiLU whose 1st-order backward uses PyTorch's exact op order."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return F.silu(x)

    @staticmethod
    def backward(ctx, out_grad):
        (x,) = ctx.saved_tensor()
        orig_dtype = x.dtype
        need_cast = orig_dtype in (paddle.float16, paddle.bfloat16)
        x_mt = x.astype("float32") if need_cast else x
        og_mt = out_grad.astype("float32") if need_cast else out_grad
        s = _PyTorchOrderSigmoid.apply(x_mt)
        dx = (og_mt * s) * (1.0 + x_mt * (1.0 - s))
        return dx.astype(orig_dtype) if need_cast else dx


def _analytic_silu_derivs_fp64(
    x: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute silu'(x), silu''(x), and silu'''(x) stably in float64."""
    x = np.asarray(x, dtype=np.float64)
    pos = x >= 0.0

    exp_neg = np.exp(-np.where(pos, x, 0.0))
    exp_pos = np.exp(np.where(pos, 0.0, x))

    s_pos = 1.0 / (1.0 + exp_neg)
    s_neg = exp_pos / (1.0 + exp_pos)
    s = np.where(pos, s_pos, s_neg)
    one_minus_s = np.where(pos, exp_neg / (1.0 + exp_neg), 1.0 / (1.0 + exp_pos))

    # Avoid 0.0 * inf if x is huge while one_minus_s / s underflows to 0.
    x_one_minus_s = np.where(one_minus_s == 0.0, 0.0, x * one_minus_s)
    silu_d1 = s * (1.0 + x_one_minus_s)

    s_u = s * one_minus_s
    one_minus_2s = 1.0 - 2.0 * s
    silu_d2 = np.where(s_u == 0.0, 0.0, s_u * (2.0 + x * one_minus_2s))
    silu_d3 = np.where(
        s_u == 0.0, 0.0, s_u * (3.0 * one_minus_2s + x * (1.0 - 6.0 * s_u))
    )
    return silu_d1, silu_d2, silu_d3


def _assert_silu_patch_active_via_3rd_grad() -> None:
    """Fail fast if the native silu_double_grad hook is not active."""
    x = paddle.to_tensor([0.0, 1.5], dtype="float32")
    x.stop_gradient = False
    y = F.silu(x)
    assert y.grad_fn.name() == "SiluGradNode"
    g1 = paddle.grad(y.sum(), x, create_graph=True)[0]
    del y
    gc.collect()
    g2 = paddle.grad(g1.sum(), x, create_graph=True)[0]
    g3 = paddle.grad(g2.sum(), x)[0]
    assert (
        abs(float(g3[0])) < 1e-6
    ), f"silu_double_grad patch inactive: expected silu'''(0) == 0, got {float(g3[0])}"


@pytest.fixture(scope="module", autouse=True)
def _ensure_silu_patch_active():
    _assert_silu_patch_active_via_3rd_grad()


def _run_python(
    code: str, env_overrides: dict | None = None
) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    return subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


# ---------------------------------------------------------------------------
# Import hooks, environment toggle & idempotency
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "import_stmt",
    [
        "import sys, ppsci; assert 'paddle' not in sys.modules; import paddle",
        "import paddle; import ppsci",
    ],
)
def test_auto_patch_both_import_orders(import_stmt: str):
    code = (
        f"{import_stmt}; "
        "import gc, paddle.nn.functional as F; "
        "from ppsci.utils import paddle_patch; "
        "assert paddle_patch.apply_silu_double_grad_patch() is False; "
        "x = paddle.to_tensor([0.0, 1.5], dtype='float32'); "
        "x.stop_gradient = False; "
        "y = F.silu(x); "
        "assert y.grad_fn.name() == 'SiluGradNode', y.grad_fn.name(); "
        "g1 = paddle.grad(y.sum(), x, create_graph=True)[0]; "
        "del y; gc.collect(); "
        "g2 = paddle.grad(g1.sum(), x, create_graph=True)[0]; "
        "g3 = paddle.grad(g2.sum(), x)[0]; "
        "assert abs(float(g3[0])) < 1e-6, f'expected silu3(0)=0, got {float(g3[0])}'"
    )
    proc = _run_python(
        code, {"PPSCI_ENABLE_PADDLE_PATCH": "1", "CUDA_VISIBLE_DEVICES": ""}
    )
    assert proc.returncode == 0, (
        f"subprocess failed ({proc.returncode}):\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )


def test_env_disable_skips_silu_double_grad_patch():
    code = (
        "import gc, ppsci, paddle, paddle.nn.functional as F; "
        "from ppsci.utils import paddle_patch; "
        "assert paddle_patch.apply_all_paddle_patches(verbose=False) == []; "
        "x = paddle.to_tensor([0.0, 1.5], dtype='float32'); "
        "x.stop_gradient = False; "
        "y = F.silu(x); "
        "g1 = paddle.grad(y.sum(), x, create_graph=True)[0]; "
        "del y; gc.collect(); "
        "g2 = paddle.grad(g1.sum(), x, create_graph=True)[0]; "
        "g3 = paddle.grad(g2.sum(), x)[0]; "
        "assert abs(float(g3[0]) - 0.125) < 1e-5, f'expected unpatched 0.125, got {float(g3[0])}'; "
        "assert paddle_patch.apply_silu_double_grad_patch() is True; "
        "x2 = paddle.to_tensor([0.0, 1.5], dtype='float32'); "
        "x2.stop_gradient = False; "
        "y2 = F.silu(x2); "
        "g1_2 = paddle.grad(y2.sum(), x2, create_graph=True)[0]; "
        "del y2; gc.collect(); "
        "g2_2 = paddle.grad(g1_2.sum(), x2, create_graph=True)[0]; "
        "g3_2 = paddle.grad(g2_2.sum(), x2)[0]; "
        "assert abs(float(g3_2[0])) < 1e-6, f'expected patched 0.0, got {float(g3_2[0])}'; "
        "assert paddle_patch.apply_silu_double_grad_patch() is False"
    )
    proc = _run_python(
        code, {"PPSCI_ENABLE_PADDLE_PATCH": "0", "CUDA_VISIBLE_DEVICES": ""}
    )
    assert proc.returncode == 0, (
        f"subprocess failed ({proc.returncode}):\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )


def test_idempotency_and_module_reload():
    assert paddle_patch.apply_silu_double_grad_patch() is False
    assert paddle_patch.apply_cinn_cpu_kernel_patch() is False
    assert paddle_patch.apply_cuda_graph_allocator_patch() is False
    assert paddle_patch.apply_cuda_graph_stream_patch() is False
    assert paddle_patch.apply_cuda_graph_rng_patch() is False
    assert paddle_patch.apply_complex_prim_patch() is False
    assert paddle_patch.apply_square_pow_patch() is False
    assert paddle_patch.apply_mse_loss_patch() is False
    assert paddle_patch.apply_dropout_static_shape_patch() is False
    assert paddle_patch.apply_cinn_parallel_matmul_patch() is False
    assert paddle_patch.apply_all_paddle_patches(verbose=False) == []

    reloaded = importlib.reload(paddle_patch)
    assert reloaded.apply_silu_double_grad_patch() is False
    assert reloaded.apply_cinn_cpu_kernel_patch() is False
    assert reloaded.apply_cuda_graph_allocator_patch() is False
    assert reloaded.apply_cuda_graph_stream_patch() is False
    assert reloaded.apply_cuda_graph_rng_patch() is False
    assert reloaded.apply_complex_prim_patch() is False
    assert reloaded.apply_square_pow_patch() is False
    assert reloaded.apply_mse_loss_patch() is False
    assert reloaded.apply_dropout_static_shape_patch() is False
    assert reloaded.apply_cinn_parallel_matmul_patch() is False
    assert reloaded.apply_all_paddle_patches(verbose=False) == []
    _assert_silu_patch_active_via_3rd_grad()


def test_find_spec_probe_does_not_disarm_lazy_hook():
    """Probing importlib.util.find_spec('paddle') must not disarm the lazy patch hook."""
    code = (
        "import gc, importlib.util, sys; "
        "import ppsci; "
        "assert 'paddle' not in sys.modules; "
        "spec = importlib.util.find_spec('paddle'); "
        "assert spec is not None; "
        "assert 'paddle' not in sys.modules; "
        "assert any(getattr(f, '_is_ppsci_paddle_patch_finder', False) for f in sys.meta_path); "
        "import paddle, paddle.nn.functional as F; "
        "assert not any(getattr(f, '_is_ppsci_paddle_patch_finder', False) for f in sys.meta_path); "
        "from ppsci.utils import paddle_patch; "
        "assert paddle_patch.apply_silu_double_grad_patch() is False; "
        "x = paddle.to_tensor([0.0, 1.5], dtype='float32'); "
        "x.stop_gradient = False; "
        "y = F.silu(x); "
        "g1 = paddle.grad(y.sum(), x, create_graph=True)[0]; "
        "del y; gc.collect(); "
        "g2 = paddle.grad(g1.sum(), x, create_graph=True)[0]; "
        "g3 = paddle.grad(g2.sum(), x)[0]; "
        "assert abs(float(g3[0])) < 1e-6, f'expected silu3(0)=0, got {float(g3[0])}'"
    )
    proc = _run_python(
        code, {"PPSCI_ENABLE_PADDLE_PATCH": "1", "CUDA_VISIBLE_DEVICES": ""}
    )
    assert proc.returncode == 0, (
        f"subprocess failed ({proc.returncode}):\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )


# ---------------------------------------------------------------------------
# Numerical accuracy (FP32, FP64, FP16, BF16)
# ---------------------------------------------------------------------------


def test_fp32_random_and_extreme_second_and_third_grad(device: str):
    paddle.seed(42)
    x_data = paddle.concat(
        [
            paddle.randn([128], dtype="float32") * 5.0,
            paddle.to_tensor(_EXTREME_VALUES, dtype="float32"),
        ]
    )
    og_data = paddle.randn(x_data.shape, dtype="float32")
    g_data = paddle.randn(x_data.shape, dtype="float32")

    x = x_data.detach().clone()
    x.stop_gradient = False
    og = og_data.detach().clone()
    og.stop_gradient = False

    y = F.silu(x)
    g1 = paddle.grad(y, x, grad_outputs=og, create_graph=True)[0]
    del y
    gc.collect()
    dx2, ddout2 = paddle.grad(g1, [x, og], grad_outputs=g_data, create_graph=True)
    dx3 = paddle.grad(dx2.sum(), x)[0]

    x_ref = x_data.detach().clone()
    x_ref.stop_gradient = False
    og_ref = og_data.detach().clone()
    og_ref.stop_gradient = False

    y_ref = _PyTorchOrderSilu.apply(x_ref)
    g1_ref = paddle.grad(y_ref, x_ref, grad_outputs=og_ref, create_graph=True)[0]
    dx2_ref, ddout2_ref = paddle.grad(
        g1_ref, [x_ref, og_ref], grad_outputs=g_data, create_graph=True
    )
    dx3_ref = paddle.grad(dx2_ref.sum(), x_ref)[0]

    if device == "cpu":
        assert dx2.place.is_cpu_place()
    assert not paddle.isnan(dx2).any().item()
    assert not paddle.isinf(dx2).any().item()
    assert not paddle.isnan(ddout2).any().item()
    assert not paddle.isinf(ddout2).any().item()
    assert not paddle.isnan(dx3).any().item()
    assert not paddle.isinf(dx3).any().item()

    assert (dx2 - dx2_ref).abs().max().item() == 0.0
    assert (ddout2 - ddout2_ref).abs().max().item() == 0.0
    assert (dx3 - dx3_ref).abs().max().item() <= 1e-5


def test_fp64_matches_analytic_second_and_third_grad():
    rng = np.random.default_rng(7)
    x_np = np.concatenate([rng.normal(0.0, 5.0, size=64), np.array(_EXTREME_VALUES)])
    og_np = rng.normal(size=x_np.shape)
    g_np = rng.normal(size=x_np.shape)

    x = paddle.to_tensor(x_np, dtype="float64")
    x.stop_gradient = False
    og = paddle.to_tensor(og_np, dtype="float64")
    og.stop_gradient = False
    g = paddle.to_tensor(g_np, dtype="float64")

    y = F.silu(x)
    g1 = paddle.grad(y, x, grad_outputs=og, create_graph=True)[0]
    del y
    gc.collect()
    dx2, ddout2 = paddle.grad(g1, [x, og], grad_outputs=g, create_graph=True)
    dx3 = paddle.grad(dx2.sum(), x)[0]

    silu_d1, silu_d2, silu_d3 = _analytic_silu_derivs_fp64(x_np)
    expected_ddout2 = g_np * silu_d1
    expected_dx2 = g_np * og_np * silu_d2
    expected_dx3 = g_np * og_np * silu_d3

    assert not paddle.isnan(dx2).any().item()
    assert not paddle.isinf(dx2).any().item()
    assert not paddle.isnan(dx3).any().item()
    assert not paddle.isinf(dx3).any().item()
    assert np.max(np.abs(dx2.numpy() - expected_dx2)) <= 1e-12
    assert np.max(np.abs(ddout2.numpy() - expected_ddout2)) <= 1e-12
    assert np.max(np.abs(dx3.numpy() - expected_dx3)) <= 1e-12


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CUDA, reason="FP16/BF16 silu test requires CUDA")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_half_precision_matches_reference(dtype: str):
    with paddle.device.device_guard("gpu:0"):
        paddle.seed(123)
        x_data = paddle.concat(
            [
                (paddle.randn([128], dtype="float32") * 5.0).astype(dtype),
                paddle.to_tensor(_EXTREME_VALUES, dtype=dtype),
            ]
        )
        og_data = paddle.randn(x_data.shape, dtype="float32").astype(dtype)
        g_data = paddle.randn(x_data.shape, dtype="float32").astype(dtype)

        x = x_data.detach().clone()
        x.stop_gradient = False
        og = og_data.detach().clone()
        og.stop_gradient = False

        y = F.silu(x)
        g1 = paddle.grad(y, x, grad_outputs=og, create_graph=True)[0]
        dx2, ddout2 = paddle.grad(g1, [x, og], grad_outputs=g_data, create_graph=True)

        x_ref = x_data.detach().clone()
        x_ref.stop_gradient = False
        og_ref = og_data.detach().clone()
        og_ref.stop_gradient = False

        y_ref = _PyTorchOrderSilu.apply(x_ref)
        g1_ref = paddle.grad(y_ref, x_ref, grad_outputs=og_ref, create_graph=True)[0]
        dx2_ref, ddout2_ref = paddle.grad(
            g1_ref, [x_ref, og_ref], grad_outputs=g_data, create_graph=True
        )

        assert dx2.dtype == x.dtype
        assert ddout2.dtype == og.dtype
        assert not paddle.isnan(dx2).any().item()
        assert not paddle.isinf(dx2).any().item()
        assert not paddle.isnan(ddout2).any().item()
        assert not paddle.isinf(ddout2).any().item()
        assert (
            dx2.astype("float32") - dx2_ref.astype("float32")
        ).abs().max().item() == 0.0
        assert (
            ddout2.astype("float32") - ddout2_ref.astype("float32")
        ).abs().max().item() == 0.0


# ---------------------------------------------------------------------------
# Partial grad requests, create_graph modes & edge shapes
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("create_graph", [False, True])
def test_partial_and_full_grad_requests(create_graph: bool):
    paddle.seed(99)
    x_data = paddle.randn([16, 4], dtype="float32")
    og_data = paddle.randn([16, 4], dtype="float32")
    g_data = paddle.randn([16, 4], dtype="float32")

    # Compute reference with both inputs requested.
    x_ref = x_data.detach().clone()
    x_ref.stop_gradient = False
    og_ref = og_data.detach().clone()
    og_ref.stop_gradient = False
    g1_ref = paddle.grad(
        _PyTorchOrderSilu.apply(x_ref), x_ref, grad_outputs=og_ref, create_graph=True
    )[0]
    dx2_ref, ddout2_ref = paddle.grad(
        g1_ref, [x_ref, og_ref], grad_outputs=g_data, create_graph=create_graph
    )

    # 1) Only x (grad_out_grad == nullptr).
    x1 = x_data.detach().clone()
    x1.stop_gradient = False
    og1 = og_data.detach().clone()
    og1.stop_gradient = True
    g1_1 = paddle.grad(F.silu(x1), x1, grad_outputs=og1, create_graph=True)[0]
    (dx2_only,) = paddle.grad(
        g1_1, [x1], grad_outputs=g_data, create_graph=create_graph
    )
    assert (dx2_only - dx2_ref).abs().max().item() == 0.0
    assert dx2_only.stop_gradient is (not create_graph)

    # 2) Only out_grad (grad_x == nullptr).
    x2 = x_data.detach().clone()
    x2.stop_gradient = False
    og2 = og_data.detach().clone()
    og2.stop_gradient = False
    g1_2 = paddle.grad(F.silu(x2), x2, grad_outputs=og2, create_graph=True)[0]
    (ddout2_only,) = paddle.grad(
        g1_2, [og2], grad_outputs=g_data, create_graph=create_graph
    )
    assert (ddout2_only - ddout2_ref).abs().max().item() == 0.0
    assert ddout2_only.stop_gradient is (not create_graph)

    # 3) Both [x, out_grad].
    x3 = x_data.detach().clone()
    x3.stop_gradient = False
    og3 = og_data.detach().clone()
    og3.stop_gradient = False
    g1_3 = paddle.grad(F.silu(x3), x3, grad_outputs=og3, create_graph=True)[0]
    dx2_both, ddout2_both = paddle.grad(
        g1_3, [x3, og3], grad_outputs=g_data, create_graph=create_graph
    )
    assert (dx2_both - dx2_ref).abs().max().item() == 0.0
    assert (ddout2_both - ddout2_ref).abs().max().item() == 0.0
    assert dx2_both.stop_gradient is (not create_graph)
    assert ddout2_both.stop_gradient is (not create_graph)


def test_edge_shapes_scalar_empty_and_noncontiguous():
    # 0-D scalar tensor
    x0 = paddle.to_tensor(1.25, dtype="float32")
    x0.stop_gradient = False
    og0 = paddle.to_tensor(0.75, dtype="float32")
    og0.stop_gradient = False
    g0 = paddle.to_tensor(-0.5, dtype="float32")

    g1_0 = paddle.grad(F.silu(x0), x0, grad_outputs=og0, create_graph=True)[0]
    dx2_0, ddout2_0 = paddle.grad(g1_0, [x0, og0], grad_outputs=g0, create_graph=True)

    x0_r = paddle.to_tensor(1.25, dtype="float32")
    x0_r.stop_gradient = False
    og0_r = paddle.to_tensor(0.75, dtype="float32")
    og0_r.stop_gradient = False
    g1_0r = paddle.grad(
        _PyTorchOrderSilu.apply(x0_r), x0_r, grad_outputs=og0_r, create_graph=True
    )[0]
    dx2_0r, ddout2_0r = paddle.grad(
        g1_0r, [x0_r, og0_r], grad_outputs=g0, create_graph=True
    )
    assert list(dx2_0.shape) == []
    assert list(ddout2_0.shape) == []
    assert (dx2_0 - dx2_0r).abs().item() == 0.0
    assert (ddout2_0 - ddout2_0r).abs().item() == 0.0

    # Empty tensor shape=[0]
    xe = paddle.empty([0], dtype="float32")
    xe.stop_gradient = False
    oge = paddle.empty([0], dtype="float32")
    oge.stop_gradient = False
    ge = paddle.empty([0], dtype="float32")
    g1_e = paddle.grad(F.silu(xe), xe, grad_outputs=oge, create_graph=True)[0]
    dx2_e, ddout2_e = paddle.grad(g1_e, [xe, oge], grad_outputs=ge, create_graph=True)
    assert list(dx2_e.shape) == [0]
    assert list(ddout2_e.shape) == [0]

    # Non-contiguous / transposed tensor
    paddle.seed(5)
    base_x = paddle.randn([4, 6], dtype="float32")
    base_og = paddle.randn([4, 6], dtype="float32")
    base_g = paddle.randn([6, 4], dtype="float32")

    xt_src = base_x.detach().clone()
    xt_src.stop_gradient = False
    xt = xt_src.transpose([1, 0])
    ogt = base_og.detach().clone().transpose([1, 0])
    ogt.stop_gradient = False

    g1_t = paddle.grad(F.silu(xt), xt, grad_outputs=ogt, create_graph=True)[0]
    dx2_t, ddout2_t = paddle.grad(
        g1_t, [xt, ogt], grad_outputs=base_g, create_graph=True
    )

    xt_r = base_x.detach().clone().transpose([1, 0]).contiguous()
    xt_r.stop_gradient = False
    ogt_r = base_og.detach().clone().transpose([1, 0]).contiguous()
    ogt_r.stop_gradient = False
    g1_tr = paddle.grad(
        _PyTorchOrderSilu.apply(xt_r), xt_r, grad_outputs=ogt_r, create_graph=True
    )[0]
    dx2_tr, ddout2_tr = paddle.grad(
        g1_tr, [xt_r, ogt_r], grad_outputs=base_g, create_graph=True
    )
    assert (dx2_t - dx2_tr).abs().max().item() == 0.0
    assert (ddout2_t - ddout2_tr).abs().max().item() == 0.0


# ---------------------------------------------------------------------------
# CUDA Graph capture & replay
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA Graph test requires CUDA")
@pytest.mark.skipif(
    os.environ.get("PPSSCI_TEST_GPU_SHARED") == "1",
    reason="two xdist workers share this GPU; concurrent capture is unsafe",
)
def test_cuda_graph_capture_and_replay_silu_second_grad():
    prev_device = paddle.device.get_device()
    paddle.device.set_device("gpu:0")
    try:
        paddle.seed(7)
        mlp = nn.Sequential(
            nn.Linear(2, 16),
            nn.Silu(),
            nn.Linear(16, 16),
            nn.Silu(),
            nn.Linear(16, 1),
        )

        def step(x_in: paddle.Tensor) -> Tuple[paddle.Tensor, paddle.Tensor]:
            u = mlp(x_in)
            du = paddle.grad(u.sum(), x_in, create_graph=True)[0]
            d2u = paddle.grad(du.sum(), x_in, create_graph=False)[0]
            return u, d2u

        static_x = paddle.randn([32, 2], dtype="float32")
        static_x.stop_gradient = False

        # Warmup before CUDA Graph capture.
        for _ in range(3):
            u_warm, d2u_warm = step(static_x)
        paddle.device.synchronize()

        graph = paddle.device.cuda.graphs.CUDAGraph()
        graph.capture_begin()
        static_u, static_d2u = step(static_x)
        graph.capture_end()
        paddle.device.synchronize()

        # Replay on initial input.
        graph.replay()
        paddle.device.synchronize()
        np.testing.assert_allclose(
            static_u.numpy(), u_warm.numpy(), rtol=1e-5, atol=1e-6
        )
        np.testing.assert_allclose(
            static_d2u.numpy(), d2u_warm.numpy(), rtol=1e-5, atol=1e-6
        )

        # Mutate static input in place and verify replay tracks new eager values.
        new_x = paddle.randn([32, 2], dtype="float32") * 2.0
        with paddle.no_grad():
            static_x.copy_(new_x, False)
        graph.replay()
        paddle.device.synchronize()

        eager_x = new_x.detach().clone()
        eager_x.stop_gradient = False
        eager_u, eager_d2u = step(eager_x)
        paddle.device.synchronize()

        np.testing.assert_allclose(
            static_u.numpy(), eager_u.numpy(), rtol=1e-5, atol=1e-6
        )
        np.testing.assert_allclose(
            static_d2u.numpy(), eager_d2u.numpy(), rtol=1e-5, atol=1e-6
        )
    finally:
        paddle.device.set_device(prev_device)


# ---------------------------------------------------------------------------
# Concurrent cold-cache compile safety (DDP / xdist)
# ---------------------------------------------------------------------------


def test_concurrent_cold_cache_compile_safety(tmp_path):
    worker_code = (
        "import gc, ppsci, paddle, paddle.nn.functional as F; "
        "from ppsci.utils import paddle_patch; "
        "assert paddle_patch.apply_silu_double_grad_patch() is False; "
        "x = paddle.to_tensor([0.0, 1.5, -20.0], dtype='float32'); "
        "x.stop_gradient = False; "
        "y = F.silu(x); "
        "g1 = paddle.grad(y.sum(), x, create_graph=True)[0]; "
        "del y; gc.collect(); "
        "g2 = paddle.grad(g1.sum(), x, create_graph=True)[0]; "
        "g3 = paddle.grad(g2.sum(), x)[0]; "
        "assert abs(float(g3[0])) < 1e-6"
    )
    env = os.environ.copy()
    env["XDG_CACHE_HOME"] = str(tmp_path)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PPSCI_ENABLE_PADDLE_PATCH"] = "1"
    env["PPSCI_PADDLE_PATCH_VERBOSE"] = "0"

    procs = [
        subprocess.Popen(
            [sys.executable, "-c", worker_code],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(4)
    ]
    try:
        results = [p.communicate(timeout=120) for p in procs]
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()

    for idx, (proc, (out, err)) in enumerate(zip(procs, results)):
        assert proc.returncode == 0, (
            f"worker {idx} failed ({proc.returncode}):\n"
            f"stdout:\n{out}\nstderr:\n{err}"
        )

    patch_dir = tmp_path / "ppsci" / "paddle_patch"
    so_files = sorted(p.name for p in patch_dir.glob("*.so"))
    leftover_cc = list(patch_dir.glob("*.cc"))
    leftover_tmp = list(patch_dir.glob("*.tmp.so"))
    expected_so_count = (
        1
        + int(paddle.is_compiled_with_cinn())
        + 3 * int(paddle.is_compiled_with_cuda())
    )
    assert (
        len(so_files) == expected_so_count
    ), f"expected {expected_so_count} cached .so, found {so_files}"
    assert not leftover_cc, f"leftover temp .cc files: {leftover_cc}"
    assert not leftover_tmp, f"leftover temp .tmp.so files: {leftover_tmp}"


# ---------------------------------------------------------------------------
# square / pow / elementwise_pow & mse_loss runtime patches (PIR / CINN)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CINN, reason="Requires CUDA GPU with CINN backend")
@pytest.mark.parametrize("kind", ["mse_loss", "square", "pow_method", "pow_op"])
def test_square_pow_cinn_fp64_bit_exact(kind: str):
    """CINN FP64 gradients match Eager bit-for-bit without pow(..., 1.0) drift."""
    with paddle.device.device_guard("gpu"):
        rng = np.random.default_rng(42)
        n = 4096
        xd = rng.standard_normal((n, 1)).astype(np.float64) * 3.7
        yd = rng.standard_normal((n, 1)).astype(np.float64) * 3.7
        wd = rng.uniform(0.1, 2.0, size=(n, 1)).astype(np.float64)

        def fn(x, y, w):
            if kind == "mse_loss":
                loss = F.mse_loss(x, y, "none")
            elif kind == "square":
                loss = paddle.square(x - y)
            elif kind == "pow_method":
                loss = (x - y).pow(2)
            else:
                loss = (x - y) ** 2
            return (loss * w).mean()

        x_e = paddle.to_tensor(xd)
        y_e = paddle.to_tensor(yd)
        w_e = paddle.to_tensor(wd)
        x_e.stop_gradient = False
        fn(x_e, y_e, w_e).backward()

        x_c = paddle.to_tensor(xd)
        y_c = paddle.to_tensor(yd)
        w_c = paddle.to_tensor(wd)
        x_c.stop_gradient = False
        static_fn = paddle.jit.to_static(fn, backend="CINN", full_graph=True)
        static_fn(x_c, y_c, w_c).backward()

        np.testing.assert_array_equal(x_c.grad.numpy(), x_e.grad.numpy())


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CINN, reason="Requires CUDA GPU with CINN backend")
def test_square_pow_cinn_overflow_and_masked_zero_stability():
    """Avoid (2 * x) early overflow and 0 * inf NaN in CINN backward."""
    with paddle.device.device_guard("gpu"):

        def fn_mse(x, y, w):
            return (F.mse_loss(x, y, "none") * w).mean()

        static_fn = paddle.jit.to_static(fn_mse, backend="CINN", full_graph=True)

        # |diff| = 2e38 > FLT_MAX / 2, mean over 1024 -> true grad 3.90625e35.
        x1 = paddle.full([1024, 1], 2e38, dtype="float32")
        y1 = paddle.zeros([1024, 1], dtype="float32")
        w1 = paddle.ones([1024, 1], dtype="float32")
        x1.stop_gradient = False
        static_fn(x1, y1, w1).backward()
        assert np.isfinite(float(x1.grad[0]))
        np.testing.assert_allclose(float(x1.grad[0]), 2.0 * 2e38 / 1024.0, rtol=1e-5)

        # Masked-out point (weight = 0.0) must have 0.0 gradient, not NaN.
        x2 = paddle.full([16, 1], 2e38, dtype="float32")
        y2 = paddle.zeros([16, 1], dtype="float32")
        w2 = paddle.zeros([16, 1], dtype="float32")
        x2.stop_gradient = False
        static_fn(x2, y2, w2).backward()
        assert float(x2.grad[0]) == 0.0


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CINN, reason="Requires CUDA GPU with CINN backend")
def test_square_cinn_nested_cond_subblock_fp64_bit_exact():
    """Recursive sinking_decomp rewrites pd_op.square inside PIR sub-blocks."""
    with paddle.device.device_guard("gpu"):
        rng = np.random.default_rng(7)
        xd = rng.standard_normal((1024, 1)).astype(np.float64) * 2.5

        def fn(x, flag):
            if flag:
                out = paddle.square(x)
            else:
                out = x
            return out.mean()

        x_e = paddle.to_tensor(xd)
        x_e.stop_gradient = False
        flag = paddle.to_tensor(True)
        fn(x_e, flag).backward()

        x_c = paddle.to_tensor(xd)
        x_c.stop_gradient = False
        static_fn = paddle.jit.to_static(fn, backend="CINN", full_graph=True)
        static_fn(x_c, flag).backward()

        np.testing.assert_array_equal(x_c.grad.numpy(), x_e.grad.numpy())


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CINN, reason="Requires CUDA GPU with CINN backend")
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_mse_loss_cinn_half_dtypes_and_amp_o1(dtype: str):
    """F.mse_loss and nn.MSELoss support FP16/BF16 and AMP O1 under CINN."""
    with paddle.device.device_guard("gpu"):
        mse_layer = nn.MSELoss(reduction="mean")

        def fn_func(x, y):
            return F.mse_loss(input=x, target=y, reduction="none").mean()

        def fn_layer(x, y):
            return mse_layer(x, y)

        def fn_amp_o1(x, y):
            with paddle.amp.auto_cast(level="O1", dtype=dtype):
                return F.mse_loss(x, y, "none").mean()

        # Pure FP16 / BF16 inputs must not raise TypeError in static/CINN mode.
        for fn in (fn_func, fn_layer):
            x = paddle.randn([64, 1], dtype=dtype)
            y = paddle.randn([64, 1], dtype=dtype)
            x.stop_gradient = False
            out = paddle.jit.to_static(fn, backend="CINN", full_graph=True)(x, y)
            out.backward()
            assert out.dtype == x.dtype
            assert x.grad is not None and x.grad.dtype == x.dtype

        # AMP O1 with both inputs low-precision and |diff| = 300 > sqrt(65504)
        # must upcast inside square to FP32 and stay finite (90000.0).
        x_big = paddle.full([16, 1], 300.0, dtype=dtype)
        y_big = paddle.zeros([16, 1], dtype=dtype)
        x_big.stop_gradient = False
        out_amp = paddle.jit.to_static(fn_amp_o1, backend="CINN", full_graph=True)(
            x_big, y_big
        )
        out_amp.backward()
        assert out_amp.dtype == paddle.float32
        np.testing.assert_allclose(float(out_amp), 90000.0, rtol=1e-3)
        np.testing.assert_allclose(float(x_big.grad[0]), 37.5, rtol=1e-2)


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CINN, reason="Requires CUDA GPU with CINN backend")
@pytest.mark.parametrize("exp", [0.0, 1.0, 2.0])
def test_pow_and_elementwise_pow_vjp_constants_cinn(exp: float):
    """Constant exponent 0/1/2 VJP for pow and broadcast elementwise_pow."""
    with paddle.device.device_guard("gpu"):

        def fn_scalar_pow(x):
            return paddle.pow(x, exp).sum()

        def fn_bc_elem_pow(x):
            e = paddle.full([8, 4], exp, dtype=x.dtype)
            return paddle.pow(x, e).sum()

        for fn, shape in ((fn_scalar_pow, [8, 4]), (fn_bc_elem_pow, [8, 1])):
            x_base = paddle.to_tensor(
                np.linspace(-2.0, 2.0, int(np.prod(shape)), dtype=np.float64).reshape(
                    shape
                )
            )
            x_e = x_base.detach().clone()
            x_e.stop_gradient = False
            fn(x_e).backward()

            x_c = x_base.detach().clone()
            x_c.stop_gradient = False
            paddle.jit.to_static(fn, backend="CINN", full_graph=True)(x_c).backward()

            np.testing.assert_allclose(
                x_c.grad.numpy(), x_e.grad.numpy(), rtol=1e-12, atol=1e-12
            )


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CINN, reason="Requires CUDA GPU with CINN backend")
def test_pow2_third_order_zero_residual_no_nan_cinn():
    """3rd-order derivative of (x - y) ** 2 at x == y must not emit NaN."""
    with paddle.device.device_guard("gpu"):

        def fn_3rd(x, y):
            loss = ((x - y) ** 2).sum()
            g1 = paddle.grad(loss, x, create_graph=True)[0]
            g2 = paddle.grad(g1.sum(), x, create_graph=True)[0]
            g3 = paddle.grad(g2.sum(), x, allow_unused=True)[0]
            return g1, g2, g3

        x = paddle.to_tensor([0.0, -0.0, 1.0, -1.0], dtype="float32")
        y = paddle.zeros_like(x)
        x.stop_gradient = False
        g1, g2, g3 = paddle.jit.to_static(fn_3rd, backend="CINN", full_graph=True)(x, y)
        np.testing.assert_allclose(g1.numpy(), [0.0, 0.0, 2.0, -2.0], atol=1e-6)
        np.testing.assert_allclose(g2.numpy(), [2.0, 2.0, 2.0, 2.0], atol=1e-6)
        if g3 is not None:
            assert np.all(np.isfinite(g3.numpy()))
            np.testing.assert_allclose(g3.numpy(), 0.0, atol=1e-6)


def test_mse_loss_patch_preserves_metadata_to_static_and_warning():
    """Patched F.mse_loss keeps paddle module metadata, to_static, and warnings."""
    import warnings

    from paddle.jit.dy2static.utils import is_paddle_func

    assert F.mse_loss.__name__ == "mse_loss"
    assert F.mse_loss.__module__ == "paddle.nn.functional.loss"
    assert is_paddle_func(F.mse_loss) is True

    x = paddle.to_tensor([1.0, -2.0], dtype="float32")
    y = paddle.to_tensor([0.5, 0.0], dtype="float32")
    static_mse = paddle.jit.to_static(F.mse_loss, full_graph=True)
    np.testing.assert_allclose(float(static_mse(x, y)), 2.125, rtol=1e-6)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = F.mse_loss(x, y, size_average=False)
    np.testing.assert_allclose(float(out), 4.25, rtol=1e-6)
    assert any(
        "mse_loss" in str(w.message) and "_patched_mse_loss" not in str(w.message)
        for w in caught
    )


def test_square_pow_patch_amp_guard_and_fwd_prim_controls():
    """Handlers isolate AMP contexts and respect fwd_prim / blacklist / dynamic shape."""
    from paddle import pir
    from paddle.autograd.ir_backward import grad as ir_grad
    from paddle.decomposition import decompose
    from paddle.framework import core

    prev_fwd = core._is_fwd_prim_enabled()
    prev_bwd = core._is_bwd_prim_enabled()
    prev_bl = paddle.get_flags(["FLAGS_prim_forward_blacklist"])[
        "FLAGS_prim_forward_blacklist"
    ]
    paddle.enable_static()
    try:
        # 1. Under active AMP OD, pow VJP must keep x's FP16 dtype (not cast to FP32).
        core._set_prim_backward_enabled(True)
        prog_amp = pir.Program()
        with pir.core.program_guard(prog_amp):
            x = paddle.static.data("x", [4, 1], "float16")
            x.stop_gradient = False
            with paddle.amp.auto_cast(level="OD", dtype="float16"):
                y = paddle.pow(x, 2.0)
                (dx,) = ir_grad(y.sum(), [x])
        assert dx.dtype == paddle.float16

        # 2. Under active AMP custom whitelist, square fwd decomp must keep FP32 dtype.
        core._set_prim_forward_enabled(True)
        prog_sq_amp = pir.Program()
        with pir.core.program_guard(prog_sq_amp):
            x2 = paddle.static.data("x2", [4], "float32")
            with paddle.amp.auto_cast(
                level="O1", dtype="float16", custom_white_list={"elementwise_mul"}
            ):
                y2 = paddle.square(x2)
                z2 = y2 + x2
                [z2] = decompose(prog_sq_amp, [z2])
        assert z2.dtype == paddle.float32
        mul_ops = [
            op for op in prog_sq_amp.global_block().ops if op.name() == "pd_op.multiply"
        ]
        assert len(mul_ops) == 1 and mul_ops[0].result(0).dtype == paddle.float32

        # 3. core._is_fwd_prim_enabled() == False must not rewrite pd_op.square.
        core._set_prim_forward_enabled(False)
        prog_off = pir.Program()
        with pir.core.program_guard(prog_off):
            x3 = paddle.static.data("x3", [4], "float32")
            y3 = paddle.square(x3)
            [y3] = decompose(prog_off, [y3])
        assert any(op.name() == "pd_op.square" for op in prog_off.global_block().ops)

        # 4. FLAGS_prim_forward_blacklist skips fwd decomp and exercises _pir_square_vjp.
        core._set_prim_forward_enabled(True)
        paddle.set_flags({"FLAGS_prim_forward_blacklist": "pd_op.foo; pd_op.square"})
        prog_bl = pir.Program()
        with pir.core.program_guard(prog_bl):
            x4 = paddle.static.data("x4", [-1, 4], "float16")
            x4.stop_gradient = False
            y4 = paddle.square(x4)
            [y4] = decompose(prog_bl, [y4])
            assert any(op.name() == "pd_op.square" for op in prog_bl.global_block().ops)
            (dx4,) = ir_grad(y4.sum(), [x4])
        assert dx4.dtype == paddle.float16
        assert all(
            op.name() not in ("pd_op.pow", "pd_op.elementwise_pow")
            for op in prog_bl.global_block().ops
        )
    finally:
        paddle.disable_static()
        core._set_prim_forward_enabled(prev_fwd)
        core._set_prim_backward_enabled(prev_bwd)
        paddle.set_flags({"FLAGS_prim_forward_blacklist": prev_bl})


# ---------------------------------------------------------------------------
# CINN CPU kernel dispatch GOT hook (PIR / CINN + CUDA Graph 905 fix)
# ---------------------------------------------------------------------------


_CINN_905_REPRO_SCRIPT = """
import os
import sys
import numpy as np
import paddle
from paddle.incubate.autograd import jvp

mode = sys.argv[1]  # "unpatched", "manual", or "patched"
n = int(sys.argv[2])
dtype = sys.argv[3]

if mode == "manual":
    import ppsci
    from ppsci.utils import paddle_patch

    assert paddle_patch.apply_all_paddle_patches(verbose=False) == []
    assert paddle_patch.apply_cinn_cpu_kernel_patch() is True
    assert paddle_patch.apply_cinn_cpu_kernel_patch() is False
elif mode == "patched":
    import ppsci  # noqa: F401
    from ppsci.utils import paddle_patch

    assert paddle_patch.apply_cinn_cpu_kernel_patch() is False
else:
    import ppsci  # noqa: F401

paddle.device.set_device("gpu")
paddle.framework.core.set_prim_eager_enabled(True)
paddle.framework.core._set_prim_all_enabled(True)
if hasattr(paddle.framework.core, "_clear_prim_vjp_skip_default_ops"):
    paddle.framework.core._clear_prim_vjp_skip_default_ops()

paddle.seed(42)
w1_init = paddle.randn([1, 4], dtype=dtype)
w2_init = paddle.randn([1, 4], dtype=dtype)
t_init = paddle.linspace(0.0, 1.0, n, dtype=dtype).reshape([n, 1])

def make_step(w1, w2):
    @paddle.jit.to_static(backend="CINN", full_graph=True)
    def step(t):
        def f(t_):
            return paddle.tanh(paddle.matmul(t_, w1)) + paddle.tanh(
                paddle.matmul(t_, w2)
            )

        _, dy = jvp(f, (t,))
        return (dy * dy).mean()

    return step

# Reference without CUDA Graph (skipped in unpatched mode, which exits on 905)
if mode != "unpatched":
    w1_ref = w1_init.clone()
    w2_ref = w2_init.clone()
    w1_ref.stop_gradient = False
    w2_ref.stop_gradient = False
    t_ref = t_init.clone()
    t_ref.stop_gradient = False
    step_ref = make_step(w1_ref, w2_ref)
    loss_ref1 = step_ref(t_ref)
    loss_ref1.backward()
    w1_ref.clear_gradient()
    w2_ref.clear_gradient()
    t_ref.clear_gradient()
    loss_ref2 = step_ref(t_ref)
    loss_ref2.backward()
    paddle.device.synchronize()

# Under CUDA Graph capture + replay
w1 = w1_init.clone()
w2 = w2_init.clone()
w1.stop_gradient = False
w2.stop_gradient = False
t = t_init.clone()
t.stop_gradient = False
step_cg = make_step(w1, w2)
loss_cg1 = step_cg(t)
loss_cg1.backward()
w1.clear_gradient()
w2.clear_gradient()
t.clear_gradient()
paddle.device.synchronize()

graph = paddle.device.cuda.graphs.CUDAGraph(mode="relaxed", keep_graph=True)
graph.capture_begin()
try:
    loss_cg2 = step_cg(t)
    loss_cg2.backward()
except Exception as exc:
    if mode == "unpatched":
        assert "CUDA error(905)" in str(exc), f"expected CUDA error(905), got: {exc}"
        os._exit(0)
    raise
graph.capture_end()
w1.clear_gradient()
w2.clear_gradient()
t.clear_gradient()
graph.replay()
paddle.device.synchronize()

if mode == "unpatched":
    raise AssertionError("Expected unpatched Paddle to raise CUDA error(905)")

np.testing.assert_allclose(
    loss_cg2.numpy(), loss_ref2.numpy(), rtol=0.0, atol=0.0
)
np.testing.assert_allclose(
    w1.grad.numpy(), w1_ref.grad.numpy(), rtol=0.0, atol=0.0
)
np.testing.assert_allclose(
    w2.grad.numpy(), w2_ref.grad.numpy(), rtol=0.0, atol=0.0
)
np.testing.assert_allclose(
    t.grad.numpy(), t_ref.grad.numpy(), rtol=0.0, atol=0.0
)
"""


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CINN, reason="CINN CUDA backend required")
@pytest.mark.skipif(
    os.environ.get("PPSSCI_TEST_GPU_SHARED") == "1",
    reason="two xdist workers share this GPU; concurrent capture is unsafe",
)
@pytest.mark.parametrize(
    ("n", "dtype"),
    [(1, "float32"), (4, "float32"), (1, "float64")],
)
def test_cinn_cpu_kernel_patch_fixes_cuda_graph_905_bit_exact(
    tmp_path, n: int, dtype: str
):
    """Patched CINN keeps small 0-input float subgraphs on GPU and matches bit-exact."""
    # @paddle.jit.to_static requires a real .py file for inspect.getsourcelines.
    script = tmp_path / "repro_cinn_905.py"
    script.write_text(_CINN_905_REPRO_SCRIPT, encoding="utf-8")
    env = os.environ.copy()
    env["PPSCI_ENABLE_PADDLE_PATCH"] = "1"
    proc = subprocess.run(
        [sys.executable, str(script), "patched", str(n), dtype],
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, (
        f"patched repro (n={n}, dtype={dtype}) failed ({proc.returncode}):\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CINN, reason="CINN CUDA backend required")
@pytest.mark.skipif(
    os.environ.get("PPSSCI_TEST_GPU_SHARED") == "1",
    reason="two xdist workers share this GPU; concurrent capture is unsafe",
)
def test_cinn_cpu_kernel_patch_env_disable_and_manual_apply(tmp_path):
    """PPSCI_ENABLE_PADDLE_PATCH=0 reproduces 905; manual apply fixes it."""
    # @paddle.jit.to_static requires a real .py file for inspect.getsourcelines.
    script = tmp_path / "repro_cinn_905.py"
    script.write_text(_CINN_905_REPRO_SCRIPT, encoding="utf-8")
    env = os.environ.copy()
    env["PPSCI_ENABLE_PADDLE_PATCH"] = "0"

    for mode in ("unpatched", "manual"):
        proc = subprocess.run(
            [sys.executable, str(script), mode, "1", "float32"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert proc.returncode == 0, (
            f"mode={mode} failed ({proc.returncode}):\n"
            f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CINN, reason="CINN CUDA backend required")
def test_cinn_cpu_kernel_patch_preserves_int_bool_control_flow():
    """Keep 0-input bool subgraphs on CPU, 0-input float on GPU, and preserve shape control flow."""
    from paddle.static import InputSpec

    class _ShapeBranchNet(nn.Layer):
        def forward(self, x, y):
            if x.shape[-1] > 1:
                y = y + 1.0
            shape_const = paddle.full([2], 4, dtype="int64")
            return paddle.reshape(y, shape_const)

    with paddle.device.device_guard("gpu"):

        @paddle.jit.to_static(backend="CINN", full_graph=True)
        def zero_input_bool():
            return paddle.logical_not(paddle.full([1], False, dtype="bool"))

        @paddle.jit.to_static(backend="CINN", full_graph=True)
        def zero_input_float():
            return paddle.scale(paddle.full([1, 1], 1.0, dtype="float32"), 2.0)

        out_bool = zero_input_bool()
        assert out_bool.place.is_cpu_place(), f"expected CPU place, got {out_bool.place}"
        np.testing.assert_array_equal(out_bool.numpy(), np.array([True]))

        out_float = zero_input_float()
        assert out_float.place.is_gpu_place(), f"expected GPU place, got {out_float.place}"
        np.testing.assert_allclose(
            out_float.numpy(), np.array([[2.0]], dtype=np.float32), rtol=0.0, atol=0.0
        )

        net_eager = _ShapeBranchNet()
        net_cinn = paddle.jit.to_static(
            _ShapeBranchNet(),
            input_spec=[
                InputSpec(shape=[None, None], dtype="float32"),
                InputSpec(shape=[16], dtype="float32"),
            ],
            full_graph=True,
            backend="CINN",
        )

        paddle.seed(123)
        x = paddle.randn([8, 4], dtype="float32")
        y = paddle.randn([16], dtype="float32")
        out_eager = net_eager(x, y)
        out_cinn = net_cinn(x, y)
        np.testing.assert_allclose(out_cinn.numpy(), out_eager.numpy(), rtol=0.0, atol=0.0)


# ---------------------------------------------------------------------------
# Complex PIR prim VJP / forward decomp & batched matmul_grad 2D flatten
# ---------------------------------------------------------------------------


def _run_pir_complex_vjp(build_fn, feed: dict, target_names: list[str], order: int = 1):
    """Build a PIR program with bwd prim enabled, take 1st/2nd-order ir_grad, and execute."""
    from paddle import pir
    from paddle.autograd.ir_backward import grad as ir_grad
    from paddle.framework import core

    prev_bwd = core._is_bwd_prim_enabled()
    prev_fwd = core._is_fwd_prim_enabled()
    prev_bl = set(core.prim_config.get("backward_blacklist", ()))
    paddle.enable_static()
    try:
        core._set_prim_backward_enabled(True)
        core._set_prim_forward_enabled(False)
        core._clear_prim_vjp_skip_default_ops()
        prog = pir.Program()
        with pir.core.program_guard(prog):
            vars_map = {}
            for name, arr in feed.items():
                v = paddle.static.data(name, list(arr.shape), str(arr.dtype))
                v.stop_gradient = name not in target_names
                vars_map[name] = v
            loss = build_fn(vars_map)
            targets = [vars_map[n] for n in target_names]
            grads = ir_grad(loss, targets)
            if order == 2:
                # Scalar real probe of 1st-order gradients for 2nd-order ir_grad.
                probe = None
                for g in grads:
                    term = (
                        (g.real() * 1.3 + g.imag() * (-0.7)).sum()
                        if g.dtype in (paddle.complex64, paddle.complex128)
                        else (g * 1.3).sum()
                    )
                    probe = term if probe is None else probe + term
                grads = ir_grad(probe, targets)
        op_names = [op.name() for op in prog.global_block().ops]
        # Prefer GPU when available because Paddle CPU complex128 exp/sigmoid
        # has float32 accuracy (~1e-7), which amplifies 2nd-order FD noise.
        place = paddle.CUDAPlace(0) if _HAS_CUDA else paddle.CPUPlace()
        exe = paddle.static.Executor(place)
        out_vals = exe.run(prog, feed=feed, fetch_list=grads)
        return out_vals, op_names
    finally:
        paddle.disable_static()
        core._set_prim_backward_enabled(prev_bwd)
        core._set_prim_forward_enabled(prev_fwd)
        if prev_bl:
            core._set_bwd_prim_blacklist(prev_bl)


def _fd_wirtinger_grad(eval_loss, arr: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Central finite-difference Wirtinger gradient dL/da + i * dL/db for complex or real."""
    is_complex = np.iscomplexobj(arr)
    grad = np.zeros_like(arr)
    flat = arr.reshape(-1)
    gflat = grad.reshape(-1)
    for idx in range(flat.size):
        p = arr.copy()
        m = arr.copy()
        p.reshape(-1)[idx] += eps
        m.reshape(-1)[idx] -= eps
        da = (eval_loss(p) - eval_loss(m)) / (2.0 * eps)
        if is_complex:
            pi = arr.copy()
            mi = arr.copy()
            pi.reshape(-1)[idx] += 1j * eps
            mi.reshape(-1)[idx] -= 1j * eps
            db = (eval_loss(pi) - eval_loss(mi)) / (2.0 * eps)
            gflat[idx] = da + 1j * db
        else:
            gflat[idx] = da
    return grad


def _weighted_real_loss(y, w_re, w_im=None):
    if y.dtype in (paddle.complex64, paddle.complex128):
        loss = (paddle._C_ops.real(y) * w_re).sum()
        if w_im is not None:
            loss = loss + (paddle._C_ops.imag(y) * w_im).sum()
        return loss
    return (y * w_re).sum()


@pytest.mark.parametrize("real_dtype", ["float32", "float64"])
def test_complex_prim_patch_matches_eager_wirtinger(real_dtype: str):
    """PIR prim VJP for complex divide/exp uses Wirtinger prims and matches eager."""
    from paddle.framework import core

    assert paddle_patch.apply_complex_prim_patch() is False

    def fn(a, b, t):
        z = paddle.complex(a, b)
        w = paddle.exp(z * t) / (
            z + paddle.complex(paddle.ones_like(a), paddle.zeros_like(b))
        )
        return (w.real() ** 2 + w.imag() ** 2).sum()

    rng = np.random.default_rng(31)
    a_np = rng.uniform(-0.8, 0.8, size=(6, 4)).astype(real_dtype)
    b_np = rng.uniform(-0.8, 0.8, size=(6, 4)).astype(real_dtype)
    t_np = rng.uniform(0.2, 1.5, size=(6, 4)).astype(real_dtype)

    a_e = paddle.to_tensor(a_np, stop_gradient=False)
    b_e = paddle.to_tensor(b_np, stop_gradient=False)
    t_e = paddle.to_tensor(t_np)
    fn(a_e, b_e, t_e).backward()

    prev_bwd = core._is_bwd_prim_enabled()
    prev_fwd = core._is_fwd_prim_enabled()
    core._set_prim_backward_enabled(True)
    core._set_prim_forward_enabled(True)
    try:
        a_s = paddle.to_tensor(a_np, stop_gradient=False)
        b_s = paddle.to_tensor(b_np, stop_gradient=False)
        t_s = paddle.to_tensor(t_np)
        static_fn = paddle.jit.to_static(fn, full_graph=True)
        static_fn(a_s, b_s, t_s).backward()
    finally:
        core._set_prim_backward_enabled(prev_bwd)
        core._set_prim_forward_enabled(prev_fwd)

    # Relaxed from 0.0 because prim decomposition reassociates FP ops vs native kernels.
    tol = 1e-5 if real_dtype == "float32" else 1e-12
    np.testing.assert_allclose(a_s.grad.numpy(), a_e.grad.numpy(), rtol=tol, atol=tol)
    np.testing.assert_allclose(b_s.grad.numpy(), b_e.grad.numpy(), rtol=tol, atol=tol)


def test_complex_prim_patch_handles_uninitialized_pir_values():
    """Mixed graph with optional/null PIR op inputs does not crash complex VJP check."""
    from paddle.framework import core

    def fn(x, a, b):
        # InstanceNorm with weight=None, bias=None emits uninitialized pir.Value inputs.
        normed = F.instance_norm(x)
        z = paddle.complex(a, b)
        return normed.sum() + paddle.exp(z).real().sum()

    rng = np.random.default_rng(37)
    x_np = rng.standard_normal((2, 3, 4, 4)).astype("float32")
    a_np = rng.uniform(-0.5, 0.5, size=(4,)).astype("float32")
    b_np = rng.uniform(-0.5, 0.5, size=(4,)).astype("float32")

    x_e = paddle.to_tensor(x_np, stop_gradient=False)
    a_e = paddle.to_tensor(a_np, stop_gradient=False)
    b_e = paddle.to_tensor(b_np, stop_gradient=False)
    fn(x_e, a_e, b_e).backward()

    prev_bwd = core._is_bwd_prim_enabled()
    prev_fwd = core._is_fwd_prim_enabled()
    core._set_prim_backward_enabled(True)
    core._set_prim_forward_enabled(True)
    try:
        x_s = paddle.to_tensor(x_np, stop_gradient=False)
        a_s = paddle.to_tensor(a_np, stop_gradient=False)
        b_s = paddle.to_tensor(b_np, stop_gradient=False)
        paddle.jit.to_static(fn, full_graph=True)(x_s, a_s, b_s).backward()
    finally:
        core._set_prim_backward_enabled(prev_bwd)
        core._set_prim_forward_enabled(prev_fwd)

    # Relaxed from 0.0 because instance_norm prim decomposition reassociates FP32 sums.
    np.testing.assert_allclose(x_s.grad.numpy(), x_e.grad.numpy(), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(a_s.grad.numpy(), a_e.grad.numpy(), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(b_s.grad.numpy(), b_e.grad.numpy(), rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    "op_name",
    [
        "divide",
        "multiply",
        "elementwise_pow",
        "pow",
        "matmul",
        "matmul_t",
        "matmul_1d",
        "dot",
        "cumprod",
        "cumprod_zero",
        "prod_all",
        "prod_axis",
        "sin",
        "cos",
        "tanh",
        "log",
        "square",
        "exp",
        "expm1",
        "sqrt",
        "sigmoid",
        "silu",
        "atan",
        "hardswish",
        "kron",
        "angle",
        "softsign",
        "abs",
        "gather",
        "gather_nd",
        "masked_select",
        "scale",
        "real",
        "imag",
        "complex",
        "sign",
        "exp_",
        "divide_",
    ],
)
def test_complex_prim_vjp_all_ops_match_wirtinger_fd(op_name: str):
    """Every patched complex PIR VJP decomposes cleanly and matches Wirtinger finite diffs."""
    rng = np.random.default_rng(101)

    def _rc(shape, lo=-1.2, hi=1.2):
        re = rng.uniform(lo, hi, size=shape)
        im = rng.uniform(lo, hi, size=shape)
        # Keep away from branch cuts/zeros unless explicitly testing singularities.
        re = np.where(np.abs(re) < 0.25, re + np.sign(re + 1e-9) * 0.4, re)
        return (re + 1j * im).astype("complex128")

    z1 = _rc((2, 3))
    z2 = _rc((2, 3))
    wr = rng.uniform(-1.0, 1.0, size=(2, 3)).astype("float64")
    wi = rng.uniform(-1.0, 1.0, size=(2, 3)).astype("float64")

    # Map each test case to (feed, targets, build_fn, forbidden_grad_op).
    if op_name == "divide":
        feed = {"x": z1, "y": z2, "wr": wr, "wi": wi}
        targets = ["x", "y"]
        build = lambda d: _weighted_real_loss(paddle._C_ops.divide(d["x"], d["y"]), d["wr"], d["wi"])
        forbid = "pd_op.divide_grad"
    elif op_name == "divide_":
        feed = {"x": z1, "y": z2, "wr": wr, "wi": wi}
        targets = ["x", "y"]
        build = lambda d: _weighted_real_loss(
            paddle._C_ops.divide_(paddle._C_ops.assign(d["x"]), d["y"]), d["wr"], d["wi"]
        )
        forbid = "pd_op.divide_grad"
    elif op_name == "multiply":
        feed = {"x": z1, "y": z2[:, :1], "wr": wr, "wi": wi}
        targets = ["x", "y"]
        build = lambda d: _weighted_real_loss(paddle._C_ops.multiply(d["x"], d["y"]), d["wr"], d["wi"])
        forbid = "pd_op.multiply_grad"
    elif op_name == "elementwise_pow":
        x_pos = _rc((2, 3), lo=0.4, hi=1.5)
        feed = {"x": x_pos, "y": z2, "wr": wr, "wi": wi}
        targets = ["x", "y"]
        build = lambda d: _weighted_real_loss(
            paddle._C_ops.elementwise_pow(d["x"], d["y"]), d["wr"], d["wi"]
        )
        forbid = "pd_op.elementwise_pow_grad"
    elif op_name == "pow":
        x_pos = _rc((2, 3), lo=0.4, hi=1.5)
        feed = {"x": x_pos, "wr": wr, "wi": wi}
        targets = ["x"]
        build = lambda d: _weighted_real_loss(paddle._C_ops.pow(d["x"], 2.5), d["wr"], d["wi"])
        forbid = "pd_op.pow_grad"
    elif op_name == "matmul":
        a = _rc((2, 3))
        b = _rc((3, 4))
        w1 = rng.uniform(-1.0, 1.0, size=(2, 4)).astype("float64")
        w2 = rng.uniform(-1.0, 1.0, size=(2, 4)).astype("float64")
        feed = {"x": a, "y": b, "wr": w1, "wi": w2}
        targets = ["x", "y"]
        build = lambda d: _weighted_real_loss(
            paddle._C_ops.matmul(d["x"], d["y"], False, False), d["wr"], d["wi"]
        )
        forbid = "pd_op.matmul_grad"
    elif op_name == "matmul_t":
        a = _rc((3, 2))
        b = _rc((4, 3))
        w1 = rng.uniform(-1.0, 1.0, size=(2, 4)).astype("float64")
        w2 = rng.uniform(-1.0, 1.0, size=(2, 4)).astype("float64")
        feed = {"x": a, "y": b, "wr": w1, "wi": w2}
        targets = ["x", "y"]
        build = lambda d: _weighted_real_loss(
            paddle._C_ops.matmul(d["x"], d["y"], True, True), d["wr"], d["wi"]
        )
        forbid = "pd_op.matmul_grad"
    elif op_name == "matmul_1d":
        a = _rc((4,))
        b = _rc((4,))
        w1 = np.array(1.3, dtype="float64")
        w2 = np.array(-0.7, dtype="float64")
        feed = {"x": a, "y": b, "wr": w1, "wi": w2}
        targets = ["x", "y"]
        build = lambda d: _weighted_real_loss(
            paddle._C_ops.matmul(d["x"], d["y"], False, False), d["wr"], d["wi"]
        )
        forbid = "pd_op.matmul_grad"
    elif op_name == "dot":
        a = _rc((2, 4))
        b = _rc((2, 4))
        w1 = rng.uniform(-1.0, 1.0, size=(2, 1)).astype("float64")
        w2 = rng.uniform(-1.0, 1.0, size=(2, 1)).astype("float64")
        feed = {"x": a, "y": b, "wr": w1, "wi": w2}
        targets = ["x", "y"]
        build = lambda d: _weighted_real_loss(paddle._C_ops.dot(d["x"], d["y"]), d["wr"], d["wi"])
        forbid = "pd_op.dot_grad"
    elif op_name == "cumprod":
        feed = {"x": z1, "wr": wr, "wi": wi}
        targets = ["x"]
        build = lambda d: _weighted_real_loss(
            paddle._C_ops.cumprod(d["x"], 1, False, False), d["wr"], d["wi"]
        )
        forbid = "pd_op.cumprod_grad"
    elif op_name == "cumprod_zero":
        z_zero = z1.copy()
        z_zero[0, 1] = 0.0 + 0.0j
        feed = {"x": z_zero, "wr": wr, "wi": wi}
        targets = ["x"]
        build = lambda d: _weighted_real_loss(
            paddle._C_ops.cumprod(d["x"], 1, False, False), d["wr"], d["wi"]
        )
        forbid = "pd_op.cumprod_grad"
    elif op_name == "prod_all":
        feed = {"x": z1, "wr": np.array(1.2, dtype="float64"), "wi": np.array(-0.8, dtype="float64")}
        targets = ["x"]
        build = lambda d: _weighted_real_loss(
            paddle._C_ops.prod(d["x"], [], False, True), d["wr"], d["wi"]
        )
        forbid = "pd_op.prod_grad"
    elif op_name == "prod_axis":
        w1 = rng.uniform(-1.0, 1.0, size=(2,)).astype("float64")
        w2 = rng.uniform(-1.0, 1.0, size=(2,)).astype("float64")
        feed = {"x": z1, "wr": w1, "wi": w2}
        targets = ["x"]
        build = lambda d: _weighted_real_loss(
            paddle._C_ops.prod(d["x"], [1], False, False), d["wr"], d["wi"]
        )
        forbid = "pd_op.prod_grad"
    elif op_name in ("sin", "cos", "tanh", "log", "square", "exp", "expm1", "sqrt", "sigmoid", "silu", "atan"):
        x_in = _rc((2, 3), lo=0.3, hi=1.2) if op_name in ("log", "sqrt") else z1
        feed = {"x": x_in, "wr": wr, "wi": wi}
        targets = ["x"]
        op_fn = getattr(paddle._C_ops, op_name)
        build = lambda d, f=op_fn: _weighted_real_loss(f(d["x"]), d["wr"], d["wi"])
        forbid = f"pd_op.{op_name}_grad"
    elif op_name == "exp_":
        feed = {"x": z1, "wr": wr, "wi": wi}
        targets = ["x"]
        build = lambda d: _weighted_real_loss(
            paddle._C_ops.exp_(paddle._C_ops.assign(d["x"])), d["wr"], d["wi"]
        )
        forbid = "pd_op.exp_grad"
    elif op_name == "hardswish":
        # Stay strictly inside each piece (-inf, -3), (-3, 3), (3, +inf) for FD smoothness.
        x_hs = np.array(
            [[-4.2 + 1.5j, -0.8 - 1.1j, 1.4 + 0.7j], [4.5 - 2.0j, 0.3 + 2.1j, -3.9 - 0.6j]],
            dtype="complex128",
        )
        feed = {"x": x_hs, "wr": wr, "wi": wi}
        targets = ["x"]
        build = lambda d: _weighted_real_loss(paddle._C_ops.hardswish(d["x"]), d["wr"], d["wi"])
        forbid = "pd_op.hardswish_grad"
    elif op_name == "kron":
        a = _rc((2, 2))
        b = _rc((2, 3))
        w1 = rng.uniform(-1.0, 1.0, size=(4, 6)).astype("float64")
        w2 = rng.uniform(-1.0, 1.0, size=(4, 6)).astype("float64")
        feed = {"x": a, "y": b, "wr": w1, "wi": w2}
        targets = ["x", "y"]
        build = lambda d: _weighted_real_loss(paddle._C_ops.kron(d["x"], d["y"]), d["wr"], d["wi"])
        forbid = "pd_op.kron_grad"
    elif op_name in ("angle", "abs"):
        feed = {"x": z1, "wr": wr}
        targets = ["x"]
        op_fn = getattr(paddle._C_ops, op_name)
        build = lambda d, f=op_fn: _weighted_real_loss(f(d["x"]), d["wr"])
        forbid = f"pd_op.{op_name}_grad"
    elif op_name in ("softsign", "sign"):
        feed = {"x": z1, "wr": wr, "wi": wi}
        targets = ["x"]
        op_fn = getattr(paddle._C_ops, op_name)
        build = lambda d, f=op_fn: _weighted_real_loss(f(d["x"]), d["wr"], d["wi"])
        forbid = f"pd_op.{op_name}_grad"
    elif op_name == "gather":
        idx = np.array([2, 0, 2], dtype="int64")
        w1 = rng.uniform(-1.0, 1.0, size=(2, 3)).astype("float64")
        w2 = rng.uniform(-1.0, 1.0, size=(2, 3)).astype("float64")
        feed = {"x": z1, "idx": idx, "wr": w1, "wi": w2}
        targets = ["x"]
        build = lambda d: _weighted_real_loss(
            paddle._C_ops.gather(d["x"], d["idx"], 1), d["wr"], d["wi"]
        )
        forbid = "pd_op.gather_grad"
    elif op_name == "gather_nd":
        idx = np.array([[0, 1], [1, 2], [0, 1]], dtype="int64")
        w1 = rng.uniform(-1.0, 1.0, size=(3,)).astype("float64")
        w2 = rng.uniform(-1.0, 1.0, size=(3,)).astype("float64")
        feed = {"x": z1, "idx": idx, "wr": w1, "wi": w2}
        targets = ["x"]
        build = lambda d: _weighted_real_loss(
            paddle._C_ops.gather_nd(d["x"], d["idx"]), d["wr"], d["wi"]
        )
        forbid = "pd_op.gather_nd_grad"
    elif op_name == "masked_select":
        mask = np.array([[True, False, True], [False, True, True]], dtype="bool")
        w1 = rng.uniform(-1.0, 1.0, size=(4,)).astype("float64")
        w2 = rng.uniform(-1.0, 1.0, size=(4,)).astype("float64")
        feed = {"x": z1, "m": mask, "wr": w1, "wi": w2}
        targets = ["x"]
        build = lambda d: _weighted_real_loss(
            paddle._C_ops.masked_select(d["x"], d["m"]), d["wr"], d["wi"]
        )
        forbid = "pd_op.masked_select_grad"
    elif op_name == "scale":
        sc = np.array(1.5 - 2.25j, dtype="complex128")
        feed = {"x": z1, "sc": sc, "wr": wr, "wi": wi}
        targets = ["x"]
        build = lambda d: _weighted_real_loss(
            paddle._C_ops.scale(d["x"], d["sc"], 0.0, True), d["wr"], d["wi"]
        )
        forbid = "pd_op.scale_grad"
    elif op_name in ("real", "imag"):
        feed = {"x": z1, "wr": wr}
        targets = ["x"]
        op_fn = getattr(paddle._C_ops, op_name)
        build = lambda d, f=op_fn: _weighted_real_loss(f(d["x"]), d["wr"])
        forbid = f"pd_op.{op_name}_grad"
    elif op_name == "complex":
        a = rng.uniform(-1.0, 1.0, size=(2, 3)).astype("float64")
        b = rng.uniform(-1.0, 1.0, size=(2, 3)).astype("float64")
        feed = {"a": a, "b": b, "wr": wr, "wi": wi}
        targets = ["a", "b"]
        build = lambda d: _weighted_real_loss(
            paddle._C_ops.complex(d["a"], d["b"]), d["wr"], d["wi"]
        )
        forbid = "pd_op.complex_grad"
    else:
        raise AssertionError(f"unhandled op_name={op_name}")

    got_grads, op_names = _run_pir_complex_vjp(build, feed, targets, order=1)
    assert forbid not in op_names, f"{forbid} should be decomposed into prims"

    # Compute finite-difference Wirtinger ground truth in eager mode.
    for t_name, got in zip(targets, got_grads):
        def _eval_loss(val, key=t_name):
            tensors = {k: paddle.to_tensor(v) for k, v in feed.items()}
            tensors[key] = paddle.to_tensor(val)
            return float(build(tensors).numpy())

        expected = _fd_wirtinger_grad(_eval_loss, feed[t_name])
        # Central FD with eps=1e-6 has O(eps^2) truncation error (~1e-10 on GPU).
        # On CPU, Paddle complex128 exp/sigmoid has FP32 (~1e-7) truncation.
        cpu_fp32_ops = {"exp", "expm1", "sigmoid", "silu", "exp_"}
        tol = 1e-2 if (not _HAS_CUDA and op_name in cpu_fp32_ops) else 1e-8
        np.testing.assert_allclose(got, expected, rtol=tol, atol=tol)


@pytest.mark.parametrize(
    "op_name",
    [
        "exp",
        "divide",
        "multiply",
        "matmul",
        "pow",
        "elementwise_pow",
        "sin",
        "tanh",
        "silu",
        "abs",
        "angle",
        "softsign",
        "sign",
        "real",
        "imag",
        "complex",
        "gather",
        "gather_nd",
        "masked_select",
        "kron",
        "prod",
        "cumprod",
    ],
)
def test_complex_prim_second_order_ad_matches_fd(op_name: str):
    """Complex prim VJP rules are closed under 2nd-order ir_grad and match FD of 1st-order."""
    rng = np.random.default_rng(203)
    z1 = (rng.uniform(0.5, 1.3, (2, 2)) + 1j * rng.uniform(-0.9, 0.9, (2, 2))).astype("complex128")
    z2 = (rng.uniform(0.5, 1.3, (2, 2)) + 1j * rng.uniform(-0.9, 0.9, (2, 2))).astype("complex128")
    wr = rng.uniform(-1.0, 1.0, (2, 2)).astype("float64")
    wi = rng.uniform(-1.0, 1.0, (2, 2)).astype("float64")

    if op_name in ("exp", "sin", "tanh", "silu", "softsign", "sign"):
        feed = {"x": z1, "wr": wr, "wi": wi}
        targets = ["x"]
        fn = getattr(paddle._C_ops, op_name)
        build = lambda d, f=fn: _weighted_real_loss(f(d["x"]), d["wr"], d["wi"])
    elif op_name in ("abs", "angle"):
        feed = {"x": z1, "wr": wr}
        targets = ["x"]
        fn = getattr(paddle._C_ops, op_name)
        build = lambda d, f=fn: _weighted_real_loss(f(d["x"]), d["wr"])
    elif op_name in ("real", "imag"):
        feed = {"x": z1, "wr": wr}
        targets = ["x"]
        fn = getattr(paddle._C_ops, op_name)
        # Compose with exp so the 2nd derivative through real/imag VJP is non-zero.
        build = lambda d, f=fn: _weighted_real_loss(f(paddle._C_ops.exp(d["x"])), d["wr"])
    elif op_name == "pow":
        feed = {"x": z1, "wr": wr, "wi": wi}
        targets = ["x"]
        build = lambda d: _weighted_real_loss(paddle._C_ops.pow(d["x"], 2.3), d["wr"], d["wi"])
    elif op_name in ("divide", "multiply", "elementwise_pow"):
        feed = {"x": z1, "y": z2, "wr": wr, "wi": wi}
        targets = ["x", "y"]
        fn = getattr(paddle._C_ops, op_name)
        build = lambda d, f=fn: _weighted_real_loss(f(d["x"], d["y"]), d["wr"], d["wi"])
    elif op_name == "matmul":
        feed = {"x": z1, "y": z2, "wr": wr, "wi": wi}
        targets = ["x", "y"]
        build = lambda d: _weighted_real_loss(
            paddle._C_ops.matmul(d["x"], d["y"], False, False), d["wr"], d["wi"]
        )
    elif op_name == "complex":
        feed = {
            "a": z1.real.copy(),
            "b": z1.imag.copy(),
            "wr": wr,
            "wi": wi,
        }
        targets = ["a", "b"]
        build = lambda d: _weighted_real_loss(
            paddle._C_ops.exp(paddle._C_ops.complex(d["a"], d["b"])), d["wr"], d["wi"]
        )
    elif op_name == "gather":
        feed = {"x": z1, "idx": np.array([1, 0], dtype="int64"), "wr": wr, "wi": wi}
        targets = ["x"]
        build = lambda d: _weighted_real_loss(
            paddle._C_ops.exp(paddle._C_ops.gather(d["x"], d["idx"], 0)), d["wr"], d["wi"]
        )
    elif op_name == "gather_nd":
        idx = np.array([[0, 1], [1, 0]], dtype="int64")
        feed = {"x": z1, "idx": idx, "wr": wr[0], "wi": wi[0]}
        targets = ["x"]
        build = lambda d: _weighted_real_loss(
            paddle._C_ops.exp(paddle._C_ops.gather_nd(d["x"], d["idx"])), d["wr"], d["wi"]
        )
    elif op_name == "masked_select":
        mask = np.array([[True, False], [True, True]], dtype="bool")
        feed = {
            "x": z1,
            "m": mask,
            "wr": rng.uniform(-1.0, 1.0, (3,)).astype("float64"),
            "wi": rng.uniform(-1.0, 1.0, (3,)).astype("float64"),
        }
        targets = ["x"]
        build = lambda d: _weighted_real_loss(
            paddle._C_ops.exp(paddle._C_ops.masked_select(d["x"], d["m"])), d["wr"], d["wi"]
        )
    elif op_name == "kron":
        w1 = rng.uniform(-1.0, 1.0, (4, 4)).astype("float64")
        w2 = rng.uniform(-1.0, 1.0, (4, 4)).astype("float64")
        feed = {"x": z1, "y": z2, "wr": w1, "wi": w2}
        targets = ["x", "y"]
        build = lambda d: _weighted_real_loss(paddle._C_ops.kron(d["x"], d["y"]), d["wr"], d["wi"])
    elif op_name == "prod":
        feed = {"x": z1, "wr": np.array(1.1, dtype="float64"), "wi": np.array(-0.6, dtype="float64")}
        targets = ["x"]
        build = lambda d: _weighted_real_loss(
            paddle._C_ops.prod(d["x"], [], False, True), d["wr"], d["wi"]
        )
    elif op_name == "cumprod":
        feed = {"x": z1, "wr": wr, "wi": wi}
        targets = ["x"]
        build = lambda d: _weighted_real_loss(
            paddle._C_ops.cumprod(d["x"], 1, False, False), d["wr"], d["wi"]
        )
    else:
        raise AssertionError(f"unhandled op_name={op_name}")

    got_order2, _ = _run_pir_complex_vjp(build, feed, targets, order=2)

    # Verify 2nd-order grads against FD of 1st-order scalar probe.
    def _eval_order1_probe(cur_feed):
        g1_list, _ = _run_pir_complex_vjp(build, cur_feed, targets, order=1)
        total = 0.0
        for g in g1_list:
            if np.iscomplexobj(g):
                total += float((g.real * 1.3 + g.imag * (-0.7)).sum())
            else:
                total += float((g * 1.3).sum())
        return total

    for t_name, got2 in zip(targets, got_order2):
        def _probe_for(val, key=t_name):
            f2 = dict(feed)
            f2[key] = val
            return _eval_order1_probe(f2)

        expected2 = _fd_wirtinger_grad(_probe_for, feed[t_name], eps=1e-5)
        # Central FD at eps=1e-5 has O(eps^2) truncation (~1e-8 on GPU).
        # On CPU, ops calling complex128 exp/sigmoid inherit ~1e-7 FP32 truncation,
        # which amplifies to ~5e-3 in central FD at eps=1e-5.
        cpu_exp_ops = {
            "exp",
            "silu",
            "real",
            "imag",
            "complex",
            "gather",
            "gather_nd",
            "masked_select",
        }
        tol = 1e-2 if (not _HAS_CUDA and op_name in cpu_exp_ops) else 1e-7
        np.testing.assert_allclose(got2, expected2, rtol=tol, atol=tol)


@pytest.mark.parametrize(
    "case_name",
    [
        "any_nonzero",
        "any_cancel",
        "unbind",
        "hardswish",
        "embedding_pad",
        "eye",
        "diag_1d_pos",
        "diag_1d_neg",
        "diag_2d_pos",
        "diag_2d_neg",
        "diag_2d_empty",
    ],
)
def test_complex_prim_fwd_decomp_all_ops_match_eager(case_name: str):
    """All 6 complex composite.h forward decompositions decompose cleanly and match eager."""
    from paddle import pir
    from paddle.framework import core

    z2d = np.array(
        [[-4.0 + 5.0j, -3.0 + 1.0j, -3.0 - 1.0j], [0.5 + 2.0j, 3.0 + 1.0j, 4.0 - 2.0j]],
        dtype="complex128",
    )
    z1d = np.array([1.0 + 2.0j, -3.0 + 4.0j, 5.0 - 6.0j], dtype="complex128")

    if case_name == "any_nonzero":
        feed = {"x": np.array([[0.0 + 0.0j, 0.0 + 1.0j], [0.0 + 0.0j, 0.0 + 0.0j]], dtype="complex128")}
        build = lambda d: [paddle._C_ops.any(d["x"], [1], False)]
        forbid = "pd_op.any"
    elif case_name == "any_cancel":
        # 1 + (-1) cancels in sum(); complex any must check non-zero elements, not sum != 0.
        feed = {"x": np.array([1.0 + 0.0j, -1.0 + 0.0j], dtype="complex128")}
        build = lambda d: [paddle._C_ops.any(d["x"], [], False)]
        forbid = "pd_op.any"
    elif case_name == "unbind":
        # Chain another decomposed complex op after unbind so _visit_block
        # iterates past the removed builtin.split without dangling C++ pointers.
        feed = {"x": z2d}
        build = lambda d: [paddle._C_ops.hardswish(p) for p in paddle.unbind(d["x"], axis=0)]
        forbid = "pd_op.unbind"
    elif case_name == "hardswish":
        feed = {"x": z2d}
        build = lambda d: [paddle._C_ops.hardswish(d["x"])]
        forbid = "pd_op.hardswish"
    elif case_name == "embedding_pad":
        feed = {"idx": np.array([[0, 1], [1, 0]], dtype="int64"), "w": z2d}
        build = lambda d: [paddle._C_ops.embedding(d["idx"], d["w"], 0, False)]
        forbid = "pd_op.embedding"
    elif case_name == "eye":
        feed = {}
        build = lambda _d: [paddle.eye(3, 4, dtype="complex128")]
        forbid = "pd_op.eye"
    elif case_name == "diag_1d_pos":
        feed = {"x": z1d}
        build = lambda d: [paddle._C_ops.diag(d["x"], 1, 2.5)]
        forbid = "pd_op.diag"
    elif case_name == "diag_1d_neg":
        feed = {"x": z1d}
        build = lambda d: [paddle._C_ops.diag(d["x"], -1, 0.0)]
        forbid = "pd_op.diag"
    elif case_name == "diag_2d_pos":
        feed = {"x": z2d}
        build = lambda d: [paddle._C_ops.diag(d["x"], 1, 0.0)]
        forbid = "pd_op.diag"
    elif case_name == "diag_2d_neg":
        feed = {"x": z2d}
        build = lambda d: [paddle._C_ops.diag(d["x"], -1, 0.0)]
        forbid = "pd_op.diag"
    elif case_name == "diag_2d_empty":
        feed = {"x": z2d}
        build = lambda d: [paddle._C_ops.diag(d["x"], 5, 0.0)]
        forbid = "pd_op.diag"
    else:
        raise AssertionError(f"unhandled case_name={case_name}")

    eager_outs = [o.numpy() for o in build({k: paddle.to_tensor(v) for k, v in feed.items()})]

    prev_fwd = core._is_fwd_prim_enabled()
    paddle.enable_static()
    try:
        core._set_prim_forward_enabled(True)
        prog = pir.Program()
        with pir.core.program_guard(prog):
            vars_map = {
                k: paddle.static.data(k, list(v.shape), str(v.dtype))
                for k, v in feed.items()
            }
            outs = build(vars_map)
        outs = core.sinking_decomp(prog, outs, set(), set(), 0, -1)
        op_names = [op.name() for op in prog.global_block().ops]
        assert forbid not in op_names, f"{forbid} was not decomposed"
        exe = paddle.static.Executor(paddle.CPUPlace())
        pir_outs = exe.run(prog, feed=feed, fetch_list=outs)
    finally:
        paddle.disable_static()
        core._set_prim_forward_enabled(prev_fwd)

    for got, ref in zip(pir_outs, eager_outs):
        assert got.dtype == ref.dtype
        assert got.shape == ref.shape
        np.testing.assert_allclose(got, ref, rtol=0.0, atol=0.0)


def test_complex_prim_patch_zero_overhead_on_real_graph():
    """Real-tensor PIR prim graphs must emit zero conj/real/imag/complex ops."""
    from paddle import pir
    from paddle.autograd.ir_backward import grad as ir_grad
    from paddle.framework import core

    prev_bwd = core._is_bwd_prim_enabled()
    prev_fwd = core._is_fwd_prim_enabled()
    paddle.enable_static()
    try:
        core._set_prim_forward_enabled(True)
        core._set_prim_backward_enabled(True)
        prog = pir.Program()
        with pir.core.program_guard(prog):
            x = paddle.static.data("x", [3, 3], "float64")
            y = paddle.static.data("y", [3, 3], "float64")
            x.stop_gradient = False
            y.stop_gradient = False
            z = paddle.matmul(F.silu(x), paddle.exp(y)) / (paddle.sin(x) + 2.0)
            z = F.hardswish(z) + paddle.abs(x)
            loss = z.sum()
            outs = core.sinking_decomp(prog, [loss], set(), set(), 0, -1)
            ir_grad(outs[0], [x, y])
        op_names = {op.name() for op in prog.global_block().ops}
        for complex_op in ("pd_op.conj", "pd_op.real", "pd_op.imag", "pd_op.complex"):
            assert complex_op not in op_names, f"unexpected {complex_op} in real graph"
    finally:
        paddle.disable_static()
        core._set_prim_backward_enabled(prev_bwd)
        core._set_prim_forward_enabled(prev_fwd)


def test_skip_tracker_preserves_custom_blacklist_on_clear_defaults():
    """_clear_prim_vjp_skip_default_ops removes default ops without wiping custom blacklist entries."""
    from paddle.framework import core

    prev_bl = set(core.prim_config.get("backward_blacklist", ()))
    try:
        core._add_skip_comp_ops("exp_grad")
        core._clear_prim_vjp_skip_default_ops()
        assert paddle_patch._is_bwd_op_skipped("exp_grad") is True
        assert paddle_patch._is_bwd_op_skipped("matmul_grad") is False
    finally:
        core._remove_skip_comp_ops("exp_grad")
        if prev_bl:
            core._set_bwd_prim_blacklist(prev_bl)


@pytest.mark.parametrize("y_rank,transpose_y", [(1, False), (2, False), (2, True)])
@pytest.mark.parametrize("dynamic_batch", [False, True])
def test_pir_matmul_vjp_batched_2d_flatten(
    y_rank: int, transpose_y: bool, dynamic_batch: bool
):
    """3D/4D x @ 2D/1D y VJP flattens batch dims instead of emitting reduce_as."""
    from paddle import pir
    from paddle.autograd.ir_backward import grad as ir_grad
    from paddle.framework import core

    x_shape = [2, 3, 4, 6]
    if y_rank == 1:
        y_shape = [6]
    else:
        y_shape = [5, 6] if transpose_y else [6, 5]

    # Unskip matmul_grad so PIR actually invokes _pir_matmul_vjp_core's 2D flatten path.
    prev_bwd = core._is_bwd_prim_enabled()
    was_matmul_skipped = paddle_patch._is_bwd_op_skipped("matmul_grad")
    core._remove_skip_comp_ops("matmul_grad")
    try:
        # 1. Verify PIR graph decomposes matmul_grad via 2D reshape (no reduce_as).
        paddle.enable_static()
        try:
            core._set_prim_backward_enabled(True)
            prog = pir.Program()
            with pir.core.program_guard(prog):
                pir_x_shape = [-1, 3, 4, 6] if dynamic_batch else x_shape
                x_sym = paddle.static.data("x", pir_x_shape, "float64")
                y_sym = paddle.static.data("y", y_shape, "float64")
                x_sym.stop_gradient = False
                y_sym.stop_gradient = False
                out_sym = paddle.matmul(x_sym, y_sym, transpose_y=transpose_y)
                ir_grad(out_sym.sum(), [x_sym, y_sym])
            op_names = [op.name() for op in prog.global_block().ops]
            assert "pd_op.matmul_grad" not in op_names
            assert "pd_op.reduce_as" not in op_names
            assert "pd_op.reshape" in op_names
        finally:
            paddle.disable_static()

        # 2. Verify bit-exact numerical parity against eager.
        rng = np.random.default_rng(41)
        x_np = rng.standard_normal(x_shape).astype("float64")
        y_np = rng.standard_normal(y_shape).astype("float64")

        def fn(x, y):
            return (paddle.matmul(x, y, transpose_y=transpose_y) ** 2).sum()

        x_e = paddle.to_tensor(x_np, stop_gradient=False)
        y_e = paddle.to_tensor(y_np, stop_gradient=False)
        fn(x_e, y_e).backward()

        core._set_prim_backward_enabled(True)
        x_s = paddle.to_tensor(x_np, stop_gradient=False)
        y_s = paddle.to_tensor(y_np, stop_gradient=False)
        spec = (
            [
                paddle.static.InputSpec(shape=[None, 3, 4, 6], dtype="float64"),
                paddle.static.InputSpec(shape=y_shape, dtype="float64"),
            ]
            if dynamic_batch
            else None
        )
        paddle.jit.to_static(fn, input_spec=spec, full_graph=True)(x_s, y_s).backward()

        np.testing.assert_allclose(x_s.grad.numpy(), x_e.grad.numpy(), rtol=0.0, atol=0.0)
        np.testing.assert_allclose(y_s.grad.numpy(), y_e.grad.numpy(), rtol=0.0, atol=0.0)
    finally:
        if was_matmul_skipped:
            core._add_skip_comp_ops("matmul_grad")
        core._set_prim_backward_enabled(prev_bwd)


# ---------------------------------------------------------------------------
# CUDA Graph DeviceContext::GetAllocator GOT hook (libphi_gpu.so)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA required")
@pytest.mark.skipif(
    os.environ.get("PPSSCI_TEST_GPU_SHARED") == "1",
    reason="two xdist workers share this GPU; concurrent capture is unsafe",
)
@pytest.mark.parametrize("mode", ["thread_local", "relaxed"])
def test_cuda_graph_allocator_patch_isolates_reduce_scratch_buffers(mode: str):
    """Global ReduceGpuKernel scratch buffers stay inside graph pool and never corrupt main pool."""
    assert paddle_patch.apply_cuda_graph_allocator_patch() is False

    prev_device = paddle.device.get_device()
    paddle.device.set_device("gpu")
    try:
        # Large 2D reduction triggers ReduceGpuKernel::ShouldReduceGlobal()
        # (allocating temporary reduction buffer + 4-byte semaphore via dev_ctx.GetAllocator()).
        x = paddle.arange(1, 256 * 256 + 1, dtype="float64").reshape([256, 256]) / 1e4
        # Warm up global reduction before capture
        _ = x.sum()
        paddle.device.synchronize()

        graph = paddle.device.cuda.graphs.CUDAGraph(mode=mode, keep_graph=True)
        graph.capture_begin()
        y = x.sum()
        graph.capture_end()
        paddle.device.synchronize()

        # Allocate many small main-pool sentinel tensors of sizes overlapping
        # typical global reduction scratch buffers (256B..4KB).
        sentinels = [
            paddle.full([n], 42.0, dtype="float64")
            for _ in range(32)
            for n in (1, 32, 64, 96, 128)
        ]
        for step in range(4):
            x.scale_(1.0 + 1e-4 * (step + 1))
            expected = x.sum().numpy()
            graph.replay()
            paddle.device.synchronize()
            np.testing.assert_allclose(y.numpy(), expected, rtol=0.0, atol=0.0)
            for idx, s in enumerate(sentinels):
                np.testing.assert_array_equal(
                    s.numpy(),
                    np.full(s.shape, 42.0, dtype="float64"),
                    err_msg=f"sentinel {idx} (shape={s.shape}) overwritten on replay {step}",
                )
    finally:
        paddle.device.set_device(prev_device)


# ---------------------------------------------------------------------------
# CUDA Graph sync cudaMemcpy(D2D) / cudaMemset GOT hook (libphi_gpu.so)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA required")
@pytest.mark.skipif(
    os.environ.get("PPSSCI_TEST_GPU_SHARED") == "1",
    reason="two xdist workers share this GPU; concurrent capture is unsafe",
)
@pytest.mark.parametrize("mode", ["thread_local", "relaxed"])
def test_cuda_graph_stream_patch_fixes_sync_memcpy_and_memset(mode: str):
    """Sync cudaMemcpy(D2D) and cudaMemset in libphi_gpu.so redirect cleanly under capture."""
    assert paddle_patch.apply_cuda_graph_stream_patch() is False

    prev_device = paddle.device.get_device()
    paddle.device.set_device("gpu")
    try:
        rng = np.random.default_rng(2026)
        x = paddle.linspace(0.0, 1.0, 4, dtype="float32").reshape([4, 1])
        x.stop_gradient = False
        labels = paddle.to_tensor([0, 1, 2, 3], dtype="int64")
        params_cg = [
            paddle.to_tensor(rng.standard_normal(shape).astype("float32"))
            for shape in ([1, 8], [8, 1], [3], [1, 1, 5, 5], [4, 5])
        ]
        for p in params_cg:
            p.stop_gradient = False

        def _run_step(x_in, params, lbls, *, retain_graph: bool = False):
            w1, w2, bias, grid, logits = params
            # 1. Higher-order 1-element slicing (StridedCopyKernel output_numel == 1)
            u = paddle.tanh(x_in @ w1) @ w2
            du = paddle.grad(u.sum(), x_in, create_graph=True)[0]
            d2u = paddle.grad(du.sum(), x_in, create_graph=True)[0]
            d3u = paddle.grad(d2u.sum(), x_in, create_graph=True)[0]
            l_euler = (
                u[0:1] ** 2 + du[1:2] ** 2 + d2u[2:3] ** 2 + d3u[3:4] ** 2
            ).sum()

            # 2. 0-D indexing backward (SliceGradStridedKernel -> output_numel == 1)
            l_bias = (
                (bias[0] * 1.5) ** 2 + (bias[1] * 2.5) ** 2 + (bias[2] * 3.5) ** 2
            )

            # 3. 1-element in-place slice assignment (SetTensorValueKernel + SliceGrad)
            y = grid * 2.0
            y[:, 0, 0, 0] = 0.5 * (y[:, 0, 0, 1] + y[:, 0, 1, 0])
            l_grid = (y**2).sum()

            # 4. Synchronous cudaMemset in nll_loss & nll_loss_grad
            l_nll = F.nll_loss(F.log_softmax(logits), lbls)

            loss = l_euler + l_bias + l_grid + l_nll
            loss.backward(retain_graph=retain_graph)
            return loss

        # Warmup before capture
        _run_step(x, params_cg, labels)
        for p in params_cg:
            p.clear_gradient(set_to_zero=False)
        paddle.device.synchronize()

        graph = paddle.device.cuda.graphs.CUDAGraph(mode=mode, keep_graph=True)
        graph.capture_begin()
        loss_cg = _run_step(x, params_cg, labels, retain_graph=True)
        graph.capture_end()
        paddle.device.synchronize()

        # Verify bit-exact match across multiple replays with mutated inputs
        for rep in range(3):
            scale = 1.0 + 0.1 * rep
            with paddle.no_grad():
                for p in params_cg:
                    p.scale_(scale)
                    # Poison captured grad buffers to verify replay overwrites them.
                    assert p.grad is not None
                    p.grad.fill_(9999.0)

            graph.replay()
            paddle.device.synchronize()
            cg_loss_val = loss_cg.numpy().copy()
            cg_grads = [p.grad.numpy().copy() for p in params_cg]

            x_ref = x.detach().clone()
            x_ref.stop_gradient = False
            ref_params = [p.detach().clone() for p in params_cg]
            for p in ref_params:
                p.stop_gradient = False
            loss_ref = _run_step(x_ref, ref_params, labels)
            paddle.device.synchronize()

            np.testing.assert_allclose(
                cg_loss_val,
                loss_ref.numpy(),
                rtol=0.0,
                atol=0.0,
                err_msg=f"loss mismatch on replay {rep} (mode={mode})",
            )
            for idx, (g_cg, p_r) in enumerate(zip(cg_grads, ref_params)):
                np.testing.assert_allclose(
                    g_cg,
                    p_r.grad.numpy(),
                    rtol=0.0,
                    atol=0.0,
                    err_msg=f"grad {idx} mismatch on replay {rep} (mode={mode})",
                )
    finally:
        paddle.device.set_device(prev_device)


@pytest.mark.gpu
@pytest.mark.skipif(
    not _HAS_CUDA or paddle.device.cuda.device_count() < 2,
    reason=">=2 CUDA GPUs required",
)
@pytest.mark.skipif(
    os.environ.get("PPSSCI_TEST_GPU_SHARED") == "1",
    reason="two xdist workers share this GPU; concurrent capture is unsafe",
)
def test_cuda_graph_stream_patch_multi_gpu_and_concurrent_thread_local():
    """Verify non-zero GPU capture and concurrent thread_local capture/end safety."""
    import ctypes
    import threading

    assert paddle_patch.apply_cuda_graph_stream_patch() is False

    prev_device = paddle.device.get_device()
    try:
        # 1. Verify capture & replay on non-zero GPU (gpu:1).
        paddle.device.set_device("gpu:1")
        w1 = paddle.to_tensor([1.0, 2.0, 3.0], dtype="float32")
        w1.stop_gradient = False
        (w1[0:1] ** 2).sum().backward()
        w1.clear_gradient(set_to_zero=False)
        paddle.device.synchronize()

        g1 = paddle.device.cuda.graphs.CUDAGraph(
            place=paddle.CUDAPlace(1), mode="thread_local", keep_graph=True
        )
        g1.capture_begin()
        out1 = (w1[0:1] ** 2).sum()
        out1.backward(retain_graph=True)
        g1.capture_end()
        with paddle.no_grad():
            assert w1.grad is not None
            w1.grad.fill_(9999.0)
        g1.replay()
        paddle.device.synchronize()
        np.testing.assert_allclose(
            w1.grad.numpy(),
            np.array([2.0, 0.0, 0.0], dtype="float32"),
            rtol=0.0,
            atol=0.0,
        )
        g1.reset()

        # 2. Stress concurrent thread_local BeginCapture/EndCapture on gpu:0 while
        #    another thread runs sync-D2D kernels on gpu:1 (no SIGSEGV / hijack).
        paddle.device.set_device("gpu:1")
        b_other = paddle.to_tensor([2.0, 4.0, 6.0], dtype="float32")
        b_other.stop_gradient = False
        og_other = paddle.to_tensor([3.0], dtype="float32")
        _ = paddle.grad(b_other[0:1], b_other, grad_outputs=og_other)[0]
        paddle.device.synchronize(paddle.CUDAPlace(1))

        paddle.device.set_device("gpu:0")
        w_main = paddle.to_tensor([1.0, 2.0, 3.0], dtype="float32")
        w_main.stop_gradient = False
        (w_main[0:1] ** 2).sum().backward()
        w_main.clear_gradient(set_to_zero=False)
        paddle.device.synchronize(paddle.CUDAPlace(0))

        cudart = ctypes.CDLL(
            os.path.join(paddle.sysconfig.get_lib(), "libphi_gpu.so"),
            mode=os.RTLD_LAZY | os.RTLD_NOLOAD,
        )
        cudart.cudaSetDevice.argtypes = [ctypes.c_int]
        cudart.cudaSetDevice.restype = ctypes.c_int

        stop_event = threading.Event()
        worker_errors: list = []
        worker_iters = [0]

        def _worker():
            try:
                assert cudart.cudaSetDevice(1) == 0
                while not stop_event.is_set():
                    g_other = paddle.grad(
                        b_other[0:1], b_other, grad_outputs=og_other
                    )[0]
                    paddle.device.synchronize(paddle.CUDAPlace(1))
                    np.testing.assert_allclose(
                        g_other.numpy(),
                        np.array([3.0, 0.0, 0.0], dtype="float32"),
                        rtol=0.0,
                        atol=0.0,
                    )
                    worker_iters[0] += 1
            except BaseException as exc:  # noqa: BLE001
                worker_errors.append(exc)

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        try:
            for _ in range(30):
                w_main.clear_gradient(set_to_zero=False)
                graph = paddle.device.cuda.graphs.CUDAGraph(
                    place=paddle.CUDAPlace(0), mode="thread_local", keep_graph=True
                )
                graph.capture_begin()
                out = (w_main[0:1] ** 2).sum()
                out.backward(retain_graph=True)
                graph.capture_end()
                with paddle.no_grad():
                    assert w_main.grad is not None
                    w_main.grad.fill_(9999.0)
                graph.replay()
                paddle.device.synchronize(paddle.CUDAPlace(0))
                np.testing.assert_allclose(
                    w_main.grad.numpy(),
                    np.array([2.0, 0.0, 0.0], dtype="float32"),
                    rtol=0.0,
                    atol=0.0,
                )
                graph.reset()
        finally:
            stop_event.set()
            t.join(timeout=30)
            assert not t.is_alive(), "concurrent worker thread timed out"

        assert not worker_errors, f"worker thread failed: {worker_errors[0]!r}"
        assert worker_iters[0] > 0, "worker thread did not execute any iterations"
    finally:
        paddle.device.set_device(prev_device)


# ---------------------------------------------------------------------------
# CUDA Graph DistributionKernel RNG replay & F.dropout static-shape patches
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA required")
@pytest.mark.skipif(
    os.environ.get("PPSSCI_TEST_GPU_SHARED") == "1",
    reason="two xdist workers share this GPU; concurrent capture is unsafe",
)
@pytest.mark.parametrize("mode", ["thread_local", "relaxed"])
def test_cuda_graph_rng_patch_advances_eager_bit_exact(mode: str):
    """Multiple DistributionKernel RNG ops in a CUDA Graph advance in launch order bit-exact with eager."""
    assert paddle_patch.apply_cuda_graph_rng_patch() is False

    prev_device = paddle.device.get_device()
    paddle.device.set_device("gpu")
    try:
        x = paddle.ones([4, 3, 2, 2], dtype="float32")

        def _run_sequence(use_cg: bool):
            paddle.seed(1234)
            out_n = paddle.zeros([4, 2], dtype="float32")
            out_u = paddle.zeros([4, 1], dtype="float32")
            out_d1 = paddle.zeros_like(x)
            out_d2 = paddle.zeros_like(x)

            def _step():
                out_n.copy_(paddle.randn([4, 2]), blocking=False)
                out_u.copy_(paddle.rand([4, 1]), blocking=False)
                # Two identical-shape dropout2d calls verify launch-order preservation.
                out_d1.copy_(F.dropout2d(x, p=0.4, training=True), blocking=False)
                out_d2.copy_(F.dropout2d(x, p=0.4, training=True), blocking=False)

            results = []
            if not use_cg:
                for _ in range(5):
                    _step()
                    paddle.device.synchronize()
                    results.append(
                        (
                            out_n.numpy().copy(),
                            out_u.numpy().copy(),
                            out_d1.numpy().copy(),
                            out_d2.numpy().copy(),
                        )
                    )
            else:
                # Warmup step 1
                _step()
                paddle.device.synchronize()
                results.append(
                    (
                        out_n.numpy().copy(),
                        out_u.numpy().copy(),
                        out_d1.numpy().copy(),
                        out_d2.numpy().copy(),
                    )
                )
                # Capture step 2 and replay steps 2..5
                graph = paddle.device.cuda.graphs.CUDAGraph(mode=mode, keep_graph=True)
                graph.capture_begin()
                _step()
                graph.capture_end()
                for _ in range(4):
                    graph.replay()
                    paddle.device.synchronize()
                    results.append(
                        (
                            out_n.numpy().copy(),
                            out_u.numpy().copy(),
                            out_d1.numpy().copy(),
                            out_d2.numpy().copy(),
                        )
                    )
                graph.reset()
            return results

        eager_res = _run_sequence(False)
        cg_res = _run_sequence(True)
        for step_idx in range(5):
            for name, a, b in zip(
                ("randn", "rand", "dropout2d_1", "dropout2d_2"),
                eager_res[step_idx],
                cg_res[step_idx],
            ):
                np.testing.assert_allclose(
                    b,
                    a,
                    rtol=0.0,
                    atol=0.0,
                    err_msg=f"step {step_idx + 1} {name} mismatch (mode={mode})",
                )
            if step_idx > 0:
                assert not np.array_equal(cg_res[step_idx][0], cg_res[step_idx - 1][0])
                assert not np.array_equal(cg_res[step_idx][1], cg_res[step_idx - 1][1])
    finally:
        paddle.device.set_device(prev_device)


@pytest.mark.gpu
@pytest.mark.skipif(
    not (_HAS_CUDA and paddle.is_compiled_with_cinn()),
    reason="CUDA + CINN required",
)
@pytest.mark.skipif(
    os.environ.get("PPSSCI_TEST_GPU_SHARED") == "1",
    reason="two xdist workers share this GPU; concurrent capture is unsafe",
)
@pytest.mark.parametrize("mode", ["thread_local", "relaxed"])
def test_cuda_graph_rng_and_dropout_static_shape_under_cinn(mode: str):
    """CINN + CUDA Graph captures F.dropout2d without CUDA 906 and matches CINN-eager RNG bit-exact."""
    assert paddle_patch.apply_cuda_graph_rng_patch() is False
    assert paddle_patch.apply_dropout_static_shape_patch() is False

    prev_device = paddle.device.get_device()
    paddle.device.set_device("gpu")
    try:

        def _fn(x):
            return (
                F.dropout2d(x, p=0.3, training=True)
                + paddle.randn([4, 3, 2, 2])
                + paddle.rand([4, 1, 1, 1])
            )

        static_fn = paddle.jit.to_static(_fn, backend="CINN", full_graph=True)
        x = paddle.ones([4, 3, 2, 2], dtype="float32")

        paddle.seed(77)
        cinn_outs = [static_fn(x).numpy().copy() for _ in range(5)]

        paddle.seed(77)
        out = paddle.zeros_like(x)
        cg_outs = []
        # Warmup step 1
        out.copy_(static_fn(x), blocking=False)
        paddle.device.synchronize()
        cg_outs.append(out.numpy().copy())
        # Capture step 2 and replay steps 2..5
        graph = paddle.device.cuda.graphs.CUDAGraph(mode=mode, keep_graph=True)
        graph.capture_begin()
        out.copy_(static_fn(x), blocking=False)
        graph.capture_end()
        for _ in range(4):
            graph.replay()
            paddle.device.synchronize()
            cg_outs.append(out.numpy().copy())
        graph.reset()

        for step_idx in range(5):
            np.testing.assert_allclose(
                cg_outs[step_idx],
                cinn_outs[step_idx],
                rtol=0.0,
                atol=0.0,
                err_msg=f"CINN+CG RNG mismatch at step {step_idx + 1} (mode={mode})",
            )
            if step_idx > 0:
                assert not np.array_equal(cg_outs[step_idx], cg_outs[step_idx - 1])
    finally:
        paddle.device.set_device(prev_device)


@pytest.mark.gpu
@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA required")
@pytest.mark.skipif(
    os.environ.get("PPSSCI_TEST_GPU_SHARED") == "1",
    reason="two xdist workers share this GPU; concurrent capture is unsafe",
)
def test_cuda_graph_rng_aborted_capture_and_mixed_dropout_safety():
    """Discarded/empty captures do not pollute the next capture, and mixing F.dropout(axis=None) with randn stays safe."""
    assert paddle_patch.apply_cuda_graph_rng_patch() is False

    prev_device = paddle.device.get_device()
    paddle.device.set_device("gpu")
    try:
        # 1. Capture and discard a graph with DistributionKernel (no replay),
        #    plus an empty capture (0 nodes -> skips cudaGraphInstantiate), so
        #    freed CUDAGraph heap slots and pending epochs are exercised cleanly.
        discarded = paddle.device.cuda.graphs.CUDAGraph(
            mode="thread_local", keep_graph=True
        )
        discarded.capture_begin()
        _ = paddle.randn([8, 4])
        discarded.capture_end()
        discarded.reset()
        del discarded

        empty_g = paddle.device.cuda.graphs.CUDAGraph(
            mode="thread_local", keep_graph=True
        )
        empty_g.capture_begin()
        empty_g.capture_end()
        empty_g.reset()
        del empty_g

        # 2. Retry capture with the same seed and verify bit-exact parity with eager.
        def _run_retry(use_cg: bool):
            paddle.seed(909)
            out = paddle.zeros([8, 4], dtype="float32")
            res = []
            if not use_cg:
                for _ in range(4):
                    out.copy_(paddle.randn([8, 4]), blocking=False)
                    paddle.device.synchronize()
                    res.append(out.numpy().copy())
            else:
                out.copy_(paddle.randn([8, 4]), blocking=False)
                paddle.device.synchronize()
                res.append(out.numpy().copy())
                g = paddle.device.cuda.graphs.CUDAGraph(mode="thread_local", keep_graph=True)
                g.capture_begin()
                out.copy_(paddle.randn([8, 4]), blocking=False)
                g.capture_end()
                for _ in range(3):
                    g.replay()
                    paddle.device.synchronize()
                    res.append(out.numpy().copy())
                g.reset()
            return res

        for step_idx, (a, b) in enumerate(zip(_run_retry(False), _run_retry(True))):
            np.testing.assert_allclose(
                b, a, rtol=0.0, atol=0.0, err_msg=f"post-abort step {step_idx + 1}"
            )

        # 3. Mix F.dropout(axis=None) (CUDAGraphNodeLauncher) and paddle.randn
        #    (DistributionKernel) in one graph; both must advance every replay.
        x = paddle.ones([16, 16], dtype="float32")
        out_drop = paddle.zeros_like(x)
        out_norm = paddle.zeros([8, 4], dtype="float32")
        _ = F.dropout(x, p=0.5, training=True) + paddle.randn([16, 16])
        paddle.device.synchronize()

        g_mix = paddle.device.cuda.graphs.CUDAGraph(mode="thread_local", keep_graph=True)
        g_mix.capture_begin()
        out_drop.copy_(F.dropout(x, p=0.5, training=True), blocking=False)
        out_norm.copy_(paddle.randn([8, 4]), blocking=False)
        g_mix.capture_end()
        drop_seq, norm_seq = [], []
        for _ in range(3):
            g_mix.replay()
            paddle.device.synchronize()
            drop_seq.append(out_drop.numpy().copy())
            norm_seq.append(out_norm.numpy().copy())
        g_mix.reset()
        assert not np.array_equal(drop_seq[0], drop_seq[1])
        assert not np.array_equal(drop_seq[1], drop_seq[2])
        assert not np.array_equal(norm_seq[0], norm_seq[1])
        assert not np.array_equal(norm_seq[1], norm_seq[2])
    finally:
        paddle.device.set_device(prev_device)


@pytest.mark.gpu
@pytest.mark.skipif(
    not _HAS_CUDA or paddle.device.cuda.device_count() < 2,
    reason=">=2 CUDA GPUs required",
)
@pytest.mark.skipif(
    os.environ.get("PPSSCI_TEST_GPU_SHARED") == "1",
    reason="two xdist workers share this GPU; concurrent capture is unsafe",
)
def test_cuda_graph_rng_concurrent_other_gpu_isolation():
    """Non-capturing paddle.randn on gpu:1 during gpu:0 capture does not pollute gpu:0 hooks."""
    import ctypes
    import threading

    assert paddle_patch.apply_cuda_graph_rng_patch() is False

    prev_device = paddle.device.get_device()
    try:
        cudart = ctypes.CDLL(
            os.path.join(paddle.sysconfig.get_lib(), "libphi_gpu.so"),
            mode=os.RTLD_LAZY | os.RTLD_NOLOAD,
        )
        cudart.cudaSetDevice.argtypes = [ctypes.c_int]
        cudart.cudaSetDevice.restype = ctypes.c_int

        paddle.device.set_device("gpu:1")
        _ = paddle.randn([8, 4])
        paddle.device.synchronize(paddle.CUDAPlace(1))

        paddle.device.set_device("gpu:0")
        out0 = paddle.zeros([8, 4], dtype="float32")
        _ = paddle.randn([8, 4])
        paddle.device.synchronize(paddle.CUDAPlace(0))

        stop_event = threading.Event()
        worker_errors: list = []
        worker_iters = [0]

        def _worker():
            try:
                assert cudart.cudaSetDevice(1) == 0
                place1 = paddle.CUDAPlace(1)
                while not stop_event.is_set():
                    _ = paddle.randn([8, 4], device=place1)
                    paddle.device.synchronize(place1)
                    worker_iters[0] += 1
            except BaseException as exc:  # noqa: BLE001
                worker_errors.append(exc)

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        try:
            for _ in range(10):
                paddle.seed(555)
                out0.copy_(paddle.randn([8, 4]), blocking=False)
                paddle.device.synchronize(paddle.CUDAPlace(0))
                g = paddle.device.cuda.graphs.CUDAGraph(
                    place=paddle.CUDAPlace(0), mode="thread_local", keep_graph=True
                )
                g.capture_begin()
                out0.copy_(paddle.randn([8, 4]), blocking=False)
                g.capture_end()
                seq = []
                for _ in range(3):
                    g.replay()
                    paddle.device.synchronize(paddle.CUDAPlace(0))
                    seq.append(out0.numpy().copy())
                g.reset()

                paddle.seed(555)
                _ = paddle.randn([8, 4])
                for step_idx, got in enumerate(seq):
                    expected = paddle.randn([8, 4]).numpy()
                    np.testing.assert_allclose(
                        got,
                        expected,
                        rtol=0.0,
                        atol=0.0,
                        err_msg=f"gpu:0 replay {step_idx + 1} polluted by gpu:1",
                    )
        finally:
            stop_event.set()
            t.join(timeout=30)
            assert not t.is_alive(), "concurrent worker thread timed out"

        assert not worker_errors, f"worker thread failed: {worker_errors[0]!r}"
        assert worker_iters[0] > 0, "worker thread did not execute any iterations"
    finally:
        paddle.device.set_device(prev_device)


def test_dropout_static_shape_patch_static_and_dynamic_pir():
    """F.dropout(axis=...) omits pd_op.shape for static dims and handles dynamic dims and PIR edge cases."""
    assert paddle_patch.apply_dropout_static_shape_patch() is False

    # 1. Static-shape PIR program should not emit pd_op.shape for dropout2d.
    def _static_fn(x):
        return F.dropout2d(x, p=0.2, training=True)

    static_prog = paddle.jit.to_static(
        _static_fn,
        input_spec=[paddle.static.InputSpec(shape=[4, 3, 2, 2], dtype="float32")],
        full_graph=True,
    )
    concrete, _ = static_prog.get_concrete_program(
        paddle.static.InputSpec(shape=[4, 3, 2, 2], dtype="float32")
    )
    op_names = [op.name() for op in concrete.main_program.global_block().ops]
    assert "pd_op.shape" not in op_names
    assert "pd_op.shape64" not in op_names

    # 2. Mixed dynamic batch + static channel dim works across varying batch sizes.
    dyn_prog = paddle.jit.to_static(
        _static_fn,
        input_spec=[paddle.static.InputSpec(shape=[None, 3, 2, 2], dtype="float32")],
        full_graph=True,
    )
    for batch_size in (2, 5):
        y = dyn_prog(paddle.ones([batch_size, 3, 2, 2], dtype="float32"))
        assert list(y.shape) == [batch_size, 3, 2, 2]

    # 3. PIR edge-case guards: training=False, p=0.0, p=1.0, axis=0, input= alias,
    #    and mode="downscale_in_infer" all work under to_static.
    x = paddle.ones([2, 3, 2, 2], dtype="float32")

    @paddle.jit.to_static(full_graph=True)
    def _eval_fn(t):
        return F.dropout2d(t, p=0.2, training=False)

    @paddle.jit.to_static(full_graph=True)
    def _p0_fn(t):
        return F.dropout(input=t, p=0.0, axis=0, training=True)

    @paddle.jit.to_static(full_graph=True)
    def _p1_fn(t):
        return F.dropout(t, p=1.0, axis=[0, 1], training=True)

    @paddle.jit.to_static(full_graph=True)
    def _downscale_fn(t):
        return F.dropout(input=t, p=0.25, axis=0, training=True, mode="downscale_in_infer")

    np.testing.assert_allclose(_eval_fn(x).numpy(), x.numpy(), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(_p0_fn(x).numpy(), x.numpy(), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(
        _p1_fn(x).numpy(), np.zeros_like(x.numpy()), rtol=0.0, atol=0.0
    )
    y_down = _downscale_fn(x).numpy()
    assert set(np.unique(y_down).tolist()).issubset({0.0, 1.0})


def test_cinn_parallel_matmul_patch_env_override_and_sequential_matmul():
    """Disabling fuse_parallel_matmul_pass prevents cyclic PIR graphs on sequential matmuls."""
    assert paddle_patch.apply_cinn_parallel_matmul_patch() is False
    assert (
        paddle.get_flags(["FLAGS_enable_fuse_parallel_matmul_pass"])[
            "FLAGS_enable_fuse_parallel_matmul_pass"
        ]
        is False
    )

    # Explicit environment override must be respected.
    code = (
        "import paddle, ppsci; "
        "from ppsci.utils import paddle_patch; "
        "assert paddle.get_flags(['FLAGS_enable_fuse_parallel_matmul_pass'])"
        "['FLAGS_enable_fuse_parallel_matmul_pass'] is True; "
        "assert paddle_patch.apply_cinn_parallel_matmul_patch() is False"
    )
    proc = _run_python(
        code,
        {
            "FLAGS_enable_fuse_parallel_matmul_pass": "1",
            "CUDA_VISIBLE_DEVICES": "",
        },
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}"

    if not _HAS_CINN:
        return

    # Sequential shared-LHS matmul (e.g. TGCN multi-hop graph_conv) must not form a CINN cycle.
    with paddle.device.device_guard("gpu"):
        paddle.seed(7)
        adj = paddle.randn([12, 12], dtype="float32")
        w = paddle.create_parameter([3, 3, 1, 1], dtype="float32")
        x_eager = paddle.randn([2, 1, 12, 4], dtype="float32")
        x_cinn = x_eager.clone().detach()
        x_eager.stop_gradient = False
        x_cinn.stop_gradient = False

        def _seq_matmul(inp):
            y1 = paddle.matmul(adj, inp)
            y2 = paddle.matmul(adj, y1)
            h = paddle.concat([inp, y1, y2], axis=1)
            return F.conv2d(h, w).mean()

        loss_eager = _seq_matmul(x_eager)
        loss_eager.backward()
        grad_x_eager = x_eager.grad.numpy().copy()
        grad_w_eager = w.grad.numpy().copy()
        w.clear_grad()

        cinn_fn = paddle.jit.to_static(_seq_matmul, full_graph=True, backend="CINN")
        loss_cinn = cinn_fn(x_cinn)
        loss_cinn.backward()
        # FP32 fused CINN reduction on loss differs by ~1 ULP (~1.2e-7) vs eager.
        np.testing.assert_allclose(
            loss_cinn.numpy(), loss_eager.numpy(), rtol=1e-6, atol=1e-7
        )
        np.testing.assert_allclose(
            x_cinn.grad.numpy(), grad_x_eager, rtol=0.0, atol=0.0
        )
        np.testing.assert_allclose(
            w.grad.numpy(), grad_w_eager, rtol=0.0, atol=0.0
        )
