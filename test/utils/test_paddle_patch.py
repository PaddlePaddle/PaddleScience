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
    assert paddle_patch.apply_square_pow_patch() is False
    assert paddle_patch.apply_mse_loss_patch() is False
    assert paddle_patch.apply_all_paddle_patches(verbose=False) == []

    reloaded = importlib.reload(paddle_patch)
    assert reloaded.apply_silu_double_grad_patch() is False
    assert reloaded.apply_cinn_cpu_kernel_patch() is False
    assert reloaded.apply_square_pow_patch() is False
    assert reloaded.apply_mse_loss_patch() is False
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
    expected_so_count = 2 if paddle.is_compiled_with_cinn() else 1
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

    @paddle.jit.to_static(backend="CINN", full_graph=True)
    def zero_input_bool():
        return paddle.logical_not(paddle.full([1], False, dtype="bool"))

    @paddle.jit.to_static(backend="CINN", full_graph=True)
    def zero_input_float():
        return paddle.scale(paddle.full([1, 1], 1.0, dtype="float32"), 2.0)

    with paddle.device.device_guard("gpu"):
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
