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

"""Python-layer Paddle API and CINN flag patches."""

from __future__ import annotations

import functools
import os
from typing import Any
from typing import Callable
from typing import List
from typing import Optional

from ppsci.utils.paddle_patch._core import _get_state
from ppsci.utils.paddle_patch._core import _paddle_mods
from ppsci.utils.paddle_patch._core import _patch_symbol

# ---------------------------------------------------------------------------
# linear_v2_double_grad patch (Eager)
# ---------------------------------------------------------------------------


def apply_linear_double_grad_patch() -> bool:
    """Patch Eager linear_v2_double_grad & no_need_buffer bugs.

    Fixes:
    - Eager (_C_ops.linear_v2): decomposes linear_v2 into matmul + add in
      dynamic mode, bypassing C++ linear_v2_double_grad (which implicitly
      converted Tensor* grad_out_grad to bool when adding grad_bias_grad) and
      the erroneous no_need_buffer: input declaration in backward.yaml.
      Transparent no-op in PIR/to_static mode.
    """
    paddle, _, _, _ = _paddle_mods()
    state = _get_state()
    if "linear_double_grad" in state["applied"]:
        return False

    def _wrap_linear_v2(orig_linear_v2: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(orig_linear_v2)
        def _patched_linear_v2(*args: Any, **kwargs: Any) -> Any:
            if paddle.in_dynamic_mode() and "out" not in kwargs:
                x = args[0] if len(args) > 0 else kwargs.get("input", kwargs.get("x"))
                weight = args[1] if len(args) > 1 else kwargs.get("weight")
                bias = args[2] if len(args) > 2 else kwargs.get("bias")
                transpose_weight = (
                    args[3] if len(args) > 3 else kwargs.get("transpose_weight", False)
                )
                if x is not None and weight is not None and bias is not None:
                    out = paddle._C_ops.matmul(x, weight, False, bool(transpose_weight))
                    return paddle._C_ops.add(out, bias)
            return orig_linear_v2(*args, **kwargs)

        return _patched_linear_v2

    _patch_symbol(paddle._C_ops, "linear_v2", _wrap_linear_v2, "linear_double_grad")
    state["applied"].add("linear_double_grad")
    return True


# ---------------------------------------------------------------------------
# F.mse_loss & nn.MSELoss static/PIR dtype patch
# ---------------------------------------------------------------------------


def apply_mse_loss_patch() -> bool:
    """Patch F.mse_loss and nn.MSELoss to allow FP16/BF16 in static/PIR mode.

    Fixes:
    - Upstream F.mse_loss and nn.MSELoss.forward enforce
      ['float32', 'float64'] when not in_dynamic_mode(), raising TypeError
      under to_static/CINN with FP16/BF16 or AMP O1/O2 inputs.
    """
    paddle, F, _, _ = _paddle_mods()
    state = _get_state()
    if "mse_loss" in state["applied"]:
        return False

    from paddle.base.data_feeder import check_variable_and_dtype
    from paddle.framework import in_dynamic_mode
    from paddle.utils.decorator_utils import legacy_reduction_decorator

    allowed_dtypes = ["float16", "uint16", "float32", "float64"]

    def _compute_mse(
        input: Any,
        label: Any,
        reduction: str,
        op_name: str,
        name: Optional[str] = None,
    ) -> Any:
        if not in_dynamic_mode():
            check_variable_and_dtype(input, "input", allowed_dtypes, op_name)
            check_variable_and_dtype(label, "label", allowed_dtypes, op_name)
        sq = paddle.square(
            paddle.subtract(input, label),
            name=name if reduction == "none" else None,
        )
        if reduction == "none":
            return sq
        if reduction == "mean":
            return paddle.mean(sq, name=name)
        return paddle.sum(sq, name=name)

    def _wrap_mse_loss(orig: Callable[..., Any]) -> Callable[..., Any]:
        @legacy_reduction_decorator(
            overload_args_list=[
                "input",
                "target",
                "size_average",
                "reduce",
                "reduction",
            ],
            alias_mapping={"target": "label"},
        )
        def mse_loss(
            input: Any,
            label: Any,
            reduction: str = "mean",
            name: Optional[str] = None,
        ) -> Any:
            if reduction not in ("sum", "mean", "none"):
                raise ValueError(
                    "'reduction' in 'mse_loss' should be 'sum', 'mean' or 'none', "
                    f"but received {reduction}."
                )
            return _compute_mse(input, label, reduction, "mse_loss", name=name)

        for attr in ("__name__", "__qualname__", "__module__", "__doc__"):
            val = getattr(orig, attr, None)
            if val is not None:
                setattr(mse_loss, attr, val)
        return mse_loss

    def _wrap_mse_loss_layer_forward(
        orig: Callable[..., Any],
    ) -> Callable[..., Any]:
        @functools.wraps(orig)
        def _patched_forward(self: Any, input: Any, label: Any) -> Any:
            return _compute_mse(input, label, self.reduction, "MSELoss")

        return _patched_forward

    _patch_symbol(F, "mse_loss", _wrap_mse_loss, "mse_loss")
    _patch_symbol(
        paddle.nn.MSELoss, "forward", _wrap_mse_loss_layer_forward, "mse_loss"
    )
    state["applied"].add("mse_loss")
    return True


# ---------------------------------------------------------------------------
# F.dropout / dropout1d / dropout2d / dropout3d static-shape patch
# ---------------------------------------------------------------------------


def apply_dropout_static_shape_patch() -> bool:
    """Patch F.dropout(axis=...) to preserve static mask dimensions in PIR mode.

    Fixes:
    - Upstream `paddle.nn.functional.common.dropout` (used by `dropout1d`,
      `dropout2d`, and `dropout3d`) builds `mask_shape[i] = paddle.shape(x)[i]`
      whenever `not in_dynamic_mode()`, even when `x.shape[i]` is a statically
      known non-negative int.
    - Passing GPU shape tensors into `paddle.uniform(mask_shape, ...)` forces
      `UniformKernel` to copy the IntArray D2H synchronously on legacy stream 0
      (`GpuMemcpySync`), failing CUDA Graph capture under `to_static`/`CINN`
      with `CUDA error(906)`.
    - Using static ints for statically known axes and falling back to
      `paddle.shape(x)[i]` only for dynamic (`< 0`) axes avoids the D2H sync
      while keeping identical mask semantics.
    """
    paddle, _, pir, _ = _paddle_mods()
    state = _get_state()
    if "dropout_static_shape" in state["applied"]:
        return False

    from paddle.base.data_feeder import check_variable_and_dtype
    from paddle.base.framework import Variable
    from paddle.framework import in_dynamic_mode
    from paddle.nn.functional import common as F_common
    from paddle.utils.decorator_utils import param_one_alias

    def _wrap_dropout(orig_dropout: Callable[..., Any]) -> Callable[..., Any]:
        @param_one_alias(["x", "input"])
        def _patched_dropout(
            x: Any,
            p: Any = 0.5,
            axis: Any = None,
            training: bool = True,
            inplace: bool = False,
            mode: str = "upscale_in_train",
            name: Optional[str] = None,
        ) -> Any:
            valid_static_dropout_nd = (
                not in_dynamic_mode()
                and axis is not None
                and training
                and not inplace
                and hasattr(x, "shape")
                and isinstance(p, (float, int, Variable, pir.Value))
                and not (isinstance(p, (int, float)) and (p <= 0 or p >= 1))
                and mode in ("downscale_in_infer", "upscale_in_train")
                and isinstance(axis, (int, list, tuple))
            )
            if valid_static_dropout_nd:
                input_shape = x.shape
                drop_axes = [axis] if isinstance(axis, int) else list(axis)
                valid_static_dropout_nd = (
                    len(drop_axes) > 0
                    and min(drop_axes) >= 0
                    and max(drop_axes) < len(input_shape)
                    and len(drop_axes) <= len(input_shape)
                )
            if not valid_static_dropout_nd:
                return orig_dropout(
                    x,
                    p=p,
                    axis=axis,
                    training=training,
                    inplace=inplace,
                    mode=mode,
                    name=name,
                )

            check_variable_and_dtype(
                x, "x", ["float16", "uint16", "float32", "float64"], "dropout"
            )
            dtype = x.dtype
            keep_prob = 1 - p
            scale_input = (
                paddle.scale(x, scale=1 / keep_prob)
                if mode == "upscale_in_train"
                else x
            )
            input_shape_tensor = None
            mask_shape: List[Any] = [1] * len(input_shape)
            for i in drop_axes:
                if isinstance(input_shape[i], int) and input_shape[i] >= 0:
                    mask_shape[i] = input_shape[i]
                else:
                    if input_shape_tensor is None:
                        input_shape_tensor = paddle.shape(x)
                    mask_shape[i] = input_shape_tensor[i]

            random_tensor = paddle.uniform(
                mask_shape, dtype="float32", min=0.0, max=1.0
            )
            p_tensor = paddle.full(shape=[1], fill_value=p, dtype="float32")
            keep_mask = paddle.greater_equal(random_tensor, p_tensor)
            scale_input = paddle.cast(scale_input, dtype)
            keep_mask = paddle.cast(keep_mask, dtype)
            return paddle.multiply(scale_input, keep_mask, name=name)

        for attr in ("__name__", "__qualname__", "__module__", "__doc__"):
            val = getattr(orig_dropout, attr, None)
            if val is not None:
                setattr(_patched_dropout, attr, val)
        return _patched_dropout

    _patch_symbol(F_common, "dropout", _wrap_dropout, "dropout_static_shape")
    state["applied"].add("dropout_static_shape")
    return True


# ---------------------------------------------------------------------------
# CINN fuse_parallel_matmul_pass flag patch
# ---------------------------------------------------------------------------


def apply_cinn_parallel_matmul_patch() -> bool:
    """Disable upstream CINN `fuse_parallel_matmul_pass` which can form cycles.

    Upstream `MergeParallelMatmulPattern` / `MergeParallelLinearPattern`
    (`paddle/cinn/hlir/dialect/operator/transforms/fuse_parallel_matmul_pass.cc`)
    merges all `pd_op.matmul` / `pd_op.fused_gemm_epilogue` ops sharing
    `operand_source(0)` without checking data dependencies between them.
    Sequential applications of the same matrix (e.g. `y = A @ x; z = A @ y`
    in multi-hop GNNs like TGCN) are rewritten into a cyclic
    `concat -> matmul -> slice -> concat` graph, failing `SubgraphDetector`
    with `PreconditionNotMet: Circles detected in subgraphs` and aborting in
    `pir::Program::~Program()`.

    Returns:
        bool: True if the flag was newly disabled, False if already applied,
            explicitly set via environment variable, or unavailable.
    """
    state = _get_state()
    if "cinn_parallel_matmul" in state["applied"]:
        return False

    flag_name = "FLAGS_enable_fuse_parallel_matmul_pass"
    if flag_name in os.environ:
        return False

    import paddle

    try:
        flags = paddle.get_flags([flag_name])
    except ValueError:
        return False

    if not flags[flag_name]:
        state["applied"].add("cinn_parallel_matmul")
        return False

    paddle.set_flags({flag_name: False})
    state["applied"].add("cinn_parallel_matmul")
    return True
