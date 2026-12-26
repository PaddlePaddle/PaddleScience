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

"""Real-valued PIR/Eager prim autodiff and forward decomposition patches."""

from __future__ import annotations

import functools
import math
from typing import Any
from typing import Callable
from typing import List
from typing import Optional
from typing import Set

from ppsci.utils.paddle_patch._core import _empty_vjp_res
from ppsci.utils.paddle_patch._core import _fallback_non_prim_vjp
from ppsci.utils.paddle_patch._core import _get_const_full_scalar
from ppsci.utils.paddle_patch._core import _get_state
from ppsci.utils.paddle_patch._core import _get_static_int_array
from ppsci.utils.paddle_patch._core import _has_dynamic_shape
from ppsci.utils.paddle_patch._core import _install_fwd_decomp_dispatcher
from ppsci.utils.paddle_patch._core import _install_vjp_dispatcher
from ppsci.utils.paddle_patch._core import _is_bwd_op_skipped
from ppsci.utils.paddle_patch._core import _is_complex_dtype
from ppsci.utils.paddle_patch._core import _is_half_dtype
from ppsci.utils.paddle_patch._core import _paddle_mods
from ppsci.utils.paddle_patch._core import _patch_symbol
from ppsci.utils.paddle_patch._core import _pir_cast_to_input_dtype
from ppsci.utils.paddle_patch._core import _pir_full_with_same_shape
from ppsci.utils.paddle_patch._core import _pir_insert_unit_dim
from ppsci.utils.paddle_patch._core import _pir_promote_to_dtype
from ppsci.utils.paddle_patch._core import _pir_slice_1d

# ---------------------------------------------------------------------------
# silu_grad patch (PIR + Eager prim)
# ---------------------------------------------------------------------------


def _pir_silu_vjp(
    op: Any,
    inputs: Any,
    outputs: Any,
    out_grads: Any,
    stop_gradients: Any,
) -> Optional[List[List[Any]]]:
    if _is_bwd_op_skipped("silu_grad"):
        return None
    paddle, _, _, _ = _paddle_mods()
    res = _empty_vjp_res(stop_gradients)
    if not stop_gradients[0][0]:
        x = inputs[0][0]
        out_grad = out_grads[0][0]
        orig_dtype = x.dtype
        need_cast = _is_half_dtype(paddle, orig_dtype)
        x_mt = paddle._C_ops.cast(x, paddle.float32) if need_cast else x
        out_grad_mt = (
            paddle._C_ops.cast(out_grad, paddle.float32) if need_cast else out_grad
        )
        one = paddle.full([], 1.0, dtype=x_mt.dtype)
        sig = paddle._C_ops.sigmoid(x_mt)
        dx = out_grad_mt * (sig * (one + x_mt * (one - sig)))
        res[0][0] = paddle._C_ops.cast(dx, orig_dtype) if need_cast else dx
    return res


def apply_silu_grad_patch() -> bool:
    """Patch silu_grad numerical stability & op-order issues (PIR & Eager prim).

    Fixes:
    - PIR VJP: rewrites out_grad * sigmoid(x) * (1 + x - out) to
      right-associated out_grad * (sig * (1 + x * (1 - sig))) with math-type
      scalar 1.0, avoiding catastrophic cancellation and removing out
      dependency in higher-order derivatives.
    - Eager prim: replaces _C_ops.silu with x * sigmoid(x) (in FP32 for
      FP16/BF16) when Eager prim is enabled, eliminating exp(-x) overflow
      NaN and 2nd-derivative sign flip at x <= -88. Zero overhead when Eager
      prim is off.
    """
    paddle, F, _, core = _paddle_mods()
    state = _get_state()
    if "silu_grad" in state["applied"]:
        return False

    _install_vjp_dispatcher()
    state["vjp_handlers"]["pd_op.silu"] = _pir_silu_vjp

    def _wrap_silu(orig_silu: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(orig_silu)
        def _patched_silu(*args: Any, **kwargs: Any) -> Any:
            if (
                paddle.in_dynamic_mode()
                and core._is_eager_prim_enabled()
                and "out" not in kwargs
            ):
                x = args[0] if len(args) == 1 else kwargs.get("x", kwargs.get("input"))
                if x is not None and len(args) <= 1:
                    orig_dtype = x.dtype
                    if _is_half_dtype(paddle, orig_dtype):
                        x_mt = paddle._C_ops.cast(x, paddle.float32)
                        return paddle._C_ops.cast(x_mt * F.sigmoid(x_mt), orig_dtype)
                    return x * F.sigmoid(x)
            return orig_silu(*args, **kwargs)

        return _patched_silu

    _patch_symbol(paddle._C_ops, "silu", _wrap_silu, "silu_grad")
    state["applied"].add("silu_grad")
    return True


# ---------------------------------------------------------------------------
# p_norm forward decomp & p_norm_grad patch (PIR + Eager prim)
# ---------------------------------------------------------------------------


def _pir_p_norm_fwd_decomp(
    block: Any,
    op: Any,
    src_vars: Any,
    removed_op_ids: Optional[Set[int]] = None,
) -> Any:
    paddle, _, pir, core = _paddle_mods()
    attrs = op.attrs()
    porder = float(attrs["porder"])
    if not math.isinf(porder):
        return src_vars
    x = op.operand_source(0)
    if (not core._enable_prim_dynamic_shape()) and _has_dynamic_shape(x.shape):
        return src_vars

    pir.set_insertion_point(op)
    axis = int(attrs["axis"])
    keepdim = bool(attrs["keepdim"])
    asvector = bool(attrs["asvector"])
    orig_dtype = x.dtype
    need_cast = _is_half_dtype(paddle, orig_dtype)
    x_tmp = paddle._C_ops.cast(x, paddle.float32) if need_cast else x
    reduce_axis = [] if asvector else [axis]

    x_abs = paddle._C_ops.abs(x_tmp)
    if porder > 0:
        out = paddle._C_ops.max(x_abs, reduce_axis, keepdim)
    else:
        out = paddle._C_ops.min(x_abs, reduce_axis, keepdim)
    if need_cast:
        out = paddle._C_ops.cast(out, orig_dtype)

    orig_out = op.result(0)
    src_vars = [out if v.is_same(orig_out) else v for v in src_vars]
    orig_out.replace_all_uses_with(out)
    block.remove_op(op)
    return src_vars


def _pir_p_norm_vjp(
    op: Any,
    inputs: Any,
    outputs: Any,
    out_grads: Any,
    stop_gradients: Any,
) -> Optional[List[List[Any]]]:
    if _is_bwd_op_skipped("p_norm_grad"):
        return None
    attrs = op.attrs()
    porder = float(attrs["porder"])
    axis = int(attrs["axis"])
    keepdim = bool(attrs["keepdim"])
    asvector = bool(attrs["asvector"])

    # Only intercept the buggy cases (p == 2.0, and p == +-inf with asvector).
    if porder != 2.0 and not (math.isinf(porder) and asvector):
        return None

    res = _empty_vjp_res(stop_gradients)
    if stop_gradients[0][0]:
        return res

    paddle, _, _, _ = _paddle_mods()
    x = inputs[0][0]
    out = outputs[0][0]
    out_grad = out_grads[0][0]
    x_rank = len(x.shape)
    if axis < 0:
        axis += x_rank

    if porder == 2.0:
        orig_dtype = x.dtype
        need_cast = _is_half_dtype(paddle, orig_dtype)
        x_mt = paddle._C_ops.cast(x, paddle.float32) if need_cast else x
        out_mt = paddle._C_ops.cast(out, paddle.float32) if need_cast else out
        out_grad_mt = (
            paddle._C_ops.cast(out_grad, paddle.float32) if need_cast else out_grad
        )
        zero_out = _pir_full_with_same_shape(paddle, out_mt, 0.0, out_mt.dtype)
        zero_mask = paddle._C_ops.equal(out_mt, zero_out)
        safe_out = out_mt + paddle._C_ops.cast(zero_mask, out_mt.dtype)
        scale_v = paddle._C_ops.where(zero_mask, zero_out, out_grad_mt / safe_out)
        if not keepdim and not asvector and x_rank > 0:
            scale_v = _pir_insert_unit_dim(paddle, scale_v, axis)
        dx = x_mt * scale_v
        res[0][0] = paddle._C_ops.cast(dx, orig_dtype) if need_cast else dx
        return res

    # porder == +-inf with asvector == True
    expand_out = out
    expand_out_grad = out_grad
    if not keepdim and x_rank > 0:
        unit_shape = [1] * x_rank
        expand_out = paddle._C_ops.reshape(out, unit_shape)
        expand_out_grad = paddle._C_ops.reshape(out_grad, unit_shape)
    x_abs = paddle._C_ops.abs(x)
    mask = paddle._C_ops.cast(
        paddle._C_ops.bitwise_or(
            paddle._C_ops.equal(x_abs, expand_out), paddle._C_ops.isnan(x_abs)
        ),
        expand_out.dtype,
    )
    x_sign = paddle._C_ops.sign(x)
    tie_count = paddle._C_ops.sum(mask, [], expand_out_grad.dtype, True)
    res[0][0] = x_sign * ((expand_out_grad / tie_count) * mask)
    return res


def _make_safe_eager_p_norm_layer(paddle: Any, orig_p_norm: Callable[..., Any]) -> Any:
    from paddle.autograd import PyLayer

    class _SafeEagerPNorm(PyLayer):
        @staticmethod
        def forward(
            ctx: Any,
            x: Any,
            porder: float,
            axis: int,
            epsilon: float,
            keepdim: bool,
            asvector: bool,
        ) -> Any:
            out = orig_p_norm(x, porder, axis, epsilon, keepdim, asvector)
            ctx.save_for_backward(x, out)
            ctx.porder = float(porder)
            ctx.axis = int(axis)
            ctx.keepdim = bool(keepdim)
            ctx.asvector = bool(asvector)
            return out

        @staticmethod
        def backward(ctx: Any, out_grad: Any) -> Any:
            x, out = ctx.saved_tensor()
            porder = ctx.porder
            axis = ctx.axis + x.ndim if ctx.axis < 0 else ctx.axis
            keepdim = ctx.keepdim
            asvector = ctx.asvector

            if porder == 0.0:
                return paddle.zeros_like(x)

            if porder == 2.0:
                orig_dtype = x.dtype
                need_cast = _is_half_dtype(paddle, orig_dtype)
                x_mt = x.astype("float32") if need_cast else x
                out_mt = out.astype("float32") if need_cast else out
                out_grad_mt = out_grad.astype("float32") if need_cast else out_grad
                zero_s = paddle.full([], 0.0, dtype=out_mt.dtype)
                one_s = paddle.full([], 1.0, dtype=out_mt.dtype)
                zero_mask = paddle.equal(out_mt, zero_s)
                safe_out = paddle.where(zero_mask, one_s, out_mt)
                scale_v = paddle.where(zero_mask, zero_s, out_grad_mt / safe_out)
                if not keepdim and not asvector and x.ndim > 0:
                    expand_shape = list(scale_v.shape)
                    expand_shape.insert(axis, 1)
                    scale_v = paddle.reshape(scale_v, expand_shape)
                dx = x_mt * scale_v
                return dx.astype(orig_dtype) if need_cast else dx

            expand_out = out
            expand_out_grad = out_grad
            if not keepdim and x.ndim > 0:
                if asvector:
                    expand_shape = [1] * x.ndim
                else:
                    expand_shape = list(out_grad.shape)
                    expand_shape.insert(axis, 1)
                expand_out = paddle.reshape(out, expand_shape)
                expand_out_grad = paddle.reshape(out_grad, expand_shape)

            if porder == 1.0:
                return paddle.sign(x) * expand_out_grad
            if math.isinf(porder):
                x_abs = paddle.abs(x)
                mask = paddle.bitwise_or(
                    paddle.equal(x_abs, expand_out), paddle.isnan(x_abs)
                ).astype(expand_out.dtype)
                reduce_axis = [] if asvector else [axis]
                tie_count = paddle.sum(
                    mask, axis=reduce_axis, dtype=expand_out_grad.dtype, keepdim=True
                )
                return paddle.sign(x) * ((expand_out_grad / tie_count) * mask)
            x_abs = paddle.abs(x)
            x_sign = paddle.sign(x)
            if porder < 1.0:
                return (
                    x_sign
                    * paddle.pow(x_abs, porder - 1.0)
                    * expand_out_grad
                    * paddle.pow(expand_out, 1.0 - porder)
                )
            zero_s = paddle.full([], 0.0, dtype=expand_out.dtype)
            one_s = paddle.full([], 1.0, dtype=expand_out.dtype)
            zero_mask = paddle.equal(expand_out, zero_s)
            safe_out = paddle.where(zero_mask, one_s, expand_out)
            ratio = paddle.where(zero_mask, zero_s, x_abs / safe_out)
            return expand_out_grad * x_sign * paddle.pow(ratio, porder - 1.0)

    return _SafeEagerPNorm


def apply_p_norm_patch() -> bool:
    """Patch p_norm forward decomp and p_norm_grad bugs (PIR & Eager prim).

    Fixes:
    - PIR forward decomp: applies max/min to abs(x) instead of raw x for
      p == +-inf.
    - PIR VJP & Eager prim: eliminates 0/0 -> NaN in higher-order backward
      for p == 2.0 (with FP32 promotion for FP16/BF16 and single reshape on
      reduced scale_v), fixes asvector=True out-of-bounds shape insert in
      Eager prim, and reduces all axes for +-inf ties when asvector=True.
    """
    paddle, _, _, core = _paddle_mods()
    state = _get_state()
    if "p_norm" in state["applied"]:
        return False

    _install_fwd_decomp_dispatcher()
    state["fwd_decomp_handlers"]["pd_op.p_norm"] = _pir_p_norm_fwd_decomp

    _install_vjp_dispatcher()
    state["vjp_handlers"]["pd_op.p_norm"] = _pir_p_norm_vjp

    def _wrap_p_norm(orig_p_norm: Callable[..., Any]) -> Callable[..., Any]:
        safe_layer = _make_safe_eager_p_norm_layer(paddle, orig_p_norm)

        @functools.wraps(orig_p_norm)
        def _patched_p_norm(*args: Any, **kwargs: Any) -> Any:
            if (
                paddle.in_dynamic_mode()
                and core._is_eager_prim_enabled()
                and "out" not in kwargs
            ):
                x = args[0] if len(args) > 0 else kwargs.get("x")
                porder = args[1] if len(args) > 1 else kwargs.get("porder", 2.0)
                axis = args[2] if len(args) > 2 else kwargs.get("axis", -1)
                epsilon = args[3] if len(args) > 3 else kwargs.get("epsilon", 1e-12)
                keepdim = args[4] if len(args) > 4 else kwargs.get("keepdim", False)
                asvector = args[5] if len(args) > 5 else kwargs.get("asvector", False)
                if x is not None and (float(porder) == 2.0 or bool(asvector)):
                    return safe_layer.apply(x, porder, axis, epsilon, keepdim, asvector)
            return orig_p_norm(*args, **kwargs)

        return _patched_p_norm

    _patch_symbol(paddle._C_ops, "p_norm", _wrap_p_norm, "p_norm")
    state["applied"].add("p_norm")
    return True


# ---------------------------------------------------------------------------
# sum_grad patch (PIR + Eager prim)
# ---------------------------------------------------------------------------


def _pir_sum_vjp(
    op: Any,
    inputs: Any,
    outputs: Any,
    out_grads: Any,
    stop_gradients: Any,
) -> Optional[List[List[Any]]]:
    if _is_bwd_op_skipped("sum_grad"):
        return None
    axis_vals = _get_static_int_array(inputs[1][0])
    if axis_vals is None:
        return None

    res = _empty_vjp_res(stop_gradients)
    if stop_gradients[0][0]:
        return res

    paddle, _, _, _ = _paddle_mods()
    x = inputs[0][0]
    out_grad = out_grads[0][0]
    keepdim = bool(op.attrs()["keepdim"])
    x_shape = list(x.shape)
    x_rank = len(x_shape)

    if x_rank == 0:
        res[0][0] = paddle._C_ops.assign(out_grad)
        return res

    axis_size = len(axis_vals)
    reduce_all = axis_size == 0 or axis_size == x_rank
    is_dynamic = _has_dynamic_shape(x_shape)

    if x_rank == 1 or reduce_all or keepdim:
        target_shape = paddle._C_ops.shape64(x) if is_dynamic else x_shape
        res[0][0] = paddle._C_ops.expand(out_grad, target_shape)
        return res

    norm_axes = sorted(a + x_rank if a < 0 else a for a in axis_vals)
    if is_dynamic:
        x_shape_t = paddle._C_ops.shape64(x)
        out_grad_shape_t = paddle._C_ops.shape64(out_grad)
        ones = paddle.full([1], 1, dtype="int64")
        total_rank = len(out_grad.shape) + len(norm_axes)
        parts = []
        j = 0
        k = 0
        for i in range(total_rank):
            if j < len(norm_axes) and norm_axes[j] == i:
                parts.append(ones)
                j += 1
            else:
                parts.append(_pir_slice_1d(paddle, out_grad_shape_t, k, k + 1))
                k += 1
        reshaped = paddle._C_ops.reshape(out_grad, paddle._C_ops.concat(parts, 0))
        res[0][0] = paddle._C_ops.expand(reshaped, x_shape_t)
    else:
        out_shape = list(out_grad.shape)
        for a in norm_axes:
            out_shape.insert(a, 1)
        reshaped = paddle._C_ops.reshape(out_grad, out_shape)
        res[0][0] = paddle._C_ops.expand(reshaped, x_shape)
    return res


def apply_sum_grad_patch() -> bool:
    """Patch sum_grad edge cases & redundant reshape (PIR & Eager prim).

    Fixes:
    - PIR VJP: guards 0-D inputs, sorts unsorted multi-axis indices (e.g.
      axis=[2, 0]) in dynamic shape mode, and skips redundant reshape when
      reduce_all || keepdim.
    - Eager prim: guards 0-D inputs and pre-sorts multi-axis indices on
      _C_ops.sum when Eager prim is enabled.
    """
    paddle, _, _, core = _paddle_mods()
    state = _get_state()
    if "sum_grad" in state["applied"]:
        return False

    _install_vjp_dispatcher()
    state["vjp_handlers"]["pd_op.sum"] = _pir_sum_vjp

    def _wrap_sum(orig_sum: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(orig_sum)
        def _patched_sum(*args: Any, **kwargs: Any) -> Any:
            if (
                paddle.in_dynamic_mode()
                and core._is_eager_prim_enabled()
                and "out" not in kwargs
            ):
                x = args[0] if len(args) > 0 else kwargs.get("x", kwargs.get("input"))
                if x is not None:
                    if x.ndim == 0:
                        dtype = args[2] if len(args) > 2 else kwargs.get("dtype")
                        if dtype is not None and dtype != x.dtype:
                            return paddle._C_ops.cast(x, dtype)
                        return paddle._C_ops.assign(x)
                    if len(args) > 1 and isinstance(args[1], (list, tuple)):
                        ax = args[1]
                        if len(ax) > 1 and all(isinstance(a, int) for a in ax):
                            args = (
                                args[0],
                                sorted(a + x.ndim if a < 0 else a for a in ax),
                                *args[2:],
                            )
                    else:
                        for key in ("axis", "dim"):
                            ax = kwargs.get(key)
                            if (
                                isinstance(ax, (list, tuple))
                                and len(ax) > 1
                                and all(isinstance(a, int) for a in ax)
                            ):
                                kwargs = dict(kwargs)
                                kwargs[key] = sorted(
                                    a + x.ndim if a < 0 else a for a in ax
                                )
                                break
            return orig_sum(*args, **kwargs)

        return _patched_sum

    _patch_symbol(paddle._C_ops, "sum", _wrap_sum, "sum_grad")
    state["applied"].add("sum_grad")
    return True


# ---------------------------------------------------------------------------
# reduce_as_grad patch (PIR)
# ---------------------------------------------------------------------------


def _pir_reduce_as_vjp(
    op: Any,
    inputs: Any,
    outputs: Any,
    out_grads: Any,
    stop_gradients: Any,
) -> Optional[List[List[Any]]]:
    if _is_bwd_op_skipped("reduce_as_grad"):
        return None
    res = _empty_vjp_res(stop_gradients)
    if stop_gradients[0][0]:
        return res

    paddle, _, _, _ = _paddle_mods()
    x = inputs[0][0]
    out_grad = out_grads[0][0]
    x_shape = list(x.shape)
    if _has_dynamic_shape(x_shape):
        res[0][0] = paddle._C_ops.expand(out_grad, paddle._C_ops.shape64(x))
    elif x_shape == list(out_grad.shape):
        res[0][0] = paddle._C_ops.assign(out_grad)
    else:
        res[0][0] = paddle._C_ops.expand(out_grad, x_shape)
    return res


def apply_reduce_as_grad_patch() -> bool:
    """Patch reduce_as_grad static-shape rank-mismatch bug (PIR).

    Fixes:
    - PIR VJP: replaces the broken get_unsqueeze_dims + reshape branch on
      rank-reducing targets with direct assign (when shapes match) or expand
      to x.shape.
    """
    state = _get_state()
    if "reduce_as_grad" in state["applied"]:
        return False

    _install_vjp_dispatcher()
    state["vjp_handlers"]["pd_op.reduce_as"] = _pir_reduce_as_vjp
    state["applied"].add("reduce_as_grad")
    return True


# ---------------------------------------------------------------------------
# matmul_grad & 1-D transpose patch (PIR + Eager)
# ---------------------------------------------------------------------------


def _pir_matmul_vjp_core(
    paddle: Any,
    orig_matmul: Callable[..., Any],
    op: Any,
    inputs: Any,
    outputs: Any,
    out_grads: Any,
    stop_gradients: Any,
    conjugate: bool = False,
) -> Optional[List[List[Any]]]:
    if _is_bwd_op_skipped("matmul_grad"):
        return None
    res = _empty_vjp_res(stop_gradients)
    need_x = not stop_gradients[0][0]
    need_y = not stop_gradients[1][0]
    if not need_x and not need_y:
        return res

    x_orig = inputs[0][0]
    y_orig = inputs[1][0]
    out_grad = out_grads[0][0]
    x = _pir_promote_to_dtype(paddle, x_orig, out_grad.dtype) if conjugate else x_orig
    y = _pir_promote_to_dtype(paddle, y_orig, out_grad.dtype) if conjugate else y_orig
    attrs = op.attrs()
    transpose_x = bool(attrs["transpose_x"])
    transpose_y = bool(attrs["transpose_y"])

    x_rank = len(x.shape)
    y_rank = len(y.shape)
    out_grad_rank = len(out_grad.shape)

    if x_rank == 1 and y_rank == 1:
        if need_x:
            y_bwd = paddle._C_ops.conj(y) if conjugate else y
            dx = out_grad * y_bwd
            res[0][0] = (
                _pir_cast_to_input_dtype(paddle, dx, x_orig.dtype) if conjugate else dx
            )
        if need_y:
            x_bwd = paddle._C_ops.conj(x) if conjugate else x
            dy = out_grad * x_bwd
            res[1][0] = (
                _pir_cast_to_input_dtype(paddle, dy, y_orig.dtype) if conjugate else dy
            )
        return res

    unsq_out_grad = out_grad
    temp_x = x
    temp_y = y
    if x_rank == 1:
        transpose_x = False
        temp_x = paddle._C_ops.unsqueeze(x, [0])
        unsq_out_grad = paddle._C_ops.unsqueeze(out_grad, [out_grad_rank - 1])
    elif y_rank == 1:
        transpose_y = False
        temp_y = paddle._C_ops.unsqueeze(y, [1])
        unsq_out_grad = paddle._C_ops.unsqueeze(out_grad, [out_grad_rank])

    if need_x:
        y_bwd = paddle._C_ops.conj(temp_y) if conjugate else temp_y
        if not transpose_x and not transpose_y:
            dx = orig_matmul(unsq_out_grad, y_bwd, False, True)
        elif transpose_x and not transpose_y:
            dx = orig_matmul(y_bwd, unsq_out_grad, False, True)
        elif not transpose_x and transpose_y:
            dx = orig_matmul(unsq_out_grad, y_bwd, False, False)
        else:
            dx = orig_matmul(y_bwd, unsq_out_grad, True, True)
        if y_rank > 2 and (
            _has_dynamic_shape(temp_x.shape)
            or _has_dynamic_shape(dx.shape)
            or list(dx.shape) != list(temp_x.shape)
        ):
            dx = paddle._C_ops.reduce_as(dx, temp_x)
        if x_rank == 1:
            dx = paddle._C_ops.squeeze(dx, [0])
        res[0][0] = (
            _pir_cast_to_input_dtype(paddle, dx, x_orig.dtype) if conjugate else dx
        )

    if need_y:
        x_bwd = paddle._C_ops.conj(temp_x) if conjugate else temp_x
        # Flatten batched [B..., K] @ [K, N] into 2-D [-1, K]^T @ [-1, N] so we
        # avoid materializing a [B..., K, N] intermediate before reduce_as (OOM).
        can_flatten_batch = (
            x_rank > 2
            and len(temp_y.shape) == 2
            and not transpose_x
            and temp_x.shape[-1] > 0
            and unsq_out_grad.shape[-1] > 0
            and list(temp_x.shape[:-1]) == list(unsq_out_grad.shape[:-1])
            and all(d != 0 for d in temp_x.shape[:-1])
        )
        if can_flatten_batch:
            x_2d = paddle._C_ops.reshape(x_bwd, [-1, temp_x.shape[-1]])
            og_2d = paddle._C_ops.reshape(unsq_out_grad, [-1, unsq_out_grad.shape[-1]])
            if not transpose_y:
                dy = orig_matmul(x_2d, og_2d, True, False)
            else:
                dy = orig_matmul(og_2d, x_2d, True, False)
        else:
            if not transpose_x and not transpose_y:
                dy = orig_matmul(x_bwd, unsq_out_grad, True, False)
            elif transpose_x and not transpose_y:
                dy = orig_matmul(x_bwd, unsq_out_grad, False, False)
            elif not transpose_x and transpose_y:
                dy = orig_matmul(unsq_out_grad, x_bwd, True, False)
            else:
                dy = orig_matmul(unsq_out_grad, x_bwd, True, True)
            if x_rank > 2 and (
                _has_dynamic_shape(temp_y.shape)
                or _has_dynamic_shape(dy.shape)
                or list(dy.shape) != list(temp_y.shape)
            ):
                dy = paddle._C_ops.reduce_as(dy, temp_y)
        if y_rank == 1:
            dy = paddle._C_ops.squeeze(dy, [1])
        res[1][0] = (
            _pir_cast_to_input_dtype(paddle, dy, y_orig.dtype) if conjugate else dy
        )

    return res


def _make_pir_matmul_vjp(
    paddle: Any, orig_matmul: Callable[..., Any]
) -> Callable[..., Any]:
    def _pir_matmul_vjp(
        op: Any,
        inputs: Any,
        outputs: Any,
        out_grads: Any,
        stop_gradients: Any,
    ) -> Optional[List[List[Any]]]:
        return _pir_matmul_vjp_core(
            paddle, orig_matmul, op, inputs, outputs, out_grads, stop_gradients
        )

    return _pir_matmul_vjp


def apply_matmul_grad_patch() -> bool:
    """Patch matmul_grad 1-D transpose/shape bugs & op counts (PIR & Eager).

    Fixes:
    - PIR VJP (when matmul_grad is not in the skip blacklist): clears
      transpose_x/transpose_y on 1-D inputs, fixes 1-D unsqueeze/squeeze axes
      and dynamic-shape 1-D handling, adds 1D x 1D elementwise fast path, and
      guards reduce_as by batch rank.
    - Eager (_C_ops.matmul): clears transpose_x/transpose_y when x.ndim < 2 /
      y.ndim < 2, avoiding 1-D bugs in C++ MatmulGradKernel and
      MatmulDoubleGradKernel.
    """
    paddle, _, _, _ = _paddle_mods()
    state = _get_state()
    if "matmul_grad" in state["applied"]:
        return False

    def _wrap_matmul(orig_matmul: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(orig_matmul)
        def _patched_matmul(*args: Any, **kwargs: Any) -> Any:
            if paddle.in_dynamic_mode():
                x = args[0] if len(args) > 0 else kwargs.get("x", kwargs.get("input"))
                y = args[1] if len(args) > 1 else kwargs.get("y", kwargs.get("other"))
                if x is not None and y is not None:
                    args_list: Optional[List[Any]] = None
                    if len(args) > 2 and args[2] and x.ndim < 2:
                        args_list = list(args)
                        args_list[2] = False
                    elif kwargs.get("transpose_x") and x.ndim < 2:
                        kwargs = dict(kwargs)
                        kwargs["transpose_x"] = False
                    if len(args) > 3 and args[3] and y.ndim < 2:
                        if args_list is None:
                            args_list = list(args)
                        args_list[3] = False
                    elif kwargs.get("transpose_y") and y.ndim < 2:
                        kwargs = dict(kwargs)
                        kwargs["transpose_y"] = False
                    if args_list is not None:
                        args = tuple(args_list)
            return orig_matmul(*args, **kwargs)

        return _patched_matmul

    orig_matmul, _ = _patch_symbol(paddle._C_ops, "matmul", _wrap_matmul, "matmul_grad")
    _install_vjp_dispatcher()
    state["vjp_handlers"]["pd_op.matmul"] = _make_pir_matmul_vjp(paddle, orig_matmul)
    state["applied"].add("matmul_grad")
    return True


# ---------------------------------------------------------------------------
# slice_grad patch (PIR)
# ---------------------------------------------------------------------------


def _pir_slice_vjp(
    op: Any,
    inputs: Any,
    outputs: Any,
    out_grads: Any,
    stop_gradients: Any,
) -> Optional[List[List[Any]]]:
    if _is_bwd_op_skipped("slice_grad"):
        return None
    starts = _get_static_int_array(inputs[1][0])
    ends = _get_static_int_array(inputs[2][0])
    if starts is None or ends is None:
        return None

    res = _empty_vjp_res(stop_gradients)
    if stop_gradients[0][0]:
        return res

    paddle, _, _, _ = _paddle_mods()
    inp = inputs[0][0]
    out_grad = out_grads[0][0]
    attrs = op.attrs()
    axes = [int(a) for a in attrs["axes"]]
    decrease_axis = [int(a) for a in attrs["decrease_axis"]]

    in_dims = list(inp.shape)
    out_dims = list(out_grad.shape)
    rank = len(in_dims)
    decrease_size = len(decrease_axis)
    origin_out_shape: List[int] = []

    if decrease_size > 0:
        if decrease_size == rank:
            origin_out_shape = [1] * rank
            out_dims = list(origin_out_shape)
        else:
            origin_out_shape = [-1] * (len(out_dims) + decrease_size)
            for d_axis in decrease_axis:
                origin_out_shape[d_axis] = 1
            idx = 0
            for i in range(len(origin_out_shape)):
                if origin_out_shape[i] == -1:
                    origin_out_shape[i] = out_dims[idx]
                    idx += 1
            out_dims = list(origin_out_shape)

    # Empty slice (out_dims[i] == 0): return all-zero grad of input shape.
    if any(d == 0 for d in out_dims):
        res[0][0] = _pir_full_with_same_shape(paddle, inp, 0.0, out_grad.dtype)
        return res

    # If any sliced axis has dynamic size, fall back to native pd_op.slice_grad.
    for axis in axes:
        if in_dims[axis] < 0 or out_dims[axis] < 0:
            return _fallback_non_prim_vjp(
                op, inputs, outputs, out_grads, stop_gradients
            )

    offsets = [0] * rank
    for axis, s in zip(axes, starts):
        start = s + in_dims[axis] if s < 0 else s
        start = max(0, min(start, in_dims[axis]))
        offsets[axis] = start

    paddings: List[int] = []
    all_zero_pad = True
    for i in range(rank):
        paddings.append(offsets[i])
        if in_dims[i] >= 0 and out_dims[i] >= 0:
            right_pad = max(in_dims[i] - out_dims[i] - offsets[i], 0)
        else:
            right_pad = 0
        paddings.append(right_pad)
        if offsets[i] != 0 or right_pad != 0:
            all_zero_pad = False

    reshape_out_grad = out_grad
    if decrease_size > 0:
        if _has_dynamic_shape(origin_out_shape):
            reshape_out_grad = paddle._C_ops.unsqueeze(out_grad, sorted(decrease_axis))
        else:
            reshape_out_grad = paddle._C_ops.reshape(out_grad, origin_out_shape)

    if all_zero_pad:
        res[0][0] = (
            paddle._C_ops.assign(out_grad) if decrease_size == 0 else reshape_out_grad
        )
        return res

    if len(axes) == 1:
        axis = axes[0]
        concat_tensors = []
        if _has_dynamic_shape(in_dims):
            in_shape_t = paddle._C_ops.shape64(inp)
            left_prefix = (
                _pir_slice_1d(paddle, in_shape_t, 0, axis) if axis > 0 else None
            )
            right_suffix = (
                _pir_slice_1d(paddle, in_shape_t, axis + 1, rank)
                if axis + 1 < rank
                else None
            )

            def _make_pad_tensor(pad_len: int) -> Any:
                pad_dim = paddle.full([1], pad_len, dtype="int64")
                if axis == 0 and rank == 1:
                    pad_shape = pad_dim
                else:
                    parts = []
                    if left_prefix is not None:
                        parts.append(left_prefix)
                    parts.append(pad_dim)
                    if right_suffix is not None:
                        parts.append(right_suffix)
                    pad_shape = paddle._C_ops.concat(parts, 0)
                return paddle.full(pad_shape, 0.0, dtype=out_grad.dtype)

            if paddings[2 * axis] != 0:
                concat_tensors.append(_make_pad_tensor(paddings[2 * axis]))
            concat_tensors.append(reshape_out_grad)
            if paddings[2 * axis + 1] != 0:
                concat_tensors.append(_make_pad_tensor(paddings[2 * axis + 1]))
        else:
            if paddings[2 * axis] != 0:
                left_shape = list(in_dims)
                left_shape[axis] = paddings[2 * axis]
                concat_tensors.append(
                    paddle.full(left_shape, 0.0, dtype=out_grad.dtype)
                )
            concat_tensors.append(reshape_out_grad)
            if paddings[2 * axis + 1] != 0:
                right_shape = list(in_dims)
                right_shape[axis] = paddings[2 * axis + 1]
                concat_tensors.append(
                    paddle.full(right_shape, 0.0, dtype=out_grad.dtype)
                )
        res[0][0] = paddle._C_ops.concat(concat_tensors, axis)
    else:
        res[0][0] = paddle._C_ops.pad(reshape_out_grad, paddings, 0.0)
    return res


def apply_slice_grad_patch() -> bool:
    """Patch slice_grad 0-D, empty-slice & dynamic-shape bugs (PIR).

    Fixes:
    - PIR VJP: preserves actual 0-D out_grad values instead of overwriting
      with constant 1, handles empty slices (out_dims == 0 / start > dim),
      adds dynamic-shape support (falling back to native pd_op.slice_grad
      when slicing a dynamic axis), and skips all-zero padding.
    """
    state = _get_state()
    if "slice_grad" in state["applied"]:
        return False

    _install_vjp_dispatcher()
    state["vjp_handlers"]["pd_op.slice"] = _pir_slice_vjp
    state["applied"].add("slice_grad")
    return True


# ---------------------------------------------------------------------------
# square / pow / elementwise_pow patch (PIR / CINN)
# ---------------------------------------------------------------------------


def _pir_square_fwd_decomp(
    block: Any,
    op: Any,
    src_vars: Any,
    removed_op_ids: Optional[Set[int]] = None,
) -> Any:
    paddle, _, pir, core = _paddle_mods()
    x = op.operand_source(0)
    if (not core._enable_prim_dynamic_shape()) and _has_dynamic_shape(x.shape):
        return src_vars

    pir.set_insertion_point(op)
    orig_dtype = x.dtype
    need_cast = _is_half_dtype(paddle, orig_dtype)
    x_cast = paddle._C_ops.cast(x, paddle.float32) if need_cast else x
    out = paddle._C_ops.multiply(x_cast, x_cast)
    if need_cast:
        out = paddle._C_ops.cast(out, orig_dtype)

    orig_out = op.result(0)
    src_vars = [out if v.is_same(orig_out) else v for v in src_vars]
    orig_out.replace_all_uses_with(out)
    block.remove_op(op)
    return src_vars


def _pir_mul_double(
    paddle: Any, out_grad: Any, x: Any, reduce_to_x: bool = False
) -> Any:
    """Compute (out_grad * x) + (out_grad * x), upcasting FP16/BF16 to FP32."""
    orig_dtype = x.dtype
    need_cast = _is_half_dtype(paddle, orig_dtype)
    x_mt = paddle._C_ops.cast(x, paddle.float32) if need_cast else x
    og_mt = paddle._C_ops.cast(out_grad, paddle.float32) if need_cast else out_grad
    prod = paddle._C_ops.multiply(og_mt, x_mt)
    dx = paddle._C_ops.add(prod, prod)
    if reduce_to_x:
        dx = paddle._C_ops.reduce_as(dx, x)
    return paddle._C_ops.cast(dx, orig_dtype) if need_cast else dx


def _pir_square_vjp(
    op: Any,
    inputs: Any,
    outputs: Any,
    out_grads: Any,
    stop_gradients: Any,
) -> Optional[List[List[Any]]]:
    if _is_bwd_op_skipped("square_grad"):
        return None
    paddle, _, _, _ = _paddle_mods()
    x = inputs[0][0]
    if _is_complex_dtype(paddle, x.dtype):
        return None

    res = _empty_vjp_res(stop_gradients)
    if stop_gradients[0][0]:
        return res

    res[0][0] = _pir_mul_double(paddle, out_grads[0][0], x)
    return res


def _pir_pow_vjp(
    op: Any,
    inputs: Any,
    outputs: Any,
    out_grads: Any,
    stop_gradients: Any,
) -> Optional[List[List[Any]]]:
    if _is_bwd_op_skipped("pow_grad"):
        return None
    y_val = float(op.attrs()["y"])
    if y_val not in (0.0, 2.0):
        return None

    paddle, _, _, _ = _paddle_mods()
    x = inputs[0][0]
    if _is_complex_dtype(paddle, x.dtype):
        return None

    res = _empty_vjp_res(stop_gradients)
    if stop_gradients[0][0]:
        return res

    if y_val == 2.0:
        res[0][0] = _pir_mul_double(paddle, out_grads[0][0], x)
    else:
        res[0][0] = _pir_full_with_same_shape(paddle, x, 0.0, x.dtype)
    return res


def _pir_elementwise_pow_vjp(
    op: Any,
    inputs: Any,
    outputs: Any,
    out_grads: Any,
    stop_gradients: Any,
) -> Optional[List[List[Any]]]:
    if _is_bwd_op_skipped("elementwise_pow_grad"):
        return None
    if not stop_gradients[1][0]:
        return None

    y_val = _get_const_full_scalar(inputs[1][0])
    if y_val not in (0.0, 1.0, 2.0):
        return None

    paddle, _, _, _ = _paddle_mods()
    x = inputs[0][0]
    if _is_complex_dtype(paddle, x.dtype):
        return None

    res = _empty_vjp_res(stop_gradients)
    if stop_gradients[0][0]:
        return res

    out_grad = out_grads[0][0]
    if y_val == 0.0:
        res[0][0] = _pir_full_with_same_shape(paddle, x, 0.0, x.dtype)
        return res

    need_reduce = (
        _has_dynamic_shape(out_grad.shape)
        or _has_dynamic_shape(x.shape)
        or list(out_grad.shape) != list(x.shape)
    )
    if y_val == 2.0:
        res[0][0] = _pir_mul_double(paddle, out_grad, x, reduce_to_x=need_reduce)
    else:
        res[0][0] = paddle._C_ops.reduce_as(out_grad, x) if need_reduce else out_grad
    return res


def apply_square_pow_patch() -> bool:
    """Patch PIR square decomp and pow/elementwise_pow VJP for CINN.

    Fixes:
    - PIR forward decomp (pd_op.square): replaces elementwise_pow(x_cast, 2)
      with multiply(x_cast, x_cast) while keeping FP32 promotion for FP16/BF16.
      Avoids CINN emitting cinn_nvgpu_pow(..., 1.0) in backward, which caused
      FP64 ULP precision loss, 3.5x-6.25x SASS bloat, and early (2 * x)
      overflow / 0 * inf NaN when |x| > MAX / 2.
    - PIR VJP (pd_op.square, pd_op.pow, pd_op.elementwise_pow): computes
      y == 2 gradients as (out_grad * x) + (out_grad * x) with FP32 upcasting
      for FP16/BF16, and simplifies y == 0 (and elementwise_pow y == 1)
      directly without emitting pow(x, 1) or pow(x, -1).
    """
    state = _get_state()
    if "square_pow" in state["applied"]:
        return False

    _install_fwd_decomp_dispatcher()
    _install_vjp_dispatcher()
    state["fwd_decomp_handlers"]["pd_op.square"] = _pir_square_fwd_decomp
    state["vjp_handlers"]["pd_op.square"] = _pir_square_vjp
    state["vjp_handlers"]["pd_op.pow"] = _pir_pow_vjp
    state["vjp_handlers"]["pd_op.elementwise_pow"] = _pir_elementwise_pow_vjp
    state["applied"].add("square_pow")
    return True
