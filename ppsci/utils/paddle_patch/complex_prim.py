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

"""Complex PIR prim VJP and forward decomposition patches (Wirtinger calculus)."""

from __future__ import annotations

import math
from typing import Any
from typing import Callable
from typing import List
from typing import Optional
from typing import Set
from typing import Tuple

from ppsci.utils.paddle_patch._core import _complex_to_real_dtype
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
from ppsci.utils.paddle_patch._core import _paddle_mods
from ppsci.utils.paddle_patch._core import _pir_cast_to_input_dtype
from ppsci.utils.paddle_patch._core import _pir_full_with_same_shape
from ppsci.utils.paddle_patch._core import _pir_insert_unit_dim
from ppsci.utils.paddle_patch._core import _pir_promote_to_dtype
from ppsci.utils.paddle_patch._core import _pir_slice_1d
from ppsci.utils.paddle_patch.pir_prim import _pir_matmul_vjp_core

# ---------------------------------------------------------------------------
# Complex PIR prim VJP & forward decomposition patch (Wirtinger calculus)
# ---------------------------------------------------------------------------


def _pir_reduce_as_if_needed(paddle: Any, val: Any, target: Any) -> Any:
    if (
        _has_dynamic_shape(val.shape)
        or _has_dynamic_shape(target.shape)
        or list(val.shape) != list(target.shape)
    ):
        return paddle._C_ops.reduce_as(val, target)
    return val


def _pir_replace_op_result(block: Any, op: Any, out: Any, src_vars: Any) -> Any:
    orig_out = op.result(0)
    src_vars = [out if v.is_same(orig_out) else v for v in src_vars]
    orig_out.replace_all_uses_with(out)
    block.remove_op(op)
    return src_vars


def _pir_expand_to_like(paddle: Any, val: Any, ref: Any) -> Any:
    if (
        _has_dynamic_shape(val.shape)
        or _has_dynamic_shape(ref.shape)
        or list(val.shape) != list(ref.shape)
    ):
        target = (
            paddle._C_ops.shape64(ref)
            if _has_dynamic_shape(ref.shape)
            else list(ref.shape)
        )
        return paddle._C_ops.expand(val, target)
    return val


def _pir_complex_unit_dir(paddle: Any, x: Any) -> Tuple[Any, Any, Any, Any, Any]:
    """Return (|x|, |x| == 0, safe |x|, x / |x| with 0 at origin, zero_c)."""
    r = paddle._C_ops.abs(x)
    zero_r = _pir_full_with_same_shape(paddle, r, 0.0, r.dtype)
    one_r = _pir_full_with_same_shape(paddle, r, 1.0, r.dtype)
    zero_mask = paddle._C_ops.equal(r, zero_r)
    safe_r = paddle._C_ops.where(zero_mask, one_r, r)
    zero_c = _pir_full_with_same_shape(paddle, x, 0.0, x.dtype)
    u = paddle._C_ops.where(zero_mask, zero_c, x / paddle._C_ops.cast(safe_r, x.dtype))
    return r, zero_mask, safe_r, u, zero_c


def _pir_complex_divide_vjp(
    op: Any, inputs: Any, outputs: Any, out_grads: Any, stop_gradients: Any
) -> Optional[List[List[Any]]]:
    if _is_bwd_op_skipped("divide_grad"):
        return None
    res = _empty_vjp_res(stop_gradients)
    need_x = not stop_gradients[0][0]
    need_y = not stop_gradients[1][0]
    if not need_x and not need_y:
        return res
    paddle, _, _, _ = _paddle_mods()
    x, y = inputs[0][0], inputs[1][0]
    out_val = outputs[0][0]
    og = out_grads[0][0]
    y_c = _pir_promote_to_dtype(paddle, y, og.dtype)
    if need_x:
        dx = _pir_reduce_as_if_needed(paddle, og / paddle._C_ops.conj(y_c), x)
        res[0][0] = _pir_cast_to_input_dtype(paddle, dx, x.dtype)
    if need_y:
        # Use out = x / y so both out-of-place divide and in-place divide_ stay exact.
        dy = _pir_reduce_as_if_needed(
            paddle, (-og) * paddle._C_ops.conj(out_val / y_c), y
        )
        res[1][0] = _pir_cast_to_input_dtype(paddle, dy, y.dtype)
    return res


def _pir_complex_multiply_vjp(
    op: Any, inputs: Any, outputs: Any, out_grads: Any, stop_gradients: Any
) -> Optional[List[List[Any]]]:
    if _is_bwd_op_skipped("multiply_grad"):
        return None
    res = _empty_vjp_res(stop_gradients)
    need_x = not stop_gradients[0][0]
    need_y = not stop_gradients[1][0]
    if not need_x and not need_y:
        return res
    paddle, _, _, _ = _paddle_mods()
    x, y = inputs[0][0], inputs[1][0]
    og = out_grads[0][0]
    x_c = _pir_promote_to_dtype(paddle, x, og.dtype)
    y_c = _pir_promote_to_dtype(paddle, y, og.dtype)
    if need_x:
        dx = _pir_reduce_as_if_needed(paddle, og * paddle._C_ops.conj(y_c), x)
        res[0][0] = _pir_cast_to_input_dtype(paddle, dx, x.dtype)
    if need_y:
        dy = _pir_reduce_as_if_needed(paddle, og * paddle._C_ops.conj(x_c), y)
        res[1][0] = _pir_cast_to_input_dtype(paddle, dy, y.dtype)
    return res


def _pir_complex_elementwise_pow_vjp(
    op: Any, inputs: Any, outputs: Any, out_grads: Any, stop_gradients: Any
) -> Optional[List[List[Any]]]:
    if _is_bwd_op_skipped("elementwise_pow_grad"):
        return None
    res = _empty_vjp_res(stop_gradients)
    need_x = not stop_gradients[0][0]
    need_y = not stop_gradients[1][0]
    if not need_x and not need_y:
        return res
    paddle, _, _, _ = _paddle_mods()
    x, y = inputs[0][0], inputs[1][0]
    out_val = outputs[0][0]
    og = out_grads[0][0]
    x_c = _pir_expand_to_like(
        paddle, _pir_promote_to_dtype(paddle, x, og.dtype), out_val
    )
    y_c = _pir_expand_to_like(
        paddle, _pir_promote_to_dtype(paddle, y, og.dtype), out_val
    )
    zero_c = _pir_full_with_same_shape(paddle, out_val, 0.0, og.dtype)
    one_c = _pir_full_with_same_shape(paddle, out_val, 1.0, og.dtype)
    x_is_zero = paddle._C_ops.equal(x_c, zero_c)
    if need_x:
        y_is_zero = paddle._C_ops.equal(y_c, zero_c)
        y_is_one = paddle._C_ops.equal(y_c, one_c)
        # Complex 0**0 and 0**(-1) produce NaN in elementwise_pow; mask x at
        # y == 0 or (x == 0 & y == 1) before forming y * x^(y - 1).
        safe_x_dx = paddle._C_ops.where(
            paddle._C_ops.bitwise_and(
                x_is_zero, paddle._C_ops.bitwise_or(y_is_zero, y_is_one)
            ),
            one_c,
            x_c,
        )
        dx_raw = paddle._C_ops.where(
            y_is_zero,
            zero_c,
            og
            * paddle._C_ops.conj(
                y_c * paddle._C_ops.elementwise_pow(safe_x_dx, y_c - one_c)
            ),
        )
        dx = _pir_reduce_as_if_needed(paddle, dx_raw, x)
        res[0][0] = _pir_cast_to_input_dtype(paddle, dx, x.dtype)
    if need_y:
        safe_x_dy = paddle._C_ops.where(x_is_zero, one_c, x_c)
        dy_raw = paddle._C_ops.where(
            x_is_zero,
            zero_c,
            og * paddle._C_ops.conj(paddle._C_ops.log(safe_x_dy) * out_val),
        )
        dy = _pir_reduce_as_if_needed(paddle, dy_raw, y)
        res[1][0] = _pir_cast_to_input_dtype(paddle, dy, y.dtype)
    return res


def _pir_complex_pow_vjp(
    op: Any, inputs: Any, outputs: Any, out_grads: Any, stop_gradients: Any
) -> Optional[List[List[Any]]]:
    if _is_bwd_op_skipped("pow_grad"):
        return None
    res = _empty_vjp_res(stop_gradients)
    if stop_gradients[0][0]:
        return res
    paddle, _, _, _ = _paddle_mods()
    x = inputs[0][0]
    og = out_grads[0][0]
    y_val = float(op.attrs()["y"])
    if y_val == 0.0:
        res[0][0] = _pir_full_with_same_shape(paddle, x, 0.0, x.dtype)
    elif y_val == 1.0:
        res[0][0] = paddle._C_ops.assign(og)
    elif y_val == 2.0:
        p = og * paddle._C_ops.conj(x)
        res[0][0] = p + p
    else:
        y_scalar = paddle.full([], y_val, dtype=x.dtype)
        res[0][0] = og * (
            y_scalar * paddle._C_ops.conj(paddle._C_ops.pow(x, y_val - 1.0))
        )
    return res


def _pir_complex_matmul_vjp(
    op: Any, inputs: Any, outputs: Any, out_grads: Any, stop_gradients: Any
) -> Optional[List[List[Any]]]:
    paddle, _, _, _ = _paddle_mods()
    return _pir_matmul_vjp_core(
        paddle,
        paddle._C_ops.matmul,
        op,
        inputs,
        outputs,
        out_grads,
        stop_gradients,
        conjugate=True,
    )


def _pir_complex_dot_vjp(
    op: Any, inputs: Any, outputs: Any, out_grads: Any, stop_gradients: Any
) -> Optional[List[List[Any]]]:
    if _is_bwd_op_skipped("dot_grad"):
        return None
    res = _empty_vjp_res(stop_gradients)
    need_x = not stop_gradients[0][0]
    need_y = not stop_gradients[1][0]
    if not need_x and not need_y:
        return res
    paddle, _, _, _ = _paddle_mods()
    x, y = inputs[0][0], inputs[1][0]
    og = out_grads[0][0]
    x_c = _pir_promote_to_dtype(paddle, x, og.dtype)
    y_c = _pir_promote_to_dtype(paddle, y, og.dtype)
    og_b = (
        _pir_insert_unit_dim(paddle, og, len(og.shape))
        if len(og.shape) < len(x_c.shape)
        else og
    )
    if need_x:
        res[0][0] = _pir_cast_to_input_dtype(
            paddle, og_b * paddle._C_ops.conj(y_c), x.dtype
        )
    if need_y:
        res[1][0] = _pir_cast_to_input_dtype(
            paddle, og_b * paddle._C_ops.conj(x_c), y.dtype
        )
    return res


def _pir_complex_cumprod_vjp(
    op: Any, inputs: Any, outputs: Any, out_grads: Any, stop_gradients: Any
) -> Optional[List[List[Any]]]:
    if _is_bwd_op_skipped("cumprod_grad"):
        return None
    res = _empty_vjp_res(stop_gradients)
    if stop_gradients[0][0]:
        return res
    paddle, _, _, _ = _paddle_mods()
    x = inputs[0][0]
    out = outputs[0][0]
    og = out_grads[0][0]
    attrs = op.attrs()
    dim = int(attrs["dim"])
    exclusive = bool(attrs["exclusive"])
    reverse = bool(attrs["reverse"])
    real_dtype = _complex_to_real_dtype(paddle, x.dtype)

    x_c = paddle._C_ops.conj(x)
    out_c = paddle._C_ops.conj(out)
    zero_c = _pir_full_with_same_shape(paddle, x, 0.0, x.dtype)
    one_c = _pir_full_with_same_shape(paddle, x, 1.0, x.dtype)
    one_r = paddle.full([], 1.0, dtype=real_dtype)
    two_r = paddle.full([], 2.0, dtype=real_dtype)

    is_zero = paddle._C_ops.equal(x, zero_c)
    zero_f = paddle._C_ops.cast(is_zero, real_dtype)
    zero_cs_excl = paddle._C_ops.cumsum(zero_f, dim, False, True, reverse)
    is_first_zero = paddle._C_ops.equal(zero_cs_excl * two_r + zero_f, one_r)

    def _cumsum_compat(val: Any) -> Any:
        # Express exclusive cumsum as inclusive cumsum minus self so PIR's
        # InplacePass cannot alias input/output on CPU cumsum_(exclusive=True).
        if exclusive:
            return paddle._C_ops.cumsum(val, dim, False, False, not reverse) - val
        return paddle._C_ops.cumsum(val, dim, False, False, not reverse)

    common_dx = _cumsum_compat(out_c * og)
    replace_one = paddle._C_ops.where(is_zero, one_c, x_c)
    replace_first_one = paddle._C_ops.where(is_first_zero, one_c, x_c)
    cumprod_recompute = paddle._C_ops.cumprod(
        replace_first_one, dim, exclusive, reverse
    )
    zeros_dx = _cumsum_compat(cumprod_recompute * og)
    res[0][0] = paddle._C_ops.where(is_first_zero, zeros_dx, common_dx) / replace_one
    return res


def _pir_complex_prod_vjp(
    op: Any, inputs: Any, outputs: Any, out_grads: Any, stop_gradients: Any
) -> Optional[List[List[Any]]]:
    if _is_bwd_op_skipped("prod_grad"):
        return None
    axis_vals = _get_static_int_array(inputs[1][0])
    if axis_vals is None:
        return None
    res = _empty_vjp_res(stop_gradients)
    if stop_gradients[0][0]:
        return res
    paddle, _, _, _ = _paddle_mods()
    x = inputs[0][0]
    og = out_grads[0][0]
    attrs = op.attrs()
    keepdim = bool(attrs["keepdim"])
    x_rank = len(x.shape)
    if x_rank == 0:
        res[0][0] = paddle._C_ops.assign(og)
        return res

    x_c = paddle._C_ops.conj(x)
    norm_axes = sorted({a + x_rank if a < 0 else a for a in axis_vals})
    reduce_all = (
        bool(attrs["reduce_all"]) or len(norm_axes) == 0 or len(norm_axes) == x_rank
    )
    if keepdim or x_rank == 1:
        og_view = og
    elif reduce_all:
        og_view = paddle._C_ops.reshape(og, [1] * x_rank)
    else:
        og_view = paddle._C_ops.unsqueeze(og, norm_axes)

    is_dynamic = _has_dynamic_shape(x.shape)
    if reduce_all:
        x_flat = paddle._C_ops.reshape(x_c, [-1])
        prod_excl = paddle._C_ops.cumprod(
            x_flat, -1, True, False
        ) * paddle._C_ops.cumprod(x_flat, -1, True, True)
        target_shape = paddle._C_ops.shape64(x) if is_dynamic else list(x.shape)
        grad_no_og = paddle._C_ops.reshape(prod_excl, target_shape)
    else:
        unchanged = [i for i in range(x_rank) if i not in norm_axes]
        perm = unchanged + norm_axes
        inv_perm = [0] * x_rank
        for i, p in enumerate(perm):
            inv_perm[p] = i
        x_t = paddle._C_ops.transpose(x_c, perm)
        if is_dynamic:
            xt_shape = paddle._C_ops.shape64(x_t)
            neg_one = paddle.full([1], -1, dtype="int64")
            cumprod_shape = paddle._C_ops.concat(
                [_pir_slice_1d(paddle, xt_shape, 0, len(unchanged)), neg_one], 0
            )
        else:
            xt_shape = list(x_t.shape)
            cumprod_shape = xt_shape[: len(unchanged)] + [-1]
        x_flat = paddle._C_ops.reshape(x_t, cumprod_shape)
        prod_excl = paddle._C_ops.cumprod(
            x_flat, -1, True, False
        ) * paddle._C_ops.cumprod(x_flat, -1, True, True)
        grad_no_og = paddle._C_ops.transpose(
            paddle._C_ops.reshape(prod_excl, xt_shape), inv_perm
        )

    res[0][0] = grad_no_og * og_view
    return res


def _make_pir_complex_unary_vjp(
    grad_op_name: str,
    formula: Callable[[Any, Any, Any, Any], Any],
) -> Callable[..., Optional[List[List[Any]]]]:
    def _vjp(
        op: Any, inputs: Any, outputs: Any, out_grads: Any, stop_gradients: Any
    ) -> Optional[List[List[Any]]]:
        if _is_bwd_op_skipped(grad_op_name):
            return None
        res = _empty_vjp_res(stop_gradients)
        if stop_gradients[0][0]:
            return res
        paddle, _, _, _ = _paddle_mods()
        res[0][0] = formula(paddle, inputs[0][0], outputs[0][0], out_grads[0][0])
        return res

    return _vjp


def _pir_complex_hardswish_vjp(
    op: Any, inputs: Any, outputs: Any, out_grads: Any, stop_gradients: Any
) -> Optional[List[List[Any]]]:
    if _is_bwd_op_skipped("hardswish_grad"):
        return None
    res = _empty_vjp_res(stop_gradients)
    if stop_gradients[0][0]:
        return res
    paddle, _, _, _ = _paddle_mods()
    x = inputs[0][0]
    og = out_grads[0][0]
    real_dtype = _complex_to_real_dtype(paddle, x.dtype)
    re_shifted = paddle._C_ops.real(x) + paddle.full([], 3.0, dtype=real_dtype)
    t1 = paddle._C_ops.cast(
        paddle._C_ops.greater_than(re_shifted, paddle.full([], 0.0, dtype=real_dtype)),
        x.dtype,
    )
    t2 = paddle._C_ops.cast(
        paddle._C_ops.less_than(re_shifted, paddle.full([], 6.0, dtype=real_dtype)),
        x.dtype,
    )
    two_c = paddle.full([], 2.0, dtype=x.dtype)
    three_c = paddle.full([], 3.0, dtype=x.dtype)
    six_c = paddle.full([], 6.0, dtype=x.dtype)
    one_c = paddle.full([], 1.0, dtype=x.dtype)
    slope = (two_c * x + three_c) / six_c
    res[0][0] = og * (t1 * t2 * paddle._C_ops.conj(slope) + (one_c - t2))
    return res


def _pir_complex_kron_vjp(
    op: Any, inputs: Any, outputs: Any, out_grads: Any, stop_gradients: Any
) -> Optional[List[List[Any]]]:
    if _is_bwd_op_skipped("kron_grad"):
        return None
    res = _empty_vjp_res(stop_gradients)
    need_x = not stop_gradients[0][0]
    need_y = not stop_gradients[1][0]
    if not need_x and not need_y:
        return res
    paddle, _, _, _ = _paddle_mods()
    x, y = inputs[0][0], inputs[1][0]
    og = out_grads[0][0]
    x_c = _pir_promote_to_dtype(paddle, x, og.dtype)
    y_c = _pir_promote_to_dtype(paddle, y, og.dtype)
    rx = len(x_c.shape)
    ry = len(y_c.shape)
    r = max(rx, ry)
    if r == 0:
        if need_x:
            res[0][0] = _pir_cast_to_input_dtype(
                paddle, og * paddle._C_ops.conj(y_c), x.dtype
            )
        if need_y:
            res[1][0] = _pir_cast_to_input_dtype(
                paddle, og * paddle._C_ops.conj(x_c), y.dtype
            )
        return res
    if r > 4:
        # Interleaved reshape uses 2*r axes (Paddle kernels cap tensor rank at 9).
        return _fallback_non_prim_vjp(op, inputs, outputs, out_grads, stop_gradients)

    is_dynamic = _has_dynamic_shape(x_c.shape) or _has_dynamic_shape(y_c.shape)
    if is_dynamic:
        one_dim = paddle.full([1], 1, dtype="int64")
        x_s = paddle._C_ops.shape64(x_c)
        y_s = paddle._C_ops.shape64(y_c)
        x_dims = [one_dim] * (r - rx) + [
            _pir_slice_1d(paddle, x_s, i, i + 1) for i in range(rx)
        ]
        y_dims = [one_dim] * (r - ry) + [
            _pir_slice_1d(paddle, y_s, i, i + 1) for i in range(ry)
        ]
        inter_shape = paddle._C_ops.concat(
            [d for pair in zip(x_dims, y_dims) for d in pair], 0
        )
        x_inter_shape = paddle._C_ops.concat(
            [d for xd in x_dims for d in (xd, one_dim)], 0
        )
        y_inter_shape = paddle._C_ops.concat(
            [d for yd in y_dims for d in (one_dim, yd)], 0
        )
        x_out_shape = x_s
        y_out_shape = y_s
    else:
        x_dims_s = [1] * (r - rx) + list(x_c.shape)
        y_dims_s = [1] * (r - ry) + list(y_c.shape)
        inter_shape = [d for pair in zip(x_dims_s, y_dims_s) for d in pair]
        x_inter_shape = [d for xd in x_dims_s for d in (xd, 1)]
        y_inter_shape = [d for yd in y_dims_s for d in (1, yd)]
        x_out_shape = list(x_c.shape)
        y_out_shape = list(y_c.shape)

    og_inter = paddle._C_ops.reshape(og, inter_shape)
    if need_x:
        y_conj = paddle._C_ops.reshape(paddle._C_ops.conj(y_c), y_inter_shape)
        dx_s = paddle._C_ops.sum(
            og_inter * y_conj, list(range(1, 2 * r, 2)), og.dtype, False
        )
        dx = paddle._C_ops.reshape(dx_s, x_out_shape) if rx != r else dx_s
        res[0][0] = _pir_cast_to_input_dtype(paddle, dx, x.dtype)
    if need_y:
        x_conj = paddle._C_ops.reshape(paddle._C_ops.conj(x_c), x_inter_shape)
        dy_s = paddle._C_ops.sum(
            og_inter * x_conj, list(range(0, 2 * r, 2)), og.dtype, False
        )
        dy = paddle._C_ops.reshape(dy_s, y_out_shape) if ry != r else dy_s
        res[1][0] = _pir_cast_to_input_dtype(paddle, dy, y.dtype)
    return res


def _pir_complex_angle_vjp(
    op: Any, inputs: Any, outputs: Any, out_grads: Any, stop_gradients: Any
) -> Optional[List[List[Any]]]:
    if _is_bwd_op_skipped("angle_grad"):
        return None
    res = _empty_vjp_res(stop_gradients)
    if stop_gradients[0][0]:
        return res
    paddle, _, _, _ = _paddle_mods()
    x = inputs[0][0]
    og = out_grads[0][0]
    re = paddle._C_ops.real(x)
    im = paddle._C_ops.imag(x)
    r2 = re * re + im * im
    zero_r = _pir_full_with_same_shape(paddle, r2, 0.0, re.dtype)
    one_r = _pir_full_with_same_shape(paddle, r2, 1.0, re.dtype)
    zero_mask = paddle._C_ops.equal(r2, zero_r)
    safe_r2 = paddle._C_ops.where(zero_mask, one_r, r2)
    scale_v = paddle._C_ops.where(zero_mask, zero_r, og / safe_r2)
    res[0][0] = paddle._C_ops.complex(-scale_v * im, scale_v * re)
    return res


def _pir_complex_softsign_vjp(
    op: Any, inputs: Any, outputs: Any, out_grads: Any, stop_gradients: Any
) -> Optional[List[List[Any]]]:
    if _is_bwd_op_skipped("softsign_grad"):
        return None
    res = _empty_vjp_res(stop_gradients)
    if stop_gradients[0][0]:
        return res
    paddle, _, _, _ = _paddle_mods()
    x = inputs[0][0]
    og = out_grads[0][0]
    r, _, _, u, _ = _pir_complex_unit_dir(paddle, x)
    d = r + paddle.full([], 1.0, dtype=r.dtype)
    proj = paddle._C_ops.real(og * paddle._C_ops.conj(u))
    res[0][0] = (
        og / paddle._C_ops.cast(d, x.dtype)
        - paddle._C_ops.cast(proj / (d * d), x.dtype) * x
    )
    return res


def _pir_complex_abs_vjp(
    op: Any, inputs: Any, outputs: Any, out_grads: Any, stop_gradients: Any
) -> Optional[List[List[Any]]]:
    if _is_bwd_op_skipped("abs_grad"):
        return None
    res = _empty_vjp_res(stop_gradients)
    if stop_gradients[0][0]:
        return res
    paddle, _, _, _ = _paddle_mods()
    x = inputs[0][0]
    og = out_grads[0][0]
    r = paddle._C_ops.abs(x)
    zero_r = _pir_full_with_same_shape(paddle, r, 0.0, r.dtype)
    one_r = _pir_full_with_same_shape(paddle, r, 1.0, r.dtype)
    zero_mask = paddle._C_ops.equal(r, zero_r)
    safe_r = paddle._C_ops.where(zero_mask, one_r, r)
    zero_c = _pir_full_with_same_shape(paddle, x, 0.0, x.dtype)
    res[0][0] = paddle._C_ops.where(
        zero_mask, zero_c, paddle._C_ops.cast(og / safe_r, x.dtype) * x
    )
    return res


def _pir_complex_gather_vjp(
    op: Any, inputs: Any, outputs: Any, out_grads: Any, stop_gradients: Any
) -> Optional[List[List[Any]]]:
    if _is_bwd_op_skipped("gather_grad"):
        return None
    axis_val = _get_const_full_scalar(inputs[2][0]) if len(inputs) > 2 else 0.0
    if axis_val is None:
        return None
    res = _empty_vjp_res(stop_gradients)
    if stop_gradients[0][0]:
        return res
    paddle, _, _, _ = _paddle_mods()
    x = inputs[0][0]
    index = inputs[1][0]
    og = out_grads[0][0]
    rank = len(x.shape)
    axis = int(axis_val)
    if axis < 0:
        axis += rank
    if len(index.shape) == 0:
        index = paddle._C_ops.reshape(index, [1])
        og = _pir_insert_unit_dim(paddle, og, axis)

    real_dtype = _complex_to_real_dtype(paddle, x.dtype)
    zeros_r = _pir_full_with_same_shape(paddle, x, 0.0, real_dtype)
    og_r = paddle._C_ops.real(og)
    og_i = paddle._C_ops.imag(og)
    if axis != 0:
        perm = [axis] + [i for i in range(rank) if i != axis]
        inv_perm = [0] * rank
        for i, p in enumerate(perm):
            inv_perm[p] = i
        zeros_r = paddle._C_ops.transpose(zeros_r, perm)
        og_r = paddle._C_ops.transpose(og_r, perm)
        og_i = paddle._C_ops.transpose(og_i, perm)
    dx_r = paddle._C_ops.scatter(zeros_r, index, og_r, False)
    dx_i = paddle._C_ops.scatter(zeros_r, index, og_i, False)
    if axis != 0:
        dx_r = paddle._C_ops.transpose(dx_r, inv_perm)
        dx_i = paddle._C_ops.transpose(dx_i, inv_perm)
    res[0][0] = paddle._C_ops.complex(dx_r, dx_i)
    return res


def _pir_complex_gather_nd_vjp(
    op: Any, inputs: Any, outputs: Any, out_grads: Any, stop_gradients: Any
) -> Optional[List[List[Any]]]:
    if _is_bwd_op_skipped("gather_nd_grad"):
        return None
    res = _empty_vjp_res(stop_gradients)
    if stop_gradients[0][0]:
        return res
    paddle, _, _, _ = _paddle_mods()
    x = inputs[0][0]
    index = inputs[1][0]
    og = out_grads[0][0]
    real_dtype = _complex_to_real_dtype(paddle, x.dtype)
    zeros_r = _pir_full_with_same_shape(paddle, x, 0.0, real_dtype)
    dx_r = paddle._C_ops.scatter_nd_add(zeros_r, index, paddle._C_ops.real(og))
    dx_i = paddle._C_ops.scatter_nd_add(zeros_r, index, paddle._C_ops.imag(og))
    res[0][0] = paddle._C_ops.complex(dx_r, dx_i)
    return res


def _pir_complex_masked_select_vjp(
    op: Any, inputs: Any, outputs: Any, out_grads: Any, stop_gradients: Any
) -> Optional[List[List[Any]]]:
    if _is_bwd_op_skipped("masked_select_grad"):
        return None
    res = _empty_vjp_res(stop_gradients)
    if stop_gradients[0][0]:
        return res
    paddle, _, _, core = _paddle_mods()
    x = inputs[0][0]
    mask = inputs[1][0]
    og = out_grads[0][0]
    real_dtype = _complex_to_real_dtype(paddle, x.dtype)
    is_dynamic = _has_dynamic_shape(x.shape) or _has_dynamic_shape(mask.shape)
    if is_dynamic:
        dummy_x = paddle.full(paddle._C_ops.shape64(x), 0.0, dtype=real_dtype)
        dummy_m = paddle.full(paddle._C_ops.shape64(mask), 0.0, dtype=real_dtype)
        zeros_bcast = dummy_x + dummy_m
        bcast_shape = paddle._C_ops.shape64(zeros_bcast)
        numel_s = paddle._C_ops.numel(zeros_bcast)
        numel_1d = paddle._C_ops.reshape(numel_s, [1])
        idx_range = paddle._C_ops.arange(
            paddle.full([], 0, dtype="int64"),
            numel_s,
            paddle.full([], 1, dtype="int64"),
            paddle.int64,
            core.Place(),
        )
        mask_flat = paddle._C_ops.reshape(
            paddle._C_ops.expand(mask, bcast_shape), numel_1d
        )
        out_indices = paddle._C_ops.masked_select(idx_range, mask_flat)
        flat_zeros_r = paddle._C_ops.reshape(zeros_bcast, numel_1d)
    else:
        xs = list(x.shape)
        ms = list(mask.shape)
        r = max(len(xs), len(ms))
        xs_p = [1] * (r - len(xs)) + xs
        ms_p = [1] * (r - len(ms)) + ms
        bcast_shape = [max(a, b) for a, b in zip(xs_p, ms_p)]
        bcast_numel = math.prod(bcast_shape) if bcast_shape else 1
        idx_range = paddle._C_ops.arange(
            paddle.full([], 0, dtype="int64"),
            paddle.full([], bcast_numel, dtype="int64"),
            paddle.full([], 1, dtype="int64"),
            paddle.int64,
            core.Place(),
        )
        bcast_mask = (
            paddle._C_ops.expand(mask, bcast_shape) if ms != bcast_shape else mask
        )
        out_indices = paddle._C_ops.masked_select(
            idx_range, paddle._C_ops.reshape(bcast_mask, [bcast_numel])
        )
        flat_zeros_r = paddle.full([bcast_numel], 0.0, dtype=real_dtype)

    dx_flat_r = paddle._C_ops.scatter(
        flat_zeros_r, out_indices, paddle._C_ops.real(og), False
    )
    dx_flat_i = paddle._C_ops.scatter(
        flat_zeros_r, out_indices, paddle._C_ops.imag(og), False
    )
    dx_bcast = paddle._C_ops.complex(
        paddle._C_ops.reshape(dx_flat_r, bcast_shape),
        paddle._C_ops.reshape(dx_flat_i, bcast_shape),
    )
    res[0][0] = _pir_reduce_as_if_needed(paddle, dx_bcast, x)
    return res


def _pir_complex_scale_vjp(
    op: Any, inputs: Any, outputs: Any, out_grads: Any, stop_gradients: Any
) -> Optional[List[List[Any]]]:
    if _is_bwd_op_skipped("scale_grad"):
        return None
    if len(inputs) < 2:
        return None
    paddle, _, _, _ = _paddle_mods()
    scale_val = inputs[1][0]
    if not _is_complex_dtype(paddle, scale_val.dtype):
        return None
    res = _empty_vjp_res(stop_gradients)
    if stop_gradients[0][0]:
        return res
    x = inputs[0][0]
    og = out_grads[0][0]
    dx = _pir_reduce_as_if_needed(paddle, og * paddle._C_ops.conj(scale_val), x)
    res[0][0] = _pir_cast_to_input_dtype(paddle, dx, x.dtype)
    return res


def _pir_complex_real_vjp(
    op: Any, inputs: Any, outputs: Any, out_grads: Any, stop_gradients: Any
) -> Optional[List[List[Any]]]:
    if _is_bwd_op_skipped("real_grad"):
        return None
    res = _empty_vjp_res(stop_gradients)
    if stop_gradients[0][0]:
        return res
    paddle, _, _, _ = _paddle_mods()
    og = out_grads[0][0]
    res[0][0] = paddle._C_ops.complex(
        og, _pir_full_with_same_shape(paddle, og, 0.0, og.dtype)
    )
    return res


def _pir_complex_imag_vjp(
    op: Any, inputs: Any, outputs: Any, out_grads: Any, stop_gradients: Any
) -> Optional[List[List[Any]]]:
    if _is_bwd_op_skipped("imag_grad"):
        return None
    res = _empty_vjp_res(stop_gradients)
    if stop_gradients[0][0]:
        return res
    paddle, _, _, _ = _paddle_mods()
    og = out_grads[0][0]
    res[0][0] = paddle._C_ops.complex(
        _pir_full_with_same_shape(paddle, og, 0.0, og.dtype), og
    )
    return res


def _pir_complex_complex_vjp(
    op: Any, inputs: Any, outputs: Any, out_grads: Any, stop_gradients: Any
) -> Optional[List[List[Any]]]:
    if _is_bwd_op_skipped("complex_grad"):
        return None
    res = _empty_vjp_res(stop_gradients)
    need_r = not stop_gradients[0][0]
    need_i = not stop_gradients[1][0]
    if not need_r and not need_i:
        return res
    paddle, _, _, _ = _paddle_mods()
    r_in, i_in = inputs[0][0], inputs[1][0]
    og = out_grads[0][0]
    if need_r:
        dr = _pir_reduce_as_if_needed(paddle, paddle._C_ops.real(og), r_in)
        res[0][0] = _pir_cast_to_input_dtype(paddle, dr, r_in.dtype)
    if need_i:
        di = _pir_reduce_as_if_needed(paddle, paddle._C_ops.imag(og), i_in)
        res[1][0] = _pir_cast_to_input_dtype(paddle, di, i_in.dtype)
    return res


def _pir_complex_sign_vjp(
    op: Any, inputs: Any, outputs: Any, out_grads: Any, stop_gradients: Any
) -> Optional[List[List[Any]]]:
    if _is_bwd_op_skipped("sign_grad"):
        return None
    res = _empty_vjp_res(stop_gradients)
    if stop_gradients[0][0]:
        return res
    paddle, _, _, _ = _paddle_mods()
    x = inputs[0][0]
    og = out_grads[0][0]
    _, zero_mask, safe_r, u, zero_c = _pir_complex_unit_dir(paddle, x)
    denom = paddle._C_ops.cast(safe_r + safe_r, x.dtype)
    res[0][0] = paddle._C_ops.where(
        zero_mask, zero_c, (og - paddle._C_ops.conj(og) * (u * u)) / denom
    )
    return res


def _pir_complex_any_fwd_decomp(
    block: Any,
    op: Any,
    src_vars: Any,
    removed_op_ids: Optional[Set[int]] = None,
) -> Any:
    paddle, _, pir, core = _paddle_mods()
    x = op.operand_source(0)
    if not _is_complex_dtype(paddle, x.dtype):
        return src_vars
    if (not core._enable_prim_dynamic_shape()) and _has_dynamic_shape(x.shape):
        return src_vars
    attrs = op.attrs()
    axis = [int(a) for a in attrs["axis"]]
    keepdim = bool(attrs["keepdim"])
    pir.set_insertion_point(op)
    nz = paddle._C_ops.cast(
        paddle._C_ops.not_equal(x, paddle.full([], 0.0, dtype=x.dtype)), paddle.int64
    )
    out = paddle._C_ops.cast(
        paddle._C_ops.sum(nz, axis, paddle.int64, keepdim), paddle.bool
    )
    return _pir_replace_op_result(block, op, out, src_vars)


def _pir_complex_unbind_fwd_decomp(
    block: Any,
    op: Any,
    src_vars: Any,
    removed_op_ids: Optional[Set[int]] = None,
) -> Any:
    paddle, _, pir, core = _paddle_mods()
    x = op.operand_source(0)
    if not _is_complex_dtype(paddle, x.dtype):
        return src_vars
    if (not core._enable_prim_dynamic_shape()) and _has_dynamic_shape(x.shape):
        return src_vars
    axis = int(op.attrs()["axis"])
    rank = len(x.shape)
    if axis < 0:
        axis += rank
    num = int(x.shape[axis])
    if num <= 0:
        return src_vars
    orig_out = op.result(0)
    users = list(orig_out.all_used_ops())
    if not users or any(
        u.name() != "builtin.split"
        or u.num_results() != num
        or u.get_parent_block() != block
        for u in users
    ):
        return src_vars
    pir.set_insertion_point(op)
    parts = paddle._C_ops.split(x, [1] * num, axis)
    squeezed = [paddle._C_ops.squeeze(p, [axis]) for p in parts]
    for u in users:
        for i, res_val in enumerate(u.results()):
            src_vars = [squeezed[i] if v.is_same(res_val) else v for v in src_vars]
            res_val.replace_all_uses_with(squeezed[i])
        if removed_op_ids is not None:
            removed_op_ids.add(u.id())
        block.remove_op(u)
    block.remove_op(op)
    return src_vars


def _pir_complex_hardswish_fwd_decomp(
    block: Any,
    op: Any,
    src_vars: Any,
    removed_op_ids: Optional[Set[int]] = None,
) -> Any:
    paddle, _, pir, core = _paddle_mods()
    x = op.operand_source(0)
    if not _is_complex_dtype(paddle, x.dtype):
        return src_vars
    if (not core._enable_prim_dynamic_shape()) and _has_dynamic_shape(x.shape):
        return src_vars
    pir.set_insertion_point(op)
    real_dtype = _complex_to_real_dtype(paddle, x.dtype)
    zero_c = _pir_full_with_same_shape(paddle, x, 0.0, x.dtype)
    three_c = paddle.full([], 3.0, dtype=x.dtype)
    six_c = _pir_full_with_same_shape(paddle, x, 6.0, x.dtype)
    six_s = paddle.full([], 6.0, dtype=x.dtype)
    zero_r = paddle.full([], 0.0, dtype=real_dtype)
    six_r = paddle.full([], 6.0, dtype=real_dtype)
    t = x + three_c
    re_t = paddle._C_ops.real(t)
    clamped = paddle._C_ops.where(
        paddle._C_ops.less_than(re_t, zero_r),
        zero_c,
        paddle._C_ops.where(paddle._C_ops.less_than(re_t, six_r), t, six_c),
    )
    out = (clamped * x) / six_s
    return _pir_replace_op_result(block, op, out, src_vars)


def _pir_complex_embedding_fwd_decomp(
    block: Any,
    op: Any,
    src_vars: Any,
    removed_op_ids: Optional[Set[int]] = None,
) -> Any:
    paddle, _, pir, core = _paddle_mods()
    x = op.operand_source(0)
    weight = op.operand_source(1)
    if not _is_complex_dtype(paddle, weight.dtype):
        return src_vars
    if (not core._enable_prim_dynamic_shape()) and (
        _has_dynamic_shape(x.shape) or _has_dynamic_shape(weight.shape)
    ):
        return src_vars
    padding_idx = int(op.attrs()["padding_idx"])
    pir.set_insertion_point(op)
    x_rank = len(x.shape)
    if x_rank == 0:
        out = paddle._C_ops.squeeze(
            paddle._C_ops.gather(weight, paddle._C_ops.reshape(x, [1]), 0), [0]
        )
    elif x_rank == 1:
        out = paddle._C_ops.gather(weight, x, 0)
    else:
        flat = paddle._C_ops.gather(weight, paddle._C_ops.reshape(x, [-1]), 0)
        if _has_dynamic_shape(x.shape) or _has_dynamic_shape(weight.shape):
            out_shape = paddle._C_ops.concat(
                [
                    paddle._C_ops.shape64(x),
                    _pir_slice_1d(paddle, paddle._C_ops.shape64(weight), 1, 2),
                ],
                0,
            )
            out = paddle._C_ops.reshape(flat, out_shape)
        else:
            out = paddle._C_ops.reshape(flat, list(x.shape) + [int(weight.shape[1])])
    if padding_idx != -1:
        pad_mask = paddle._C_ops.equal(
            paddle._C_ops.cast(x, paddle.int64),
            paddle.full([], padding_idx, dtype="int64"),
        )
        pad_mask = _pir_expand_to_like(
            paddle, paddle._C_ops.unsqueeze(pad_mask, [-1]), out
        )
        zero_out = _pir_full_with_same_shape(paddle, out, 0.0, weight.dtype)
        out = paddle._C_ops.where(pad_mask, zero_out, out)
    return _pir_replace_op_result(block, op, out, src_vars)


def _pir_complex_eye_fwd_decomp(
    block: Any,
    op: Any,
    src_vars: Any,
    removed_op_ids: Optional[Set[int]] = None,
) -> Any:
    paddle, _, pir, _ = _paddle_mods()
    attrs = op.attrs()
    dtype = attrs["dtype"]
    if not _is_complex_dtype(paddle, dtype):
        return src_vars
    place = attrs["place"]
    pir.set_insertion_point(op)
    nr = paddle._C_ops.cast(op.operand_source(0), paddle.int64)
    nc = paddle._C_ops.cast(op.operand_source(1), paddle.int64)
    zero_i = paddle.full([], 0, dtype="int64")
    one_i = paddle.full([], 1, dtype="int64")
    rows = paddle._C_ops.reshape(
        paddle._C_ops.arange(zero_i, nr, one_i, paddle.int64, place), [-1, 1]
    )
    cols = paddle._C_ops.reshape(
        paddle._C_ops.arange(zero_i, nc, one_i, paddle.int64, place), [1, -1]
    )
    out = paddle._C_ops.cast(paddle._C_ops.equal(rows, cols), dtype)
    return _pir_replace_op_result(block, op, out, src_vars)


def _pir_complex_diag_fwd_decomp(
    block: Any,
    op: Any,
    src_vars: Any,
    removed_op_ids: Optional[Set[int]] = None,
) -> Any:
    paddle, _, pir, core = _paddle_mods()
    x = op.operand_source(0)
    if not _is_complex_dtype(paddle, x.dtype):
        return src_vars
    if _has_dynamic_shape(x.shape):
        return src_vars
    attrs = op.attrs()
    offset = int(attrs["offset"])
    padding_value = float(attrs["padding_value"])
    rank = len(x.shape)
    pir.set_insertion_point(op)
    if rank == 1:
        n = int(x.shape[0])
        m = n + abs(offset)
        if n == 0:
            out = paddle.full([m, m], padding_value, dtype=x.dtype)
        else:
            real_dtype = _complex_to_real_dtype(paddle, x.dtype)
            start = offset if offset >= 0 else -offset * m
            stride = m + 1
            end = start + n * stride
            flat_idx = paddle._C_ops.arange(
                paddle.full([], start, dtype="int64"),
                paddle.full([], end, dtype="int64"),
                paddle.full([], stride, dtype="int64"),
                paddle.int64,
                core.Place(),
            )
            base_r = paddle.full([m * m], padding_value, dtype=real_dtype)
            base_i = paddle.full([m * m], 0.0, dtype=real_dtype)
            out_r = paddle._C_ops.reshape(
                paddle._C_ops.scatter(base_r, flat_idx, paddle._C_ops.real(x), True),
                [m, m],
            )
            out_i = paddle._C_ops.reshape(
                paddle._C_ops.scatter(base_i, flat_idx, paddle._C_ops.imag(x), True),
                [m, m],
            )
            out = paddle._C_ops.complex(out_r, out_i)
    elif rank == 2:
        n, m = int(x.shape[0]), int(x.shape[1])
        if offset <= -n or offset >= m:
            out = paddle.full([0], 0.0, dtype=x.dtype)
        else:
            start = offset if offset >= 0 else -offset * m
            num = min(n, m - offset) if offset >= 0 else min(n + offset, m)
            stride = m + 1
            end = start + num * stride
            flat_idx = paddle._C_ops.arange(
                paddle.full([], start, dtype="int64"),
                paddle.full([], end, dtype="int64"),
                paddle.full([], stride, dtype="int64"),
                paddle.int64,
                core.Place(),
            )
            out = paddle._C_ops.gather(paddle._C_ops.reshape(x, [n * m]), flat_idx, 0)
    else:
        return src_vars
    return _pir_replace_op_result(block, op, out, src_vars)


def _pir_complex_silu_formula(paddle: Any, x: Any, out: Any, og: Any) -> Any:
    sig = paddle._C_ops.sigmoid(x)
    one = paddle.full([], 1.0, dtype=x.dtype)
    return og * paddle._C_ops.conj(sig * (one + x * (one - sig)))


def _pir_complex_square_formula(paddle: Any, x: Any, out: Any, og: Any) -> Any:
    prod = og * paddle._C_ops.conj(x)
    return prod + prod


def apply_complex_prim_patch() -> bool:
    """Patch complex PIR prim VJP and forward decomposition rules.

    Fixes:
    - Adds Wirtinger conj() and complex-safe decompositions for all 28 PIR
      complex VJP rules in upstream details.h (plus inplace aliases), fixing
      incorrect gradients and complex scatter/repeat_interleave crashes.
    - Adds prim VJP closure rules for real, imag, complex, and sign so complex
      graphs support arbitrary-order autodiff without non-prim fallbacks.
    - Replaces 6 complex-incompatible composite.h forward decompositions (any,
      unbind, hardswish, embedding, eye, diag) with complex-safe prims.
    - Zero overhead on real tensors: complex handlers only trigger when an op
      involves complex64/complex128 PIR values, emitting no conj() ops on real
      graphs.
    """
    state = _get_state()
    if "complex_prim" in state["applied"]:
        return False

    _install_vjp_dispatcher()
    _install_fwd_decomp_dispatcher()

    c_vjp = state["complex_vjp_handlers"]
    unary_specs: List[Tuple[str, Callable[[Any, Any, Any, Any], Any]]] = [
        ("sin", lambda p, x, out, og: og * p._C_ops.conj(p._C_ops.cos(x))),
        ("cos", lambda p, x, out, og: (-og) * p._C_ops.conj(p._C_ops.sin(x))),
        (
            "tanh",
            lambda p, x, out, og: og
            * p._C_ops.conj(p.full([], 1.0, dtype=out.dtype) - out * out),
        ),
        ("log", lambda p, x, out, og: og / p._C_ops.conj(x)),
        ("square", _pir_complex_square_formula),
        ("exp", lambda p, x, out, og: og * p._C_ops.conj(out)),
        ("expm1", lambda p, x, out, og: og * p._C_ops.conj(out) + og),
        (
            "sqrt",
            lambda p, x, out, og: og
            * (p.full([], 0.5, dtype=out.dtype) / p._C_ops.conj(out)),
        ),
        (
            "sigmoid",
            lambda p, x, out, og: og
            * p._C_ops.conj(out * (p.full([], 1.0, dtype=out.dtype) - out)),
        ),
        ("silu", _pir_complex_silu_formula),
        (
            "atan",
            lambda p, x, out, og: og
            / p._C_ops.conj(p.full([], 1.0, dtype=x.dtype) + x * x),
        ),
    ]
    for op_name, fn in unary_specs:
        handler = _make_pir_complex_unary_vjp(f"{op_name}_grad", fn)
        c_vjp[f"pd_op.{op_name}"] = handler
        c_vjp[f"pd_op.{op_name}_"] = handler

    structured_vjp: List[Tuple[str, bool, Callable[..., Any]]] = [
        ("divide", True, _pir_complex_divide_vjp),
        ("multiply", True, _pir_complex_multiply_vjp),
        ("elementwise_pow", False, _pir_complex_elementwise_pow_vjp),
        ("pow", True, _pir_complex_pow_vjp),
        ("matmul", False, _pir_complex_matmul_vjp),
        ("dot", False, _pir_complex_dot_vjp),
        ("cumprod", True, _pir_complex_cumprod_vjp),
        ("prod", False, _pir_complex_prod_vjp),
        ("hardswish", True, _pir_complex_hardswish_vjp),
        ("kron", False, _pir_complex_kron_vjp),
        ("angle", False, _pir_complex_angle_vjp),
        ("softsign", False, _pir_complex_softsign_vjp),
        ("abs", True, _pir_complex_abs_vjp),
        ("gather", False, _pir_complex_gather_vjp),
        ("gather_nd", False, _pir_complex_gather_nd_vjp),
        ("masked_select", False, _pir_complex_masked_select_vjp),
        ("scale", True, _pir_complex_scale_vjp),
        ("real", False, _pir_complex_real_vjp),
        ("imag", False, _pir_complex_imag_vjp),
        ("complex", False, _pir_complex_complex_vjp),
        ("sign", True, _pir_complex_sign_vjp),
    ]
    for op_name, has_inplace, handler in structured_vjp:
        c_vjp[f"pd_op.{op_name}"] = handler
        if has_inplace:
            c_vjp[f"pd_op.{op_name}_"] = handler

    fwd = state["fwd_decomp_handlers"]
    fwd["pd_op.any"] = _pir_complex_any_fwd_decomp
    fwd["pd_op.unbind"] = _pir_complex_unbind_fwd_decomp
    fwd["pd_op.hardswish"] = _pir_complex_hardswish_fwd_decomp
    fwd["pd_op.embedding"] = _pir_complex_embedding_fwd_decomp
    fwd["pd_op.eye"] = _pir_complex_eye_fwd_decomp
    fwd["pd_op.diag"] = _pir_complex_diag_fwd_decomp

    from paddle.autograd import backward_utils

    allow_dyn = getattr(backward_utils, "ALLOW_DYNAMIC_SHAPE_VJP_OPS", None)
    if isinstance(allow_dyn, list):
        for op_name in (
            "pd_op.real",
            "pd_op.imag",
            "pd_op.complex",
            "pd_op.sign",
            "pd_op.sign_",
        ):
            if op_name not in allow_dyn:
                allow_dyn.append(op_name)

    state["applied"].add("complex_prim")
    return True
