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

"""Runtime patches for upstream Paddle PIR/CINN prim decomposition & Eager bugs.

Only the standard library is imported at module load time so ppsci/__init__.py
can register install_paddle_patch_hook without eagerly importing paddle.

Each apply_*_patch function is idempotent (persisted on paddle.framework.core
to survive importlib.reload), asserts target anchors fail-fast, rebinds
from-import early-bound copies across sys.modules, and can be enabled
individually after import paddle or all at once via apply_all_paddle_patches.

Set PPSCI_ENABLE_PADDLE_PATCH=0 to disable automatic patching.
"""

from __future__ import annotations

import ctypes
import functools
import hashlib
import importlib.abc
import importlib.util
import logging
import math
import os
import platform
import shlex
import shutil
import subprocess
import sys
import threading
import time
from typing import Any
from typing import Callable
from typing import Dict
from typing import List
from typing import NamedTuple
from typing import Optional
from typing import Sequence
from typing import Set
from typing import Tuple

_LOGGER = logging.getLogger(__name__)

# Sentinel attribute stored on paddle.framework.core so idempotency and
# dispatcher registries remain intact even if this module is reloaded.
_STATE_ATTR = "_ppsci_paddle_patch_state"

_REBIND_PREFIXES: Tuple[str, ...] = ("paddle.", "ppsci.")


def _paddle_mods() -> Tuple[Any, Any, Any, Any]:
    """Lazily import paddle runtime modules when a patch actually executes."""
    import paddle
    import paddle.nn.functional as F
    from paddle import pir
    from paddle.framework import core

    return paddle, F, pir, core


def _is_half_dtype(paddle: Any, dtype: Any) -> bool:
    return dtype in (paddle.float16, paddle.bfloat16)


def _is_complex_dtype(paddle: Any, dtype: Any) -> bool:
    return dtype in (paddle.complex64, paddle.complex128)


def _complex_to_real_dtype(paddle: Any, dtype: Any) -> Any:
    if dtype == paddle.complex64:
        return paddle.float32
    if dtype == paddle.complex128:
        return paddle.float64
    raise ValueError(f"Expected complex dtype, got {dtype}")


def _has_complex_vjp_value(
    paddle: Any, inputs: Any, outputs: Any, out_grads: Any
) -> bool:
    for group in (inputs, outputs, out_grads):
        for slot in group:
            for val in slot:
                if (
                    val is not None
                    and val.initialized()
                    and val.is_dense_tensor_type()
                    and _is_complex_dtype(paddle, val.dtype)
                ):
                    return True
    return False


def _get_state() -> Dict[str, Any]:
    from paddle.framework import core

    state = getattr(core, _STATE_ATTR, None)
    if state is None:
        state = {
            "applied": set(),
            "vjp_handlers": {},
            "complex_vjp_handlers": {},
            "fwd_decomp_handlers": {},
            "orig_call_vjp": None,
            "orig_sinking_decomp": None,
            "skipped_bwd_ops": set(),
            "skip_tracker_installed": False,
            "rebound": {},
            "native_handles": {},
            "native_install_lock": threading.Lock(),
        }
        setattr(core, _STATE_ATTR, state)
    return state


def _is_enabled_by_env() -> bool:
    return os.environ.get("PPSCI_ENABLE_PADDLE_PATCH", "1").lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _is_verbose_by_env() -> bool:
    return os.environ.get("PPSCI_PADDLE_PATCH_VERBOSE", "1").lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _patch_symbol(
    target: Any,
    attr: str,
    wrapper_factory: Callable[[Any], Any],
    patch_name: str,
    prefixes: Tuple[str, ...] = _REBIND_PREFIXES,
) -> Tuple[Any, List[str]]:
    """Replace target.attr fail-fast and rebind early from-import copies."""
    orig = getattr(target, attr, None)
    target_name = getattr(target, "__name__", type(target).__name__)
    assert orig is not None, (
        f"[paddle_patch:{patch_name}] anchor missing: {target_name}.{attr} "
        "not found; upstream Paddle layout changed and this patch cannot apply."
    )
    patched = wrapper_factory(orig)
    setattr(target, attr, patched)

    rebound: List[str] = []
    for mod_name, mod in list(sys.modules.items()):
        if mod is None or mod is target or mod_name == __name__:
            continue
        if not any(
            mod_name == p.rstrip(".") or mod_name.startswith(p) for p in prefixes
        ):
            continue
        if getattr(mod, attr, None) is orig:
            try:
                setattr(mod, attr, patched)
                rebound.append(mod_name)
            except (AttributeError, TypeError):
                pass

    state = _get_state()
    if rebound:
        state["rebound"].setdefault(f"{target_name}.{attr}", []).extend(rebound)
    return orig, rebound


def _install_skip_tracker() -> None:
    """Track mutations to Paddle's C++ prim backward skip list."""
    from paddle.framework import core

    state = _get_state()
    if state["skip_tracker_installed"]:
        return
    state["skip_tracker_installed"] = True

    skipped: Set[str] = state["skipped_bwd_ops"]
    skipped.clear()
    skipped.update(
        op.removeprefix("pd_op.")
        for op in core.prim_config.get("backward_blacklist", ())
    )

    def _wrap_add(orig: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(orig)
        def _tracked_add(op_name: str) -> Any:
            res = orig(op_name)
            skipped.add(op_name.removeprefix("pd_op."))
            return res

        return _tracked_add

    def _wrap_remove(orig: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(orig)
        def _tracked_remove(op_name: str) -> Any:
            res = orig(op_name)
            skipped.discard(op_name.removeprefix("pd_op."))
            return res

        return _tracked_remove

    def _wrap_set_bl(orig: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(orig)
        def _tracked_set_bl(ops: Any) -> Any:
            res = orig(ops)
            for item in ops:
                skipped.add(str(item).removeprefix("pd_op."))
            return res

        return _tracked_set_bl

    _patch_symbol(core, "_add_skip_comp_ops", _wrap_add, "skip_tracker")
    _patch_symbol(core, "_remove_skip_comp_ops", _wrap_remove, "skip_tracker")
    _patch_symbol(core, "_set_bwd_prim_blacklist", _wrap_set_bl, "skip_tracker")


def _is_bwd_op_skipped(grad_op_name: str) -> bool:
    return grad_op_name.removeprefix("pd_op.") in _get_state()["skipped_bwd_ops"]


def _install_vjp_dispatcher() -> None:
    """Install a single dispatcher on paddle.framework.core.call_vjp."""
    paddle, _, _, core = _paddle_mods()

    state = _get_state()
    if state["orig_call_vjp"] is not None:
        return
    _install_skip_tracker()
    vjp_handlers: Dict[str, Callable[..., Any]] = state["vjp_handlers"]
    complex_vjp_handlers: Dict[str, Callable[..., Any]] = state["complex_vjp_handlers"]

    def _wrap_call_vjp(orig: Callable[..., Any]) -> Callable[..., Any]:
        state["orig_call_vjp"] = orig

        @functools.wraps(orig)
        def _dispatched_call_vjp(
            op: Any,
            inputs: Any,
            outputs: Any,
            out_grads: Any,
            stop_gradients: Any,
        ) -> Any:
            if core._is_bwd_prim_enabled():
                c_handler = complex_vjp_handlers.get(op.name())
                if c_handler is not None and _has_complex_vjp_value(
                    paddle, inputs, outputs, out_grads
                ):
                    with paddle.amp.auto_cast(enable=False):
                        res = c_handler(
                            op, inputs, outputs, out_grads, stop_gradients
                        )
                    if res is not None:
                        return res
                handler = vjp_handlers.get(op.name())
                if handler is not None:
                    with paddle.amp.auto_cast(enable=False):
                        res = handler(op, inputs, outputs, out_grads, stop_gradients)
                    if res is not None:
                        return res
            return orig(op, inputs, outputs, out_grads, stop_gradients)

        return _dispatched_call_vjp

    _patch_symbol(core, "call_vjp", _wrap_call_vjp, "vjp_dispatcher")


def _install_fwd_decomp_dispatcher() -> None:
    """Install a single dispatcher on paddle.framework.core.sinking_decomp."""
    paddle, _, pir, core = _paddle_mods()

    state = _get_state()
    if state["orig_sinking_decomp"] is not None:
        return
    fwd_handlers: Dict[str, Callable[..., Any]] = state["fwd_decomp_handlers"]

    def _wrap_sinking_decomp(orig: Callable[..., Any]) -> Callable[..., Any]:
        state["orig_sinking_decomp"] = orig

        def _visit_block(
            block: Any,
            ops: List[Any],
            src_vars: Any,
            blacklist: Any,
            whitelist: Any,
        ) -> Any:
            removed_op_ids: Set[int] = set()
            for op_id, op in [(o.id(), o) for o in ops]:
                if op_id in removed_op_ids:
                    continue
                for sub_block in op.blocks():
                    src_vars = _visit_block(
                        sub_block,
                        list(sub_block.ops),
                        src_vars,
                        blacklist,
                        whitelist,
                    )
                op_name = op.name()
                handler = fwd_handlers.get(op_name)
                if handler is None:
                    continue
                if op_name in blacklist:
                    continue
                if whitelist and op_name not in whitelist:
                    continue
                src_vars = handler(block, op, src_vars, removed_op_ids)
            return src_vars

        @functools.wraps(orig)
        def _dispatched_sinking_decomp(
            program: Any,
            src_vars: Any,
            blacklist: Any,
            whitelist: Any,
            start_index: int,
            end_index: int,
        ) -> Any:
            if not core._is_fwd_prim_enabled():
                return orig(
                    program, src_vars, blacklist, whitelist, start_index, end_index
                )
            flag_bl = paddle.get_flags(["FLAGS_prim_forward_blacklist"])[
                "FLAGS_prim_forward_blacklist"
            ]
            effective_blacklist = set(blacklist)
            if flag_bl:
                effective_blacklist.update(
                    s for name in flag_bl.split(";") if (s := name.strip())
                )
            block = program.global_block()
            ops = list(block.ops)
            orig_len = len(ops)
            start = max(start_index, 0)
            end = orig_len if end_index == -1 else end_index
            with pir.core.program_guard(program), paddle.amp.auto_cast(enable=False):
                src_vars = _visit_block(
                    block, ops[start:end], src_vars, effective_blacklist, whitelist
                )
            if end_index != -1:
                end_index += len(block.ops) - orig_len
            return orig(program, src_vars, blacklist, whitelist, start_index, end_index)

        return _dispatched_sinking_decomp

    _patch_symbol(core, "sinking_decomp", _wrap_sinking_decomp, "fwd_decomp_dispatcher")


# ---------------------------------------------------------------------------
# PIR helper utilities
# ---------------------------------------------------------------------------


def _has_dynamic_shape(shape: Sequence[int]) -> bool:
    return any(dim < 0 for dim in shape)


def _empty_vjp_res(stop_gradients: Sequence[Sequence[bool]]) -> List[List[Any]]:
    return [[None] * len(arg) for arg in stop_gradients]


def _get_static_int_array(value: Any) -> Optional[List[int]]:
    def_op = value.get_defining_op()
    if def_op is None or def_op.name() != "pd_op.full_int_array":
        return None
    return [int(v) for v in def_op.attrs()["value"]]


def _get_const_full_scalar(value: Any) -> Optional[float]:
    def_op = value.get_defining_op()
    if def_op is None or def_op.name() != "pd_op.full":
        return None
    try:
        return float(def_op.attrs()["value"])
    except (TypeError, ValueError):
        return None


def _pir_full_with_same_shape(
    paddle: Any, tensor: Any, fill_value: float, dtype: Any
) -> Any:
    if _has_dynamic_shape(tensor.shape):
        return paddle.full(paddle._C_ops.shape64(tensor), fill_value, dtype=dtype)
    return paddle.full(list(tensor.shape), fill_value, dtype=dtype)


def _pir_slice_1d(paddle: Any, vec: Any, start: int, end: int) -> Any:
    return paddle._C_ops.slice(vec, [0], [start], [end], [1], [])


def _pir_insert_unit_dim(paddle: Any, tensor: Any, axis: int) -> Any:
    if _has_dynamic_shape(tensor.shape):
        shape_t = paddle._C_ops.shape64(tensor)
        rank = len(tensor.shape)
        parts = []
        if axis > 0:
            parts.append(_pir_slice_1d(paddle, shape_t, 0, axis))
        parts.append(paddle.full([1], 1, dtype="int64"))
        if axis < rank:
            parts.append(_pir_slice_1d(paddle, shape_t, axis, rank))
        new_shape = parts[0] if len(parts) == 1 else paddle._C_ops.concat(parts, 0)
        return paddle._C_ops.reshape(tensor, new_shape)
    new_shape = list(tensor.shape)
    new_shape.insert(axis, 1)
    return paddle._C_ops.reshape(tensor, new_shape)


def _fallback_non_prim_vjp(
    op: Any,
    inputs: Any,
    outputs: Any,
    out_grads: Any,
    stop_gradients: Any,
) -> Any:
    """Emit the native fused backward op by temporarily disabling bwd prim."""
    from paddle.framework import core

    orig_call_vjp = _get_state()["orig_call_vjp"]
    assert orig_call_vjp is not None
    core._set_prim_backward_enabled(False)
    try:
        return orig_call_vjp(op, inputs, outputs, out_grads, stop_gradients)
    finally:
        core._set_prim_backward_enabled(True)


# ---------------------------------------------------------------------------
# 1. silu_grad patch (PIR + Eager prim)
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
# 2. p_norm forward decomp & p_norm_grad patch (PIR + Eager prim)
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
# 3. sum_grad patch (PIR + Eager prim)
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
# 4. reduce_as_grad patch (PIR)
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
# 5. matmul_grad & 1-D transpose patch (PIR + Eager)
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
    x = (
        _pir_promote_to_dtype(paddle, x_orig, out_grad.dtype)
        if conjugate
        else x_orig
    )
    y = (
        _pir_promote_to_dtype(paddle, y_orig, out_grad.dtype)
        if conjugate
        else y_orig
    )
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
                _pir_cast_to_input_dtype(paddle, dx, x_orig.dtype)
                if conjugate
                else dx
            )
        if need_y:
            x_bwd = paddle._C_ops.conj(x) if conjugate else x
            dy = out_grad * x_bwd
            res[1][0] = (
                _pir_cast_to_input_dtype(paddle, dy, y_orig.dtype)
                if conjugate
                else dy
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
            og_2d = paddle._C_ops.reshape(
                unsq_out_grad, [-1, unsq_out_grad.shape[-1]]
            )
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
# 5b. Complex PIR prim VJP & forward decomposition patch (Wirtinger calculus)
# ---------------------------------------------------------------------------


def _pir_reduce_as_if_needed(paddle: Any, val: Any, target: Any) -> Any:
    if (
        _has_dynamic_shape(val.shape)
        or _has_dynamic_shape(target.shape)
        or list(val.shape) != list(target.shape)
    ):
        return paddle._C_ops.reduce_as(val, target)
    return val


def _pir_promote_to_dtype(paddle: Any, val: Any, target_dtype: Any) -> Any:
    return paddle._C_ops.cast(val, target_dtype) if val.dtype != target_dtype else val


def _pir_cast_to_input_dtype(paddle: Any, val: Any, target_dtype: Any) -> Any:
    if val.dtype == target_dtype:
        return val
    if _is_complex_dtype(paddle, val.dtype) and not _is_complex_dtype(
        paddle, target_dtype
    ):
        val = paddle._C_ops.real(val)
    return paddle._C_ops.cast(val, target_dtype) if val.dtype != target_dtype else val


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
    u = paddle._C_ops.where(
        zero_mask, zero_c, x / paddle._C_ops.cast(safe_r, x.dtype)
    )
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
    x_c = _pir_expand_to_like(paddle, _pir_promote_to_dtype(paddle, x, og.dtype), out_val)
    y_c = _pir_expand_to_like(paddle, _pir_promote_to_dtype(paddle, y, og.dtype), out_val)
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
        res[0][0] = og * (y_scalar * paddle._C_ops.conj(paddle._C_ops.pow(x, y_val - 1.0)))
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
        dx_s = paddle._C_ops.sum(og_inter * y_conj, list(range(1, 2 * r, 2)), og.dtype, False)
        dx = paddle._C_ops.reshape(dx_s, x_out_shape) if rx != r else dx_s
        res[0][0] = _pir_cast_to_input_dtype(paddle, dx, x.dtype)
    if need_y:
        x_conj = paddle._C_ops.reshape(paddle._C_ops.conj(x_c), x_inter_shape)
        dy_s = paddle._C_ops.sum(og_inter * x_conj, list(range(0, 2 * r, 2)), og.dtype, False)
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


# ---------------------------------------------------------------------------
# 6. slice_grad patch (PIR)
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
# 7. linear_v2_double_grad patch (Eager)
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
# Native Linux GOT hook helpers
# ---------------------------------------------------------------------------

_LINUX_GOT_PATCH_HELPERS_SRC = r"""#include <dlfcn.h>
#include <elf.h>
#include <link.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>

#if defined(__x86_64__)
#define PPSCI_JUMP_SLOT_TYPE R_X86_64_JUMP_SLOT
#elif defined(__aarch64__)
#define PPSCI_JUMP_SLOT_TYPE R_AARCH64_JUMP_SLOT
#else
#error "Unsupported architecture for native GOT hook"
#endif

namespace ppsci_got_patch {

void set_err(char* buf, size_t len, const char* msg) {
  if (buf && len > 0) {
    std::snprintf(buf, len, "%s", msg);
  }
}

template <typename Fn>
bool resolve_sym(void* handle,
                 const char* sym,
                 Fn* out_fn,
                 char* err_buf,
                 size_t err_buf_len) {
  void* addr = dlsym(handle, sym);
  if (!addr) {
    if (err_buf && err_buf_len > 0) {
      std::snprintf(err_buf, err_buf_len, "dlsym failed for symbol: %s", sym);
    }
    return false;
  }
  *out_fn = reinterpret_cast<Fn>(addr);
  return true;
}

struct GotPatchCtx {
  const char* target_path;
  const char* symbol_name;
  void* new_fn;
  bool patched;
  bool found_lib;
  bool failed;
  char* err_buf;
  size_t err_buf_len;
};

bool match_target_lib(const char* dlpi_name, const char* target_path) {
  if (!dlpi_name || dlpi_name[0] == '\0' || !target_path ||
      target_path[0] == '\0') {
    return false;
  }
  if (std::strcmp(dlpi_name, target_path) == 0) {
    return true;
  }
  const char* slash = std::strrchr(target_path, '/');
  const char* base_name = slash ? (slash + 1) : target_path;
  const size_t base_len = std::strlen(base_name);
  const size_t name_len = std::strlen(dlpi_name);
  if (std::strcmp(dlpi_name, base_name) == 0) {
    return true;
  }
  return name_len > base_len &&
         dlpi_name[name_len - base_len - 1] == '/' &&
         std::strcmp(dlpi_name + name_len - base_len, base_name) == 0;
}

bool write_got_slot(void** got_slot,
                    void* new_fn,
                    bool has_relro,
                    uintptr_t relro_start,
                    uintptr_t relro_end,
                    char* err_buf,
                    size_t err_buf_len) {
  const uintptr_t slot_addr = reinterpret_cast<uintptr_t>(got_slot);
  bool is_ro_page = false;
  uintptr_t page_size = 0;
  uintptr_t page_start = 0;

  if (has_relro && slot_addr >= relro_start && slot_addr < relro_end) {
    const long page_size_l = sysconf(_SC_PAGESIZE);
    if (page_size_l <= 0) {
      set_err(err_buf, err_buf_len, "sysconf(_SC_PAGESIZE) failed");
      return false;
    }
    page_size = static_cast<uintptr_t>(page_size_l);
    page_start = slot_addr & ~(page_size - 1);
    // glibc/musl rounds relro_end down for partial RELRO, leaving any trailing shared page RW.
    const uintptr_t relro_page_end = relro_end & ~(page_size - 1);
    is_ro_page = (page_start < relro_page_end);
  }

  if (!is_ro_page) {
    __atomic_store_n(got_slot, new_fn, __ATOMIC_RELEASE);
    return true;
  }

  void* page_ptr = reinterpret_cast<void*>(page_start);
  void* orig_fn = __atomic_load_n(got_slot, __ATOMIC_RELAXED);
  if (mprotect(page_ptr, page_size, PROT_READ | PROT_WRITE) != 0) {
    if (err_buf && err_buf_len > 0) {
      std::snprintf(
          err_buf, err_buf_len,
          "mprotect(PROT_READ | PROT_WRITE) failed on RELRO GOT slot: %s",
          std::strerror(errno));
    }
    return false;
  }
  __atomic_store_n(got_slot, new_fn, __ATOMIC_RELEASE);
  if (mprotect(page_ptr, page_size, PROT_READ) != 0) {
    const int saved_errno = errno;
    __atomic_store_n(got_slot, orig_fn, __ATOMIC_RELEASE);
    if (err_buf && err_buf_len > 0) {
      std::snprintf(err_buf, err_buf_len,
                    "mprotect(PROT_READ) restore failed on RELRO GOT slot: %s",
                    std::strerror(saved_errno));
    }
    return false;
  }
  return true;
}

int patch_got_callback(struct dl_phdr_info* info, size_t size, void* data) {
  (void)size;
  auto* ctx = static_cast<GotPatchCtx*>(data);
  if (!match_target_lib(info->dlpi_name, ctx->target_path)) {
    return 0;
  }
  ctx->found_lib = true;

  const ElfW(Addr) base = info->dlpi_addr;
  const ElfW(Dyn)* dyn = nullptr;
  bool has_relro = false;
  uintptr_t relro_start = 0;
  uintptr_t relro_end = 0;

  for (ElfW(Half) i = 0; i < info->dlpi_phnum; ++i) {
    const ElfW(Phdr)& phdr = info->dlpi_phdr[i];
    if (phdr.p_type == PT_DYNAMIC) {
      dyn = reinterpret_cast<const ElfW(Dyn)*>(base + phdr.p_vaddr);
    } else if (phdr.p_type == PT_GNU_RELRO) {
      has_relro = true;
      relro_start = static_cast<uintptr_t>(base + phdr.p_vaddr);
      relro_end = relro_start + static_cast<uintptr_t>(phdr.p_memsz);
    }
  }

  if (!dyn) {
    ctx->failed = true;
    if (ctx->err_buf && ctx->err_buf_len > 0) {
      std::snprintf(ctx->err_buf, ctx->err_buf_len,
                    "PT_DYNAMIC not found in %s", ctx->target_path);
    }
    return 1;
  }

  ElfW(Addr) jmprel_addr = 0;
  size_t pltrelsz = 0;
  ElfW(Sxword) pltrel_type = 0;
  ElfW(Addr) symtab_addr = 0;
  ElfW(Addr) strtab_addr = 0;

  for (const ElfW(Dyn)* d = dyn; d->d_tag != DT_NULL; ++d) {
    switch (d->d_tag) {
      case DT_JMPREL:
        jmprel_addr = d->d_un.d_ptr;
        break;
      case DT_PLTRELSZ:
        pltrelsz = static_cast<size_t>(d->d_un.d_val);
        break;
      case DT_PLTREL:
        pltrel_type = static_cast<ElfW(Sxword)>(d->d_un.d_val);
        break;
      case DT_SYMTAB:
        symtab_addr = d->d_un.d_ptr;
        break;
      case DT_STRTAB:
        strtab_addr = d->d_un.d_ptr;
        break;
      default:
        break;
    }
  }

  if (pltrel_type != DT_RELA) {
    ctx->failed = true;
    if (ctx->err_buf && ctx->err_buf_len > 0) {
      std::snprintf(ctx->err_buf, ctx->err_buf_len,
                    "DT_PLTREL is not DT_RELA in %s", ctx->target_path);
    }
    return 1;
  }
  if (jmprel_addr == 0 || pltrelsz == 0 || symtab_addr == 0 ||
      strtab_addr == 0) {
    ctx->failed = true;
    if (ctx->err_buf && ctx->err_buf_len > 0) {
      std::snprintf(ctx->err_buf, ctx->err_buf_len,
                    "Missing PLT relocation metadata in %s", ctx->target_path);
    }
    return 1;
  }

  auto normalize_ptr = [base](ElfW(Addr) ptr) -> ElfW(Addr) {
    return (ptr < base) ? (base + ptr) : ptr;
  };

  const auto* relas =
      reinterpret_cast<const ElfW(Rela)*>(normalize_ptr(jmprel_addr));
  const auto* symtab =
      reinterpret_cast<const ElfW(Sym)*>(normalize_ptr(symtab_addr));
  const char* strtab =
      reinterpret_cast<const char*>(normalize_ptr(strtab_addr));
  const size_t rela_count = pltrelsz / sizeof(ElfW(Rela));

  for (size_t i = 0; i < rela_count; ++i) {
    const ElfW(Rela)& rela = relas[i];
    if (ELF64_R_TYPE(rela.r_info) != PPSCI_JUMP_SLOT_TYPE) {
      continue;
    }
    const size_t sym_idx = static_cast<size_t>(ELF64_R_SYM(rela.r_info));
    const char* name = strtab + symtab[sym_idx].st_name;
    if (std::strcmp(name, ctx->symbol_name) != 0) {
      continue;
    }

    auto* got_slot = reinterpret_cast<void**>(base + rela.r_offset);
    ctx->patched = write_got_slot(got_slot, ctx->new_fn, has_relro, relro_start,
                                  relro_end, ctx->err_buf, ctx->err_buf_len);
    if (!ctx->patched) {
      ctx->failed = true;
    }
    return 1;
  }

  return 1;
}

}  // namespace ppsci_got_patch
"""


def _find_cxx_compiler() -> Optional[Tuple[List[str], str]]:
    """Locate a C++ compiler command and its resolved binary path."""
    cxx_env = os.environ.get("CXX", "").strip()
    if cxx_env:
        try:
            tokens = shlex.split(cxx_env)
        except ValueError:
            tokens = []
        if tokens:
            resolved = shutil.which(tokens[0])
            if resolved:
                return [resolved, *tokens[1:]], os.path.realpath(resolved)

    for candidate in ("g++", "c++", "clang++"):
        resolved = shutil.which(candidate)
        if resolved:
            return [resolved], os.path.realpath(resolved)
    return None


def _get_patch_cache_dir(patch_name: str) -> Optional[str]:
    """Resolve persistent cache directory for native patch artifacts."""
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache:
        expanded = os.path.expanduser(xdg_cache)
        if not os.path.isabs(expanded):
            _LOGGER.warning(
                "[paddle_patch:%s] XDG_CACHE_HOME is not an "
                "absolute path (%s); skipping.",
                patch_name,
                expanded,
            )
            return None
        return os.path.join(expanded, "ppsci", "paddle_patch")

    home = os.path.expanduser("~")
    if not os.path.isabs(home):
        _LOGGER.warning(
            "[paddle_patch:%s] cannot resolve home directory "
            "(%s) and XDG_CACHE_HOME is unset; skipping.",
            patch_name,
            home,
        )
        return None
    return os.path.join(home, ".cache", "ppsci", "paddle_patch")


def _probe_linux_libpaddle(
    paddle: Any, patch_name: str
) -> Optional[Tuple[str, str, ctypes.CDLL]]:
    """Verify supported Linux architecture and return loaded libpaddle.so handle."""
    system = platform.system()
    arch = platform.machine()
    if system != "Linux" or arch not in ("x86_64", "aarch64"):
        _LOGGER.warning(
            "[paddle_patch:%s] unsupported platform %s/%s; skipping.",
            patch_name,
            system,
            arch,
        )
        return None

    raw_libpaddle = os.path.join(
        os.path.dirname(paddle.__file__), "base", "libpaddle.so"
    )
    if not os.path.isfile(raw_libpaddle):
        _LOGGER.warning(
            "[paddle_patch:%s] libpaddle.so not found at %s; skipping.",
            patch_name,
            raw_libpaddle,
        )
        return None
    libpaddle_path = os.path.realpath(raw_libpaddle)

    try:
        libpaddle = ctypes.CDLL(libpaddle_path, mode=os.RTLD_LAZY | os.RTLD_NOLOAD)
    except OSError as exc:
        _LOGGER.warning(
            "[paddle_patch:%s] failed to open loaded libpaddle.so (%s): %s; skipping.",
            patch_name,
            libpaddle_path,
            exc,
        )
        return None

    return arch, libpaddle_path, libpaddle


def _compile_native_hook_so(
    patch_name: str,
    so_path: str,
    source_code: str,
    cmd_builder: Callable[[str, str], List[str]],
) -> Optional[str]:
    """Return cached hook shared library path, compiling once under file lock."""
    if os.path.isfile(so_path):
        return so_path

    import fcntl

    cache_dir = os.path.dirname(so_path)
    lock_path = f"{so_path}.lock"
    token = f"{os.getpid()}.{os.urandom(4).hex()}"
    tmp_cc = f"{so_path}.{token}.cc"
    tmp_so = f"{so_path}.{token}.tmp.so"

    try:
        os.makedirs(cache_dir, exist_ok=True)
        with open(lock_path, "a+") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            if os.path.isfile(so_path):
                return so_path

            try:
                with open(tmp_cc, "w", encoding="utf-8") as src_file:
                    src_file.write(source_code)

                cmd = cmd_builder(tmp_cc, tmp_so)
                proc = subprocess.run(
                    cmd,
                    env={**os.environ, "TMPDIR": cache_dir},
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if proc.returncode != 0:
                    detail = (proc.stderr or proc.stdout or "").strip()
                    _LOGGER.warning(
                        "[paddle_patch:%s] C++ hook compilation failed "
                        "(exit %d): %s",
                        patch_name,
                        proc.returncode,
                        detail,
                    )
                    return None

                os.replace(tmp_so, so_path)
                return so_path
            finally:
                for path in (tmp_cc, tmp_so):
                    try:
                        os.unlink(path)
                    except FileNotFoundError:
                        pass
                    except OSError as exc:
                        _LOGGER.warning(
                            "[paddle_patch:%s] failed to clean temp file %s: %s",
                            patch_name,
                            path,
                            exc,
                        )
    except OSError as exc:
        _LOGGER.warning(
            "[paddle_patch:%s] failed to build hook in %s: %s",
            patch_name,
            cache_dir,
            exc,
        )
        return None


# ---------------------------------------------------------------------------
# 8. silu_double_grad native GOT hook patch (Eager C++)
# ---------------------------------------------------------------------------

_SILU_DOUBLE_GRAD_SYMBOL = (
    "_ZN6paddle4prim16silu_double_gradINS_6TensorEEEvRKS2_S4_S4_S4_PS2_S5_"
)
_SILU_DOUBLE_GRAD_ABI1_SYMBOL = "_ZN18SiluDoubleGradNode4nameB5cxx11Ev"
_SILU_DOUBLE_GRAD_ABI0_SYMBOL = "_ZN18SiluDoubleGradNode4nameEv"

_SILU_DOUBLE_GRAD_HOOK_SRC = (
    _LINUX_GOT_PATCH_HELPERS_SRC
    + r"""
#include "paddle/phi/api/include/tensor.h"
#include "paddle/phi/common/data_type.h"
#include "paddle/phi/common/scalar.h"

namespace {

using SigmoidFn = paddle::Tensor (*)(const paddle::Tensor&);
using ScaleFn = paddle::Tensor (*)(const paddle::Tensor&,
                                   const paddle::Scalar&,
                                   const paddle::Scalar&,
                                   bool);
using BinaryFn = paddle::Tensor (*)(const paddle::Tensor&,
                                    const paddle::Tensor&);
using CastFn = paddle::Tensor (*)(const paddle::Tensor&, phi::DataType);
using SetOutputFn = void (*)(const paddle::Tensor&, paddle::Tensor*);

struct PrimFuncs {
  SigmoidFn sigmoid;
  ScaleFn scale;
  BinaryFn multiply;
  BinaryFn subtract;
  BinaryFn add;
  CastFn cast;
  SetOutputFn set_output;
};

std::mutex g_hook_mutex;
bool g_installed = false;
PrimFuncs g_prim{};

void custom_silu_double_grad(const paddle::Tensor& x,
                             const paddle::Tensor& out,
                             const paddle::Tensor& out_grad,
                             const paddle::Tensor& ddx,
                             paddle::Tensor* grad_x,
                             paddle::Tensor* grad_out_grad) {
  (void)out;
  if (!grad_x && !grad_out_grad) {
    return;
  }

  const phi::DataType orig_dtype = x.dtype();
  const bool need_cast = (orig_dtype == phi::DataType::FLOAT16 ||
                          orig_dtype == phi::DataType::BFLOAT16);

  paddle::Tensor x_mt = need_cast ? g_prim.cast(x, phi::DataType::FLOAT32) : x;
  paddle::Tensor g_mt =
      need_cast ? g_prim.cast(ddx, phi::DataType::FLOAT32) : ddx;

  // Reverse-mode AD of 1st-order graph: s = sigmoid(x), u = 1 - s,
  // v = x * u, w = 1 + v, p = out_grad * s, dx1 = p * w.
  // paddle::prim::scale(t, a, b, true) computes a * t + b.
  const paddle::Scalar neg_one(-1.0);
  const paddle::Scalar pos_one(1.0);

  paddle::Tensor s = g_prim.sigmoid(x_mt);
  paddle::Tensor u = g_prim.scale(s, neg_one, pos_one, true);
  paddle::Tensor v = g_prim.multiply(x_mt, u);
  paddle::Tensor w = g_prim.scale(v, pos_one, pos_one, true);
  paddle::Tensor gp = g_prim.multiply(g_mt, w);

  if (grad_out_grad) {
    paddle::Tensor ddout = g_prim.multiply(gp, s);
    if (need_cast) {
      ddout = g_prim.cast(ddout, orig_dtype);
    }
    g_prim.set_output(ddout, grad_out_grad);
  }

  if (grad_x) {
    paddle::Tensor og_mt =
        need_cast ? g_prim.cast(out_grad, phi::DataType::FLOAT32) : out_grad;

    paddle::Tensor p = g_prim.multiply(og_mt, s);
    paddle::Tensor gw = g_prim.multiply(g_mt, p);
    paddle::Tensor gx_from_v = g_prim.multiply(gw, u);
    paddle::Tensor gs_from_p = g_prim.multiply(gp, og_mt);
    paddle::Tensor gu = g_prim.multiply(gw, x_mt);
    paddle::Tensor gs = g_prim.subtract(gs_from_p, gu);
    paddle::Tensor gx_from_s = g_prim.multiply(g_prim.multiply(gs, u), s);
    paddle::Tensor dx = g_prim.add(gx_from_v, gx_from_s);
    if (need_cast) {
      dx = g_prim.cast(dx, orig_dtype);
    }
    g_prim.set_output(dx, grad_x);
  }
}

}  // namespace

extern "C" __attribute__((visibility("default"))) int
install_silu_double_grad_hook(const char* libpaddle_path,
                              char* err_buf,
                              size_t err_buf_len) {
  std::lock_guard<std::mutex> lock(g_hook_mutex);
  if (err_buf && err_buf_len > 0) {
    err_buf[0] = '\0';
  }
  if (g_installed) {
    return 0;
  }
  if (!libpaddle_path || libpaddle_path[0] == '\0') {
    ppsci_got_patch::set_err(err_buf, err_buf_len, "libpaddle_path is empty");
    return -1;
  }

  void* handle = dlopen(libpaddle_path, RTLD_LAZY | RTLD_NOLOAD);
  if (!handle) {
    const char* dl_err = dlerror();
    if (err_buf && err_buf_len > 0) {
      std::snprintf(err_buf, err_buf_len,
                    "dlopen(RTLD_NOLOAD) failed for %s: %s", libpaddle_path,
                    dl_err ? dl_err : "unknown error");
    }
    return -2;
  }

  PrimFuncs resolved{};
  const bool ok =
      ppsci_got_patch::resolve_sym(
          handle, "_ZN6paddle4prim7sigmoidINS_6TensorEEES2_RKS2_",
          &resolved.sigmoid, err_buf, err_buf_len) &&
      ppsci_got_patch::resolve_sym(
          handle,
          "_ZN6paddle4prim5scaleINS_6TensorEEES2_RKS2_RKNS_12experimental10ScalarBaseIS2_EES9_b",
          &resolved.scale, err_buf, err_buf_len) &&
      ppsci_got_patch::resolve_sym(
          handle, "_ZN6paddle4prim8multiplyINS_6TensorEEES2_RKS2_S4_",
          &resolved.multiply, err_buf, err_buf_len) &&
      ppsci_got_patch::resolve_sym(
          handle, "_ZN6paddle4prim8subtractINS_6TensorEEES2_RKS2_S4_",
          &resolved.subtract, err_buf, err_buf_len) &&
      ppsci_got_patch::resolve_sym(
          handle, "_ZN6paddle4prim3addINS_6TensorEEES2_RKS2_S4_",
          &resolved.add, err_buf, err_buf_len) &&
      ppsci_got_patch::resolve_sym(
          handle, "_ZN6paddle4prim4castINS_6TensorEEES2_RKS2_N3phi8DataTypeE",
          &resolved.cast, err_buf, err_buf_len) &&
      ppsci_got_patch::resolve_sym(
          handle, "_ZN6paddle4prim10set_outputINS_6TensorEEEvRKS2_PS2_",
          &resolved.set_output, err_buf, err_buf_len);
  dlclose(handle);
  if (!ok) {
    return -3;
  }

  g_prim = resolved;

  ppsci_got_patch::GotPatchCtx ctx{};
  ctx.target_path = libpaddle_path;
  ctx.symbol_name =
      "_ZN6paddle4prim16silu_double_gradINS_6TensorEEEvRKS2_S4_S4_S4_PS2_S5_";
  ctx.new_fn = reinterpret_cast<void*>(&custom_silu_double_grad);
  ctx.patched = false;
  ctx.found_lib = false;
  ctx.err_buf = err_buf;
  ctx.err_buf_len = err_buf_len;

  dl_iterate_phdr(&ppsci_got_patch::patch_got_callback, &ctx);

  if (!ctx.patched) {
    if (err_buf && err_buf_len > 0 && err_buf[0] == '\0') {
      if (!ctx.found_lib) {
        ppsci_got_patch::set_err(err_buf, err_buf_len,
                                 "libpaddle.so not found in dl_iterate_phdr");
      } else {
        ppsci_got_patch::set_err(
            err_buf, err_buf_len,
            "silu_double_grad JUMP_SLOT not found in libpaddle.so");
      }
    }
    return -4;
  }

  g_installed = true;
  return 0;
}
"""
)


class _SiluDoubleGradBuildSpec(NamedTuple):
    libpaddle_path: str
    so_path: str
    cxx_cmd: List[str]
    cxx11_abi: int
    paddle_include: str
    paddle_lib_dir: str
    phi_lib_stem: str


def _resolve_silu_double_grad_build_spec(
    paddle: Any,
) -> Optional[_SiluDoubleGradBuildSpec]:
    """Probe platform, ABI, headers, compiler, and cache path for the hook."""
    probed = _probe_linux_libpaddle(paddle, "silu_double_grad")
    if probed is None:
        return None
    arch, libpaddle_path, libpaddle = probed

    if not hasattr(libpaddle, _SILU_DOUBLE_GRAD_SYMBOL):
        _LOGGER.warning(
            "[paddle_patch:silu_double_grad] target symbol %s not found in %s; "
            "skipping.",
            _SILU_DOUBLE_GRAD_SYMBOL,
            libpaddle_path,
        )
        return None

    if hasattr(libpaddle, _SILU_DOUBLE_GRAD_ABI1_SYMBOL):
        cxx11_abi = 1
    elif hasattr(libpaddle, _SILU_DOUBLE_GRAD_ABI0_SYMBOL):
        cxx11_abi = 0
    else:
        _LOGGER.warning(
            "[paddle_patch:silu_double_grad] could not detect CXX11 ABI in %s; "
            "skipping.",
            libpaddle_path,
        )
        return None

    paddle_include = paddle.sysconfig.get_include()
    tensor_header = os.path.join(
        paddle_include, "paddle", "phi", "api", "include", "tensor.h"
    )
    if not os.path.isfile(tensor_header):
        _LOGGER.warning(
            "[paddle_patch:silu_double_grad] Paddle header not found at %s; skipping.",
            tensor_header,
        )
        return None

    paddle_lib_dir = paddle.sysconfig.get_lib()
    if os.path.isfile(os.path.join(paddle_lib_dir, "libphi_core.so")):
        phi_lib_stem = "phi_core"
    elif os.path.isfile(os.path.join(paddle_lib_dir, "libphi.so")):
        phi_lib_stem = "phi"
    else:
        _LOGGER.warning(
            "[paddle_patch:silu_double_grad] neither libphi_core.so nor libphi.so "
            "found in %s; skipping.",
            paddle_lib_dir,
        )
        return None

    cxx_info = _find_cxx_compiler()
    if cxx_info is None:
        _LOGGER.warning(
            "[paddle_patch:silu_double_grad] no C++ compiler found (checked CXX, "
            "g++, c++, clang++); skipping."
        )
        return None
    cxx_cmd, cxx_realpath = cxx_info

    cache_dir = _get_patch_cache_dir("silu_double_grad")
    if cache_dir is None:
        return None

    try:
        libpaddle_st = os.stat(libpaddle_path)
        cxx_st = os.stat(cxx_realpath)
    except OSError as exc:
        _LOGGER.warning(
            "[paddle_patch:silu_double_grad] failed to stat build inputs: %s; "
            "skipping.",
            exc,
        )
        return None

    key_parts = [
        _SILU_DOUBLE_GRAD_HOOK_SRC,
        arch,
        str(cxx11_abi),
        phi_lib_stem,
        paddle_lib_dir,
        paddle_include,
        libpaddle_path,
        str(libpaddle_st.st_size),
        str(libpaddle_st.st_mtime_ns),
        cxx_realpath,
        str(cxx_st.st_size),
        str(cxx_st.st_mtime_ns),
        "\x1f".join(cxx_cmd[1:]),
        str(getattr(paddle.version, "commit", "")),
    ]
    cache_key = hashlib.sha256("\0".join(key_parts).encode("utf-8")).hexdigest()[:16]
    so_path = os.path.join(cache_dir, f"silu_double_grad_hook_{cache_key}.so")

    return _SiluDoubleGradBuildSpec(
        libpaddle_path=libpaddle_path,
        so_path=so_path,
        cxx_cmd=cxx_cmd,
        cxx11_abi=cxx11_abi,
        paddle_include=paddle_include,
        paddle_lib_dir=paddle_lib_dir,
        phi_lib_stem=phi_lib_stem,
    )


def apply_silu_double_grad_patch() -> bool:
    """Patch Eager C++ silu_double_grad via a cached Linux .got.plt hook.

    Fixes:
    - Eliminates dependency on forward output `out` in Eager `silu_double_grad`,
      fixing 3rd-order derivative corruption when forward output is detached or
      garbage-collected.
    - Computes reverse-mode AD in exact `(out_grad * s) * (1 + x * (1 - s))`
      order with FP32 upcasting for FP16/BF16, matching PyTorch precision and
      preventing extreme-value instability while keeping native fused forward
      and 1st-order backward kernels untouched.
    """
    paddle, _, _, _ = _paddle_mods()
    state = _get_state()
    if "silu_double_grad" in state["applied"]:
        return False

    spec = _resolve_silu_double_grad_build_spec(paddle)
    if spec is None:
        return False

    built_so = _compile_native_hook_so(
        patch_name="silu_double_grad",
        so_path=spec.so_path,
        source_code=_SILU_DOUBLE_GRAD_HOOK_SRC,
        cmd_builder=lambda tmp_cc, tmp_so: [
            *spec.cxx_cmd,
            "-O2",
            "-std=c++17",
            "-pipe",
            "-shared",
            "-fPIC",
            "-fvisibility=hidden",
            f"-D_GLIBCXX_USE_CXX11_ABI={spec.cxx11_abi}",
            f"-I{spec.paddle_include}",
            tmp_cc,
            f"-L{spec.paddle_lib_dir}",
            f"-l{spec.phi_lib_stem}",
            f"-Wl,-rpath,{spec.paddle_lib_dir}",
            "-ldl",
            "-o",
            tmp_so,
        ],
    )
    if built_so is None:
        return False

    install_lock = state.setdefault("native_install_lock", threading.Lock())
    with install_lock:
        if "silu_double_grad" in state["applied"]:
            return False

        try:
            lib = ctypes.CDLL(built_so)
            install_fn = lib.install_silu_double_grad_hook
        except (OSError, AttributeError) as exc:
            _LOGGER.warning(
                "[paddle_patch:silu_double_grad] failed to load hook %s: %s; skipping.",
                built_so,
                exc,
            )
            return False

        install_fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
        install_fn.restype = ctypes.c_int
        err_buf = ctypes.create_string_buffer(512)
        rc = install_fn(os.fsencode(spec.libpaddle_path), err_buf, len(err_buf))
        if rc != 0:
            err_msg = err_buf.value.decode("utf-8", errors="replace") or f"code {rc}"
            _LOGGER.warning(
                "[paddle_patch:silu_double_grad] hook installation failed: %s; skipping.",
                err_msg,
            )
            return False

        state["native_handles"]["silu_double_grad"] = lib
        state["applied"].add("silu_double_grad")
        return True


# ---------------------------------------------------------------------------
# 8b. CINN CPU kernel dispatch native GOT hook patch (PIR / CINN + CUDA Graph)
# ---------------------------------------------------------------------------

_CINN_CPU_KERNEL_SYMBOL = (
    "_ZN6paddle7dialect22CanGroupOpRunCpuKernelERKSt6vectorIN3pir5ValueESaIS3_EES7_"
)

_CINN_CPU_KERNEL_HOOK_SRC = (
    _LINUX_GOT_PATCH_HELPERS_SRC
    + r"""
#include <atomic>
#include <type_traits>
#include <vector>

#include "paddle/pir/include/core/builtin_type.h"
#include "paddle/pir/include/core/value.h"

namespace {

static_assert(sizeof(pir::Value) == sizeof(void*),
              "unexpected pir::Value layout");
static_assert(std::is_trivially_copyable_v<pir::Value>,
              "pir::Value must be trivially copyable");
static_assert(sizeof(pir::Type) == sizeof(void*),
              "unexpected pir::Type layout");
static_assert(std::is_trivially_copyable_v<pir::Type>,
              "pir::Type must be trivially copyable");
static_assert(sizeof(pir::DenseTensorType) == sizeof(void*),
              "unexpected pir::DenseTensorType layout");
static_assert(std::is_trivially_copyable_v<pir::DenseTensorType>,
              "pir::DenseTensorType must be trivially copyable");
static_assert(sizeof(pir::TypeId) == sizeof(void*),
              "unexpected pir::TypeId layout");
static_assert(std::is_trivially_copyable_v<pir::TypeId>,
              "pir::TypeId must be trivially copyable");

constexpr const char* kCanGroupOpRunCpuKernelSym =
    "_ZN6paddle7dialect22CanGroupOpRunCpuKernelERKSt6vectorIN3pir5ValueESaIS3_EES7_";

using CanGroupOpRunCpuKernelFn = bool (*)(const std::vector<pir::Value>&,
                                          const std::vector<pir::Value>&);
using ValueBoolFn = bool (*)(const pir::Value*);
using ValueTypeFn = pir::Type (*)(const pir::Value*);
using TypeIdFn = pir::TypeId (*)(pir::Type*);
using DenseDynCastFn = pir::DenseTensorType (*)(pir::Type);
using DenseDtypeFn = pir::Type (*)(const pir::DenseTensorType*);

constexpr size_t kMaxDynCastFns = 2;
constexpr size_t kMaxFloatTypeIds = 12;

struct PirCpuKernelFuncs {
  CanGroupOpRunCpuKernelFn orig_can_group_op_run_cpu_kernel;
  ValueBoolFn value_bool;
  ValueTypeFn value_type;
  TypeIdFn type_id;
  DenseDtypeFn dense_dtype;
  DenseDynCastFn dense_dyn_cast[kMaxDynCastFns];
  size_t dense_dyn_cast_count;
  void* float_type_ids[kMaxFloatTypeIds];
  size_t float_type_id_count;
};

std::mutex g_cinn_hook_mutex;
bool g_cinn_installed = false;
PirCpuKernelFuncs g_pir{};
std::atomic<const PirCpuKernelFuncs*> g_pir_ptr{nullptr};

void append_unique_type_id(PirCpuKernelFuncs* out, void* tid) {
  if (!tid || out->float_type_id_count >= kMaxFloatTypeIds) {
    return;
  }
  for (size_t i = 0; i < out->float_type_id_count; ++i) {
    if (out->float_type_ids[i] == tid) {
      return;
    }
  }
  out->float_type_ids[out->float_type_id_count++] = tid;
}

bool collect_float_type_ids(void* handle,
                            bool require_core_floats,
                            PirCpuKernelFuncs* out,
                            char* err_buf,
                            size_t err_buf_len) {
  constexpr const char* kRequiredFloatSyms[] = {
      "_ZN3pir6detail14TypeIdResolverINS_11Float16TypeEE3id_E",
      "_ZN3pir6detail14TypeIdResolverINS_12BFloat16TypeEE3id_E",
      "_ZN3pir6detail14TypeIdResolverINS_11Float32TypeEE3id_E",
      "_ZN3pir6detail14TypeIdResolverINS_11Float64TypeEE3id_E",
  };
  constexpr const char* kOptionalFloatSyms[] = {
      "_ZN3pir6detail14TypeIdResolverINS_16Float8E4M3FNTypeEE3id_E",
      "_ZN3pir6detail14TypeIdResolverINS_14Float8E5M2TypeEE3id_E",
  };

  for (const char* sym : kRequiredFloatSyms) {
    void* addr = dlsym(handle, sym);
    if (!addr) {
      if (require_core_floats) {
        if (err_buf && err_buf_len > 0) {
          std::snprintf(err_buf, err_buf_len, "dlsym failed for symbol: %s",
                        sym);
        }
        return false;
      }
      continue;
    }
    append_unique_type_id(out, addr);
  }
  for (const char* sym : kOptionalFloatSyms) {
    append_unique_type_id(out, dlsym(handle, sym));
  }
  return true;
}

pir::DenseTensorType dyn_cast_dense_tensor_type(const PirCpuKernelFuncs* pir,
                                                pir::Type t) {
  for (size_t i = 0; i < pir->dense_dyn_cast_count; ++i) {
    pir::DenseTensorType dense = pir->dense_dyn_cast[i](t);
    if (dense) {
      return dense;
    }
  }
  return pir::DenseTensorType();
}

bool is_float_type_id(const PirCpuKernelFuncs* pir, void* tid) {
  for (size_t i = 0; i < pir->float_type_id_count; ++i) {
    if (pir->float_type_ids[i] == tid) {
      return true;
    }
  }
  return false;
}

bool custom_can_group_op_run_cpu_kernel(
    const std::vector<pir::Value>& vec_inputs,
    const std::vector<pir::Value>& vec_outputs) {
  // Keep zero-input floating-point CINN subgraphs (such as [1, 1] jvp tangents)
  // on the GPU stream. CPU lowering inserts pd_op.memcpy_h2d on kH2DStream and
  // causes CUDA error(905) during CUDA Graph capture. Keep integer and bool
  // subgraphs on Paddle's original heuristic.
  const PirCpuKernelFuncs* pir = g_pir_ptr.load(std::memory_order_acquire);
  bool has_input = false;
  for (const pir::Value& in : vec_inputs) {
    if (pir->value_bool(&in) && pir->value_type(&in)) {
      has_input = true;
      break;
    }
  }
  if (!has_input) {
    for (const pir::Value& out : vec_outputs) {
      if (!pir->value_bool(&out)) {
        continue;
      }
      pir::Type out_type = pir->value_type(&out);
      if (!out_type) {
        continue;
      }
      pir::DenseTensorType dense_type = dyn_cast_dense_tensor_type(pir, out_type);
      if (!dense_type) {
        continue;
      }
      pir::Type dtype = pir->dense_dtype(&dense_type);
      if (!dtype) {
        continue;
      }
      void* tid = static_cast<void*>(pir->type_id(&dtype));
      if (is_float_type_id(pir, tid)) {
        return false;
      }
    }
  }
  return pir->orig_can_group_op_run_cpu_kernel(vec_inputs, vec_outputs);
}

}  // namespace

extern "C" __attribute__((visibility("default"))) int
install_cinn_cpu_kernel_hook(const char* libpaddle_path,
                             const char* libcinnapi_path,
                             char* err_buf,
                             size_t err_buf_len) {
  std::lock_guard<std::mutex> lock(g_cinn_hook_mutex);
  if (err_buf && err_buf_len > 0) {
    err_buf[0] = '\0';
  }
  if (g_cinn_installed) {
    return 0;
  }
  if (!libpaddle_path || libpaddle_path[0] == '\0') {
    ppsci_got_patch::set_err(err_buf, err_buf_len, "libpaddle_path is empty");
    return -1;
  }

  void* lp_handle = dlopen(libpaddle_path, RTLD_LAZY | RTLD_NOLOAD);
  if (!lp_handle) {
    const char* dl_err = dlerror();
    if (err_buf && err_buf_len > 0) {
      std::snprintf(err_buf, err_buf_len,
                    "dlopen(RTLD_NOLOAD) failed for %s: %s", libpaddle_path,
                    dl_err ? dl_err : "unknown error");
    }
    return -2;
  }

  PirCpuKernelFuncs resolved{};
  DenseDynCastFn lp_dyn_cast = nullptr;
  const bool ok =
      ppsci_got_patch::resolve_sym(
          lp_handle, kCanGroupOpRunCpuKernelSym,
          &resolved.orig_can_group_op_run_cpu_kernel, err_buf, err_buf_len) &&
      ppsci_got_patch::resolve_sym(
          lp_handle, "_ZNK3pir5ValuecvbEv", &resolved.value_bool, err_buf,
          err_buf_len) &&
      ppsci_got_patch::resolve_sym(
          lp_handle, "_ZNK3pir5Value4typeEv", &resolved.value_type, err_buf,
          err_buf_len) &&
      ppsci_got_patch::resolve_sym(
          lp_handle, "_ZN3pir4Type7type_idEv", &resolved.type_id, err_buf,
          err_buf_len) &&
      ppsci_got_patch::resolve_sym(
          lp_handle, "_ZN3pir15DenseTensorType13dyn_cast_implENS_4TypeE",
          &lp_dyn_cast, err_buf, err_buf_len) &&
      ppsci_got_patch::resolve_sym(
          lp_handle, "_ZNK3pir15DenseTensorType5dtypeEv", &resolved.dense_dtype,
          err_buf, err_buf_len) &&
      collect_float_type_ids(lp_handle, true, &resolved, err_buf, err_buf_len);
  dlclose(lp_handle);
  if (!ok) {
    return -3;
  }
  resolved.dense_dyn_cast[resolved.dense_dyn_cast_count++] = lp_dyn_cast;

  // Also collect PIR TypeId addresses from libcinnapi.so when present, because
  // libpaddle.so and libcinnapi.so can hold distinct static TypeIdResolver copies.
  if (libcinnapi_path && libcinnapi_path[0] != '\0') {
    void* cinn_handle = dlopen(libcinnapi_path, RTLD_LAZY | RTLD_NOLOAD);
    if (cinn_handle) {
      DenseDynCastFn cinn_dyn_cast = reinterpret_cast<DenseDynCastFn>(
          dlsym(cinn_handle,
                "_ZN3pir15DenseTensorType13dyn_cast_implENS_4TypeE"));
      if (cinn_dyn_cast && cinn_dyn_cast != lp_dyn_cast) {
        resolved.dense_dyn_cast[resolved.dense_dyn_cast_count++] =
            cinn_dyn_cast;
      }
      collect_float_type_ids(cinn_handle, false, &resolved, nullptr, 0);
      dlclose(cinn_handle);
    }
  }

  g_pir = resolved;
  g_pir_ptr.store(&g_pir, std::memory_order_release);

  ppsci_got_patch::GotPatchCtx ctx{};
  ctx.target_path = libpaddle_path;
  ctx.symbol_name = kCanGroupOpRunCpuKernelSym;
  ctx.new_fn = reinterpret_cast<void*>(&custom_can_group_op_run_cpu_kernel);
  ctx.patched = false;
  ctx.found_lib = false;
  ctx.err_buf = err_buf;
  ctx.err_buf_len = err_buf_len;

  dl_iterate_phdr(&ppsci_got_patch::patch_got_callback, &ctx);

  if (!ctx.patched) {
    if (err_buf && err_buf_len > 0 && err_buf[0] == '\0') {
      if (!ctx.found_lib) {
        ppsci_got_patch::set_err(err_buf, err_buf_len,
                                 "libpaddle.so not found in dl_iterate_phdr");
      } else {
        ppsci_got_patch::set_err(
            err_buf, err_buf_len,
            "CanGroupOpRunCpuKernel JUMP_SLOT not found in libpaddle.so");
      }
    }
    return -4;
  }

  g_cinn_installed = true;
  return 0;
}
"""
)


class _CinnCpuKernelBuildSpec(NamedTuple):
    libpaddle_path: str
    libcinnapi_path: str
    so_path: str
    cxx_cmd: List[str]
    paddle_include: str


def _resolve_cinn_cpu_kernel_build_spec(
    paddle: Any,
) -> Optional[_CinnCpuKernelBuildSpec]:
    """Probe platform, symbols, PIR headers, compiler, and cache path."""
    probed = _probe_linux_libpaddle(paddle, "cinn_cpu_kernel")
    if probed is None:
        return None
    arch, libpaddle_path, libpaddle = probed

    if not hasattr(libpaddle, _CINN_CPU_KERNEL_SYMBOL):
        _LOGGER.warning(
            "[paddle_patch:cinn_cpu_kernel] target symbol %s not found in %s; "
            "skipping.",
            _CINN_CPU_KERNEL_SYMBOL,
            libpaddle_path,
        )
        return None

    paddle_include = paddle.sysconfig.get_include()
    for rel_header in (
        ("paddle", "pir", "include", "core", "value.h"),
        ("paddle", "pir", "include", "core", "builtin_type.h"),
    ):
        header_path = os.path.join(paddle_include, *rel_header)
        if not os.path.isfile(header_path):
            _LOGGER.warning(
                "[paddle_patch:cinn_cpu_kernel] PIR header not found at %s; skipping.",
                header_path,
            )
            return None

    paddle_lib_dir = paddle.sysconfig.get_lib()
    raw_libcinnapi = os.path.join(paddle_lib_dir, "libcinnapi.so")
    libcinnapi_path = (
        os.path.realpath(raw_libcinnapi) if os.path.isfile(raw_libcinnapi) else ""
    )

    cxx_info = _find_cxx_compiler()
    if cxx_info is None:
        _LOGGER.warning(
            "[paddle_patch:cinn_cpu_kernel] no C++ compiler found (checked CXX, "
            "g++, c++, clang++); skipping."
        )
        return None
    cxx_cmd, cxx_realpath = cxx_info

    cache_dir = _get_patch_cache_dir("cinn_cpu_kernel")
    if cache_dir is None:
        return None

    try:
        libpaddle_st = os.stat(libpaddle_path)
        cxx_st = os.stat(cxx_realpath)
    except OSError as exc:
        _LOGGER.warning(
            "[paddle_patch:cinn_cpu_kernel] failed to stat build inputs: %s; skipping.",
            exc,
        )
        return None

    key_parts = [
        _CINN_CPU_KERNEL_HOOK_SRC,
        arch,
        paddle_include,
        libpaddle_path,
        str(libpaddle_st.st_size),
        str(libpaddle_st.st_mtime_ns),
        cxx_realpath,
        str(cxx_st.st_size),
        str(cxx_st.st_mtime_ns),
        "\x1f".join(cxx_cmd[1:]),
        str(getattr(paddle.version, "commit", "")),
    ]
    cache_key = hashlib.sha256("\0".join(key_parts).encode("utf-8")).hexdigest()[:16]
    so_path = os.path.join(cache_dir, f"cinn_cpu_kernel_hook_{cache_key}.so")

    return _CinnCpuKernelBuildSpec(
        libpaddle_path=libpaddle_path,
        libcinnapi_path=libcinnapi_path,
        so_path=so_path,
        cxx_cmd=cxx_cmd,
        paddle_include=paddle_include,
    )


def apply_cinn_cpu_kernel_patch() -> bool:
    """Patch PIR CanGroupOpRunCpuKernel via a cached Linux .got.plt hook.

    Fixes:
    - Upstream Paddle CINN lowers zero-input floating-point subgraphs with
      numel <= 4 (such as [1, 1] jvp tangents) onto CPU.
    - CPU lowering inserts pd_op.memcpy_h2d on kH2DStream. Combined with
      CinnJitInstruction shadowing InstructionBase::dev_ctx_, PirStreamAnalyzer
      emits cross-step stream events that abort CUDA Graph capture with
      CUDA error(905) (cudaErrorStreamCaptureIsolation).
    - Returning false for zero-input floating-point outputs keeps small float
      tensors on the GPU stream. Integer and bool subgraphs remain on Paddle's
      original heuristic.
    """
    paddle, _, _, _ = _paddle_mods()
    state = _get_state()
    if "cinn_cpu_kernel" in state["applied"]:
        return False

    if not paddle.is_compiled_with_cinn():
        return False

    spec = _resolve_cinn_cpu_kernel_build_spec(paddle)
    if spec is None:
        return False

    built_so = _compile_native_hook_so(
        patch_name="cinn_cpu_kernel",
        so_path=spec.so_path,
        source_code=_CINN_CPU_KERNEL_HOOK_SRC,
        cmd_builder=lambda tmp_cc, tmp_so: [
            *spec.cxx_cmd,
            "-O2",
            "-std=c++17",
            "-pipe",
            "-shared",
            "-fPIC",
            "-fvisibility=hidden",
            f"-I{spec.paddle_include}",
            tmp_cc,
            "-ldl",
            "-o",
            tmp_so,
        ],
    )
    if built_so is None:
        return False

    install_lock = state.setdefault("native_install_lock", threading.Lock())
    with install_lock:
        if "cinn_cpu_kernel" in state["applied"]:
            return False

        try:
            lib = ctypes.CDLL(built_so)
            install_fn = lib.install_cinn_cpu_kernel_hook
        except (OSError, AttributeError) as exc:
            _LOGGER.warning(
                "[paddle_patch:cinn_cpu_kernel] failed to load hook %s: %s; skipping.",
                built_so,
                exc,
            )
            return False

        install_fn.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        install_fn.restype = ctypes.c_int
        err_buf = ctypes.create_string_buffer(512)
        rc = install_fn(
            os.fsencode(spec.libpaddle_path),
            os.fsencode(spec.libcinnapi_path),
            err_buf,
            len(err_buf),
        )
        if rc != 0:
            err_msg = err_buf.value.decode("utf-8", errors="replace") or f"code {rc}"
            _LOGGER.warning(
                "[paddle_patch:cinn_cpu_kernel] hook installation failed: %s; skipping.",
                err_msg,
            )
            return False

        state["native_handles"]["cinn_cpu_kernel"] = lib
        state["applied"].add("cinn_cpu_kernel")
        return True


# ---------------------------------------------------------------------------
# Shared libphi_gpu.so / libphi_core.so native GOT hook helpers (8c, 8d, 8e)
# ---------------------------------------------------------------------------


class _LibPhiGpuHookBuildSpec(NamedTuple):
    libphi_core_path: str
    libphi_gpu_path: str
    so_path: str
    cxx_cmd: List[str]
    paddle_include: str


def _resolve_libphi_gpu_hook_build_spec(
    paddle: Any,
    patch_name: str,
    source_code: str,
    required_headers: Sequence[Tuple[str, ...]],
) -> Optional[_LibPhiGpuHookBuildSpec]:
    """Probe platform, libphi libraries, headers, compiler, and cache path."""
    system = platform.system()
    arch = platform.machine()
    if system != "Linux" or arch not in ("x86_64", "aarch64"):
        _LOGGER.warning(
            "[paddle_patch:%s] unsupported platform %s/%s; skipping.",
            patch_name,
            system,
            arch,
        )
        return None

    paddle_lib_dir = paddle.sysconfig.get_lib()
    raw_core = os.path.join(paddle_lib_dir, "libphi_core.so")
    raw_gpu = os.path.join(paddle_lib_dir, "libphi_gpu.so")
    if not (os.path.isfile(raw_core) and os.path.isfile(raw_gpu)):
        _LOGGER.warning(
            "[paddle_patch:%s] libphi_core.so or libphi_gpu.so "
            "not found in %s; skipping.",
            patch_name,
            paddle_lib_dir,
        )
        return None
    libphi_core_path = os.path.realpath(raw_core)
    libphi_gpu_path = os.path.realpath(raw_gpu)

    paddle_include = paddle.sysconfig.get_include()
    for rel_header in required_headers:
        header_path = os.path.join(paddle_include, *rel_header)
        if not os.path.isfile(header_path):
            _LOGGER.warning(
                "[paddle_patch:%s] header not found at %s; skipping.",
                patch_name,
                header_path,
            )
            return None

    cxx_info = _find_cxx_compiler()
    if cxx_info is None:
        _LOGGER.warning(
            "[paddle_patch:%s] no C++ compiler found; skipping.",
            patch_name,
        )
        return None
    cxx_cmd, cxx_realpath = cxx_info

    cache_dir = _get_patch_cache_dir(patch_name)
    if cache_dir is None:
        return None

    try:
        core_st = os.stat(libphi_core_path)
        gpu_st = os.stat(libphi_gpu_path)
        cxx_st = os.stat(cxx_realpath)
    except OSError as exc:
        _LOGGER.warning(
            "[paddle_patch:%s] failed to stat build inputs: %s; skipping.",
            patch_name,
            exc,
        )
        return None

    key_parts = [
        source_code,
        arch,
        paddle_include,
        libphi_core_path,
        str(core_st.st_size),
        str(core_st.st_mtime_ns),
        libphi_gpu_path,
        str(gpu_st.st_size),
        str(gpu_st.st_mtime_ns),
        cxx_realpath,
        str(cxx_st.st_size),
        str(cxx_st.st_mtime_ns),
        "\x1f".join(cxx_cmd[1:]),
        str(getattr(paddle.version, "commit", "")),
    ]
    cache_key = hashlib.sha256("\0".join(key_parts).encode("utf-8")).hexdigest()[:16]
    so_path = os.path.join(cache_dir, f"{patch_name}_hook_{cache_key}.so")

    return _LibPhiGpuHookBuildSpec(
        libphi_core_path=libphi_core_path,
        libphi_gpu_path=libphi_gpu_path,
        so_path=so_path,
        cxx_cmd=cxx_cmd,
        paddle_include=paddle_include,
    )


def _install_libphi_gpu_hook(
    patch_name: str,
    source_code: str,
    install_symbol: str,
    required_headers: Sequence[Tuple[str, ...]],
) -> bool:
    """Build, load, and install a libphi_gpu.so/libphi_core.so .got.plt hook idempotently."""
    paddle, _, _, _ = _paddle_mods()
    state = _get_state()
    if patch_name in state["applied"]:
        return False

    if not paddle.is_compiled_with_cuda():
        return False

    spec = _resolve_libphi_gpu_hook_build_spec(
        paddle, patch_name, source_code, required_headers
    )
    if spec is None:
        return False

    built_so = _compile_native_hook_so(
        patch_name=patch_name,
        so_path=spec.so_path,
        source_code=source_code,
        cmd_builder=lambda tmp_cc, tmp_so: [
            *spec.cxx_cmd,
            "-O2",
            "-std=c++17",
            "-pipe",
            "-shared",
            "-fPIC",
            "-fvisibility=hidden",
            f"-I{spec.paddle_include}",
            tmp_cc,
            "-ldl",
            "-o",
            tmp_so,
        ],
    )
    if built_so is None:
        return False

    install_lock = state.setdefault("native_install_lock", threading.Lock())
    with install_lock:
        if patch_name in state["applied"]:
            return False

        try:
            lib = ctypes.CDLL(built_so)
            install_fn = getattr(lib, install_symbol)
        except (OSError, AttributeError) as exc:
            _LOGGER.warning(
                "[paddle_patch:%s] failed to load hook %s: %s; skipping.",
                patch_name,
                built_so,
                exc,
            )
            return False

        install_fn.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        install_fn.restype = ctypes.c_int
        err_buf = ctypes.create_string_buffer(512)
        rc = install_fn(
            os.fsencode(spec.libphi_core_path),
            os.fsencode(spec.libphi_gpu_path),
            err_buf,
            len(err_buf),
        )
        if rc != 0:
            err_msg = err_buf.value.decode("utf-8", errors="replace") or f"code {rc}"
            _LOGGER.warning(
                "[paddle_patch:%s] hook installation failed: %s; skipping.",
                patch_name,
                err_msg,
            )
            return False

        state["native_handles"][patch_name] = lib
        state["applied"].add(patch_name)
        return True


# ---------------------------------------------------------------------------
# 8c. CUDA Graph DeviceContext::GetAllocator GOT hook (libphi_gpu.so)
# ---------------------------------------------------------------------------

_CUDA_GRAPH_ALLOCATOR_HOOK_SRC = (
    _LINUX_GOT_PATCH_HELPERS_SRC
    + r"""
#include <atomic>
#include <memory>
#include <thread>

#include "paddle/utils/optional.h"
namespace {

constexpr const char* kGetAllocatorSym =
    "_ZNK3phi13DeviceContext12GetAllocatorEv";
constexpr const char* kGetCgAllocatorSym =
    "_ZNK3phi13DeviceContext21GetCUDAGraphAllocatorEv";
constexpr const char* kIsCgAllocValidSym =
    "_ZNK3phi13DeviceContext25IsCUDAGraphAllocatorValidEv";
constexpr const char* kCapturingGraphSym =
    "_ZN3phi8backends3gpu9CUDAGraph16capturing_graph_E";
constexpr const char* kCapturingThreadIdSym =
    "_ZN3phi8backends3gpu9CUDAGraph20capturing_thread_id_E";

using GetAllocFn = const void* (*)(const void*);
using IsCgValidFn = bool (*)(const void*);

static_assert(sizeof(std::unique_ptr<char>) == sizeof(void*),
              "std::unique_ptr expected to be pointer-sized");

struct CgAllocFuncs {
  GetAllocFn orig_get_alloc;
  GetAllocFn get_cg_alloc;
  IsCgValidFn is_cg_alloc_valid;
  const std::unique_ptr<char>* capturing_graph;
  const paddle::optional<std::thread::id>* capturing_thread_id;
};

CgAllocFuncs g_cg_alloc{};
std::atomic<const CgAllocFuncs*> g_cg_alloc_ptr{nullptr};
std::mutex g_cg_alloc_mutex;
bool g_cg_alloc_installed = false;

const void* custom_get_allocator(const void* self) {
  const CgAllocFuncs* f = g_cg_alloc_ptr.load(std::memory_order_acquire);
  if (__builtin_expect(f->capturing_graph->get() != nullptr, 0)) {
    const auto& tid = *f->capturing_thread_id;
    if ((!tid.is_initialized() || tid.get() == std::this_thread::get_id()) &&
        f->is_cg_alloc_valid(self)) {
      return f->get_cg_alloc(self);
    }
  }
  return f->orig_get_alloc(self);
}

}  // namespace

extern "C" __attribute__((visibility("default"))) int
install_cuda_graph_allocator_hook(const char* libphi_core_path,
                                  const char* libphi_gpu_path,
                                  char* err_buf,
                                  size_t err_buf_len) {
  std::lock_guard<std::mutex> lock(g_cg_alloc_mutex);
  if (err_buf && err_buf_len > 0) {
    err_buf[0] = '\0';
  }
  if (g_cg_alloc_installed) {
    return 0;
  }
  if (!libphi_core_path || libphi_core_path[0] == '\0' || !libphi_gpu_path ||
      libphi_gpu_path[0] == '\0') {
    ppsci_got_patch::set_err(err_buf, err_buf_len,
                             "libphi_core_path or libphi_gpu_path is empty");
    return -1;
  }

  void* core_handle = dlopen(libphi_core_path, RTLD_LAZY | RTLD_NOLOAD);
  if (!core_handle) {
    const char* dl_err = dlerror();
    if (err_buf && err_buf_len > 0) {
      std::snprintf(err_buf, err_buf_len,
                    "dlopen(RTLD_NOLOAD) failed for %s: %s", libphi_core_path,
                    dl_err ? dl_err : "unknown error");
    }
    return -2;
  }

  CgAllocFuncs resolved{};
  const bool ok =
      ppsci_got_patch::resolve_sym(core_handle, kGetAllocatorSym,
                                   &resolved.orig_get_alloc, err_buf,
                                   err_buf_len) &&
      ppsci_got_patch::resolve_sym(core_handle, kGetCgAllocatorSym,
                                   &resolved.get_cg_alloc, err_buf,
                                   err_buf_len) &&
      ppsci_got_patch::resolve_sym(core_handle, kIsCgAllocValidSym,
                                   &resolved.is_cg_alloc_valid, err_buf,
                                   err_buf_len) &&
      ppsci_got_patch::resolve_sym(core_handle, kCapturingGraphSym,
                                   &resolved.capturing_graph, err_buf,
                                   err_buf_len) &&
      ppsci_got_patch::resolve_sym(core_handle, kCapturingThreadIdSym,
                                   &resolved.capturing_thread_id, err_buf,
                                   err_buf_len);
  dlclose(core_handle);
  if (!ok) {
    return -3;
  }

  g_cg_alloc = resolved;
  g_cg_alloc_ptr.store(&g_cg_alloc, std::memory_order_release);

  ppsci_got_patch::GotPatchCtx ctx{};
  ctx.target_path = libphi_gpu_path;
  ctx.symbol_name = kGetAllocatorSym;
  ctx.new_fn = reinterpret_cast<void*>(&custom_get_allocator);
  ctx.patched = false;
  ctx.found_lib = false;
  ctx.err_buf = err_buf;
  ctx.err_buf_len = err_buf_len;

  dl_iterate_phdr(&ppsci_got_patch::patch_got_callback, &ctx);

  if (!ctx.patched) {
    if (err_buf && err_buf_len > 0 && err_buf[0] == '\0') {
      if (!ctx.found_lib) {
        ppsci_got_patch::set_err(err_buf, err_buf_len,
                                 "libphi_gpu.so not found in dl_iterate_phdr");
      } else {
        ppsci_got_patch::set_err(
            err_buf, err_buf_len,
            "DeviceContext::GetAllocator JUMP_SLOT not found in libphi_gpu.so");
      }
    }
    return -4;
  }

  g_cg_alloc_installed = true;
  return 0;
}
"""
)


def apply_cuda_graph_allocator_patch() -> bool:
    """Patch libphi_gpu.so DeviceContext::GetAllocator via a cached .got.plt hook.

    Fixes:
    - Upstream Paddle GPU kernels that call `dev_ctx.GetAllocator()` directly
      (such as `ReduceGpuKernel`'s global reduction buffer and semaphore
      allocations) receive the main-pool allocator instead of
      `cuda_graph_allocator_` during CUDA Graph capture.
    - Those temporary allocations are immediately freed back to the main pool
      after capture, so later main-pool allocations (e.g. optimizer states)
      can alias captured scratch buffers and be silently overwritten on replay.
    - Redirecting `libphi_gpu.so`'s `DeviceContext::GetAllocator()` slot to
      `GetCUDAGraphAllocator()` while the current thread is capturing isolates
      kernel scratch buffers inside the CUDA Graph private memory pool.
    """
    return _install_libphi_gpu_hook(
        patch_name="cuda_graph_allocator",
        source_code=_CUDA_GRAPH_ALLOCATOR_HOOK_SRC,
        install_symbol="install_cuda_graph_allocator_hook",
        required_headers=(("paddle", "utils", "optional.h"),),
    )


# ---------------------------------------------------------------------------
# 8d. CUDA Graph sync cudaMemcpy(D2D) / cudaMemset GOT hook (libphi_gpu.so)
# ---------------------------------------------------------------------------

_CUDA_GRAPH_STREAM_HOOK_SRC = (
    _LINUX_GOT_PATCH_HELPERS_SRC
    + r"""
#include <atomic>
#include <memory>
#include <thread>
#include <type_traits>

#include "paddle/phi/common/place.h"
#include "paddle/utils/optional.h"

namespace {

constexpr int kCudaSuccess = 0;
constexpr int kCudaMemcpyDeviceToDevice = 3;
constexpr int kCudaStreamCaptureStatusActive = 1;

constexpr const char* kCapturingGraphSym =
    "_ZN3phi8backends3gpu9CUDAGraph16capturing_graph_E";
constexpr const char* kCapturingThreadIdSym =
    "_ZN3phi8backends3gpu9CUDAGraph20capturing_thread_id_E";
constexpr const char* kPoolIsInitializedSym =
    "_ZN3phi17DeviceContextPool13IsInitializedEv";
constexpr const char* kPoolInstanceSym =
    "_ZN3phi17DeviceContextPool8InstanceEv";
constexpr const char* kPoolGetSym =
    "_ZN3phi17DeviceContextPool3GetERKNS_5PlaceE";
constexpr const char* kGpuCtxStreamSym =
    "_ZNK3phi10GPUContext6streamEv";

using CudaMemcpyFn = int (*)(void*, const void*, size_t, int);
using CudaMemcpyAsyncFn = int (*)(void*, const void*, size_t, int, void*);
using CudaMemsetFn = int (*)(void*, int, size_t);
using CudaMemsetAsyncFn = int (*)(void*, int, size_t, void*);
using CudaStreamIsCapturingFn = int (*)(void*, int*);
using CudaGetDeviceFn = int (*)(int*);
using PoolIsInitializedFn = bool (*)();
using PoolInstanceFn = void* (*)();
using PoolGetFn = const void* (*)(void*, const phi::Place&);
using GpuCtxStreamFn = void* (*)(const void*);

static_assert(sizeof(std::unique_ptr<char>) == sizeof(void*),
              "std::unique_ptr expected to be pointer-sized");
static_assert(std::is_trivially_copyable_v<phi::Place>,
              "phi::Place must be trivially copyable");

struct CgStreamFuncs {
  CudaMemcpyFn orig_memcpy;
  CudaMemcpyAsyncFn memcpy_async;
  CudaMemsetFn orig_memset;
  CudaMemsetAsyncFn memset_async;
  CudaStreamIsCapturingFn stream_is_capturing;
  CudaGetDeviceFn get_device;
  const std::unique_ptr<char>* capturing_graph;
  const paddle::optional<std::thread::id>* capturing_thread_id;
  PoolIsInitializedFn pool_is_initialized;
  PoolInstanceFn pool_instance;
  PoolGetFn pool_get;
  GpuCtxStreamFn gpu_ctx_stream;
};

CgStreamFuncs g_cg_stream{};
std::atomic<const CgStreamFuncs*> g_cg_stream_ptr{nullptr};
std::mutex g_cg_stream_mutex;
bool g_cg_stream_installed = false;

bool is_other_thread_capturing(const CgStreamFuncs* f) {
  const auto& tid = *f->capturing_thread_id;
  return tid.is_initialized() && tid.get() != std::this_thread::get_id();
}

void* get_active_capturing_stream(const CgStreamFuncs* f) {
  // Fast-path hint without dereferencing capturing_graph_, which can be
  // concurrently mutated by CUDAGraph::BeginCapture / EndCapture.
  if (__builtin_expect(
          __atomic_load_n(reinterpret_cast<void* const*>(f->capturing_graph),
                          __ATOMIC_ACQUIRE) == nullptr,
          1)) {
    return nullptr;
  }
  if (is_other_thread_capturing(f)) {
    return nullptr;
  }
  if (!f->pool_is_initialized()) {
    return nullptr;
  }
  int cur_dev = -1;
  if (f->get_device(&cur_dev) != kCudaSuccess || cur_dev < 0 || cur_dev > 127) {
    return nullptr;
  }
  phi::Place place;
  place.Reset(phi::AllocationType::GPU, static_cast<int8_t>(cur_dev));
  void* stream = nullptr;
  try {
    void* pool = f->pool_instance();
    const void* dev_ctx = f->pool_get(pool, place);
    if (dev_ctx) {
      stream = f->gpu_ctx_stream(dev_ctx);
    }
  } catch (...) {
    return nullptr;
  }
  if (!stream) {
    return nullptr;
  }
  int status = 0;
  if (f->stream_is_capturing(stream, &status) != kCudaSuccess ||
      status != kCudaStreamCaptureStatusActive) {
    return nullptr;
  }
  // Re-check after cudaStreamIsCapturing to close the BeginCapture window
  // where capturing_graph_ is set before capturing_thread_id_.
  if (is_other_thread_capturing(f)) {
    return nullptr;
  }
  return stream;
}

int custom_cuda_memcpy(void* dst, const void* src, size_t count, int kind) {
  const CgStreamFuncs* f = g_cg_stream_ptr.load(std::memory_order_acquire);
  if (kind == kCudaMemcpyDeviceToDevice) {
    if (void* stream = get_active_capturing_stream(f)) {
      return f->memcpy_async(dst, src, count, kind, stream);
    }
  }
  return f->orig_memcpy(dst, src, count, kind);
}

int custom_cuda_memset(void* dev_ptr, int value, size_t count) {
  const CgStreamFuncs* f = g_cg_stream_ptr.load(std::memory_order_acquire);
  if (void* stream = get_active_capturing_stream(f)) {
    return f->memset_async(dev_ptr, value, count, stream);
  }
  return f->orig_memset(dev_ptr, value, count);
}

}  // namespace

extern "C" __attribute__((visibility("default"))) int
install_cuda_graph_stream_hook(const char* libphi_core_path,
                               const char* libphi_gpu_path,
                               char* err_buf,
                               size_t err_buf_len) {
  std::lock_guard<std::mutex> lock(g_cg_stream_mutex);
  if (err_buf && err_buf_len > 0) {
    err_buf[0] = '\0';
  }
  if (g_cg_stream_installed) {
    return 0;
  }
  if (!libphi_core_path || libphi_core_path[0] == '\0' || !libphi_gpu_path ||
      libphi_gpu_path[0] == '\0') {
    ppsci_got_patch::set_err(err_buf, err_buf_len,
                             "libphi_core_path or libphi_gpu_path is empty");
    return -1;
  }

  void* core_handle = dlopen(libphi_core_path, RTLD_LAZY | RTLD_NOLOAD);
  if (!core_handle) {
    const char* dl_err = dlerror();
    if (err_buf && err_buf_len > 0) {
      std::snprintf(err_buf, err_buf_len,
                    "dlopen(RTLD_NOLOAD) failed for %s: %s", libphi_core_path,
                    dl_err ? dl_err : "unknown error");
    }
    return -2;
  }
  void* gpu_handle = dlopen(libphi_gpu_path, RTLD_LAZY | RTLD_NOLOAD);
  if (!gpu_handle) {
    const char* dl_err = dlerror();
    dlclose(core_handle);
    if (err_buf && err_buf_len > 0) {
      std::snprintf(err_buf, err_buf_len,
                    "dlopen(RTLD_NOLOAD) failed for %s: %s", libphi_gpu_path,
                    dl_err ? dl_err : "unknown error");
    }
    return -2;
  }

  CgStreamFuncs resolved{};
  const bool ok =
      ppsci_got_patch::resolve_sym(gpu_handle, "cudaMemcpy",
                                   &resolved.orig_memcpy, err_buf,
                                   err_buf_len) &&
      ppsci_got_patch::resolve_sym(gpu_handle, "cudaMemcpyAsync",
                                   &resolved.memcpy_async, err_buf,
                                   err_buf_len) &&
      ppsci_got_patch::resolve_sym(gpu_handle, "cudaMemset",
                                   &resolved.orig_memset, err_buf,
                                   err_buf_len) &&
      ppsci_got_patch::resolve_sym(gpu_handle, "cudaMemsetAsync",
                                   &resolved.memset_async, err_buf,
                                   err_buf_len) &&
      ppsci_got_patch::resolve_sym(gpu_handle, "cudaStreamIsCapturing",
                                   &resolved.stream_is_capturing, err_buf,
                                   err_buf_len) &&
      ppsci_got_patch::resolve_sym(gpu_handle, "cudaGetDevice",
                                   &resolved.get_device, err_buf,
                                   err_buf_len) &&
      ppsci_got_patch::resolve_sym(core_handle, kCapturingGraphSym,
                                   &resolved.capturing_graph, err_buf,
                                   err_buf_len) &&
      ppsci_got_patch::resolve_sym(core_handle, kCapturingThreadIdSym,
                                   &resolved.capturing_thread_id, err_buf,
                                   err_buf_len) &&
      ppsci_got_patch::resolve_sym(core_handle, kPoolIsInitializedSym,
                                   &resolved.pool_is_initialized, err_buf,
                                   err_buf_len) &&
      ppsci_got_patch::resolve_sym(core_handle, kPoolInstanceSym,
                                   &resolved.pool_instance, err_buf,
                                   err_buf_len) &&
      ppsci_got_patch::resolve_sym(core_handle, kPoolGetSym,
                                   &resolved.pool_get, err_buf,
                                   err_buf_len) &&
      ppsci_got_patch::resolve_sym(core_handle, kGpuCtxStreamSym,
                                   &resolved.gpu_ctx_stream, err_buf,
                                   err_buf_len);
  dlclose(gpu_handle);
  dlclose(core_handle);
  if (!ok) {
    return -3;
  }

  g_cg_stream = resolved;
  g_cg_stream_ptr.store(&g_cg_stream, std::memory_order_release);

  auto patch_slot = [&](const char* sym, void* new_fn, char* eb, size_t ebl) {
    ppsci_got_patch::GotPatchCtx ctx{};
    ctx.target_path = libphi_gpu_path;
    ctx.symbol_name = sym;
    ctx.new_fn = new_fn;
    ctx.err_buf = eb;
    ctx.err_buf_len = ebl;
    dl_iterate_phdr(&ppsci_got_patch::patch_got_callback, &ctx);
    return ctx;
  };

  auto memcpy_ctx = patch_slot(
      "cudaMemcpy", reinterpret_cast<void*>(&custom_cuda_memcpy),
      err_buf, err_buf_len);
  if (memcpy_ctx.failed) {
    return -5;
  }
  if (!memcpy_ctx.found_lib) {
    ppsci_got_patch::set_err(err_buf, err_buf_len,
                             "libphi_gpu.so not found in dl_iterate_phdr");
    return -4;
  }

  auto memset_ctx = patch_slot(
      "cudaMemset", reinterpret_cast<void*>(&custom_cuda_memset),
      err_buf, err_buf_len);
  if (memset_ctx.failed) {
    if (memcpy_ctx.patched) {
      char rollback_err[256] = {};
      patch_slot("cudaMemcpy", reinterpret_cast<void*>(resolved.orig_memcpy),
                 rollback_err, sizeof(rollback_err));
    }
    return -5;
  }

  // Either JUMP_SLOT suffices in case a newer Paddle build has already removed
  // sync calls for one of the two APIs.
  if (!memcpy_ctx.patched && !memset_ctx.patched) {
    ppsci_got_patch::set_err(
        err_buf, err_buf_len,
        "neither cudaMemcpy nor cudaMemset JUMP_SLOT found in libphi_gpu.so");
    return -4;
  }

  g_cg_stream_installed = true;
  return 0;
}
"""
)


def apply_cuda_graph_stream_patch() -> bool:
    """Patch libphi_gpu.so sync cudaMemcpy(D2D) and cudaMemset via .got.plt.

    Fixes:
    - Upstream Paddle GPU kernels `StridedCopyKernel` (when `output_numel == 1`),
      `StridedElementwiseCopyKernel` (when `numel == 1`), and
      `WeightQuantizeKernel` call synchronous `cudaMemcpy(..., DeviceToDevice)`
      on the legacy default stream 0 instead of `cudaMemcpyAsync` on
      `dev_ctx.stream()`. Any 0-D or 1-element slice backward (`SliceGradStrided`)
      or in-place slice assignment (`SetTensorValueKernel`) therefore invalidates
      CUDA Graph capture with `CUDA error(901) cudaErrorStreamCaptureInvalidated`.
    - Similarly, `nll_loss`, `nll_loss_grad`, `group_norm`, `dropout_grad`, and
      `send_u_recv_grad` call synchronous `cudaMemset` on stream 0 instead of
      `cudaMemsetAsync` on `dev_ctx.stream()`.
    - Redirecting `libphi_gpu.so`'s `cudaMemcpy` (strictly for
      `cudaMemcpyDeviceToDevice`) and `cudaMemset` slots to their async
      counterparts on the active capturing stream eliminates `CUDA error(901)`
      with zero overhead outside CUDA Graph capture.

    Limitations:
    - Under `cudaStreamCaptureModeRelaxed` (`capturing_thread_id_` unset),
      concurrent non-capturing threads must not run GPU ops on the same GPU
      device being captured, as their `libphi_gpu.so` sync D2D/memset calls
      would also observe that device's active capturing stream.
    - Multi-stream `ProgramInterpreter` capture using dedicated contexts from
      `CUDAGraphContextManager` (`FLAGS_new_executor_use_cuda_graph=True`) is
      not redirected because the GOT hook resolves the device's
      `DeviceContextPool` stream.
    """
    return _install_libphi_gpu_hook(
        patch_name="cuda_graph_stream",
        source_code=_CUDA_GRAPH_STREAM_HOOK_SRC,
        install_symbol="install_cuda_graph_stream_hook",
        required_headers=(
            ("paddle", "utils", "optional.h"),
            ("paddle", "phi", "common", "place.h"),
        ),
    )


# ---------------------------------------------------------------------------
# 8e. CUDA Graph DistributionKernel Philox RNG replay GOT hook
# ---------------------------------------------------------------------------

_CUDA_GRAPH_RNG_HOOK_SRC = (
    _LINUX_GOT_PATCH_HELPERS_SRC
    + r"""
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "paddle/utils/optional.h"

namespace {

constexpr int kCudaSuccess = 0;
constexpr int kCudaErrorUnknown = 999;
constexpr int kCudaStreamCaptureStatusActive = 1;
constexpr int kCuGraphNodeTypeKernel = 0;

constexpr char kDistKernelPrefix[] = "_ZN3phi5funcs18DistributionKernel";

constexpr const char* kCapturingGraphSym =
    "_ZN3phi8backends3gpu9CUDAGraph16capturing_graph_E";
constexpr const char* kCapturingThreadIdSym =
    "_ZN3phi8backends3gpu9CUDAGraph20capturing_thread_id_E";
constexpr const char* kIncrementOffsetSym =
    "_ZN3phi9Generator15IncrementOffsetEm";
constexpr const char* kGetStateIndexSym =
    "_ZN3phi9Generator13GetStateIndexEv";
constexpr const char* kSetStateIndexSym =
    "_ZN3phi9Generator13SetStateIndexEm";

struct CudaDim3 {
  unsigned int x;
  unsigned int y;
  unsigned int z;
};

// Matches CUDA_KERNEL_NODE_PARAMS_v2 in cuda.h (leading 56 bytes also match v1).
struct CudaKernelNodeParamsV2 {
  void* func;
  unsigned int gridDimX;
  unsigned int gridDimY;
  unsigned int gridDimZ;
  unsigned int blockDimX;
  unsigned int blockDimY;
  unsigned int blockDimZ;
  unsigned int sharedMemBytes;
  void** kernelParams;
  void** extra;
  void* kern;
  void* ctx;
};

using SeedOffsetPair = std::pair<uint64_t, uint64_t>;
static_assert(sizeof(SeedOffsetPair) == 16 &&
                  std::is_trivially_copy_constructible_v<SeedOffsetPair> &&
                  std::is_trivially_destructible_v<SeedOffsetPair>,
              "std::pair<uint64_t, uint64_t> must match 16-byte register ABI");
static_assert(sizeof(std::unique_ptr<char>) == sizeof(void*),
              "std::unique_ptr expected to be pointer-sized");
static_assert(sizeof(CudaDim3) == 12, "CudaDim3 must match CUDA dim3");

using IncrementOffsetFn = SeedOffsetPair (*)(void*, uint64_t);
using GetStateIndexFn = uint64_t (*)(void*);
using SetStateIndexFn = void (*)(void*, uint64_t);
using CudaLaunchKernelFn = int (*)(const void*, CudaDim3, CudaDim3, void**,
                                   size_t, void*);
using CudaStreamBeginCaptureFn = int (*)(void*, int);
using CudaStreamGetCaptureInfoFn = int (*)(void*, int*, unsigned long long*);
using CudaGetFuncBySymbolFn = int (*)(void**, const void*);
using CudaGraphGetNodesFn = int (*)(void*, void**, size_t*);
// SysV ABI register-compatible passthrough supporting both CUDA 11's 5-arg
// (pGraphExec, graph, pErrorNode, pLogBuffer, bufferSize) and CUDA 12's 3-arg
// (pGraphExec, graph, flags) signatures without branch logic.
using CudaGraphInstantiateFn = int (*)(void**, void*, unsigned long long, void*,
                                       size_t);
using CudaGraphInstantiateWithFlagsFn = int (*)(void**, void*,
                                                unsigned long long);
using CudaGraphLaunchFn = int (*)(void*, void*);
using CudaGraphExecDestroyFn = int (*)(void*);
using CuGraphNodeGetTypeFn = int (*)(void*, int*);
using CuGraphKernelNodeGetParamsFn = int (*)(void*, CudaKernelNodeParamsV2*);
using CuGraphExecKernelNodeSetParamsFn =
    int (*)(void*, void*, const CudaKernelNodeParamsV2*);

struct CgRngFuncs {
  IncrementOffsetFn orig_increment_offset;
  GetStateIndexFn get_state_index;
  SetStateIndexFn set_state_index;
  CudaLaunchKernelFn orig_launch_kernel;
  CudaStreamBeginCaptureFn orig_stream_begin_capture;
  CudaStreamGetCaptureInfoFn stream_get_capture_info;
  CudaGetFuncBySymbolFn get_func_by_symbol;
  CudaGraphGetNodesFn graph_get_nodes;
  CudaGraphInstantiateFn orig_graph_instantiate;
  CudaGraphInstantiateWithFlagsFn orig_graph_instantiate_with_flags;
  CudaGraphLaunchFn orig_graph_launch;
  CudaGraphExecDestroyFn orig_graph_exec_destroy;
  CuGraphNodeGetTypeFn cu_graph_node_get_type;
  CuGraphKernelNodeGetParamsFn cu_graph_kernel_node_get_params;
  CuGraphExecKernelNodeSetParamsFn cu_graph_exec_kernel_node_set_params;
  const std::unique_ptr<char>* capturing_graph;
  const paddle::optional<std::thread::id>* capturing_thread_id;
};

struct LastIncrement {
  uint64_t epoch = 0;
  void* gen = nullptr;
  uint64_t state_index = 0;
  uint64_t increment = 0;
  uint64_t seed = 0;
  uint64_t offset = 0;
  bool valid = false;
};

struct PendingRngLaunch {
  void* cu_func = nullptr;
  void* gen = nullptr;
  uint64_t state_index = 0;
  uint64_t increment = 0;
  uint64_t size = 0;
  uint64_t seed = 0;
  uint64_t offset = 0;
};

struct RngNodeHook {
  void* node = nullptr;
  CudaKernelNodeParamsV2 params{};
  void* gen = nullptr;
  uint64_t state_index = 0;
  uint64_t increment = 0;
};

struct ExecGraphEntry {
  std::vector<RngNodeHook> nodes;
  bool is_first_run = true;
};

CgRngFuncs g_cg_rng{};
std::atomic<const CgRngFuncs*> g_cg_rng_ptr{nullptr};
std::mutex g_cg_rng_install_mutex;
bool g_cg_rng_installed = false;
// Retains an open handle to libcuda.so.1 for process lifetime once the hook
// is active so driver function pointers in g_cg_rng cannot be unloaded.
void* g_cuda_driver_handle = nullptr;

std::mutex g_dist_cache_mutex;
std::unordered_map<const void*, bool> g_dist_kernel_cache;

// Pending launches are scoped to a monotonic capture epoch and exact CUDA
// stream capture ID (shared across PirInterpreter worker threads and the main
// thread calling cudaGraphInstantiate), while g_tls_last_inc stays thread-local
// to pair IncrementOffset with the immediately following cudaLaunchKernel.
std::atomic<uint64_t> g_capture_epoch{0};
std::atomic<unsigned long long> g_active_capture_id{0};
std::mutex g_pending_mutex;
uint64_t g_pending_epoch = 0;
std::vector<PendingRngLaunch> g_pending_launches;

std::mutex g_exec_graphs_mutex;
std::unordered_map<void*, ExecGraphEntry> g_exec_graphs;
std::atomic<bool> g_has_rng_graphs{false};

thread_local LastIncrement g_tls_last_inc;

bool has_active_capture(const CgRngFuncs* f) {
  return __atomic_load_n(reinterpret_cast<void* const*>(f->capturing_graph),
                         __ATOMIC_ACQUIRE) != nullptr;
}

bool is_distribution_kernel(const void* func) {
  if (!func) {
    return false;
  }
  {
    std::lock_guard<std::mutex> lk(g_dist_cache_mutex);
    auto it = g_dist_kernel_cache.find(func);
    if (it != g_dist_kernel_cache.end()) {
      return it->second;
    }
  }
  Dl_info info{};
  bool matched = false;
  // Require exact symbol address match so non-exported kernels located after a
  // DistributionKernel symbol in .text are never misclassified.
  if (dladdr(func, &info) != 0 && info.dli_sname != nullptr &&
      info.dli_saddr == func) {
    matched = std::strncmp(info.dli_sname, kDistKernelPrefix,
                           sizeof(kDistKernelPrefix) - 1) == 0;
  }
  std::lock_guard<std::mutex> lk(g_dist_cache_mutex);
  g_dist_kernel_cache.emplace(func, matched);
  return matched;
}

int custom_cuda_stream_begin_capture(void* stream, int mode) {
  const CgRngFuncs* f = g_cg_rng_ptr.load(std::memory_order_acquire);
  const int rc = f->orig_stream_begin_capture(stream, mode);
  if (rc == kCudaSuccess) {
    int status = 0;
    unsigned long long cap_id = 0;
    if (f->stream_get_capture_info(stream, &status, &cap_id) == kCudaSuccess &&
        status == kCudaStreamCaptureStatusActive && cap_id != 0) {
      std::lock_guard<std::mutex> lk(g_pending_mutex);
      const uint64_t next_epoch =
          g_capture_epoch.load(std::memory_order_relaxed) + 1;
      g_pending_epoch = next_epoch;
      g_pending_launches.clear();
      g_active_capture_id.store(cap_id, std::memory_order_release);
      g_capture_epoch.store(next_epoch, std::memory_order_release);
    }
  }
  return rc;
}

SeedOffsetPair custom_increment_offset(void* gen, uint64_t increment) {
  const CgRngFuncs* f = g_cg_rng_ptr.load(std::memory_order_acquire);
  const SeedOffsetPair res = f->orig_increment_offset(gen, increment);
  if (__builtin_expect(has_active_capture(f), 0)) {
    const uint64_t epoch = g_capture_epoch.load(std::memory_order_acquire);
    if (epoch != 0) {
      g_tls_last_inc.epoch = epoch;
      g_tls_last_inc.gen = gen;
      g_tls_last_inc.state_index = f->get_state_index(gen);
      g_tls_last_inc.increment = increment;
      g_tls_last_inc.seed = res.first;
      g_tls_last_inc.offset = res.second;
      g_tls_last_inc.valid = true;
    }
  }
  return res;
}

int custom_cuda_launch_kernel(const void* func,
                              CudaDim3 grid_dim,
                              CudaDim3 block_dim,
                              void** args,
                              size_t shared_mem,
                              void* stream) {
  const CgRngFuncs* f = g_cg_rng_ptr.load(std::memory_order_acquire);
  if (__builtin_expect(has_active_capture(f), 0) && g_tls_last_inc.valid) {
    const LastIncrement last = g_tls_last_inc;
    // Consume immediately so unrelated kernels never borrow a prior offset.
    g_tls_last_inc.valid = false;
    const uint64_t cur_epoch = g_capture_epoch.load(std::memory_order_acquire);
    int capture_status = 0;
    unsigned long long cap_id = 0;
    // Verify DistributionKernel identity and exact active capture ID before
    // dereferencing args[0..2] so shorter-arity kernels never read OOB.
    if (cur_epoch != 0 && last.epoch == cur_epoch &&
        is_distribution_kernel(func) &&
        f->stream_get_capture_info(stream, &capture_status, &cap_id) ==
            kCudaSuccess &&
        capture_status == kCudaStreamCaptureStatusActive && cap_id != 0 &&
        cap_id == g_active_capture_id.load(std::memory_order_acquire) &&
        args != nullptr && args[0] != nullptr && args[1] != nullptr &&
        args[2] != nullptr) {
      const uint64_t size = *reinterpret_cast<const uint64_t*>(args[0]);
      const uint64_t seed = *reinterpret_cast<const uint64_t*>(args[1]);
      const uint64_t offset = *reinterpret_cast<const uint64_t*>(args[2]);
      if (seed == last.seed && offset == last.offset) {
        void* cu_func = nullptr;
        if (f->get_func_by_symbol(&cu_func, func) == kCudaSuccess &&
            cu_func != nullptr) {
          PendingRngLaunch pending{};
          pending.cu_func = cu_func;
          pending.gen = last.gen;
          pending.state_index = last.state_index;
          pending.increment = last.increment;
          pending.size = size;
          pending.seed = seed;
          pending.offset = offset;
          std::lock_guard<std::mutex> lk(g_pending_mutex);
          if (g_pending_epoch == last.epoch) {
            g_pending_launches.push_back(pending);
          }
        }
      }
    }
  }
  return f->orig_launch_kernel(func, grid_dim, block_dim, args, shared_mem,
                               stream);
}

void clear_pending_launches_for_current_epoch() {
  const uint64_t cur_epoch = g_capture_epoch.load(std::memory_order_acquire);
  std::lock_guard<std::mutex> lk(g_pending_mutex);
  if (g_pending_epoch == cur_epoch) {
    g_pending_launches.clear();
  }
  g_tls_last_inc.valid = false;
}

void register_rng_nodes_for_exec_graph(const CgRngFuncs* f,
                                       void* graph,
                                       void* exec_graph) {
  if (!has_active_capture(f)) {
    return;
  }
  const auto& tid = *f->capturing_thread_id;
  if (tid.is_initialized() && tid.get() != std::this_thread::get_id()) {
    return;
  }

  const uint64_t cur_epoch = g_capture_epoch.load(std::memory_order_acquire);
  std::vector<PendingRngLaunch> pending;
  {
    std::lock_guard<std::mutex> lk(g_pending_mutex);
    if (cur_epoch == 0 || g_pending_epoch != cur_epoch ||
        g_pending_launches.empty()) {
      return;
    }
    pending.swap(g_pending_launches);
  }
  g_tls_last_inc.valid = false;

  size_t num_nodes = 0;
  if (f->graph_get_nodes(graph, nullptr, &num_nodes) != kCudaSuccess ||
      num_nodes == 0) {
    return;
  }
  std::vector<void*> nodes(num_nodes, nullptr);
  if (f->graph_get_nodes(graph, nodes.data(), &num_nodes) != kCudaSuccess) {
    return;
  }

  // Preserve exact capture launch order (pending[0..n-1]) instead of
  // cudaGraphGetNodes' arbitrary node order so multiple RNG ops in one graph
  // consume Philox offsets identically to eager execution.
  std::vector<RngNodeHook> ordered_hooks(pending.size());
  size_t remaining = pending.size();
  for (void* node : nodes) {
    if (remaining == 0) {
      break;
    }
    int node_type = -1;
    if (f->cu_graph_node_get_type(node, &node_type) != 0 ||
        node_type != kCuGraphNodeTypeKernel) {
      continue;
    }
    CudaKernelNodeParamsV2 params{};
    if (f->cu_graph_kernel_node_get_params(node, &params) != 0 ||
        params.func == nullptr || params.kernelParams == nullptr) {
      continue;
    }
    // Only inspect kernelParams[0..2] after confirming params.func matches an
    // unmatched DistributionKernel CUfunction.
    bool func_is_pending = false;
    for (size_t i = 0; i < pending.size(); ++i) {
      if (ordered_hooks[i].node == nullptr &&
          pending[i].cu_func == params.func) {
        func_is_pending = true;
        break;
      }
    }
    if (!func_is_pending || params.kernelParams[0] == nullptr ||
        params.kernelParams[1] == nullptr ||
        params.kernelParams[2] == nullptr) {
      continue;
    }
    const uint64_t size =
        *reinterpret_cast<const uint64_t*>(params.kernelParams[0]);
    const uint64_t seed =
        *reinterpret_cast<const uint64_t*>(params.kernelParams[1]);
    const uint64_t offset =
        *reinterpret_cast<const uint64_t*>(params.kernelParams[2]);
    for (size_t i = 0; i < pending.size(); ++i) {
      if (ordered_hooks[i].node == nullptr &&
          pending[i].cu_func == params.func && pending[i].size == size &&
          pending[i].seed == seed && pending[i].offset == offset) {
        ordered_hooks[i].node = node;
        ordered_hooks[i].params = params;
        ordered_hooks[i].gen = pending[i].gen;
        ordered_hooks[i].state_index = pending[i].state_index;
        ordered_hooks[i].increment = pending[i].increment;
        --remaining;
        break;
      }
    }
  }

  if (remaining == pending.size()) {
    return;
  }
  if (remaining > 0) {
    size_t write_idx = 0;
    for (size_t i = 0; i < ordered_hooks.size(); ++i) {
      if (ordered_hooks[i].node != nullptr) {
        if (write_idx != i) {
          ordered_hooks[write_idx] = ordered_hooks[i];
        }
        ++write_idx;
      }
    }
    ordered_hooks.resize(write_idx);
  }

  std::lock_guard<std::mutex> lk(g_exec_graphs_mutex);
  ExecGraphEntry entry{};
  entry.nodes = std::move(ordered_hooks);
  entry.is_first_run = true;
  g_exec_graphs[exec_graph] = std::move(entry);
  g_has_rng_graphs.store(true, std::memory_order_release);
}

// Forward all 5 register arguments so one wrapper works for both CUDA 12's
// 3-arg cudaGraphInstantiate(pGraphExec, graph, flags) and CUDA 11's 5-arg
// cudaGraphInstantiate(pGraphExec, graph, pErrorNode, pLogBuffer, bufferSize).
int custom_cuda_graph_instantiate(void** p_graph_exec,
                                  void* graph,
                                  unsigned long long flags_or_err_node,
                                  void* log_buffer,
                                  size_t buffer_size) {
  const CgRngFuncs* f = g_cg_rng_ptr.load(std::memory_order_acquire);
  const int rc = f->orig_graph_instantiate(p_graph_exec, graph,
                                           flags_or_err_node, log_buffer,
                                           buffer_size);
  if (rc == kCudaSuccess && p_graph_exec != nullptr &&
      *p_graph_exec != nullptr) {
    register_rng_nodes_for_exec_graph(f, graph, *p_graph_exec);
  } else {
    clear_pending_launches_for_current_epoch();
  }
  return rc;
}

int custom_cuda_graph_instantiate_with_flags(void** p_graph_exec,
                                             void* graph,
                                             unsigned long long flags) {
  const CgRngFuncs* f = g_cg_rng_ptr.load(std::memory_order_acquire);
  const int rc =
      f->orig_graph_instantiate_with_flags(p_graph_exec, graph, flags);
  if (rc == kCudaSuccess && p_graph_exec != nullptr &&
      *p_graph_exec != nullptr) {
    register_rng_nodes_for_exec_graph(f, graph, *p_graph_exec);
  } else {
    clear_pending_launches_for_current_epoch();
  }
  return rc;
}

int custom_cuda_graph_launch(void* exec_graph, void* stream) {
  const CgRngFuncs* f = g_cg_rng_ptr.load(std::memory_order_acquire);
  if (__builtin_expect(g_has_rng_graphs.load(std::memory_order_acquire), 0)) {
    std::lock_guard<std::mutex> lk(g_exec_graphs_mutex);
    auto it = g_exec_graphs.find(exec_graph);
    if (it != g_exec_graphs.end()) {
      ExecGraphEntry& entry = it->second;
      if (entry.is_first_run) {
        // Match Paddle's CUDAGraph::Replay(): capture already consumed the
        // first offset, so replay #1 uses it and replay #2+ advances.
        entry.is_first_run = false;
      } else {
        for (auto& hook : entry.nodes) {
          const uint64_t prev_idx = f->get_state_index(hook.gen);
          if (prev_idx != hook.state_index) {
            f->set_state_index(hook.gen, hook.state_index);
          }
          const SeedOffsetPair next_so =
              f->orig_increment_offset(hook.gen, hook.increment);
          if (prev_idx != hook.state_index) {
            f->set_state_index(hook.gen, prev_idx);
          }
          *reinterpret_cast<uint64_t*>(hook.params.kernelParams[1]) =
              next_so.first;
          *reinterpret_cast<uint64_t*>(hook.params.kernelParams[2]) =
              next_so.second;
          if (f->cu_graph_exec_kernel_node_set_params(
                  exec_graph, hook.node, &hook.params) != 0) {
            return kCudaErrorUnknown;
          }
        }
      }
    }
  }
  return f->orig_graph_launch(exec_graph, stream);
}

int custom_cuda_graph_exec_destroy(void* exec_graph) {
  const CgRngFuncs* f = g_cg_rng_ptr.load(std::memory_order_acquire);
  if (__builtin_expect(g_has_rng_graphs.load(std::memory_order_acquire), 0)) {
    std::lock_guard<std::mutex> lk(g_exec_graphs_mutex);
    g_exec_graphs.erase(exec_graph);
    if (g_exec_graphs.empty()) {
      g_has_rng_graphs.store(false, std::memory_order_release);
    }
  }
  return f->orig_graph_exec_destroy(exec_graph);
}

}  // namespace

extern "C" __attribute__((visibility("default"))) int
install_cuda_graph_rng_hook(const char* libphi_core_path,
                            const char* libphi_gpu_path,
                            char* err_buf,
                            size_t err_buf_len) {
  std::lock_guard<std::mutex> lock(g_cg_rng_install_mutex);
  if (err_buf && err_buf_len > 0) {
    err_buf[0] = '\0';
  }
  if (g_cg_rng_installed) {
    return 0;
  }
  if (!libphi_core_path || libphi_core_path[0] == '\0' || !libphi_gpu_path ||
      libphi_gpu_path[0] == '\0') {
    ppsci_got_patch::set_err(err_buf, err_buf_len,
                             "libphi_core_path or libphi_gpu_path is empty");
    return -1;
  }

  void* core_handle = dlopen(libphi_core_path, RTLD_LAZY | RTLD_NOLOAD);
  if (!core_handle) {
    const char* dl_err = dlerror();
    if (err_buf && err_buf_len > 0) {
      std::snprintf(err_buf, err_buf_len,
                    "dlopen(RTLD_NOLOAD) failed for %s: %s", libphi_core_path,
                    dl_err ? dl_err : "unknown error");
    }
    return -2;
  }
  void* gpu_handle = dlopen(libphi_gpu_path, RTLD_LAZY | RTLD_NOLOAD);
  if (!gpu_handle) {
    const char* dl_err = dlerror();
    dlclose(core_handle);
    if (err_buf && err_buf_len > 0) {
      std::snprintf(err_buf, err_buf_len,
                    "dlopen(RTLD_NOLOAD) failed for %s: %s", libphi_gpu_path,
                    dl_err ? dl_err : "unknown error");
    }
    return -2;
  }
  void* cuda_handle = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
  if (!cuda_handle) {
    cuda_handle = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
  }
  if (!cuda_handle) {
    const char* dl_err = dlerror();
    dlclose(gpu_handle);
    dlclose(core_handle);
    if (err_buf && err_buf_len > 0) {
      std::snprintf(err_buf, err_buf_len, "dlopen failed for libcuda.so.1: %s",
                    dl_err ? dl_err : "unknown error");
    }
    return -2;
  }

  CgRngFuncs resolved{};
  bool ok =
      ppsci_got_patch::resolve_sym(core_handle, kIncrementOffsetSym,
                                   &resolved.orig_increment_offset, err_buf,
                                   err_buf_len) &&
      ppsci_got_patch::resolve_sym(core_handle, kGetStateIndexSym,
                                   &resolved.get_state_index, err_buf,
                                   err_buf_len) &&
      ppsci_got_patch::resolve_sym(core_handle, kSetStateIndexSym,
                                   &resolved.set_state_index, err_buf,
                                   err_buf_len) &&
      ppsci_got_patch::resolve_sym(gpu_handle, "cudaLaunchKernel",
                                   &resolved.orig_launch_kernel, err_buf,
                                   err_buf_len) &&
      ppsci_got_patch::resolve_sym(core_handle, "cudaStreamBeginCapture",
                                   &resolved.orig_stream_begin_capture, err_buf,
                                   err_buf_len) &&
      ppsci_got_patch::resolve_sym(gpu_handle, "cudaStreamGetCaptureInfo",
                                   &resolved.stream_get_capture_info, err_buf,
                                   err_buf_len) &&
      ppsci_got_patch::resolve_sym(gpu_handle, "cudaGetFuncBySymbol",
                                   &resolved.get_func_by_symbol, err_buf,
                                   err_buf_len) &&
      ppsci_got_patch::resolve_sym(core_handle, "cudaGraphGetNodes",
                                   &resolved.graph_get_nodes, err_buf,
                                   err_buf_len) &&
      ppsci_got_patch::resolve_sym(core_handle, "cudaGraphInstantiate",
                                   &resolved.orig_graph_instantiate, err_buf,
                                   err_buf_len) &&
      ppsci_got_patch::resolve_sym(core_handle, "cudaGraphLaunch",
                                   &resolved.orig_graph_launch, err_buf,
                                   err_buf_len) &&
      ppsci_got_patch::resolve_sym(core_handle, "cudaGraphExecDestroy",
                                   &resolved.orig_graph_exec_destroy, err_buf,
                                   err_buf_len) &&
      ppsci_got_patch::resolve_sym(core_handle, kCapturingGraphSym,
                                   &resolved.capturing_graph, err_buf,
                                   err_buf_len) &&
      ppsci_got_patch::resolve_sym(core_handle, kCapturingThreadIdSym,
                                   &resolved.capturing_thread_id, err_buf,
                                   err_buf_len) &&
      ppsci_got_patch::resolve_sym(cuda_handle, "cuGraphNodeGetType",
                                   &resolved.cu_graph_node_get_type, err_buf,
                                   err_buf_len);

  if (ok) {
    char ignore_err[128] = {};
    if (!ppsci_got_patch::resolve_sym(cuda_handle,
                                      "cuGraphKernelNodeGetParams_v2",
                                      &resolved.cu_graph_kernel_node_get_params,
                                      ignore_err, sizeof(ignore_err))) {
      ok = ppsci_got_patch::resolve_sym(
          cuda_handle, "cuGraphKernelNodeGetParams",
          &resolved.cu_graph_kernel_node_get_params, err_buf, err_buf_len);
    }
  }
  if (ok) {
    char ignore_err[128] = {};
    if (!ppsci_got_patch::resolve_sym(
            cuda_handle, "cuGraphExecKernelNodeSetParams_v2",
            &resolved.cu_graph_exec_kernel_node_set_params, ignore_err,
            sizeof(ignore_err))) {
      ok = ppsci_got_patch::resolve_sym(
          cuda_handle, "cuGraphExecKernelNodeSetParams",
          &resolved.cu_graph_exec_kernel_node_set_params, err_buf, err_buf_len);
    }
  }
  if (ok) {
    // Optional on older CUDA runtimes (< 11.4).
    char ignore_err[128] = {};
    ppsci_got_patch::resolve_sym(core_handle, "cudaGraphInstantiateWithFlags",
                                 &resolved.orig_graph_instantiate_with_flags,
                                 ignore_err, sizeof(ignore_err));
  }

  dlclose(gpu_handle);
  dlclose(core_handle);
  if (!ok) {
    dlclose(cuda_handle);
    return -3;
  }

  g_cg_rng = resolved;
  g_cg_rng_ptr.store(&g_cg_rng, std::memory_order_release);

  struct PatchedSlot {
    const char* target;
    const char* sym;
    void* orig_fn;
  };
  std::vector<PatchedSlot> patched_slots;
  auto patch_one = [&](const char* target, const char* sym, void* new_fn,
                       void* orig_fn, bool required) -> bool {
    ppsci_got_patch::GotPatchCtx ctx{};
    ctx.target_path = target;
    ctx.symbol_name = sym;
    ctx.new_fn = new_fn;
    ctx.err_buf = err_buf;
    ctx.err_buf_len = err_buf_len;
    dl_iterate_phdr(&ppsci_got_patch::patch_got_callback, &ctx);
    if (ctx.failed) {
      return false;
    }
    if (!ctx.patched) {
      if (!required) {
        return true;
      }
      if (err_buf && err_buf_len > 0 && err_buf[0] == '\0') {
        std::snprintf(err_buf, err_buf_len, "JUMP_SLOT %s not found in %s", sym,
                      target);
      }
      return false;
    }
    patched_slots.push_back({target, sym, orig_fn});
    return true;
  };

  auto rollback = [&]() {
    char rb_err[256] = {};
    for (auto it = patched_slots.rbegin(); it != patched_slots.rend(); ++it) {
      ppsci_got_patch::GotPatchCtx ctx{};
      ctx.target_path = it->target;
      ctx.symbol_name = it->sym;
      ctx.new_fn = it->orig_fn;
      ctx.err_buf = rb_err;
      ctx.err_buf_len = sizeof(rb_err);
      dl_iterate_phdr(&ppsci_got_patch::patch_got_callback, &ctx);
    }
  };

  bool all_ok =
      patch_one(libphi_gpu_path, kIncrementOffsetSym,
                reinterpret_cast<void*>(&custom_increment_offset),
                reinterpret_cast<void*>(resolved.orig_increment_offset),
                true) &&
      patch_one(libphi_gpu_path, "cudaLaunchKernel",
                reinterpret_cast<void*>(&custom_cuda_launch_kernel),
                reinterpret_cast<void*>(resolved.orig_launch_kernel), true) &&
      patch_one(libphi_core_path, "cudaStreamBeginCapture",
                reinterpret_cast<void*>(&custom_cuda_stream_begin_capture),
                reinterpret_cast<void*>(resolved.orig_stream_begin_capture),
                true) &&
      patch_one(libphi_core_path, "cudaGraphInstantiate",
                reinterpret_cast<void*>(&custom_cuda_graph_instantiate),
                reinterpret_cast<void*>(resolved.orig_graph_instantiate),
                true) &&
      (resolved.orig_graph_instantiate_with_flags == nullptr ||
       patch_one(
           libphi_core_path, "cudaGraphInstantiateWithFlags",
           reinterpret_cast<void*>(&custom_cuda_graph_instantiate_with_flags),
           reinterpret_cast<void*>(resolved.orig_graph_instantiate_with_flags),
           false)) &&
      patch_one(libphi_core_path, "cudaGraphLaunch",
                reinterpret_cast<void*>(&custom_cuda_graph_launch),
                reinterpret_cast<void*>(resolved.orig_graph_launch), true) &&
      patch_one(libphi_core_path, "cudaGraphExecDestroy",
                reinterpret_cast<void*>(&custom_cuda_graph_exec_destroy),
                reinterpret_cast<void*>(resolved.orig_graph_exec_destroy),
                true);

  if (!all_ok) {
    rollback();
    dlclose(cuda_handle);
    return -4;
  }

  g_cuda_driver_handle = cuda_handle;
  g_cg_rng_installed = true;
  return 0;
}
"""
)


def apply_cuda_graph_rng_patch() -> bool:
    """Patch DistributionKernel RNG replay under CUDA Graph via .got.plt.

    Fixes:
    - Upstream Paddle `phi::funcs::distribution_and_transform` (powering
      `paddle.randn`, `paddle.rand`, `paddle.uniform`, `paddle.normal`,
      `paddle.randint`, `paddle.exponential`, `F.dropout2d`, and `F.dropout3d`)
      launches `DistributionKernel(size, seed, offset, ...)` directly without
      registering with `CUDAGraphNodeLauncher`.
    - Every `CUDAGraph.replay()` therefore reuses the capture-time Philox
      `(seed, offset)` and produces identical frozen random tensors forever.
    - Recording captured `DistributionKernel` launches and advancing their
      `(seed, offset)` kernel node parameters via `Generator::IncrementOffset`
      and `cuGraphExecKernelNodeSetParams` before replay #2+ restores bit-exact
      parity with eager execution while keeping zero overhead outside capture
      and for non-RNG graphs.
    """
    return _install_libphi_gpu_hook(
        patch_name="cuda_graph_rng",
        source_code=_CUDA_GRAPH_RNG_HOOK_SRC,
        install_symbol="install_cuda_graph_rng_hook",
        required_headers=(("paddle", "utils", "optional.h"),),
    )


# ---------------------------------------------------------------------------
# 9. square / pow / elementwise_pow patch (PIR / CINN)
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


# ---------------------------------------------------------------------------
# 10. F.mse_loss & nn.MSELoss static/PIR dtype patch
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
# 11. F.dropout / dropout1d / dropout2d / dropout3d static-shape patch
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


# ---------------------------------------------------------------------------
# Unified entrypoint & lazy import hook
# ---------------------------------------------------------------------------


def _emit_status(msg: str, emit: bool) -> None:
    if not emit:
        return
    ppsci_logger = logging.getLogger("ppsci")
    if ppsci_logger.handlers:
        ppsci_logger.info(msg)
        return
    ts = time.strftime("%Y/%m/%d %H:%M:%S")
    print(f"[{ts}] ppsci INFO: {msg}", flush=True)


def apply_all_paddle_patches(
    include_eager_linear: bool = False,
    verbose: bool = True,
) -> List[str]:
    """Apply all runtime Paddle patches in an idempotent manner.

    Set PPSCI_ENABLE_PADDLE_PATCH=0 to skip all patches, or
    PPSCI_PADDLE_PATCH_VERBOSE=0 to suppress summary output.

    Args:
        include_eager_linear (bool, optional): Whether to also apply
            apply_linear_double_grad_patch (splits Eager linear_v2 into
            matmul + add, avoiding Eager linear_v2_double_grad bugs on
            weight/bias 2nd-order grads at the cost of losing Eager GEMM+bias
            fusion; no effect on PIR/CINN). Defaults to False.
        verbose (bool, optional): Whether to emit a concise one-line status
            message when patches are applied or skipped. Defaults to True.

    Returns:
        List[str]: Names of patches newly applied during this call.
    """
    emit = verbose and _is_verbose_by_env()

    if not _is_enabled_by_env():
        _emit_status(
            "[paddle_patch] Skipped runtime patches " "(PPSCI_ENABLE_PADDLE_PATCH=0).",
            emit,
        )
        return []

    patch_funcs: List[Tuple[str, Callable[[], bool]]] = [
        ("silu_grad", apply_silu_grad_patch),
        ("silu_double_grad", apply_silu_double_grad_patch),
        ("cinn_cpu_kernel", apply_cinn_cpu_kernel_patch),
        ("cuda_graph_allocator", apply_cuda_graph_allocator_patch),
        ("cuda_graph_stream", apply_cuda_graph_stream_patch),
        ("cuda_graph_rng", apply_cuda_graph_rng_patch),
        ("p_norm", apply_p_norm_patch),
        ("sum_grad", apply_sum_grad_patch),
        ("reduce_as_grad", apply_reduce_as_grad_patch),
        ("matmul_grad", apply_matmul_grad_patch),
        ("complex_prim", apply_complex_prim_patch),
        ("slice_grad", apply_slice_grad_patch),
        ("square_pow", apply_square_pow_patch),
        ("mse_loss", apply_mse_loss_patch),
        ("dropout_static_shape", apply_dropout_static_shape_patch),
        ("cinn_parallel_matmul", apply_cinn_parallel_matmul_patch),
    ]
    if include_eager_linear:
        patch_funcs.append(("linear_double_grad", apply_linear_double_grad_patch))

    newly_applied: List[str] = []
    for name, fn in patch_funcs:
        if fn():
            newly_applied.append(name)

    if newly_applied:
        rebound_mods = sorted(
            {mod for mods in _get_state()["rebound"].values() for mod in mods}
        )
        _LOGGER.debug(
            "[paddle_patch] rebound early imports: %s", rebound_mods or "none"
        )
        _emit_status(
            f"[paddle_patch] Applied runtime patches: {', '.join(newly_applied)} "
            "to fix upstream Paddle autodiff/prim bugs "
            "(set PPSCI_ENABLE_PADDLE_PATCH=0 to disable).",
            emit,
        )

    return newly_applied


class _PostExecLoader(importlib.abc.Loader):
    """Wrap paddle's loader so patches run right after paddle/__init__.py."""

    def __init__(
        self,
        orig_loader: Any,
        callback: Callable[[], Any],
        finder: Optional[_PaddlePatchFinder] = None,
    ) -> None:
        self._orig_loader = orig_loader
        self._callback = callback
        self._finder = finder

    def create_module(self, spec: Any) -> Any:
        if hasattr(self._orig_loader, "create_module"):
            return self._orig_loader.create_module(spec)
        return None

    def exec_module(self, module: Any) -> None:
        if self._finder is not None:
            try:
                sys.meta_path.remove(self._finder)
            except ValueError:
                pass
        self._orig_loader.exec_module(module)
        self._callback()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._orig_loader, name)


class _PaddlePatchFinder(importlib.abc.MetaPathFinder):
    """One-shot meta_path finder that triggers patching when paddle is imported."""

    _is_ppsci_paddle_patch_finder = True

    def __init__(
        self, include_eager_linear: bool = False, verbose: bool = True
    ) -> None:
        self._include_eager_linear = include_eager_linear
        self._verbose = verbose
        self._in_find_spec = False

    def find_spec(
        self,
        fullname: str,
        path: Optional[Sequence[str]],
        target: Any = None,
    ) -> Any:
        if fullname != "paddle" or self._in_find_spec:
            return None
        self._in_find_spec = True
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            self._in_find_spec = False
        if spec is not None and spec.loader is not None:
            spec.loader = _PostExecLoader(
                spec.loader,
                functools.partial(
                    apply_all_paddle_patches,
                    include_eager_linear=self._include_eager_linear,
                    verbose=self._verbose,
                ),
                finder=self,
            )
        return spec


def install_paddle_patch_hook(
    include_eager_linear: bool = False,
    verbose: bool = True,
) -> None:
    """Install lazy auto-patching without eagerly importing paddle.

    If paddle is already imported, applies all patches immediately (rebinding
    existing paddle.* early imports). Otherwise registers a one-shot
    sys.meta_path hook so patches apply automatically the moment paddle is
    first imported, preserving ppsci's lazy-import startup semantics.
    """
    if not _is_enabled_by_env():
        _emit_status(
            "[paddle_patch] Skipped runtime patches " "(PPSCI_ENABLE_PADDLE_PATCH=0).",
            verbose and _is_verbose_by_env(),
        )
        return
    if "paddle" in sys.modules:
        apply_all_paddle_patches(
            include_eager_linear=include_eager_linear, verbose=verbose
        )
        return
    if any(
        getattr(finder, "_is_ppsci_paddle_patch_finder", False)
        for finder in sys.meta_path
    ):
        return
    sys.meta_path.insert(
        0,
        _PaddlePatchFinder(include_eager_linear=include_eager_linear, verbose=verbose),
    )


__all__ = [
    "apply_silu_grad_patch",
    "apply_silu_double_grad_patch",
    "apply_cinn_cpu_kernel_patch",
    "apply_cuda_graph_allocator_patch",
    "apply_cuda_graph_stream_patch",
    "apply_cuda_graph_rng_patch",
    "apply_p_norm_patch",
    "apply_sum_grad_patch",
    "apply_reduce_as_grad_patch",
    "apply_matmul_grad_patch",
    "apply_complex_prim_patch",
    "apply_slice_grad_patch",
    "apply_square_pow_patch",
    "apply_mse_loss_patch",
    "apply_dropout_static_shape_patch",
    "apply_cinn_parallel_matmul_patch",
    "apply_linear_double_grad_patch",
    "apply_all_paddle_patches",
    "install_paddle_patch_hook",
]
