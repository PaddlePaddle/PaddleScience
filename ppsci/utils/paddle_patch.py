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


def _get_state() -> Dict[str, Any]:
    from paddle.framework import core

    state = getattr(core, _STATE_ATTR, None)
    if state is None:
        state = {
            "applied": set(),
            "vjp_handlers": {},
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
            skipped.add(op_name.removeprefix("pd_op."))
            return orig(op_name)

        return _tracked_add

    def _wrap_remove(orig: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(orig)
        def _tracked_remove(op_name: str) -> Any:
            skipped.discard(op_name.removeprefix("pd_op."))
            return orig(op_name)

        return _tracked_remove

    def _wrap_set_bl(orig: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(orig)
        def _tracked_set_bl(ops: Any) -> Any:
            for item in ops:
                skipped.add(str(item).removeprefix("pd_op."))
            return orig(ops)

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
            for op in ops:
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
                src_vars = handler(block, op, src_vars)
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


def _pir_p_norm_fwd_decomp(block: Any, op: Any, src_vars: Any) -> Any:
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
        if _is_bwd_op_skipped("matmul_grad"):
            return None
        res = _empty_vjp_res(stop_gradients)
        need_x = not stop_gradients[0][0]
        need_y = not stop_gradients[1][0]
        if not need_x and not need_y:
            return res

        x = inputs[0][0]
        y = inputs[1][0]
        out_grad = out_grads[0][0]
        attrs = op.attrs()
        transpose_x = bool(attrs["transpose_x"])
        transpose_y = bool(attrs["transpose_y"])

        x_rank = len(x.shape)
        y_rank = len(y.shape)
        out_grad_rank = len(out_grad.shape)

        if x_rank == 1 and y_rank == 1:
            if need_x:
                res[0][0] = out_grad * y
            if need_y:
                res[1][0] = out_grad * x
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
            if not transpose_x and not transpose_y:
                dx = orig_matmul(unsq_out_grad, temp_y, False, True)
            elif transpose_x and not transpose_y:
                dx = orig_matmul(temp_y, unsq_out_grad, False, True)
            elif not transpose_x and transpose_y:
                dx = orig_matmul(unsq_out_grad, temp_y, False, False)
            else:
                dx = orig_matmul(temp_y, unsq_out_grad, True, True)
            if y_rank > 2 and (
                _has_dynamic_shape(temp_x.shape)
                or _has_dynamic_shape(dx.shape)
                or list(dx.shape) != list(temp_x.shape)
            ):
                dx = paddle._C_ops.reduce_as(dx, temp_x)
            if x_rank == 1:
                dx = paddle._C_ops.squeeze(dx, [0])
            res[0][0] = dx

        if need_y:
            if not transpose_x and not transpose_y:
                dy = orig_matmul(temp_x, unsq_out_grad, True, False)
            elif transpose_x and not transpose_y:
                dy = orig_matmul(temp_x, unsq_out_grad, False, False)
            elif not transpose_x and transpose_y:
                dy = orig_matmul(unsq_out_grad, temp_x, True, False)
            else:
                dy = orig_matmul(unsq_out_grad, temp_x, True, True)
            if x_rank > 2 and (
                _has_dynamic_shape(temp_y.shape)
                or _has_dynamic_shape(dy.shape)
                or list(dy.shape) != list(temp_y.shape)
            ):
                dy = paddle._C_ops.reduce_as(dy, temp_y)
            if y_rank == 1:
                dy = paddle._C_ops.squeeze(dy, [1])
            res[1][0] = dy

        return res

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
  char* err_buf;
  size_t err_buf_len;
};

bool match_libpaddle(const char* dlpi_name, const char* target_path) {
  if (!dlpi_name || dlpi_name[0] == '\0') {
    return false;
  }
  if (target_path && std::strcmp(dlpi_name, target_path) == 0) {
    return true;
  }
  constexpr const char kSuffix[] = "/libpaddle.so";
  constexpr size_t kSuffixLen = sizeof(kSuffix) - 1;
  const size_t name_len = std::strlen(dlpi_name);
  if (name_len >= kSuffixLen &&
      std::strcmp(dlpi_name + name_len - kSuffixLen, kSuffix) == 0) {
    return true;
  }
  return std::strcmp(dlpi_name, "libpaddle.so") == 0;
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
  if (!match_libpaddle(info->dlpi_name, ctx->target_path)) {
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
    set_err(ctx->err_buf, ctx->err_buf_len,
            "PT_DYNAMIC not found in libpaddle.so");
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
    set_err(ctx->err_buf, ctx->err_buf_len,
            "DT_PLTREL is not DT_RELA in libpaddle.so");
    return 1;
  }
  if (jmprel_addr == 0 || pltrelsz == 0 || symtab_addr == 0 ||
      strtab_addr == 0) {
    set_err(ctx->err_buf, ctx->err_buf_len,
            "Missing PLT relocation metadata in libpaddle.so");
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
# 9. square / pow / elementwise_pow patch (PIR / CINN)
# ---------------------------------------------------------------------------


def _pir_square_fwd_decomp(block: Any, op: Any, src_vars: Any) -> Any:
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
        ("p_norm", apply_p_norm_patch),
        ("sum_grad", apply_sum_grad_patch),
        ("reduce_as_grad", apply_reduce_as_grad_patch),
        ("matmul_grad", apply_matmul_grad_patch),
        ("slice_grad", apply_slice_grad_patch),
        ("square_pow", apply_square_pow_patch),
        ("mse_loss", apply_mse_loss_patch),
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
    "apply_p_norm_patch",
    "apply_sum_grad_patch",
    "apply_reduce_as_grad_patch",
    "apply_matmul_grad_patch",
    "apply_slice_grad_patch",
    "apply_square_pow_patch",
    "apply_mse_loss_patch",
    "apply_linear_double_grad_patch",
    "apply_all_paddle_patches",
    "install_paddle_patch_hook",
]
