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

"""Shared state, symbol rebinding, PIR dispatchers, and PIR IR helpers."""

from __future__ import annotations

import functools
import logging
import sys
import threading
from typing import Any
from typing import Callable
from typing import Dict
from typing import List
from typing import Optional
from typing import Sequence
from typing import Set
from typing import Tuple

_LOGGER = logging.getLogger(__package__ or __name__)

# Sentinel attribute stored on paddle.framework.core so idempotency and
# dispatcher registries remain intact even if this package or module is reloaded.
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

    pkg = __package__ or __name__
    pkg_prefix = f"{pkg}."
    rebound: List[str] = []
    for mod_name, mod in list(sys.modules.items()):
        if (
            mod is None
            or mod is target
            or mod_name == pkg
            or mod_name.startswith(pkg_prefix)
        ):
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
                        res = c_handler(op, inputs, outputs, out_grads, stop_gradients)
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
