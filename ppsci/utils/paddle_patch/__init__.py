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

Only the standard library is imported at package load time so ppsci/__init__.py
can register install_paddle_patch_hook without eagerly importing paddle.

Each apply_*_patch function is idempotent (persisted on paddle.framework.core
to survive importlib.reload), asserts target anchors fail-fast, rebinds
from-import early-bound copies across sys.modules, and can be enabled
individually after import paddle or all at once via apply_all_paddle_patches.

Set PPSCI_ENABLE_PADDLE_PATCH=0 to disable automatic patching.
"""

from __future__ import annotations

import functools
import importlib.abc
import importlib.util
import logging
import os
import sys
import time
from typing import Any
from typing import Callable
from typing import List
from typing import Optional
from typing import Sequence
from typing import Tuple

# _is_bwd_op_skipped is re-exported for test/utils/test_paddle_patch.py.
from ppsci.utils.paddle_patch._core import _LOGGER
from ppsci.utils.paddle_patch._core import _get_state
from ppsci.utils.paddle_patch._core import _is_bwd_op_skipped as _is_bwd_op_skipped
from ppsci.utils.paddle_patch.complex_prim import apply_complex_prim_patch
from ppsci.utils.paddle_patch.native_cuda_graph import apply_cuda_graph_allocator_patch
from ppsci.utils.paddle_patch.native_cuda_graph import apply_cuda_graph_rng_patch
from ppsci.utils.paddle_patch.native_cuda_graph import apply_cuda_graph_stream_patch
from ppsci.utils.paddle_patch.native_libpaddle import apply_cinn_cpu_kernel_patch
from ppsci.utils.paddle_patch.native_libpaddle import apply_silu_double_grad_patch
from ppsci.utils.paddle_patch.pir_prim import apply_matmul_grad_patch
from ppsci.utils.paddle_patch.pir_prim import apply_p_norm_patch
from ppsci.utils.paddle_patch.pir_prim import apply_reduce_as_grad_patch
from ppsci.utils.paddle_patch.pir_prim import apply_silu_grad_patch
from ppsci.utils.paddle_patch.pir_prim import apply_slice_grad_patch
from ppsci.utils.paddle_patch.pir_prim import apply_square_pow_patch
from ppsci.utils.paddle_patch.pir_prim import apply_sum_grad_patch
from ppsci.utils.paddle_patch.python_api import apply_cinn_parallel_matmul_patch
from ppsci.utils.paddle_patch.python_api import apply_dropout_static_shape_patch
from ppsci.utils.paddle_patch.python_api import apply_linear_double_grad_patch
from ppsci.utils.paddle_patch.python_api import apply_mse_loss_patch

# ---------------------------------------------------------------------------
# Unified entrypoint & lazy import hook
# ---------------------------------------------------------------------------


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
