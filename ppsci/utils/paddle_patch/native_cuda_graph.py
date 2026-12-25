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

"""Native Linux ELF GOT hook patches targeting libphi_gpu.so and libphi_core.so for CUDA Graph."""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import threading
from typing import Any
from typing import List
from typing import NamedTuple
from typing import Optional
from typing import Sequence
from typing import Tuple

from ppsci.utils.paddle_patch._core import _LOGGER
from ppsci.utils.paddle_patch._core import _get_state
from ppsci.utils.paddle_patch._core import _paddle_mods
from ppsci.utils.paddle_patch._native_got import _LINUX_GOT_PATCH_HELPERS_SRC
from ppsci.utils.paddle_patch._native_got import _compile_native_hook_so
from ppsci.utils.paddle_patch._native_got import _find_cxx_compiler
from ppsci.utils.paddle_patch._native_got import _get_patch_cache_dir

# ---------------------------------------------------------------------------
# Shared libphi_gpu.so / libphi_core.so native GOT hook helpers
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
# CUDA Graph DeviceContext::GetAllocator GOT hook (libphi_gpu.so)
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
# CUDA Graph sync cudaMemcpy(D2D) / cudaMemset GOT hook (libphi_gpu.so)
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
# CUDA Graph DistributionKernel Philox RNG replay GOT hook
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
