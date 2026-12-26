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

"""Native Linux ELF GOT hook patches targeting libpaddle.so."""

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
from typing import Tuple

from ppsci.utils.paddle_patch._core import _LOGGER
from ppsci.utils.paddle_patch._core import _get_state
from ppsci.utils.paddle_patch._core import _paddle_mods
from ppsci.utils.paddle_patch._native_got import _LINUX_GOT_PATCH_HELPERS_SRC
from ppsci.utils.paddle_patch._native_got import _compile_native_hook_so
from ppsci.utils.paddle_patch._native_got import _find_cxx_compiler
from ppsci.utils.paddle_patch._native_got import _get_patch_cache_dir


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


# ---------------------------------------------------------------------------
# silu_double_grad native GOT hook patch (Eager C++)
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
# CINN CPU kernel dispatch native GOT hook patch (PIR / CINN + CUDA Graph)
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
