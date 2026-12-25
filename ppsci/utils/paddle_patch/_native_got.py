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

"""Shared Linux ELF GOT hook C++ helpers and JIT build utilities."""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
from typing import Callable
from typing import List
from typing import Optional
from typing import Tuple

from ppsci.utils.paddle_patch._core import _LOGGER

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
