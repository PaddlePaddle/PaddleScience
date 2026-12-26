# Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Runtime guard against a Paddle DataLoader fork/SIGTERM deadlock.

Only the standard library is imported here so that `ppsci` can install the
guard at package import time without pulling in Paddle.

Root cause
----------
`import paddle` initializes glog, whose `InstallFailureSignalHandler` installs
a *native* (C-level) SIGTERM handler in the process. Paddle's DataLoader
workers are forked from that process and inherit the handler; the worker's own
handler is only installed later, at the start of `_worker_loop`
(`core._set_process_signal_handler()`). In between lies
`BaseProcess._bootstrap` -> `multiprocessing.util._run_after_forkers()`, which
does a large amount of list/reallocation work while rebuilding forked state.

`multiprocessing`'s interpreter-exit hook (`util._exit_function`) sends SIGTERM
to daemon children and then joins them **without a timeout**
(`BaseProcess.join()` -> `Popen.wait()` -> `waitpid`). The inherited glog
handler formats a crash report by allocating memory. If SIGTERM arrives while
the child is inside `malloc`/`realloc` holding the glibc arena lock, the
handler re-enters the same non-recursive lock and the child self-deadlocks.
The parent then waits forever:

    MainThread:  _exit_function -> BaseProcess.join -> wait4
    reader thd:  _DataLoaderIterMultiProcess.__del__ -> _try_shutdown_all -> join
    worker:      malloc/futex (glibc main_arena) inside glog SignalHandle

This was reproduced on Linux, Python 3.12, Paddle 3.x, with no DataLoader
involved at all: `import paddle`, `fork`, send SIGTERM, keep allocating.

Fix
---
Reset SIGTERM to `SIG_DFL` in every forked child, before the child returns to
its bootstrap code. The default action terminates the child immediately, which
is the correct behaviour for a daemon worker and never runs an allocating
handler. Paddle's worker installs its own SIGTERM handler once `_worker_loop`
starts, so cleanup of shared memory on worker faults is unaffected.

The same reset is harmless for non-DataLoader forks: a forked child inheriting
a crash-reporting handler that can deadlock in malloc is never desirable.

This is a workaround for upstream Paddle; it can be removed once the DataLoader
worker fork path resets signal handlers before `_bootstrap` allocates.
"""

from __future__ import annotations

import os
import signal

_INSTALLED_ATTR = "_ppsci_sigterm_fork_guard_installed"


def _reset_sigterm_in_forked_child() -> None:
    try:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
    except (ValueError, OSError):
        # `signal.signal` only works in the main thread. Falling through keeps
        # the inherited disposition, i.e. the behaviour before this guard.
        pass


def install_sigterm_fork_guard() -> None:
    """Install the child-side SIGTERM reset once per process."""
    if getattr(install_sigterm_fork_guard, _INSTALLED_ATTR, False):
        return
    if os.name == "posix" and hasattr(os, "register_at_fork"):
        os.register_at_fork(after_in_child=_reset_sigterm_in_forked_child)
    setattr(install_sigterm_fork_guard, _INSTALLED_ATTR, True)
