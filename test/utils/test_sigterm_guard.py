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

import multiprocessing
import os
import signal
import sys

import pytest


def _sigterm_is_caught(pid=None) -> bool:
    status = f"/proc/{pid}/status" if pid is not None else "/proc/self/status"
    with open(status) as f:
        for line in f:
            if line.startswith("SigCgt:"):
                return bool(int(line.split()[1], 16) & (1 << (signal.SIGTERM - 1)))
    raise RuntimeError("SigCgt not found in /proc status")


def _child_reports_caught(conn):
    try:
        conn.send(_sigterm_is_caught())
    finally:
        conn.close()


@pytest.mark.skipif(
    sys.platform != "linux", reason="reads /proc/<pid>/status signal masks"
)
def test_guard_resets_sigterm_in_forked_child():
    """A forked child must not inherit glog's allocating SIGTERM handler.

    Paddle installs a native SIGTERM handler at import; inheriting it into a
    worker that is then force-terminated while allocating deadlocks the child
    (see ppsci/utils/sigterm_guard.py). The guard must reset it to SIG_DFL.
    """
    import paddle  # noqa: F401  (installs glog's SIGTERM handler)

    from ppsci.utils.sigterm_guard import install_sigterm_fork_guard

    install_sigterm_fork_guard()

    ctx = multiprocessing.get_context("fork")
    recv, send = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_child_reports_caught, args=(send,))
    proc.start()
    send.close()
    try:
        assert recv.poll(30), "forked child did not report back"
        caught_in_child = recv.recv()
    finally:
        recv.close()
        proc.join(timeout=30)
        if proc.is_alive():
            proc.kill()
            proc.join()

    assert caught_in_child is False


@pytest.mark.skipif(
    sys.platform != "linux", reason="reads /proc/<pid>/status signal masks"
)
def test_guard_install_is_idempotent():
    from ppsci.utils.sigterm_guard import install_sigterm_fork_guard

    # calling it repeatedly must not stack duplicate fork hooks
    install_sigterm_fork_guard()
    install_sigterm_fork_guard()
    install_sigterm_fork_guard()
    assert getattr(install_sigterm_fork_guard, "_ppsci_sigterm_fork_guard_installed")


def test_install_registers_fork_hook_once(monkeypatch):
    """The installer registers one `at_fork` hook and marks itself installed."""
    from ppsci.utils import sigterm_guard

    calls = []
    monkeypatch.setattr(
        sigterm_guard.os, "register_at_fork", lambda **kw: calls.append(kw)
    )
    monkeypatch.delattr(
        sigterm_guard.install_sigterm_fork_guard,
        "_ppsci_sigterm_fork_guard_installed",
        raising=False,
    )

    sigterm_guard.install_sigterm_fork_guard()
    sigterm_guard.install_sigterm_fork_guard()

    assert len(calls) == 1
    assert (
        calls[0]["after_in_child"] is sigterm_guard._reset_sigterm_in_forked_child
    )
    assert getattr(
        sigterm_guard.install_sigterm_fork_guard,
        "_ppsci_sigterm_fork_guard_installed",
    )


def test_reset_helper_swallows_signal_errors(monkeypatch):
    """`signal.signal` raises outside the main thread; the hook must not fail."""
    from ppsci.utils import sigterm_guard

    def _raise(*args):
        raise ValueError("signal only works in main thread")

    monkeypatch.setattr(sigterm_guard.signal, "signal", _raise)
    # must not propagate
    assert sigterm_guard._reset_sigterm_in_forked_child() is None


def test_reset_helper_sets_sig_dfl(monkeypatch):
    from ppsci.utils import sigterm_guard

    seen = []
    monkeypatch.setattr(
        sigterm_guard.signal, "signal", lambda sig, handler: seen.append((sig, handler))
    )
    sigterm_guard._reset_sigterm_in_forked_child()
    assert seen == [(signal.SIGTERM, signal.SIG_DFL)]
