# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Shared pytest fixtures."""

import os
import random
import sys


def _pin_gpu_per_worker() -> None:
    """Give each pytest-xdist worker its own GPU.

    Tests default to `gpu:0`, so parallel workers would all capture CUDA
    Graphs on the same device. Concurrent graph capture then corrupts the
    device context of some workers, and every later test in them fails with
    `cudaErrorIllegalAddress`. Restrict each worker to one visible device
    before Paddle initializes CUDA. Only active when `CUDA_VISIBLE_DEVICES`
    is set to more than one device; workers beyond the device count share.

    Run with e.g. `CUDA_VISIBLE_DEVICES=0,1,2,3 pytest -n 4`. Two workers on
    one device corrupt each other's CUDA Graph capture, so workers beyond the
    device count mark themselves shared and skip the capture tests.
    Multi-device tests such as `test_solver_distributed.py` skip themselves
    under xdist, so run those separately.
    """
    worker = os.environ.get("PYTEST_XDIST_WORKER")  # e.g. "gw3", set by xdist
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not worker or not visible:
        return
    devices = [device for device in visible.split(",") if device]
    if len(devices) < 2:
        return
    index = int(worker[2:])
    if index >= len(devices):
        os.environ["PPSSCI_TEST_GPU_SHARED"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = devices[index % len(devices)]


# Must run before importing paddle: CUDA reads the device list on first use.
_pin_gpu_per_worker()


# Set by `_cap_blas_threads_per_worker`; the limits revert when it is collected.
_BLAS_LIMITS = None


def _cap_blas_threads_per_worker() -> None:
    """Keep BLAS from oversubscribing cores when many workers run at once.

    Paddle forces `OMP_NUM_THREADS=1` at import time when the user has not set
    it, so a serial run is single-threaded BLAS. In an N-worker run that both
    wastes cores and makes CPU-heavy tests (dense quadrature, HMC sampling)
    dominate wall time. Under xdist, split the cores across workers instead.
    An explicit `OMP_NUM_THREADS` below `cores / workers` is respected.

    pytest plugins may import numpy before this conftest runs, so exporting
    `OMP_NUM_THREADS` here does not resize the OpenBLAS pool that already
    exists. `threadpoolctl` resizes it at runtime; it is a transitive
    dependency of scikit-learn, which scikit-optimize requires.
    """
    global _BLAS_LIMITS
    if "PYTEST_XDIST_WORKER" not in os.environ:
        return
    workers = int(os.environ.get("PYTEST_XDIST_WORKER_COUNT", "1"))
    per_worker = max(1, (os.cpu_count() or 1) // workers)

    # Paddle overwrites an unset value with "1", so "1" means "paddle default".
    requested = os.environ.get("OMP_NUM_THREADS")
    if requested not in (None, "", "1"):
        per_worker = min(per_worker, int(requested))
    os.environ["OMP_NUM_THREADS"] = str(per_worker)

    try:
        import threadpoolctl
    except ImportError:
        return
    # Keep the handle: dropping it makes threadpoolctl restore the old limits.
    _BLAS_LIMITS = threadpoolctl.threadpool_limits(limits=per_worker)


_cap_blas_threads_per_worker()

import numpy as np  # noqa: E402
import paddle  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def reset_random_state():
    """Reset RNG state before every test and restore device and autodiff state after."""
    prev_device = paddle.device.get_device()
    random.seed(1024)
    np.random.seed(1024)
    paddle.seed(1024)
    try:
        yield
    finally:
        ad = sys.modules.get("ppsci.autodiff")
        if ad is not None:
            ad.clear()
        if paddle.device.get_device() != prev_device:
            paddle.device.set_device(prev_device)


def _has_cuda() -> bool:
    return (
        paddle.device.is_compiled_with_cuda()
        and paddle.device.cuda.device_count() > 0
    )


@pytest.fixture(params=["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def device(request):
    """Run the test on each available device and restore the previous one."""
    dev = request.param
    if dev == "gpu" and not _has_cuda():
        pytest.skip("CUDA device not available")
    with paddle.device.device_guard(dev):
        yield dev
