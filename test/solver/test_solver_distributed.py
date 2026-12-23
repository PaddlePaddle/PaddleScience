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

"""Forces the DDP branches of `Solver.__init__` via a real 2-GPU launch.

The heavy lifting happens in `_dist/dist_solver_init.py`, executed inside
`paddle.distributed.launch` so `fleet.init()` and `DataParallel` wrapping run
for real rather than being mocked.
"""

import os
import subprocess
import sys
from pathlib import Path

import paddle
import pytest

_SCRIPT = Path(__file__).parent / "_dist" / "dist_solver_init.py"


def _launch_devices():
    """Return (device labels, CUDA_VISIBLE_DEVICES) for the 2-rank launch.

    `paddle.distributed.launch --devices` compares against the labels parsed
    from `CUDA_VISIBLE_DEVICES`, not against physical indices, so pass the
    labels of the first two visible devices.
    """
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        devices = [device.strip() for device in visible.split(",") if device.strip()]
        return devices[:2], ",".join(devices[:2])
    devices = [str(index) for index in range(paddle.device.cuda.device_count())]
    return devices[:2], None


pytestmark = pytest.mark.skipif(
    "PYTEST_XDIST_WORKER" in os.environ,
    reason="spawns its own multi-GPU launch; run it without -n",
)


@pytest.mark.skipif(
    not paddle.device.is_compiled_with_cuda() or len(_launch_devices()[0]) < 2,
    reason="needs at least 2 CUDA devices",
)
def test_solver_init_and_train_under_ddp(tmp_path):
    log_dir = tmp_path / "logs"
    labels, visible = _launch_devices()
    cmd = [
        sys.executable,
        "-m",
        "paddle.distributed.launch",
        "--devices",
        ",".join(labels),
        "--log_dir",
        str(log_dir),
        str(_SCRIPT),
    ]
    env = dict(os.environ)
    if visible is not None:
        env["CUDA_VISIBLE_DEVICES"] = visible
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900, env=env)
    combined = proc.stdout + proc.stderr
    assert proc.returncode == 0, combined[-4000:]
    for rank in (0, 1):
        worker_log = log_dir / f"workerlog.{rank}"
        assert worker_log.is_file(), combined[-2000:]
        assert f"RANK{rank}_OK" in worker_log.read_text(), worker_log.read_text()[
            -2000:
        ]


if __name__ == "__main__":
    pytest.main()
