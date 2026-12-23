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

"""Real 2-GPU DDP tests for `Solver` initialization, deferred sync, `jet`, and `cinn`.

Scripts in `_dist/` execute inside `paddle.distributed.launch` so `fleet.init()`
and `DataParallel` wrapping run for real rather than being mocked:

- `_dist/dist_solver_init.py`: `Solver.__init__` and basic DDP training.
- `_dist/dist_ddp_deferred_sync.py`: deferred `EagerReducer` sync and fallbacks.
- `_dist/dist_ddp_jet_cinn.py`: `jet` and `cinn` integration under DDP.
- `_dist/dist_ddp_lbfgs_cuda_graph.py`: L-BFGS + CUDA Graph sync under DDP.
"""

import os
import subprocess
import sys
from pathlib import Path

import paddle
import pytest

_INIT_SCRIPT = Path(__file__).parent / "_dist" / "dist_solver_init.py"
_DEFERRED_SYNC_SCRIPT = Path(__file__).parent / "_dist" / "dist_ddp_deferred_sync.py"
_JET_CINN_SCRIPT = Path(__file__).parent / "_dist" / "dist_ddp_jet_cinn.py"
_LBFGS_CG_SCRIPT = Path(__file__).parent / "_dist" / "dist_ddp_lbfgs_cuda_graph.py"


def _launch_devices(num_ranks: int = 2):
    """Return (device labels, CUDA_VISIBLE_DEVICES) for an N-rank launch.

    `paddle.distributed.launch --devices` compares against the labels parsed
    from `CUDA_VISIBLE_DEVICES`, not against physical indices, so pass the
    labels of the first `num_ranks` visible devices.
    """
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        devices = [device.strip() for device in visible.split(",") if device.strip()]
        return devices[:num_ranks], ",".join(devices[:num_ranks])
    devices = [str(index) for index in range(paddle.device.cuda.device_count())]
    return devices[:num_ranks], None


pytestmark = [
    pytest.mark.skipif(
        "PYTEST_XDIST_WORKER" in os.environ,
        reason="spawns its own multi-GPU launch; run it without -n",
    ),
    pytest.mark.skipif(
        not paddle.device.is_compiled_with_cuda() or len(_launch_devices()[0]) < 2,
        reason="needs at least 2 CUDA devices",
    ),
]


def _run_dist_script(
    script: Path, log_dir: Path, ok_marker: str, extra_args=(), num_ranks: int = 2
):
    labels, visible = _launch_devices(num_ranks)
    cmd = [
        sys.executable,
        "-m",
        "paddle.distributed.launch",
        "--devices",
        ",".join(labels),
        "--log_dir",
        str(log_dir),
        str(script),
        *extra_args,
    ]
    env = dict(os.environ)
    if visible is not None:
        env["CUDA_VISIBLE_DEVICES"] = visible
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900, env=env)
    combined = proc.stdout + proc.stderr
    assert proc.returncode == 0, combined[-4000:]
    for rank in range(num_ranks):
        worker_log = log_dir / f"workerlog.{rank}"
        assert worker_log.is_file(), combined[-2000:]
        text = worker_log.read_text()
        assert f"RANK{rank}_{ok_marker}" in text, text[-2000:]


def test_solver_init_and_train_under_ddp(tmp_path):
    _run_dist_script(
        _INIT_SCRIPT,
        tmp_path / "logs",
        "OK",
        extra_args=(str(tmp_path / "outputs_init"),),
    )


def test_solver_ddp_deferred_sync(tmp_path):
    _run_dist_script(
        _DEFERRED_SYNC_SCRIPT,
        tmp_path / "logs_deferred_sync",
        "DEFERRED_SYNC_OK",
        extra_args=(str(tmp_path / "outputs"),),
    )


def test_solver_ddp_jet_and_cinn(tmp_path):
    _run_dist_script(
        _JET_CINN_SCRIPT,
        tmp_path / "logs_ddp_jet_cinn",
        "DDP_JET_CINN_OK",
        extra_args=(str(tmp_path / "outputs_jet_cinn"),),
    )


def test_solver_ddp_lbfgs_cuda_graph(tmp_path):
    _run_dist_script(
        _LBFGS_CG_SCRIPT,
        tmp_path / "logs_ddp_lbfgs_cg",
        "LBFGS_CG_DDP_OK",
        extra_args=(str(tmp_path / "outputs_lbfgs_cg"),),
    )


@pytest.mark.skipif(
    len(_launch_devices(4)[0]) < 4,
    reason="needs at least 4 CUDA devices",
)
def test_solver_ddp_lbfgs_cuda_graph_4gpu(tmp_path):
    _run_dist_script(
        _LBFGS_CG_SCRIPT,
        tmp_path / "logs_ddp_lbfgs_cg_4gpu",
        "LBFGS_CG_DDP_OK",
        extra_args=(str(tmp_path / "outputs_lbfgs_cg_4gpu"),),
        num_ranks=4,
    )


if __name__ == "__main__":
    pytest.main()
