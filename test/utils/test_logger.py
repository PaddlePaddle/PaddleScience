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

import logging
import sys

import paddle.distributed as dist
import pytest

from ppsci.utils import logger


@pytest.fixture(autouse=True)
def restore_global_logger():
    original_logger = logger._logger
    yield
    if logger._logger is not None and logger._logger is not original_logger:
        for handler in list(logger._logger.handlers):
            logger._logger.removeHandler(handler)
            handler.close()
    logger._logger = original_logger


def test_scalar_writes_only_on_rank0_without_barrier(monkeypatch):
    vdl_records = []
    wandb_records = []
    tbd_records = []

    class DummyVdlWriter:
        def add_scalar(self, name, value, step):
            vdl_records.append((name, value, step))

    class DummyWandbWriter:
        def log(self, data):
            wandb_records.append(data)

    class DummyTbdWriter:
        def add_scalar(self, name, value, global_step):
            tbd_records.append((name, value, global_step))

    def forbid_barrier():
        raise AssertionError("dist.barrier must not be called in logger.scalar")

    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dist, "barrier", forbid_barrier)

    vdl = DummyVdlWriter()
    wandb = DummyWandbWriter()
    tbd = DummyTbdWriter()

    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    logger.scalar(
        {"loss": 0.5, "lr": 1e-3},
        step=10,
        vdl_writer=vdl,
        wandb_writer=wandb,
        tbd_writer=tbd,
    )
    assert vdl_records == [("loss", 0.5, 10), ("lr", 1e-3, 10)]
    assert wandb_records == [{"step": 10, "loss": 0.5, "lr": 1e-3}]
    assert tbd_records == [("loss", 0.5, 10), ("lr", 1e-3, 10)]

    monkeypatch.setattr(dist, "get_rank", lambda: 1)
    logger.scalar(
        {"loss": 0.25},
        step=20,
        vdl_writer=vdl,
        wandb_writer=wandb,
        tbd_writer=tbd,
    )
    assert vdl_records == [("loss", 0.5, 10), ("lr", 1e-3, 10)]
    assert wandb_records == [{"step": 10, "loss": 0.5, "lr": 1e-3}]
    assert tbd_records == [("loss", 0.5, 10), ("lr", 1e-3, 10)]


def test_error_emits_on_rank1_while_info_and_warning_suppressed(monkeypatch, capsys):
    monkeypatch.setattr(dist, "get_rank", lambda: 1)
    logger.init_logger("ppsci_test_rank1", log_file=None, log_level="info")

    logger.info("rank1-info")
    logger.warning("rank1-warning")
    logger.error("rank1-error")

    out = capsys.readouterr().out
    assert "rank1-error" in out
    assert "rank1-info" not in out
    assert "rank1-warning" not in out

    # Also verify auto-init path on rank 1 still emits error without warning.
    logger._logger = None
    logger.error("rank1-auto-error")
    out = capsys.readouterr().out
    assert "rank1-auto-error" in out
    assert "automatically initialized" not in out


def test_init_logger_closes_previous_file_handlers_and_keeps_stdout_open(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    logger_name = "ppsci_test_reinit"

    logger.init_logger(logger_name, str(tmp_path / "run1.log"), log_level="info")
    file_handlers_1 = [
        h for h in logger._logger.handlers if isinstance(h, logging.FileHandler)
    ]
    assert len(file_handlers_1) == 1
    stream1 = file_handlers_1[0].stream
    assert stream1 is not None and not stream1.closed

    logger.init_logger(logger_name, str(tmp_path / "run2.log"), log_level="info")
    assert stream1.closed
    assert file_handlers_1[0].stream is None
    file_handlers_2 = [
        h for h in logger._logger.handlers if isinstance(h, logging.FileHandler)
    ]
    assert len(file_handlers_2) == 1
    stream2 = file_handlers_2[0].stream
    assert stream2 is not None and not stream2.closed

    logger.init_logger(logger_name, None, log_level="info")
    assert stream2.closed
    assert file_handlers_2[0].stream is None
    assert not sys.stdout.closed
    assert len(logger._logger.handlers) == 1
    logger.info("stdout remains usable")


if __name__ == "__main__":
    pytest.main()
