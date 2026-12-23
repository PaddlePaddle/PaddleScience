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

"""Covers the optional experiment writers and the ONNX export path."""

import os

import numpy as np
import paddle
import pytest

import ppsci


@pytest.fixture(autouse=True)
def _cpu():
    prev = paddle.device.get_device()
    paddle.device.set_device("cpu")
    paddle.seed(0)
    yield
    paddle.device.set_device(prev)


def _model():
    return ppsci.arch.MLP(("x", "y"), ("u",), 2, 8)


def _solver_cfg(output_dir, **extra):
    from omegaconf import OmegaConf

    from ppsci.utils.config import EvalConfig
    from ppsci.utils.config import InferConfig
    from ppsci.utils.config import SolverConfig
    from ppsci.utils.config import TrainConfig

    train_kwargs = {
        "epochs": 1,
        "iters_per_epoch": 1,
        "ema": {"use_ema": False},
        "swa": {"use_swa": False},
    }
    cfg = SolverConfig(
        mode="train",
        output_dir=output_dir,
        log_freq=100,
        device="cpu",
        TRAIN=TrainConfig(**train_kwargs),
        EVAL=EvalConfig(),
        INFER=InferConfig(),
    )
    cfg = OmegaConf.create(cfg.model_dump())
    for key, value in extra.items():
        cfg[key] = value
    return cfg


def test_solver_visualdl_writer_is_created(tmp_path):
    pytest.importorskip("visualdl")
    cfg = _solver_cfg(str(tmp_path), use_vdl=True)
    solver = ppsci.solver.Solver(_model(), cfg=cfg)
    assert solver.vdl_writer is not None


def test_solver_tensorboard_writer_is_created(tmp_path):
    pytest.importorskip("tensorboardX")
    cfg = _solver_cfg(str(tmp_path), use_tbd=True)
    solver = ppsci.solver.Solver(_model(), cfg=cfg)
    assert solver.tbd_writer is not None


def test_solver_wandb_writer_offline(tmp_path, monkeypatch):
    pytest.importorskip("wandb")
    # keep wandb fully local so the test never touches the network
    monkeypatch.setenv("WANDB_MODE", "offline")
    cfg = _solver_cfg(
        str(tmp_path), use_wandb=True, wandb_config={"project": "ppsci-test"}
    )
    solver = ppsci.solver.Solver(_model(), cfg=cfg)
    assert solver.wandb_writer is not None


def test_solver_wandb_keeps_proxy_when_offline(tmp_path, monkeypatch):
    """In offline/disabled mode the proxy env is intentionally left untouched."""
    pytest.importorskip("wandb")
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setenv("http_proxy_original", "http://orig:1234")
    monkeypatch.setenv("http_proxy", "http://proxy:8080")

    cfg = _solver_cfg(str(tmp_path), use_wandb=True, wandb_config={})
    ppsci.solver.Solver(_model(), cfg=cfg)

    assert os.environ["http_proxy"] == "http://proxy:8080"


def test_solver_export_onnx_requires_paddle2onnx(tmp_path, monkeypatch):
    import importlib.util

    import ppsci.solver.solver as solver_module

    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        solver_module.importlib.util,
        "find_spec",
        lambda name, *a, **k: None if name == "paddle2onnx" else real_find_spec(name, *a, **k),
    )
    monkeypatch.setattr(paddle.jit, "enable_to_static", lambda flag: None)
    monkeypatch.setattr(paddle.jit, "to_static", lambda *a, **k: _model())
    monkeypatch.setattr(paddle.jit, "save", lambda *a, **k: None)

    model = _model()
    solver = ppsci.solver.Solver(model, device="cpu")
    input_spec = [
        {key: paddle.static.InputSpec([None, 1], "float32", name=key)
         for key in model.input_keys}
    ]
    with pytest.raises(ModuleNotFoundError, match="paddle2onnx"):
        solver.export(input_spec, str(tmp_path / "m"), with_onnx=True)


if __name__ == "__main__":
    pytest.main()
