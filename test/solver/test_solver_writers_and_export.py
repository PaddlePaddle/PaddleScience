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

import paddle
import pytest

import ppsci


@pytest.fixture(autouse=True)
def _cpu():
    with paddle.device.device_guard("cpu"):
        paddle.seed(0)
        yield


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
    try:
        assert solver.vdl_writer is not None
    finally:
        if solver.vdl_writer is not None:
            solver.vdl_writer.close()


def test_solver_tensorboard_writer_is_created(tmp_path):
    pytest.importorskip("tensorboardX")
    cfg = _solver_cfg(str(tmp_path), use_tbd=True)
    solver = ppsci.solver.Solver(_model(), cfg=cfg)
    try:
        assert solver.tbd_writer is not None
    finally:
        if solver.tbd_writer is not None:
            solver.tbd_writer.close()


def test_solver_wandb_writer_offline(tmp_path, monkeypatch):
    pytest.importorskip("wandb")
    # keep wandb fully local so the test never touches the network
    monkeypatch.setenv("WANDB_MODE", "offline")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    cfg = _solver_cfg(
        str(tmp_path), use_wandb=True, wandb_config={"project": "ppsci-test"}
    )
    solver = ppsci.solver.Solver(_model(), cfg=cfg)
    try:
        assert solver.wandb_writer is not None
    finally:
        if solver.wandb_writer is not None:
            solver.wandb_writer.finish()


def test_solver_wandb_keeps_proxy_when_offline(tmp_path, monkeypatch):
    """In offline/disabled mode the proxy env is intentionally left untouched."""
    pytest.importorskip("wandb")
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path))
    monkeypatch.setenv("http_proxy_original", "http://orig:1234")
    monkeypatch.setenv("http_proxy", "http://proxy:8080")

    cfg = _solver_cfg(str(tmp_path), use_wandb=True, wandb_config={})
    solver = ppsci.solver.Solver(_model(), cfg=cfg)
    try:
        assert os.environ["http_proxy"] == "http://proxy:8080"
    finally:
        if solver.wandb_writer is not None:
            solver.wandb_writer.finish()


def test_solver_export_onnx_requires_paddle2onnx(tmp_path, monkeypatch):
    import importlib.util

    import ppsci.solver.solver as solver_module

    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        solver_module.importlib.util,
        "find_spec",
        lambda name, *a, **k: None
        if name == "paddle2onnx"
        else real_find_spec(name, *a, **k),
    )
    monkeypatch.setattr(paddle.jit, "enable_to_static", lambda flag: None)
    monkeypatch.setattr(paddle.jit, "to_static", lambda *a, **k: _model())
    monkeypatch.setattr(paddle.jit, "save", lambda *a, **k: None)

    model = _model()
    solver = ppsci.solver.Solver(model, device="cpu")
    input_spec = [
        {
            key: paddle.static.InputSpec([None, 1], "float32", name=key)
            for key in model.input_keys
        }
    ]
    with pytest.raises(ModuleNotFoundError, match="paddle2onnx"):
        solver.export(input_spec, str(tmp_path / "m"), with_onnx=True)


def test_solver_export_onnx_non_pir_model_filename_precedence(tmp_path, monkeypatch):
    import sys
    import types

    import ppsci.solver.solver as solver_module

    recorded = {}
    fake_p2o = types.ModuleType("paddle2onnx")
    fake_p2o.export = lambda **kwargs: recorded.update(kwargs)
    monkeypatch.setitem(sys.modules, "paddle2onnx", fake_p2o)
    monkeypatch.setattr(
        solver_module.importlib.util, "find_spec", lambda name, *a, **k: object()
    )
    monkeypatch.setattr(paddle.jit, "enable_to_static", lambda flag: None)
    monkeypatch.setattr(paddle.jit, "to_static", lambda *a, **k: _model())
    monkeypatch.setattr(paddle.jit, "save", lambda *a, **k: None)
    monkeypatch.setattr(paddle.framework, "use_pir_api", lambda: False)

    model = _model()
    solver = ppsci.solver.Solver(model, device="cpu")
    export_path = str(tmp_path / "exported_model")
    input_spec = [
        {
            key: paddle.static.InputSpec([None, 1], "float32", name=key)
            for key in model.input_keys
        }
    ]
    solver.export(input_spec, export_path, with_onnx=True)
    assert recorded["model_filename"] == export_path + ".pdmodel"
    assert recorded["params_filename"] == export_path + ".pdiparams"


if __name__ == "__main__":
    pytest.main()
