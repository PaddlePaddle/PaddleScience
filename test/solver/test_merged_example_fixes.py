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

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import hydra
import numpy as np
import paddle
import pytest
from omegaconf import OmegaConf

import ppsci
from ppsci.utils.config import SolverConfig

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


@pytest.fixture
def load_example(monkeypatch):
    loaded_siblings = []

    def _load(rel_path: str):
        path = EXAMPLES / rel_path
        sibling_names = {p.stem for p in path.parent.glob("*.py")}
        for name in sibling_names:
            monkeypatch.delitem(sys.modules, name, raising=False)
        monkeypatch.syspath_prepend(str(path.parent))
        module_name = f"_test_merged_example_{path.parent.name}_{path.stem}"
        spec = importlib.util.spec_from_file_location(module_name, path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, module_name, module)
        spec.loader.exec_module(module)
        loaded_siblings.extend(name for name in sibling_names if name in sys.modules)
        return module

    yield _load
    for name in loaded_siblings:
        sys.modules.pop(name, None)


class _StubMosaic(paddle.nn.Layer):
    def __init__(self, config, num_noise_samples=1):
        super().__init__()
        self.config = config
        self.num_noise_samples = num_noise_samples
        self.linear = paddle.nn.Linear(2, 2)
        self.static_args = None
        self.interp_args = None
        self.num_params = 6

    def initialize_static_vars(self, values, longitude, latitude):
        self.static_args = (values, longitude, latitude)

    def initialize_interpolation(self, longitude, latitude):
        self.interp_args = (longitude, latitude)


def _tiny_mosaic_config():
    return dict(
        variables=["2m_temperature", "geopotential_500"],
        static_variables=["orography"],
        num_history_steps=2,
        noise_dim=8,
    )


def _write_mosaic_static(path: Path, *, include_data: bool = True):
    arrays = dict(
        longitude=(np.arange(4, dtype="float32") * 90.0),
        latitude=np.asarray([-60.0, 0.0, 60.0], dtype="float32"),
    )
    if include_data:
        arrays["data"] = np.zeros((4, 3, 1), dtype="float32")
    np.savez(path, **arrays)


def _compose_weather_rf_cfg(config_name: str, *overrides: str):
    config_dir = (EXAMPLES / "weather_rf" / "conf").resolve()
    with hydra.initialize_config_dir(config_dir=str(config_dir), version_base=None):
        return hydra.compose(config_name=config_name, overrides=list(overrides))


def _active_device():
    return "gpu" if paddle.device.is_compiled_with_cuda() else "cpu"


def test_mosaic_rollout_phase_increment_preserved(load_example):
    rollout = load_example("mosaic/rollout.py")
    seen_phases = []

    def predict(normalized, phase, noise):
        seen_phases.append(phase.copy())
        return normalized[:, -1:]

    history = np.ones((1, 2, 4, 3, 2), dtype="float32")
    initial_phase = np.asarray([[0.25, 0.5]], dtype="float32")
    mean = np.zeros((2,), dtype="float32")
    std = np.ones((2,), dtype="float32")
    out = rollout.forecast_rollout(
        predict, history, initial_phase, mean, std, noise_dim=4, seed=7, steps=3
    )

    assert out.shape == (1, 3, 4, 3, 2)
    step = np.asarray([1.0, 4.0 / 365.25], dtype="float32")
    expected_0 = initial_phase.copy()
    expected_1 = expected_0 + step
    expected_2 = expected_1 + step
    np.testing.assert_array_equal(seen_phases[0], expected_0)
    np.testing.assert_array_equal(seen_phases[1], expected_1)
    np.testing.assert_array_equal(seen_phases[2], expected_2)


def test_mosaic_model_utils_closes_npz_on_success_and_error(
    load_example, monkeypatch, tmp_path
):
    model_utils = load_example("mosaic/model_utils.py")
    monkeypatch.setattr(model_utils, "Mosaic", _StubMosaic)
    real_load = np.load
    opened = []

    def tracking_load(*args, **kwargs):
        handle = real_load(*args, **kwargs)
        opened.append(handle)
        return handle

    monkeypatch.setattr(model_utils.np, "load", tracking_load)

    valid_static = tmp_path / "static_valid.npz"
    _write_mosaic_static(valid_static, include_data=True)
    model = model_utils.initialize_model(_tiny_mosaic_config(), valid_static)
    assert model.static_args is not None and model.interp_args is not None
    assert len(opened) == 1
    assert opened[0].fid is None and opened[0].zip is None

    invalid_static = tmp_path / "static_missing_data.npz"
    _write_mosaic_static(invalid_static, include_data=False)
    with pytest.raises(KeyError):
        model_utils.initialize_model(_tiny_mosaic_config(), invalid_static)
    assert len(opened) == 2
    assert opened[1].fid is None and opened[1].zip is None


def test_mosaic_benchmark_fixture_closes_npz_files(load_example, monkeypatch, tmp_path):
    benchmark = load_example("mosaic/benchmark.py")
    monkeypatch.setattr(benchmark, "Mosaic", _StubMosaic)
    config = _tiny_mosaic_config()
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    (fixture / "config.json").write_text(json.dumps(config))

    np.savez(
        fixture / "inputs.npz",
        static=np.zeros((4, 3, 1), dtype="float32"),
        longitude=(np.arange(4, dtype="float32") * 90.0),
        latitude=np.asarray([-60.0, 0.0, 60.0], dtype="float32"),
        state=np.zeros((1, 1, 2, 4, 3, 2), dtype="float32"),
        time=np.zeros((1, 1, 2), dtype="float32"),
        noise=np.zeros((2, config["noise_dim"]), dtype="float32"),
    )

    template = _StubMosaic(config, num_noise_samples=2)
    np.savez(
        fixture / "initial.npz",
        **{key: value.numpy() for key, value in template.state_dict().items()},
    )

    real_load = np.load
    opened = []

    def tracking_load(*args, **kwargs):
        handle = real_load(*args, **kwargs)
        opened.append(handle)
        return handle

    class StopAtTimed(Exception):
        pass

    def stop_at_timed(*args, **kwargs):
        raise StopAtTimed()

    monkeypatch.setattr(benchmark.np, "load", tracking_load)
    monkeypatch.setattr(benchmark, "timed", stop_at_timed)

    args = SimpleNamespace(
        fixture=fixture,
        model=None,
        static=None,
        stats=None,
        data=None,
        output=tmp_path / "report.json",
        device=_active_device(),
        steps=1,
        warmup=1,
        atol=1e-4,
        samples=1,
    )
    with pytest.raises(StopAtTimed):
        benchmark.main(args)

    assert len(opened) == 2
    assert all(handle.fid is None and handle.zip is None for handle in opened)

    # Error while loading initial.npz still closes both handles.
    opened.clear()

    def fail_set_state_dict(self, state):
        raise ValueError("bad state")

    monkeypatch.setattr(_StubMosaic, "set_state_dict", fail_set_state_dict)
    with pytest.raises(ValueError, match="bad state"):
        benchmark.main(args)

    assert len(opened) == 2
    assert all(handle.fid is None and handle.zip is None for handle in opened)


def test_mosaic_benchmark_full_model_closes_npz_files(
    load_example, monkeypatch, tmp_path
):
    benchmark = load_example("mosaic/benchmark.py")
    model_utils = load_example("mosaic/model_utils.py")
    monkeypatch.setattr(model_utils, "Mosaic", _StubMosaic)
    monkeypatch.setitem(sys.modules, "model_utils", model_utils)
    config = _tiny_mosaic_config()

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps(config))

    static_path = tmp_path / "static.npz"
    _write_mosaic_static(static_path, include_data=True)
    template = model_utils.initialize_model(config, static_path)
    paddle.save(template.state_dict(), str(model_dir / "model.pdparams"))

    stats_path = tmp_path / "stats.npz"
    np.savez(
        stats_path,
        state_mean=np.zeros((2,), dtype="float32"),
        state_std=np.ones((2,), dtype="float32"),
    )

    data_path = tmp_path / "data.npz"
    np.savez(
        data_path,
        state=np.zeros((2, 2, 4, 3, 2), dtype="float32"),
        target=np.ones((2, 4, 3, 2), dtype="float32"),
        time=np.zeros((2, 2), dtype="float32"),
        longitude=(np.arange(4, dtype="float32") * 90.0),
        latitude=np.asarray([-60.0, 0.0, 60.0], dtype="float32"),
    )

    real_load = np.load
    opened = []

    def tracking_load(*args, **kwargs):
        handle = real_load(*args, **kwargs)
        opened.append(handle)
        return handle

    class StopAtTimed(Exception):
        pass

    def stop_at_timed(*args, **kwargs):
        raise StopAtTimed()

    monkeypatch.setattr(np, "load", tracking_load)
    monkeypatch.setattr(benchmark, "timed", stop_at_timed)

    base_args = dict(
        fixture=None,
        model=model_dir,
        static=static_path,
        stats=stats_path,
        data=data_path,
        output=tmp_path / "full_report.json",
        device=_active_device(),
        steps=1,
        warmup=1,
        atol=1e-4,
    )

    # Normal load closes all NpzFile handles before timing starts.
    with pytest.raises(StopAtTimed):
        benchmark.full_model(SimpleNamespace(samples=2, **base_args))
    assert len(opened) == 4
    assert all(handle.fid is None and handle.zip is None for handle in opened)

    # Out-of-range sample count still closes every opened NpzFile handle.
    opened.clear()
    with pytest.raises(ValueError, match="Requested sample count outside data"):
        benchmark.full_model(SimpleNamespace(samples=99, **base_args))
    assert len(opened) == 4
    assert all(handle.fid is None and handle.zip is None for handle in opened)


def test_mosaic_losses_removes_ensemble_forecast(load_example):
    losses = load_example("mosaic/losses.py")
    assert not hasattr(losses, "ensemble_forecast")

    weights = losses.variable_weights(["2m_temperature", "geopotential_500"])
    assert weights.shape == (2,)
    pred = paddle.ones([1, 2, 1, 1, 2], dtype="float32")
    target = paddle.zeros([1, 1, 1, 1, 2], dtype="float32")
    weight_tensor = paddle.to_tensor(weights)[None, None, None, None, :]
    mse = losses.weighted_loss(pred, target, weight_tensor, kind="mse")
    np.testing.assert_allclose(
        float(mse.numpy()), float(weights.mean()), rtol=0.0, atol=0.0
    )


class _TinyMosaicModel(paddle.nn.Layer):
    def __init__(self):
        super().__init__()
        self.proj = paddle.nn.Linear(2, 2)

    def forward(self, inputs):
        state = inputs["state"]
        # state shape: [B, 1, H, lon, lat, C] -> forecast shape: [B, 1, lon, lat, C]
        return {"forecast": self.proj(state[:, :, -1])}


@pytest.mark.parametrize("rank", [0, 1])
def test_mosaic_rank_zero_guards_artifacts(load_example, monkeypatch, tmp_path, rank):
    mosaic = load_example("mosaic/mosaic.py")
    monkeypatch.setattr(paddle.distributed, "get_rank", lambda: rank)

    config = {"variables": ["2m_temperature", "geopotential_500"], "noise_dim": 4}
    data = {
        "latitude": np.asarray([-60.0, 0.0, 60.0], dtype="float32"),
        "longitude": np.asarray([0.0, 90.0, 180.0, 270.0], dtype="float32"),
        "state": np.zeros((1, 2, 4, 3, 2), dtype="float32"),
        "target": np.zeros((1, 4, 3, 2), dtype="float32"),
        "time": np.zeros((1, 2), dtype="float32"),
    }
    inputs = {
        "state": np.zeros((1, 1, 2, 4, 3, 2), dtype="float32"),
        "time": np.zeros((1, 1, 2), dtype="float32"),
        "noise": np.zeros((1, 1, 4), dtype="float32"),
    }
    labels = {"forecast": np.zeros((1, 1, 4, 3, 2), dtype="float32")}
    mean = np.zeros((2,), dtype="float32")
    std = np.ones((2,), dtype="float32")

    train_out = tmp_path / f"train_r{rank}"
    train_cfg = OmegaConf.create(
        {
            "output_dir": str(train_out),
            "log_freq": 1,
            "seed": 2026,
            "DATA": {
                "train_path": str(tmp_path / "era5.npz"),
                "start_index": 0,
                "num_workers": 0,
            },
            "TRAIN": {
                "batch_size": 1,
                "loss": "mse",
                "learning_rate": 1e-3,
                "epochs": 1,
                "iters_per_epoch": 1,
                "save_freq": 0,
                "checkpoint_path": None,
                "members": 1,
            },
            "EVAL": {"batch_size": 1, "members": 1},
            "INFER": {"batch_size": 1, "rollout_steps": 1},
        }
    )
    mosaic.train(
        train_cfg, _TinyMosaicModel(), config, inputs, labels, data, manifest=None
    )
    if rank == 0:
        assert (train_out / "model.pdparams").is_file()
        assert (train_out / "config.json").is_file()
        assert (train_out / "training.json").is_file()
    else:
        assert not train_out.exists()

    eval_out = tmp_path / f"eval_r{rank}"
    eval_cfg = OmegaConf.merge(train_cfg, {"output_dir": str(eval_out)})
    mosaic.evaluate(eval_cfg, _TinyMosaicModel(), config, inputs, labels, data, std)
    if rank == 0:
        assert (eval_out / "evaluation.json").is_file()
    else:
        assert not eval_out.exists()

    infer_out = tmp_path / f"infer_r{rank}"
    infer_cfg = OmegaConf.merge(
        train_cfg,
        {
            "output_dir": str(infer_out),
            "DATA": {"infer_path": str(tmp_path / "era5.npz")},
        },
    )
    mosaic.inference(
        infer_cfg, _TinyMosaicModel(), config, inputs, labels, data, mean, std
    )
    if rank == 0:
        assert (infer_out / "prediction.npz").is_file()
        assert (infer_out / "inference.json").is_file()
    else:
        assert not infer_out.exists()


class _TinySTLDMModel(paddle.nn.Layer):
    def __init__(self):
        super().__init__()
        self.scale = self.create_parameter(
            [1], default_initializer=paddle.nn.initializer.Constant(2.0)
        )

    def forward(self, inputs):
        x = inputs["input"]
        if "target" in inputs:
            loss = ((x * self.scale - inputs["target"]) ** 2).mean()
            return {
                "recon_loss": loss,
                "mu_loss": loss * 0.1,
                "diff_loss": loss * 0.2,
                "prior_loss": loss * 0.3,
            }
        return {"prediction": x * self.scale}


@pytest.mark.parametrize("rank", [0, 1])
def test_stldm_inference_rank_zero_guard(load_example, monkeypatch, tmp_path, rank):
    stldm = load_example("stldm/stldm.py")
    monkeypatch.setattr(paddle.distributed, "get_rank", lambda: rank)

    infer_npz = tmp_path / "stldm_infer.npz"
    raw_input = np.asarray([[[1.5]], [[2.5]]], dtype="float32")
    np.savez(infer_npz, input=raw_input)

    out_dir = tmp_path / f"stldm_out_r{rank}"
    cfg = OmegaConf.create(
        {
            "output_dir": str(out_dir),
            "seed": 2026,
            "MODEL": {"input_keys": ["input"]},
            "DATA": {"infer_path": str(infer_npz)},
            "INFER": {"pretrained_model_path": None, "batch_size": 1},
        }
    )

    stldm.inference(cfg, _TinySTLDMModel())

    pred_file = out_dir / "prediction.npz"
    if rank == 0:
        assert pred_file.is_file()
        with np.load(pred_file) as saved:
            np.testing.assert_array_equal(saved["prediction"], raw_input * 2.0)
    else:
        assert not pred_file.exists()
        assert not out_dir.exists()


@pytest.mark.parametrize("iters_per_epoch,expected_steps", [(-1, 3), (2, 2)])
def test_stldm_train_passes_iters_per_epoch_directly(
    load_example, monkeypatch, tmp_path, iters_per_epoch, expected_steps
):
    stldm = load_example("stldm/stldm.py")
    train_npz = tmp_path / "stldm_train.npz"
    np.savez(
        train_npz,
        input=np.ones((3, 2), dtype="float32"),
        target=np.zeros((3, 2), dtype="float32"),
    )

    real_solver = ppsci.solver.Solver
    recorded = {}

    class RecordingSolver(real_solver):
        def __init__(self, *args, **kwargs):
            recorded["passed_iters_per_epoch"] = kwargs.get("iters_per_epoch")
            super().__init__(*args, **kwargs)
            recorded["solver"] = self

    monkeypatch.setattr(stldm.ppsci.solver, "Solver", RecordingSolver)

    cfg = OmegaConf.create(
        {
            "output_dir": str(tmp_path / "stldm_train_out"),
            "log_freq": 1,
            "seed": 2026,
            "MODEL": {"input_keys": ["input"]},
            "DATA": {"train_path": str(train_npz), "num_workers": 0},
            "TRAIN": {
                "batch_size": 1,
                "learning_rate": 1e-3,
                "epochs": 1,
                "iters_per_epoch": iters_per_epoch,
                "save_freq": 0,
                "pretrained_model_path": None,
                "checkpoint_path": None,
            },
        }
    )
    stldm.train(cfg, _TinySTLDMModel())

    assert recorded["passed_iters_per_epoch"] == iters_per_epoch
    assert recorded["solver"].iters_per_epoch == expected_steps
    assert recorded["solver"].global_step == expected_steps


class _TinyWeatherModel(paddle.nn.Layer):
    def __init__(self):
        super().__init__()
        self.scale = self.create_parameter(
            [1], default_initializer=paddle.nn.initializer.Constant(3.0)
        )

    def forward(self, inputs):
        video = inputs["video"]
        if self.training:
            return {"loss": (video * self.scale).mean()}
        return {"prediction": video * self.scale}


@pytest.mark.parametrize("config_name", ["weather_rf_sevir.yaml", "freud_sevir.yaml"])
def test_weather_rf_configs_and_solver_use_cfg(
    load_example, monkeypatch, tmp_path, config_name
):
    weather_rf = load_example("weather_rf/weather_rf.py")
    data_npz = tmp_path / "radar.npz"
    np.savez(
        data_npz,
        video=np.ones((2, 1, 14, 4, 4), dtype="float32"),
        target=np.ones((2, 1, 2, 4, 4), dtype="float32"),
    )

    device = _active_device()
    default_cfg = _compose_weather_rf_cfg(config_name, f"device={device}")
    validated = SolverConfig(**dict(default_cfg))
    assert validated.EVAL.eval_with_no_grad is True
    assert validated.log_freq == 1

    real_solver = ppsci.solver.Solver
    captured = []

    class RecordingSolver(real_solver):
        def __init__(self, *args, **kwargs):
            captured.append((kwargs.get("cfg"), self))
            super().__init__(*args, **kwargs)

        def train(self):
            return None

        def eval(self):
            return 0.0, {}

        def predict(self, inputs, batch_size=None, return_numpy=False):
            return {"prediction": np.ones((2, 1, 2, 4, 4), dtype="float32")}

    monkeypatch.setattr(weather_rf.ppsci.solver, "Solver", RecordingSolver)
    loaded_pretrain = []
    monkeypatch.setattr(
        ppsci.utils.save_load,
        "load_pretrain",
        lambda model, path, *args, **kwargs: loaded_pretrain.append(path),
    )

    # Train: cfg overrides (log_freq, epochs, iters_per_epoch=-1, use_amp) flow to Solver.
    train_cfg = _compose_weather_rf_cfg(
        config_name,
        "mode=train",
        f"device={device}",
        f"output_dir={tmp_path / 'train_out'}",
        f"DATA.train_path={data_npz}",
        "log_freq=4",
        "TRAIN.epochs=2",
        "TRAIN.iters_per_epoch=-1",
        "use_amp=true",
    )
    weather_rf.train(train_cfg, _TinyWeatherModel())
    passed_cfg, solver = captured[-1]
    assert passed_cfg is train_cfg
    assert solver.cfg is train_cfg
    assert solver.log_freq == 4
    assert solver.epochs == 2
    assert solver.iters_per_epoch == 2
    assert solver.use_amp is True

    # Evaluate: default eval_with_no_grad=True and log_freq=1 come from YAML via cfg.
    eval_cfg = _compose_weather_rf_cfg(
        config_name,
        "mode=eval",
        f"device={device}",
        f"output_dir={tmp_path / 'eval_out'}",
        f"DATA.eval_path={data_npz}",
        "EVAL.pretrained_model_path=eval_weights",
    )
    weather_rf.evaluate(eval_cfg, _TinyWeatherModel())
    passed_cfg, solver = captured[-1]
    assert passed_cfg is eval_cfg
    assert solver.cfg is eval_cfg
    assert solver.log_freq == 1
    assert solver.eval_with_no_grad is True
    assert loaded_pretrain[-1] == "eval_weights"

    # Inference: Solver receives cfg including CLI log_freq and INFER.pretrained_model_path.
    infer_cfg = _compose_weather_rf_cfg(
        config_name,
        "mode=infer",
        f"device={device}",
        f"output_dir={tmp_path / 'infer_out'}",
        f"DATA.infer_path={data_npz}",
        "log_freq=5",
        "INFER.pretrained_model_path=infer_weights",
    )
    weather_rf.inference(infer_cfg, _TinyWeatherModel())
    passed_cfg, solver = captured[-1]
    assert passed_cfg is infer_cfg
    assert solver.cfg is infer_cfg
    assert solver.log_freq == 5
    assert loaded_pretrain[-1] == "infer_weights"


def test_weather_rf_inference_rank_zero_and_atomic_write(
    load_example, monkeypatch, tmp_path
):
    weather_rf = load_example("weather_rf/weather_rf.py")
    infer_npz = tmp_path / "weather_infer.npz"
    raw_video = np.asarray([[[1.0, 2.0]]], dtype="float32")
    np.savez(infer_npz, video=raw_video)
    device = _active_device()

    # 1. Non-zero rank skips directory creation, writing, and save logging.
    rank1_dir = tmp_path / "rank1_infer"
    rank1_cfg = _compose_weather_rf_cfg(
        "weather_rf_sevir.yaml",
        "mode=infer",
        f"device={device}",
        f"output_dir={rank1_dir}",
        f"DATA.infer_path={infer_npz}",
    )
    log_messages = []
    monkeypatch.setattr(paddle.distributed, "get_rank", lambda: 1)
    monkeypatch.setattr(
        weather_rf.ppsci.utils.logger, "info", lambda msg: log_messages.append(msg)
    )
    weather_rf.inference(rank1_cfg, _TinyWeatherModel())
    assert not rank1_dir.exists()
    assert not any("Saved prediction" in msg for msg in log_messages)

    # 2. Rank 0 atomically replaces an existing prediction.npz with no leftover temp files.
    rank0_dir = tmp_path / "rank0_infer"
    rank0_dir.mkdir()
    target_file = rank0_dir / "prediction.npz"
    sentinel = np.asarray([99.0], dtype="float32")
    np.savez(target_file, prediction=sentinel)

    rank0_cfg = _compose_weather_rf_cfg(
        "weather_rf_sevir.yaml",
        "mode=infer",
        f"device={device}",
        f"output_dir={rank0_dir}",
        f"DATA.infer_path={infer_npz}",
    )
    log_messages.clear()
    monkeypatch.setattr(paddle.distributed, "get_rank", lambda: 0)
    weather_rf.inference(rank0_cfg, _TinyWeatherModel())

    assert target_file.is_file()
    with np.load(target_file) as saved:
        np.testing.assert_array_equal(saved["prediction"], raw_video * 3.0)
    assert list(rank0_dir.iterdir()) == [target_file]
    assert any("Saved prediction" in msg for msg in log_messages)

    # 3. Failure during np.savez preserves existing prediction.npz and deletes temp file in output_dir.
    np.savez(target_file, prediction=sentinel)
    seen_tmp_paths = []

    def failing_savez(file_obj, **kwargs):
        seen_tmp_paths.append(Path(file_obj.name))
        file_obj.write(b"partial")
        raise RuntimeError("simulated write failure")

    monkeypatch.setattr(weather_rf.np, "savez", failing_savez)
    with pytest.raises(RuntimeError, match="simulated write failure"):
        weather_rf.inference(rank0_cfg, _TinyWeatherModel())

    assert len(seen_tmp_paths) == 1
    assert seen_tmp_paths[0].parent == rank0_dir
    assert not seen_tmp_paths[0].exists()
    assert list(rank0_dir.iterdir()) == [target_file]
    with np.load(target_file) as intact:
        np.testing.assert_array_equal(intact["prediction"], sentinel)
