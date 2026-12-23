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

import ast
import copy
import importlib.util
import logging
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import hydra
import numpy as np
import paddle
import pytest
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

import ppsci
from ppsci.utils import logger
from ppsci.utils import misc
from ppsci.utils import save_load
from ppsci.utils.config import SolverConfig

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def _name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _name(node.value)
        return f"{parent}.{node.attr}" if parent else None
    return None


@pytest.fixture
def example_cfg(tmp_path):
    previous_hydra = HydraConfig.instance().cfg
    previous_device = paddle.device.get_device()
    paddle.device.set_device("cpu")

    def compose(example, *overrides, config_name=None, temporary_output=True):
        path = EXAMPLES / example
        tree = ast.parse(path.read_text())
        decorator = next(
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and _name(node.func) == "hydra.main"
        )
        options = {
            keyword.arg: ast.literal_eval(keyword.value)
            for keyword in decorator.keywords
        }
        # These tests do not launch jobs, so the optional QNM launcher is unnecessary.
        launcher = ["hydra/launcher=basic"] if example.startswith("qnm/") else []
        with hydra.initialize_config_dir(
            config_dir=str((path.parent / options["config_path"]).resolve()),
            version_base=None,
        ):
            cfg = hydra.compose(
                config_name=config_name or options["config_name"],
                return_hydra_config=True,
                overrides=[*launcher, *overrides],
            )
        HydraConfig.instance().set_config(cfg)
        if temporary_output:
            cfg.output_dir = str(tmp_path)
        return cfg

    yield compose
    HydraConfig.instance().cfg = previous_hydra
    paddle.device.set_device(previous_device)


def _prepare(example, cfg, ordinal=0, *, values=None, targets=(), calls=()):
    """Run the example's configuration preparation without loading models or data.

    Keep the original assignment order and branches. Tests supply the small runtime
    values needed by the selected statements; Solver still parses the resulting cfg.
    """
    path = EXAMPLES / example
    tree = ast.parse(path.read_text())
    solver_calls = sorted(
        (
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and _name(node.func) in ("ppsci.solver.Solver", "Solver")
        ),
        key=lambda node: node.lineno,
    )
    call = solver_calls[ordinal]
    cfg_expression = next(
        keyword.value for keyword in call.keywords if keyword.arg == "cfg"
    )
    parents = {
        child: parent
        for parent in ast.walk(tree)
        for child in ast.iter_child_nodes(parent)
    }
    scope = parents[call]
    while not isinstance(scope, ast.FunctionDef):
        scope = parents[scope]

    selected = {
        _name(cfg_expression),
        "cfg.to_static",
        "cfg.TRAIN.iters_per_epoch",
        "cfg_t",
        "cfg_warmup",
        "cfg_warmup.TRAIN.epochs",
        "ITERS_PER_EPOCH",
        "iters_per_epoch",
        "EPOCHS",
        "OUTPUT_DIR",
        "output_dir",
        "pretrained_model_path",
        "t_epoch",
        "load_epoch",
        *targets,
    }

    def select_block(statements):
        result = []
        for statement in statements:
            if statement.lineno >= call.lineno:
                continue
            if isinstance(statement, ast.Assign):
                if any(_name(target) in selected for target in statement.targets):
                    result.append(statement)
            elif isinstance(statement, ast.AnnAssign):
                if _name(statement.target) in selected:
                    result.append(statement)
            elif isinstance(statement, (ast.If, ast.For)):
                body = select_block(statement.body)
                otherwise = select_block(statement.orelse)
                if body or otherwise:
                    statement = copy.deepcopy(statement)
                    statement.body = body or [ast.Pass()]
                    statement.orelse = otherwise
                    result.append(statement)
            elif (
                isinstance(statement, ast.Expr)
                and isinstance(statement.value, ast.Call)
                and _name(statement.value.func) in calls
            ):
                result.append(statement)
        return result

    namespace = {
        "cfg": cfg,
        "OmegaConf": OmegaConf,
        "copy": copy,
        "os": os,
        "osp": os.path,
        "paddle": paddle,
        "ppsci": ppsci,
        **(values or {}),
    }
    code = ast.fix_missing_locations(
        ast.Module(body=select_block(scope.body), type_ignores=[])
    )
    exec(compile(code, str(path), "exec"), namespace)
    prepared = eval(
        compile(ast.Expression(cfg_expression), str(path), "eval"), namespace
    )
    return prepared, namespace


def _parsed(cfg):
    solver = ppsci.solver.Solver.__new__(ppsci.solver.Solver)
    solver._parse_params_from_cfg(cfg)
    return solver


def _constraint(length):
    return SimpleNamespace(data_loader=range(length), output_expr={})


@pytest.mark.parametrize(
    "example,config_name",
    [
        ("LatentNO/LatentNO-time.py", "LatentNO-NS2d"),
        ("LatentNO/LatentNO-steady.py", "LatentNO-Darcy"),
        ("LatentNO/LatentNO-steady.py", "LatentNO-Elasticity"),
        ("LatentNO/LatentNO-steady.py", "LatentNO-Pipe"),
    ],
)
@pytest.mark.parametrize("mode", ["train", "eval"])
@pytest.mark.parametrize("output_source", ["default", "hydra", "solver"])
def test_latentno_output_comes_from_config(
    example_cfg, tmp_path, example, config_name, mode, output_source
):
    overrides = [f"mode={mode}"]
    expected = "./output/"
    if output_source != "default":
        expected = str(tmp_path / "chosen_output")
        field = "hydra.run.dir" if output_source == "hydra" else "output_dir"
        overrides.append(f"{field}={expected}")
    cfg = example_cfg(
        example,
        *overrides,
        config_name=config_name,
        temporary_output=False,
    )
    prepared, _ = _prepare(
        example,
        cfg,
        0 if mode == "train" else 1,
        values={"sup_constraint": _constraint(7)},
    )
    assert _parsed(prepared).output_dir == expected
    if output_source != "solver":
        assert HydraConfig.get().run.dir == expected


@pytest.mark.parametrize(
    "example,batch_size",
    [
        ("control_arm/inverse_parameter.py", 1024),
        ("darcy/darcy2d.py", 8192),
        ("gpinn/poisson_1d.py", 100),
        ("ldc/ldc2d_steady_Re10.py", 8192),
        ("ldc/ldc2d_unsteady_Re10.py", 8192),
    ],
)
def test_eval_batch_size_is_valid_for_init_callback(example_cfg, example, batch_size):
    cfg = example_cfg(example)
    validated = SolverConfig(**dict(cfg))
    assert validated.EVAL.batch_size == batch_size
    if example.startswith("control_arm/"):
        assert cfg.EVAL.visualizer_batch_size == 100000


def _load_gpinn_module(monkeypatch):
    path = EXAMPLES / "gpinn/poisson_1d.py"
    module_name = "_example_gpinn_export_infer"
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)
    return module


def test_gpinn_export_infer_config(example_cfg):
    cfg = example_cfg("gpinn/poisson_1d.py", "mode=export")
    assert cfg.INFER.pretrained_model_path.endswith(
        "gpinn_poisson_1d_pretrained.pdparams"
    )
    assert cfg.INFER.export_path == "./inference/gpinn_poisson_1d"
    assert cfg.INFER.pdmodel_path == "./inference/gpinn_poisson_1d.pdmodel"
    assert cfg.INFER.pdiparams_path == "./inference/gpinn_poisson_1d.pdiparams"
    assert cfg.INFER.onnx_path == "./inference/gpinn_poisson_1d.onnx"
    assert cfg.INFER.engine == "native"
    assert cfg.INFER.precision == "fp32"
    assert cfg.INFER.memory_optim is False
    assert cfg.INFER.total_size == 1000
    assert cfg.INFER.batch_size == 1000
    assert cfg.INFER.batch_size <= cfg.INFER.max_batch_size
    assert cfg.MODEL.input_keys == ["x"]
    assert cfg.MODEL.output_keys == ["u"]
    validated = SolverConfig(**dict(cfg))
    assert validated.INFER.pdmodel_path == cfg.INFER.pdmodel_path


@pytest.mark.parametrize("mode", ["export", "infer"])
def test_gpinn_export_infer_mode_dispatch(example_cfg, monkeypatch, mode):
    module = _load_gpinn_module(monkeypatch)
    cfg = example_cfg("gpinn/poisson_1d.py", f"mode={mode}")
    calls = []
    function_name = "export" if mode == "export" else "inference"
    monkeypatch.setattr(module, function_name, lambda cfg: calls.append(cfg))
    module.main.__wrapped__(cfg)
    assert calls == [cfg]


def test_gpinn_export_applies_physical_trial_solution(
    example_cfg, monkeypatch, tmp_path
):
    module = _load_gpinn_module(monkeypatch)
    export_path = tmp_path / "gpinn_poisson_1d"
    cfg = example_cfg(
        "gpinn/poisson_1d.py",
        "mode=export",
        f"INFER.export_path={export_path}",
        "INFER.pretrained_model_path=null",
    )
    captured = {}

    class SolverStub:
        def __init__(self, model, cfg):
            captured["model"] = model

        def export(self, input_spec, path):
            captured["input_spec"] = input_spec
            captured["export_path"] = path

    monkeypatch.setattr(module.ppsci.solver, "Solver", SolverStub)
    module.export(cfg)

    assert captured["export_path"] == str(export_path)
    input_spec = captured["input_spec"][0]["x"]
    assert tuple(input_spec.shape) == (-1, 1)
    assert input_spec.dtype in ("float32", paddle.float32)
    assert input_spec.name == "x"

    model = captured["model"]
    x = paddle.to_tensor(np.array([[0.0], [0.37], [np.pi]], dtype="float32"))
    with paddle.no_grad():
        transformed = model({"x": x})["u"]
        model._output_transform = None
        raw = model({"x": x})["u"]
        expected = x + paddle.tanh(x) * paddle.tanh(np.pi - x) * raw

    assert transformed.shape == [3, 1]
    np.testing.assert_allclose(
        transformed.numpy(), expected.numpy(), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        transformed.numpy()[[0, -1]],
        np.array([[0.0], [np.pi]], dtype="float32"),
        atol=1e-6,
    )


@pytest.mark.parametrize("mode,expected", [("train", 10), ("eval", 10)])
@pytest.mark.parametrize("log_freq", [None, 7])
def test_stafnet_keeps_effective_log_frequency_in_yaml(
    example_cfg, mode, expected, log_freq
):
    overrides = [f"mode={mode}"]
    if log_freq is not None:
        overrides.append(f"log_freq={log_freq}")
    cfg = example_cfg("stafnet/stafnet.py", *overrides)
    prepared, _ = _prepare("stafnet/stafnet.py", cfg, 0 if mode == "train" else 1)
    assert _parsed(prepared).log_freq == (expected if log_freq is None else log_freq)


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_preformer_eval_uses_device_from_cfg(example_cfg, device):
    cfg = example_cfg("preformer/main.py", "mode=eval", f"device={device}")
    prepared, _ = _prepare("preformer/main.py", cfg, 1)
    assert prepared.device == device
    assert _parsed(prepared).device == device


@pytest.mark.parametrize("config_name", ["shock_wave_Ma2.0", "shock_wave_Ma0.728"])
@pytest.mark.parametrize("eval_freq", [None, 7])
def test_shock_wave_eval_frequency_comes_from_yaml(example_cfg, config_name, eval_freq):
    overrides = [] if eval_freq is None else [f"TRAIN.eval_freq={eval_freq}"]
    cfg = example_cfg("shock_wave/shock_wave.py", *overrides, config_name=config_name)
    prepared, _ = _prepare("shock_wave/shock_wave.py", cfg)
    assert _parsed(prepared).eval_freq == (1 if eval_freq is None else eval_freq)


@pytest.mark.parametrize(
    "example", ["shock_wave/shock_wave.py", "nsfnet/VP_NSFNet2.py"]
)
@pytest.mark.parametrize("mode", ["train", "eval"])
def test_hydra_initializes_seed_and_log_before_model(
    example_cfg, monkeypatch, tmp_path, example, mode
):
    path = EXAMPLES / example
    module_name = f"_example_callback_{path.stem}"
    monkeypatch.syspath_prepend(str(path.parent))
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)
    # Match execution as a script so Hydra resolves ./conf relative to its file.
    module.main.__wrapped__.__module__ = "__main__"

    output_dir = tmp_path / "results"
    log_file = output_dir / f"{mode}.log"
    seed = 37
    events = []
    samples = []
    set_random_seed = misc.set_random_seed
    init_logger = logger.init_logger
    current_logger = logging.getLogger("ppsci")
    previous_handlers = current_logger.handlers[:]
    previous_level = current_logger.level
    previous_propagate = current_logger.propagate
    previous_logger = logger._logger

    class ModelReached(Exception):
        pass

    def record_seed(value):
        events.append(("seed", value))
        set_random_seed(value)

    def record_logger(name, filename=None, level="info"):
        events.append(("logger", name, filename, level))
        init_logger(name, filename, level)

    def stop_at_model(**kwargs):
        events.append(("model",))
        assert log_file.is_file()
        assert paddle.device.get_device() == "cpu"
        samples.extend((random.random(), np.random.random(), paddle.rand([1]).item()))
        raise ModelReached

    monkeypatch.setattr(misc, "set_random_seed", record_seed)
    monkeypatch.setattr(logger, "init_logger", record_logger)
    monkeypatch.setattr(ppsci.arch, "MLP", stop_at_model)
    monkeypatch.setenv("HYDRA_FULL_ERROR", "1")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(path),
            f"mode={mode}",
            f"seed={seed}",
            "device=cpu",
            "log_level=debug",
            f"output_dir={output_dir}",
            f"hydra.run.dir={tmp_path / 'hydra'}",
            "hydra.job.chdir=false",
        ],
    )
    try:
        with pytest.raises(ModelReached):
            module.main()
        assert events == [
            ("seed", seed),
            ("logger", "ppsci", str(log_file), "debug"),
            ("model",),
        ]
        set_random_seed(seed)
        expected = [random.random(), np.random.random(), paddle.rand([1]).item()]
        assert samples == expected
    finally:
        for handler in current_logger.handlers:
            if handler not in previous_handlers:
                handler.close()
        current_logger.handlers = previous_handlers
        current_logger.setLevel(previous_level)
        current_logger.propagate = previous_propagate
        logger._logger = previous_logger


@pytest.mark.parametrize(
    "example,size,batch_size,fraction,world_size,expected",
    [
        ("drivaernet/drivaernet.py", 2776, 1, 1, 1, 2777),
        ("drivaernet/drivaernet.py", 320, 8, 1, 2, 21),
        ("drivaernet/drivaernet.py", 320, 8, 0.5, 2, 11),
        ("drivaernetplusplus/drivaernetplusplus.py", 5399, 32, None, 1, 169),
        ("drivaernetplusplus/drivaernetplusplus.py", 320, 8, None, 2, 21),
    ],
)
def test_drivaernet_preserves_iteration_formula(
    example_cfg, monkeypatch, example, size, batch_size, fraction, world_size, expected
):
    overrides = [f"TRAIN.dataset_size={size}", f"TRAIN.batch_size={batch_size}"]
    if fraction is not None:
        overrides.append(f"TRAIN.train_fractions={fraction}")
    cfg = example_cfg(example, *overrides)
    monkeypatch.setattr(paddle.distributed, "get_world_size", lambda: world_size)
    prepared, _ = _prepare(example, cfg)
    assert _parsed(prepared).iters_per_epoch == expected
    assert cfg.TRAIN.iters_per_epoch == expected


def test_stafnet_preserves_schedule_with_inferred_loader_length(example_cfg):
    cfg = example_cfg("stafnet/stafnet.py")
    constraint = _constraint(7)
    prepared, namespace = _prepare(
        "stafnet/stafnet.py",
        cfg,
        values={"sup_constraint": constraint},
        targets=("lr_scheduler",),
    )
    model = paddle.nn.Linear(1, 1)
    scheduler = namespace["lr_scheduler"]
    optimizer = ppsci.optimizer.Adam(scheduler)(model)
    solver = ppsci.solver.Solver(
        model, {"sup": constraint}, optimizer=optimizer, cfg=prepared
    )
    assert solver.iters_per_epoch == 7
    assert cfg.TRAIN.iters_per_epoch == -1
    assert solver.lr_scheduler is scheduler
    assert scheduler.step_size == 20 * 400
    assert (solver.save_freq, solver.eval_freq, solver.log_freq) == (0, 1, 10)


@pytest.mark.parametrize(
    "example",
    [
        "NLS-MB/NLS-MB_optical_rogue_wave.py",
        "NLS-MB/NLS-MB_optical_soliton.py",
        "darcy/darcy2d.py",
    ],
)
def test_adam_and_lbfgs_configs_are_independent(example_cfg, example):
    cfg = example_cfg(
        example,
        "TRAIN.epochs=20",
        "TRAIN.iters_per_epoch=3",
        "TRAIN.lbfgs.iters_per_epoch=2",
        "TRAIN.checkpoint_path=unused_resume",
        "TRAIN.pretrained_model_path=unused_weights",
    )
    adam, _ = _prepare(example, cfg, 0)
    lbfgs, _ = _prepare(example, cfg, 1)
    assert (_parsed(adam).epochs, _parsed(adam).iters_per_epoch) == (20, 3)
    assert (_parsed(lbfgs).epochs, _parsed(lbfgs).iters_per_epoch) == (2, 2)
    assert lbfgs.output_dir == cfg.TRAIN.lbfgs.output_dir
    assert adam.output_dir == cfg.output_dir
    # The Adam stage trains from `cfg` directly, so a user-supplied resume
    # checkpoint/pretrained weights are honored (see user_guide.md).
    assert adam.TRAIN.checkpoint_path == "unused_resume"
    assert adam.TRAIN.pretrained_model_path == "unused_weights"
    # The L-BFGS fine-tuning stage must not inherit the Adam stage's resume
    # state, otherwise it would resume from an Adam checkpoint.
    assert lbfgs.TRAIN.checkpoint_path is None
    assert lbfgs.TRAIN.pretrained_model_path is None
    lbfgs.TRAIN.epochs = 1
    assert adam.TRAIN.epochs == cfg.TRAIN.epochs == 20


def test_biharmonic_lbfgs_keeps_one_step_when_adam_steps_change(example_cfg):
    cfg = example_cfg(
        "biharmonic2d/biharmonic2d.py", "TRAIN.epochs=20", "TRAIN.iters_per_epoch=9"
    )
    adam, _ = _prepare("biharmonic2d/biharmonic2d.py", cfg, 0)
    lbfgs, _ = _prepare("biharmonic2d/biharmonic2d.py", cfg, 1)
    assert (_parsed(adam).epochs, _parsed(adam).iters_per_epoch) == (20, 9)
    assert (_parsed(lbfgs).epochs, _parsed(lbfgs).iters_per_epoch) == (1, 1)
    assert cfg.TRAIN.epochs == 20


def test_ntopo_child_training_does_not_change_outer_loop(example_cfg):
    cfg = example_cfg(
        "ntopo/ntopo.py",
        "TRAIN.disp_net.epochs=2",
        "TRAIN.density_net.epochs=3",
        "TRAIN.checkpoint_path_disp=disp_resume",
        "TRAIN.checkpoint_path_density=density_resume",
    )
    displacement, _ = _prepare("ntopo/ntopo.py", cfg, 0)
    density, _ = _prepare("ntopo/ntopo.py", cfg, 1)
    assert (displacement.TRAIN.epochs, displacement.TRAIN.iters_per_epoch) == (2, 1000)
    assert (density.TRAIN.epochs, density.TRAIN.iters_per_epoch) == (3, 50)
    assert displacement.output_dir == cfg.output_dir_disp
    assert density.output_dir == cfg.output_dir_density
    assert displacement.TRAIN.checkpoint_path == "disp_resume"
    assert density.TRAIN.checkpoint_path == "density_resume"
    assert cfg.TRAIN.epochs == 100


def test_solar_search_uses_its_own_epoch_budget(example_cfg):
    example = "perovskite_solar_cells/psc_nn.py"
    cfg = example_cfg(example, "TRAIN.epochs=10", "TRAIN.search_epochs=3")
    search, _ = _prepare(example, cfg, 0, values={"X_train": range(640)})
    final, _ = _prepare(example, cfg, 1, values={"X_train": range(640)})
    assert (_parsed(search).epochs, _parsed(final).epochs) == (3, 10)
    assert search.TRAIN.iters_per_epoch == final.TRAIN.iters_per_epoch == 10
    assert _parsed(search).log_freq == cfg.TRAIN.log_freq
    assert cfg.TRAIN.epochs == 10


@pytest.mark.parametrize(
    "example",
    ["control_arm/forward_analysis.py", "control_arm/inverse_parameter.py"],
)
@pytest.mark.parametrize("eval_with_no_grad", [False, True])
def test_control_arm_eval_gradient_follows_yaml(
    example_cfg, example, eval_with_no_grad
):
    cfg = example_cfg(example, f"TRAIN.eval_with_no_grad={eval_with_no_grad}")
    assert cfg.EVAL.eval_with_no_grad is eval_with_no_grad
    training, _ = _prepare(example, cfg, 0, values={"enable_parallel": False})
    assert _parsed(training).eval_with_no_grad is eval_with_no_grad
    cfg.mode = "eval"
    evaluation, _ = _prepare(example, cfg, 1)
    assert _parsed(evaluation).eval_with_no_grad is eval_with_no_grad


@pytest.mark.parametrize(
    "example,eval_with_no_grad",
    [
        ("aneurysm/aneurysm_flow.py", False),
        ("operator_learning/deeponet.py", False),
        ("pipe/poiseuille_flow.py", False),
        ("nsfnet/VP_NSFNet4.py", True),
        ("phycrnet/main.py", True),
        ("qnm/main.py", False),
        ("qnm/main_deeponet.py", False),
        ("topopt/topopt.py", False),
    ],
)
def test_eval_gradient_setting_comes_from_yaml(example_cfg, example, eval_with_no_grad):
    cfg = example_cfg(example)
    assert cfg.EVAL.eval_with_no_grad is eval_with_no_grad


@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_tgcn_uses_device_from_cfg(example_cfg, device):
    cfg = example_cfg("tgcn/run.py", f"device={device}")
    training, _ = _prepare("tgcn/run.py", cfg, 0)
    evaluation, _ = _prepare("tgcn/run.py", cfg, 1)
    assert _parsed(training).device == device
    assert _parsed(evaluation).device == device


@pytest.mark.parametrize("number,eval_freq", [(2, 100), (3, 5000)])
def test_nsfnet_preserves_training_budget_and_uses_configured_output(
    example_cfg, number, eval_freq
):
    example = f"nsfnet/VP_NSFNet{number}.py"
    cfg = example_cfg(example)
    prepared, _ = _prepare(example, cfg)
    solver = _parsed(prepared)
    assert (solver.epochs, solver.iters_per_epoch) == (110000, 1)
    assert (solver.log_freq, solver.eval_freq) == (5000, eval_freq)
    assert solver.eval_during_train is True
    assert solver.eval_with_no_grad is False
    assert solver.output_dir == cfg.output_dir


def test_nsfnet1_stage_overrides_use_standard_fields(example_cfg):
    example = "nsfnet/VP_NSFNet1.py"
    cfg = example_cfg(
        example,
        "TRAIN.epochs=9",
        "TRAIN.eval_freq=11",
        "TRAIN.lbfgs.epochs=3",
        "TRAIN.lbfgs.log_freq=7",
        "TRAIN.lbfgs.eval_freq=13",
    )
    adam, _ = _prepare(example, cfg, 0)
    lbfgs, _ = _prepare(example, cfg, 1)
    assert (_parsed(adam).epochs, _parsed(adam).eval_freq) == (9, 11)
    assert (_parsed(lbfgs).epochs, _parsed(lbfgs).eval_freq) == (3, 13)
    assert _parsed(lbfgs).log_freq == 7
    assert cfg.TRAIN.epochs == 9


@pytest.mark.parametrize("number", [1, 2, 3])
def test_nsfnet_loads_standard_eval_weights_once(example_cfg, monkeypatch, number):
    example = f"nsfnet/VP_NSFNet{number}.py"
    cfg = example_cfg(
        example,
        "mode=eval",
        "pretrained_model_path=legacy_weights",
        "EVAL.pretrained_model_path=eval_weights",
        "TRAIN.checkpoint_path=unused_resume",
    )
    events = []

    def load_pretrain(model, path, *args, **kwargs):
        events.append(path)

    monkeypatch.setattr(ppsci.utils, "load_pretrain", load_pretrain)
    monkeypatch.setattr(save_load, "load_pretrain", load_pretrain)
    model = paddle.nn.Linear(1, 1)
    prepared, _ = _prepare(
        example,
        cfg,
        2 if number == 1 else 1,
        values={"model": model},
        calls=("ppsci.utils.load_pretrain",),
    )
    ppsci.solver.Solver(model, cfg=prepared)
    assert events == ["eval_weights"]
    assert prepared.TRAIN.checkpoint_path is None
    assert cfg.pretrained_model_path == "legacy_weights"


@pytest.mark.parametrize(
    "data_label,epochs,path",
    [
        ("tox21", None, None),
        ("sider", None, None),
        ("tox21", 19, None),
        ("sider", None, "chosen_weights"),
    ],
)
def test_ifm_eval_path_follows_data_label_and_training_epochs(
    example_cfg, data_label, epochs, path
):
    overrides = ["mode=eval", f"data_label={data_label}", "TRAIN.save_freq=6"]
    if epochs is not None:
        overrides.append(f"TRAIN.epochs={epochs}")
    if path is not None:
        overrides.append(f"EVAL.pretrained_model_path={path}")
    cfg = example_cfg("ifm/ifm.py", *overrides)
    prepared, _ = _prepare("ifm/ifm.py", cfg, 1)
    epoch = epochs or {"tox21": 44, "sider": 20}[data_label]
    assert cfg.TRAIN.epochs == epoch
    expected = path or os.path.join(
        cfg.output_dir, "checkpoints", f"epoch_{epoch - epoch % 6}.pdparams"
    )
    assert _parsed(prepared).pretrained_model_path == expected
    assert cfg.EVAL.pretrained_model_path == path


@pytest.mark.parametrize("case", ["normal", "large"])
def test_nowcast_output_appends_case_once(example_cfg, case):
    cfg = example_cfg("nowcastnet/nowcastnet.py", f"CASE_TYPE={case}")
    base = cfg.output_dir
    prepared, _ = _prepare("nowcastnet/nowcastnet.py", cfg)
    assert _parsed(prepared).output_dir == os.path.join(base, case)
    assert cfg.output_dir == base


@pytest.mark.parametrize(
    "example",
    ["phygeonet/heat_equation.py", "phygeonet/heat_equation_with_bc.py"],
)
@pytest.mark.parametrize("batch_size", [1, 4])
def test_phygeonet_keeps_sample_count_as_training_steps(
    example_cfg, example, batch_size
):
    cfg = example_cfg(example, f"TRAIN.batch_size={batch_size}", "epochs=123")
    prepared, _ = _prepare(
        example, cfg, values={"coords": SimpleNamespace(shape=(11, 19, 84))}
    )
    model = paddle.nn.Linear(1, 1)
    solver = ppsci.solver.Solver(
        model, {"sup": _constraint((11 + batch_size - 1) // batch_size)}, cfg=prepared
    )
    assert (solver.epochs, solver.iters_per_epoch) == (123, 11)
    assert solver.eval_with_no_grad is False


@pytest.mark.parametrize("example", ["qnm/main.py", "qnm/main_deeponet.py"])
def test_qnm_curriculum_uses_eval_budget_and_does_not_reload_weights(
    example_cfg, example
):
    cfg = example_cfg(
        example,
        "mode=eval",
        "TRAIN.epochs=99",
        "TRAIN.save_freq=7",
        "TRAIN.checkpoint_path=unused_resume",
        "EVAL.epochs=3",
        "EVAL.iters_per_epoch=5",
    )
    prepared, _ = _prepare(example, cfg, 1, values={"a": 0.1})
    solver = _parsed(prepared)
    assert (solver.epochs, solver.iters_per_epoch, solver.save_freq) == (3, 5, 0)
    assert solver.eval_with_no_grad is False
    assert solver.checkpoint_path is solver.pretrained_model_path is None
    suffix = "/a_0.1/" if example == "qnm/main.py" else "/"
    assert solver.output_dir == cfg.output_dir + suffix
    assert cfg.TRAIN.epochs == 99


def test_qnm_deeponet_warmup_uses_yaml_gradient_setting(example_cfg):
    cfg = example_cfg("qnm/main_deeponet.py")
    prepared, _ = _prepare("qnm/main_deeponet.py", cfg)
    assert prepared.TRAIN.epochs == 5
    assert prepared.EVAL.eval_with_no_grad is False
    assert cfg.TRAIN.epochs == 500


@pytest.mark.parametrize("use_cinn", [False, True])
def test_climax_environment_switch_and_manual_weights(example_cfg, use_cinn):
    cfg = example_cfg(
        "climax/main.py", "mode=eval", "EVAL.pretrained_model_path=wrapped_weights"
    )
    cfg.to_static = not use_cinn
    events = []
    prepared, _ = _prepare(
        "climax/main.py",
        cfg,
        1,
        values={
            "model": paddle.nn.Linear(1, 1),
            "_USE_CINN": use_cinn,
            "_load_weights_strict": lambda model, path: events.append(path),
        },
        calls=("_load_weights_strict",),
    )
    solver = _parsed(prepared)
    assert solver.to_static is use_cinn
    assert solver.pretrained_model_path is solver.checkpoint_path is None
    assert prepared.TRAIN.ema.use_ema is False
    assert prepared.TRAIN.swa.use_swa is False
    assert events == ["wrapped_weights"]
