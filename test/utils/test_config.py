import copy
import inspect
import subprocess
import sys
from pathlib import Path

import hydra
import paddle
import pytest
import yaml
from hydra.core.hydra_config import HydraConfig
from hydra.core.config_store import ConfigStore
from hydra.core.object_type import ObjectType
from omegaconf import OmegaConf

from ppsci.utils import config as config_module
from ppsci.utils.callbacks import InitCallback


@pytest.fixture
def isolated_config_registries():
    """Restore process-global Hydra and OmegaConf state after each config test."""
    cs = ConfigStore.instance()
    repo = copy.deepcopy(cs.repo)
    resolvers = {name: OmegaConf._get_resolver(name) for name in ("numpy", "sum")}
    yield cs
    cs.repo = repo
    for name, resolver in resolvers.items():
        OmegaConf.clear_resolver(name)
        if resolver is not None:
            # OmegaConf exposes no public API for restoring a wrapped resolver.
            from omegaconf.basecontainer import BaseContainer

            BaseContainer._resolvers[name] = resolver


def test_package_import_applies_config():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "from hydra.core.config_store import ConfigStore; "
            "from omegaconf import OmegaConf; "
            "assert not OmegaConf.has_resolver('sum'); "
            "assert not OmegaConf.has_resolver('numpy'); "
            "import ppsci; "
            "assert ConfigStore.instance().load('ppsci_default.yaml').node.seed == 42; "
            "assert OmegaConf.create({'x': '${sum:[1, 2, 3]}'}).x == 6; "
            "assert OmegaConf.has_resolver('numpy')",
        ],
        check=True,
    )


def test_reload_config_does_not_register_defaults_or_resolvers():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import copy, importlib, sys; "
            "from ppsci.utils import config; "
            "from hydra.core.config_store import ConfigStore; "
            "from omegaconf import OmegaConf; "
            "cs = ConfigStore.instance(); "
            "del cs.repo['ppsci_default.yaml']; "
            "OmegaConf.clear_resolver('sum'); "
            "OmegaConf.clear_resolver('numpy'); "
            "before = copy.deepcopy(cs.repo); "
            "importlib.reload(config); "
            "assert cs.repo == before; "
            "assert not OmegaConf.has_resolver('numpy'); "
            "assert not OmegaConf.has_resolver('sum'); "
            "assert 'ppsci.utils.logger' not in sys.modules; "
            "assert 'paddle' not in sys.modules; "
            "config.SolverConfig(); "
            "assert cs.repo == before",
        ],
        check=True,
    )


def test_apply_config_registers_defaults_idempotently(
    isolated_config_registries, monkeypatch
):
    cs = isolated_config_registries
    config_module.apply_config()
    defaults = {
        "ppsci_default.yaml": config_module.SolverConfig,
        "TRAIN/train_default.yaml": config_module.TrainConfig,
        "TRAIN/ema/ema_default.yaml": config_module.EMAConfig,
        "TRAIN/swa/swa_default.yaml": config_module.SWAConfig,
        "EVAL/eval_default.yaml": config_module.EvalConfig,
        "INFER/infer_default.yaml": config_module.InferConfig,
    }
    for path, schema in defaults.items():
        node = cs.load(path).node
        expected = schema().model_dump()
        if schema is config_module.SolverConfig:
            expected["to_static"] = "${cinn}"
            expected["full_graph"] = "${cinn}"
        assert OmegaConf.to_container(node) == expected

    excluded = cs.load(
        "hydra/job/config/override_dirname/exclude_keys/exclude_keys_default.yaml"
    ).node
    assert "TRAIN.save_freq" in excluded
    assert "TRAIN.find_unused_parameters" in excluded
    assert "INFER.batch_size" in excluded

    def fail_on_store(*args, **kwargs):
        pytest.fail("Repeated apply_config() must not rewrite registered configs")

    monkeypatch.setattr(cs, "store", fail_on_store)
    config_module.apply_config()


def test_apply_config_resolvers_support_lists_and_nested_interpolations(
    isolated_config_registries,
):
    config_module.apply_config()
    cfg = OmegaConf.create(
        {
            "values": [10, 20, 30],
            "total": "${sum:${values}}",
            "literal_total": "${sum:[1, 2, 3]}",
            "pi": "${numpy:pi}",
        }
    )
    assert cfg.total == 60
    assert cfg.literal_total == 6
    assert cfg.pi == pytest.approx(3.141592653589793)


def test_apply_config_preserves_application_registrations(isolated_config_registries):
    cs = isolated_config_registries
    cs.store(name="ppsci_default", node={"seed": 123})
    OmegaConf.clear_resolver("sum")
    if "replace" in inspect.signature(OmegaConf.register_resolver).parameters:
        register_resolver = OmegaConf.register_resolver
    else:
        register_resolver = OmegaConf.register_new_resolver
    register_resolver("sum", lambda values: 99)

    config_module.apply_config()

    assert cs.load("ppsci_default.yaml").node.seed == 123
    assert OmegaConf.create({"total": "${sum:[1, 2]}"}).total == 99


def test_apply_config_restores_removed_registrations(isolated_config_registries):
    cs = isolated_config_registries
    config_module.apply_config()
    del cs.repo["ppsci_default.yaml"]
    OmegaConf.clear_resolver("sum")
    OmegaConf.clear_resolver("numpy")

    config_module.apply_config()

    assert cs.get_type("ppsci_default.yaml") == ObjectType.CONFIG
    assert OmegaConf.has_resolver("sum")
    assert OmegaConf.has_resolver("numpy")


def test_package_import_supports_hydra_compose():
    config_dir = Path(__file__).resolve().parents[2] / "examples/allen_cahn/conf"
    with hydra.initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = hydra.compose(config_name="allen_cahn_piratenet.yaml")
    assert cfg.seed == 42
    assert cfg.TRAIN.update_freq == 1
    assert cfg.TRAIN.ema.use_ema is False
    assert cfg.TRAIN.swa.use_swa is False
    assert cfg.INFER.gpu_id == 0


@pytest.mark.parametrize(
    "overrides,expected",
    [
        ([], (False, False, False)),
        (["cinn=1"], (True, True, True)),
        (["cinn=1", "to_static=0"], (True, False, True)),
        (["cinn=1", "full_graph=0"], (True, True, False)),
        (["cinn=0", "to_static=1", "full_graph=1"], (False, True, True)),
        (["to_static=1", "full_graph=0"], (False, True, False)),
    ],
)
def test_cinn_sets_compilation_defaults(overrides, expected):
    config_dir = Path(__file__).resolve().parents[2] / "examples/gpinn/conf"
    with hydra.initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = hydra.compose(config_name="poisson_1d.yaml", overrides=overrides)
    assert (cfg.cinn, cfg.to_static, cfg.full_graph) == expected


@pytest.mark.parametrize(
    "config_cls,kwargs,message",
    [
        # EMAConfig
        (config_module.EMAConfig, {"decay": 0.0}, "ema.decay"),
        (config_module.EMAConfig, {"decay": 1.0}, "ema.decay"),
        (config_module.EMAConfig, {"avg_freq": 0}, "ema.avg_freq"),
        # SWAConfig
        (config_module.SWAConfig, {"avg_range": (5, 2)}, "swa.avg_range"),
        (config_module.SWAConfig, {"avg_range": (-1, 2)}, "should be a non-negative"),
        (config_module.SWAConfig, {"avg_freq": 0}, "swa.avg_freq"),
        # TrainConfig
        (config_module.TrainConfig, {"epochs": 0}, "TRAIN.epochs"),
        (config_module.TrainConfig, {"iters_per_epoch": 0}, "TRAIN.iters_per_epoch"),
        (config_module.TrainConfig, {"update_freq": 0}, "TRAIN.update_freq"),
        (config_module.TrainConfig, {"save_freq": -1}, "TRAIN.save_freq"),
        (
            config_module.TrainConfig,
            {"save_latest": "not-a-bool"},
            "save_latest",
        ),
        (
            config_module.TrainConfig,
            {"find_unused_parameters": "not-a-bool"},
            "find_unused_parameters",
        ),
        (
            config_module.TrainConfig,
            {"eval_during_train": True, "start_eval_epoch": 0},
            "TRAIN.start_eval_epoch",
        ),
        (
            config_module.TrainConfig,
            {"eval_during_train": True, "eval_freq": 0},
            "TRAIN.eval_freq",
        ),
        (
            config_module.TrainConfig,
            {"epochs": 5, "swa": {"use_swa": True, "avg_range": (1, 10)}},
            "swa.avg_range",
        ),
        (
            config_module.TrainConfig,
            {
                "ema": {"use_ema": True},
                "swa": {"use_swa": True},
            },
            "Cannot enable both EMA and SWA",
        ),
        # EvalConfig / InferConfig
        (config_module.EvalConfig, {"batch_size": 0}, "EVAL.batch_size"),
        (config_module.InferConfig, {"engine": "mkldnn"}, "mkldnn"),
        (config_module.InferConfig, {"engine": "tensorrt", "device": "cpu"}, "tensorrt"),
        (
            config_module.InferConfig,
            {"engine": "onednn", "device": "gpu"},
            "onednn",
        ),
        (config_module.InferConfig, {"min_subgraph_size": 0}, "min_subgraph_size"),
        (config_module.InferConfig, {"gpu_mem": 0}, "gpu_mem"),
        (config_module.InferConfig, {"gpu_id": -1}, "gpu_id"),
        (config_module.InferConfig, {"max_batch_size": 0}, "max_batch_size"),
        (config_module.InferConfig, {"num_cpu_threads": -1}, "num_cpu_threads"),
        (config_module.InferConfig, {"batch_size": 0}, "INFER.batch_size"),
        (config_module.SolverConfig, {"seed": -1}, "seed"),
        (
            config_module.SolverConfig,
            {"use_wandb": True, "wandb_config": "not-a-dict"},
            "wandb_config",
        ),
    ],
)
def test_config_validators_reject_invalid_values(config_cls, kwargs, message):
    """Each pydantic validator must reject its documented invalid values."""
    with pytest.raises(Exception, match=message):
        config_cls(**kwargs)


@pytest.mark.parametrize(
    "overrides,expected_tail",
    [
        (["pretrain=foo.pdparams"], "foo.pdparams"),
        (["ckpt=bar"], "bar"),
    ],
)
def test_aliases_fill_paths_via_callback(overrides, expected_tail):
    from ppsci.utils.callbacks import InitCallback

    cfg = OmegaConf.create(
        {
            "mode": "train",
            "pretrain": None,
            "ckpt": None,
            "TRAIN": {"pretrained_model_path": None, "checkpoint_path": None},
            "EVAL": {"pretrained_model_path": None},
            "INFER": {"pretrained_model_path": None},
        }
    )
    for override in overrides:
        key, value = override.split("=", 1)
        cfg[key] = value
    callback = InitCallback()
    callback.on_run_start(config=cfg)
    raw = OmegaConf.to_container(cfg, resolve=False)
    if overrides[0].startswith("pretrain"):
        assert raw["TRAIN"]["pretrained_model_path"] == "${pretrain}"
        assert raw["EVAL"]["pretrained_model_path"] == "${pretrain}"
        assert raw["INFER"]["pretrained_model_path"] == "${pretrain}"
        assert cfg.TRAIN.pretrained_model_path == expected_tail
    else:
        assert raw["TRAIN"]["checkpoint_path"] == "${ckpt}"
        assert cfg.TRAIN.checkpoint_path == expected_tail


def test_alias_interpolation_is_recorded_in_composed_config():
    from ppsci.utils.callbacks import InitCallback

    config_dir = Path(__file__).resolve().parents[2] / "examples/gpinn/conf"
    config_module.apply_config()
    with hydra.initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = hydra.compose(
            config_name="poisson_1d.yaml",
            overrides=["pretrain=/tmp/pre.pdparams", "ckpt=/tmp/ckpt"],
        )
    InitCallback().on_run_start(config=cfg)
    raw = OmegaConf.to_container(cfg, resolve=False)
    assert raw["TRAIN"]["pretrained_model_path"] == "${pretrain}"
    assert raw["EVAL"]["pretrained_model_path"] == "${pretrain}"
    assert raw["INFER"]["pretrained_model_path"] == "${pretrain}"
    assert raw["TRAIN"]["checkpoint_path"] == "${ckpt}"
    assert cfg.TRAIN.pretrained_model_path == "/tmp/pre.pdparams"
    assert cfg.TRAIN.checkpoint_path == "/tmp/ckpt"


def test_alias_does_not_override_without_alias():
    from ppsci.utils.callbacks import InitCallback

    cfg = OmegaConf.create(
        {
            "mode": "train",
            "pretrain": None,
            "ckpt": None,
            "TRAIN": {
                "pretrained_model_path": "old.pdparams",
                "checkpoint_path": "old_ckpt",
            },
            "EVAL": {"pretrained_model_path": "eval.pdparams"},
            "INFER": {"pretrained_model_path": "infer.pdparams"},
        }
    )
    InitCallback().on_run_start(config=cfg)
    assert cfg.TRAIN.pretrained_model_path == "old.pdparams"
    assert cfg.TRAIN.checkpoint_path == "old_ckpt"
    assert cfg.EVAL.pretrained_model_path == "eval.pdparams"
    assert cfg.INFER.pretrained_model_path == "infer.pdparams"


def test_solver_config_rejects_invalid_log_freq_and_wandb_config():
    with pytest.raises(Exception, match="log_freq"):
        config_module.SolverConfig(log_freq=0)
    with pytest.raises(Exception, match="wandb_config"):
        config_module.SolverConfig(use_wandb=True, wandb_config=None)


@pytest.mark.parametrize(
    "epochs,mode,seed",
    [
        (-1, "train", 1024),
        (10, "eval", -1),
    ],
)
def test_invalid_epochs(tmp_path, epochs, mode, seed):
    cfg_dict = {
        "hydra": {
            "callbacks": {
                "init_callback": {"_target_": "ppsci.utils.callbacks.InitCallback"}
            }
        },
        "mode": mode,
        "seed": seed,
        "TRAIN": {
            "epochs": epochs,
        },
    }

    (tmp_path / "test_config.yaml").write_text(yaml.dump(cfg_dict))

    with hydra.initialize_config_dir(config_dir=str(tmp_path), version_base=None):
        cfg = hydra.compose(config_name="test_config.yaml")

        with pytest.raises(SystemExit) as exec_info:
            InitCallback().on_job_start(config=cfg)
        assert exec_info.value.code == 2


@pytest.mark.parametrize(
    "to_static,full_graph,overrides,expect_disabled",
    [
        (True, True, [], True),
        (True, False, [], False),
        (False, True, [], False),
        (False, False, ["pin_mem=0"], True),
        (False, False, ["pin_mem=1"], False),
        (False, False, ["pin_mem=false"], True),
    ],
)
def test_init_callback_pinned_memory_for_full_graph(
    tmp_path,
    monkeypatch,
    to_static,
    full_graph,
    overrides,
    expect_disabled,
):
    config_module.apply_config()
    cfg_dict = {
        "defaults": ["ppsci_default", "_self_"],
        "mode": "train",
        "seed": 42,
        "to_static": to_static,
        "full_graph": full_graph,
        "TRAIN": {
            "epochs": 1,
        },
    }
    (tmp_path / "test_config.yaml").write_text(yaml.dump(cfg_dict))

    calls = []
    monkeypatch.setattr(
        paddle.io.reader,
        "use_pinned_memory",
        lambda value: calls.append(value),
        raising=False,
    )
    monkeypatch.setattr(
        HydraConfig,
        "get",
        staticmethod(
            lambda: OmegaConf.create({"job": {}, "launcher": {}})
        ),
    )
    with hydra.initialize_config_dir(config_dir=str(tmp_path), version_base=None):
        cfg = hydra.compose(config_name="test_config.yaml", overrides=overrides)
        InitCallback().on_job_start(config=cfg)

    assert calls == ([False] if expect_disabled else [])


# 这部分通常不需要，除非你想直接从脚本运行测试
if __name__ == "__main__":
    pytest.main()


def test_alias_interpolation_in_multirun_overrides():
    from ppsci.utils.callbacks import InitCallback

    cfg = OmegaConf.create(
        {
            "pretrain": None,
            "ckpt": None,
            "TRAIN": {"pretrained_model_path": None, "checkpoint_path": None},
            "EVAL": {"pretrained_model_path": None},
            "INFER": {"pretrained_model_path": None},
            "hydra": {"overrides": {"task": ["pretrain=foo,bar", "ckpt=baz"]}},
        }
    )
    InitCallback().on_multirun_start(config=cfg)
    tasks = OmegaConf.to_container(cfg.hydra.overrides.task, resolve=False)
    assert tasks[-4:] == [
        "TRAIN.pretrained_model_path=${pretrain}",
        "EVAL.pretrained_model_path=${pretrain}",
        "INFER.pretrained_model_path=${pretrain}",
        "TRAIN.checkpoint_path=${ckpt}",
    ]
