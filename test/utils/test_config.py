import copy
import inspect
import subprocess
import sys
from pathlib import Path

import hydra
import paddle
import pytest
import yaml
from hydra.core.config_store import ConfigStore
from hydra.core.hydra_config import HydraConfig
from hydra.core.object_type import ObjectType
from omegaconf import OmegaConf
from pydantic import ValidationError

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
        (config_module.InferConfig, {"engine": "mkldnn"}, "deprecated.*onednn"),
        (
            config_module.InferConfig,
            {"engine": "tensorrt", "device": "cpu"},
            "tensorrt",
        ),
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
    with pytest.raises(ValidationError, match=message):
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
    with pytest.raises(ValidationError, match="log_freq"):
        config_module.SolverConfig(log_freq=0)
    with pytest.raises(ValidationError, match="wandb_config"):
        config_module.SolverConfig(use_wandb=True, wandb_config=None)


def test_cross_field_validators_raise_validation_error_not_key_error():
    full_train_cfg = config_module.TrainConfig().model_dump()
    full_train_cfg["eval_during_train"] = "not-a-bool"
    with pytest.raises(ValidationError, match="eval_during_train"):
        config_module.TrainConfig(**full_train_cfg)

    for engine in ("tensorrt", "onednn"):
        with pytest.raises(ValidationError, match="device"):
            config_module.InferConfig(device="invalid", engine=engine)


def test_train_config_swa_without_avg_range():
    cfg = config_module.TrainConfig(epochs=5, swa={"use_swa": True})
    assert cfg.swa.use_swa is True
    assert cfg.swa.avg_range is None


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
        staticmethod(lambda: OmegaConf.create({"job": {}, "launcher": {}})),
    )
    with hydra.initialize_config_dir(config_dir=str(tmp_path), version_base=None):
        cfg = hydra.compose(config_name="test_config.yaml", overrides=overrides)
        InitCallback().on_job_start(config=cfg)

    assert calls == [not expect_disabled]


@pytest.mark.parametrize(
    "job_num,n_jobs,current_device,expected_devices",
    [
        (0, 4, "gpu:0", ["gpu:0"]),
        (1, 4, "gpu:0", ["gpu:1"]),
        (0, -1, "gpu:0", []),
        (1, -1, "gpu:0", []),
        (0, 4, "cpu", []),
        (1, 4, "cpu", []),
    ],
)
def test_init_callback_multirun_device_binding(
    monkeypatch, job_num, n_jobs, current_device, expected_devices
):
    cfg = OmegaConf.create(
        {
            "mode": "train",
            "seed": 42,
            "TRAIN": {"epochs": 1},
        }
    )
    set_device_calls = []
    monkeypatch.setattr(paddle, "get_device", lambda: current_device)
    monkeypatch.setattr(paddle, "set_device", lambda dev: set_device_calls.append(dev))
    monkeypatch.setattr(
        HydraConfig,
        "get",
        staticmethod(
            lambda: OmegaConf.create(
                {"job": {"num": job_num}, "launcher": {"n_jobs": n_jobs}}
            )
        ),
    )

    InitCallback().on_job_start(config=cfg)

    assert set_device_calls == expected_devices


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


def test_init_callback_serial_multirun_resets_pinned_memory_and_prim(monkeypatch):
    from paddle.framework import core

    pinned_calls = []
    prim_eager_calls = []
    prim_all_calls = []
    monkeypatch.setattr(
        paddle.io.reader,
        "use_pinned_memory",
        lambda value: pinned_calls.append(value),
        raising=False,
    )
    monkeypatch.setattr(
        core,
        "set_prim_eager_enabled",
        lambda value: prim_eager_calls.append(value),
    )
    monkeypatch.setattr(
        core,
        "_set_prim_all_enabled",
        lambda value: prim_all_calls.append(value),
    )
    monkeypatch.setattr(
        HydraConfig,
        "get",
        staticmethod(lambda: OmegaConf.create({"job": {}, "launcher": {}})),
    )

    callback = InitCallback()
    callback.on_job_start(
        config=OmegaConf.create(
            {
                "mode": "train",
                "seed": 42,
                "to_static": True,
                "full_graph": True,
                "prim": True,
            }
        )
    )
    callback.on_job_start(
        config=OmegaConf.create(
            {
                "mode": "train",
                "seed": 42,
                "to_static": False,
                "full_graph": False,
                "pin_mem": True,
                "prim": False,
            }
        )
    )

    assert pinned_calls == [False, True]
    assert prim_eager_calls == [True, False]
    assert prim_all_calls == [True, False]


def test_init_callback_prints_traceback_on_unexpected_error(capsys):
    with pytest.raises(SystemExit) as exec_info:
        InitCallback().on_job_start(config=None)
    assert exec_info.value.code == 1
    captured = capsys.readouterr()
    assert "Traceback (most recent call last):" in captured.err
    assert "TypeError" in captured.err


def test_init_callback_trace_detached_head_output_dir_and_rank(tmp_path, monkeypatch):
    from git import Repo

    from ppsci.utils import logger

    repo_dir = tmp_path / "repo"
    with Repo.init(repo_dir) as repo:
        with repo.config_writer() as cw:
            cw.set_value("user", "name", "test")
            cw.set_value("user", "email", "test@example.com")
        sample = repo_dir / "sample.txt"
        sample.write_text("base\n", encoding="utf-8")
        repo.index.add(["sample.txt"])
        repo.index.commit("initial")
        repo.git.checkout("--detach", "HEAD")
        sample.write_text("staged\n", encoding="utf-8")
        repo.index.add(["sample.txt"])
        sample.write_text("unstaged\n", encoding="utf-8")

    monkeypatch.chdir(repo_dir)
    monkeypatch.setattr(
        HydraConfig,
        "get",
        staticmethod(lambda: OmegaConf.create({"job": {}, "launcher": {}})),
    )

    opened_repos = []
    closed_repos = set()
    orig_init = Repo.__init__
    orig_close = Repo.close

    def tracked_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        opened_repos.append(self)

    def tracked_close(self):
        closed_repos.add(id(self))
        return orig_close(self)

    monkeypatch.setattr(Repo, "__init__", tracked_init)
    monkeypatch.setattr(Repo, "close", tracked_close)

    messages = []
    warnings = []
    orig_message = logger.message
    orig_warning = logger.warning
    monkeypatch.setattr(
        logger,
        "message",
        lambda msg: messages.append(msg) or orig_message(msg),
    )
    monkeypatch.setattr(
        logger,
        "warning",
        lambda msg: warnings.append(msg) or orig_warning(msg),
    )

    callback = InitCallback()

    # 1. Detached HEAD on rank 0 with output_dir writes both diff files.
    out_dir = tmp_path / "out_rank0"
    callback.on_job_start(
        config=OmegaConf.create(
            {
                "mode": "train",
                "seed": 42,
                "trace": True,
                "output_dir": str(out_dir),
            }
        )
    )
    assert any("DETACHED" in msg for msg in messages)
    staged_diff = out_dir / "code_snapshot" / "staged.diff"
    unstaged_diff = out_dir / "code_snapshot" / "unstaged.diff"
    assert staged_diff.is_file() and len(staged_diff.read_text(encoding="utf-8")) > 0
    assert (
        unstaged_diff.is_file() and len(unstaged_diff.read_text(encoding="utf-8")) > 0
    )
    assert len(opened_repos) == 1 and id(opened_repos[-1]) in closed_repos

    # 2. output_dir=None logs a warning and skips writing diff files.
    warnings.clear()
    callback.on_job_start(
        config=OmegaConf.create(
            {
                "mode": "train",
                "seed": 42,
                "trace": True,
                "output_dir": None,
            }
        )
    )
    assert any("output_dir" in msg for msg in warnings)
    assert not (repo_dir / "code_snapshot").exists()
    assert len(opened_repos) == 2 and id(opened_repos[-1]) in closed_repos

    # 3. Non-zero rank skips writing diff files even when output_dir is set.
    rank1_dir = tmp_path / "out_rank1"
    with monkeypatch.context() as mp:
        mp.setattr(paddle.distributed, "get_rank", lambda: 1)
        try:
            callback.on_job_start(
                config=OmegaConf.create(
                    {
                        "mode": "train",
                        "seed": 42,
                        "trace": True,
                        "output_dir": str(rank1_dir),
                    }
                )
            )
            assert not (rank1_dir / "code_snapshot").exists()
            assert len(opened_repos) == 3 and id(opened_repos[-1]) in closed_repos
        finally:
            mp.undo()
            logger.init_logger("ppsci")
