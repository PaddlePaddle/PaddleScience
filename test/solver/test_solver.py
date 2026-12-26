# Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import logging
import math
import re
import subprocess
import sys
import typing
from contextlib import contextmanager
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import paddle
import pytest

import ppsci
from ppsci.utils import save_load


@pytest.fixture(autouse=True)
def _pin_cpu(request):
    """Pin device-independent tests to CPU; tests requesting `device` choose."""
    if "device" in request.fixturenames:
        yield
    else:
        with paddle.device.device_guard("cpu"):
            yield


def _make_model():
    return ppsci.arch.MLP(("x", "y"), ("u",), 2, 8)


def _make_optimizer(model):
    return ppsci.optimizer.Adam(1e-3)(model)


def _make_interior_constraint(iters_per_epoch=1, batch_size=8):
    geom = ppsci.geometry.Rectangle((0, 0), (1, 1))
    return ppsci.constraint.InteriorConstraint(
        {"u": lambda out: out["u"]},
        {"u": 0},
        geom,
        {
            "dataset": "IterableNamedArrayDataset",
            "iters_per_epoch": iters_per_epoch,
            "batch_size": batch_size,
        },
        ppsci.loss.MSELoss("mean"),
        name="EQ",
    )


def _make_supervised_validator(num_samples=20, keep_batch=False):
    rng = np.random.default_rng(0)
    input_data = {
        "x": rng.random((num_samples, 1), dtype="float32"),
        "y": rng.random((num_samples, 1), dtype="float32"),
    }
    label_data = {"u": rng.random((num_samples, 1), dtype="float32")}
    dataset = ppsci.data.dataset.NamedArrayDataset(input_data, label_data)
    dataloader_cfg = {
        "dataset": dataset,
        "batch_size": 8,
        "sampler": {
            "name": "BatchSampler",
            "drop_last": False,
            "shuffle": False,
        },
    }
    return ppsci.validate.SupervisedValidator(
        dataloader_cfg,
        ppsci.loss.MSELoss("mean"),
        {"u": lambda out: out["u"]},
        metric={"MSE": ppsci.metric.MSE(keep_batch=keep_batch)},
        name="sup",
    )


def test_solver_train_with_grad_accumulation_and_epoch_scheduler(tmp_path, device):
    """`update_freq > 1` divides the loss and steps params on cadence; an
    epoch-based scheduler steps once per epoch."""
    model = _make_model()
    scheduler = ppsci.optimizer.lr_scheduler.Step(
        epochs=2,
        iters_per_epoch=3,
        learning_rate=1e-3,
        step_size=1,
        gamma=0.5,
        by_epoch=True,
    )()
    optimizer = ppsci.optimizer.Adam(scheduler)(model)
    solver = ppsci.solver.Solver(
        model,
        {"EQ": _make_interior_constraint()},
        output_dir=str(tmp_path),
        optimizer=optimizer,
        epochs=2,
        iters_per_epoch=3,
        update_freq=2,
        log_freq=100,
        device=device,
    )

    before = [p.clone() for p in model.parameters()]
    solver.train()

    assert solver.global_step == 6
    assert any(
        not bool(paddle.equal_all(old, new).item())
        for old, new in zip(before, model.parameters())
    )
    # epoch-based scheduler advanced once per epoch
    assert scheduler.get_lr() == pytest.approx(1e-3 * 0.25, rel=1e-6)


def test_solver_train_with_iter_scheduler_and_save_freq(tmp_path, device):
    """An iter-based scheduler steps each iteration; `save_freq` writes files."""
    model = _make_model()
    scheduler = ppsci.optimizer.lr_scheduler.Step(
        epochs=1,
        iters_per_epoch=2,
        learning_rate=1e-3,
        step_size=1,
        gamma=0.5,
        by_epoch=False,
    )()
    optimizer = ppsci.optimizer.Adam(scheduler)(model)
    solver = ppsci.solver.Solver(
        model,
        {"EQ": _make_interior_constraint()},
        output_dir=str(tmp_path),
        optimizer=optimizer,
        epochs=1,
        iters_per_epoch=2,
        save_freq=1,
        log_freq=100,
        device=device,
    )

    solver.train()

    assert scheduler.get_lr() < 1e-3
    assert (tmp_path / "checkpoints" / "epoch_1.pdparams").is_file()


def test_solver_eval_during_train_updates_best_metric(tmp_path, device):
    """Training with a validator records the best metric and saves best_model."""
    model = _make_model()
    validator = _make_supervised_validator()
    solver = ppsci.solver.Solver(
        model,
        {"EQ": _make_interior_constraint()},
        output_dir=str(tmp_path),
        optimizer=_make_optimizer(model),
        validator={"sup": validator},
        epochs=2,
        iters_per_epoch=1,
        eval_during_train=True,
        eval_freq=1,
        log_freq=100,
        device=device,
    )

    solver.train()

    assert math.isfinite(solver.best_metric["metric"])
    assert solver.best_metric["epoch"] >= 1
    assert (tmp_path / "checkpoints" / "best_model.pdparams").is_file()


def test_solver_finetune_loads_pretrained_and_trains(tmp_path, device):
    """`finetune` loads weights from disk then runs `train`."""
    source = _make_model()
    save_load.save_checkpoint(
        source,
        _make_optimizer(source),
        output_dir=str(tmp_path),
        prefix="pretrain",
    )

    model = _make_model()
    solver = ppsci.solver.Solver(
        model,
        {"EQ": _make_interior_constraint()},
        output_dir=str(tmp_path),
        optimizer=_make_optimizer(model),
        epochs=1,
        iters_per_epoch=1,
        log_freq=100,
        device=device,
    )
    solver.finetune(str(tmp_path / "checkpoints" / "pretrain"))

    assert solver.global_step == 1


def test_solver_callbacks_fire_in_order(tmp_path, device):
    model = _make_model()
    solver = ppsci.solver.Solver(
        model,
        {"EQ": _make_interior_constraint()},
        output_dir=str(tmp_path),
        optimizer=_make_optimizer(model),
        epochs=1,
        iters_per_epoch=2,
        log_freq=100,
        device=device,
    )
    events = []
    solver.register_callback_on_epoch_begin(lambda s: events.append("epoch_begin"))
    solver.register_callback_on_epoch_end(lambda s: events.append("epoch_end"))
    solver.register_callback_on_iter_begin(lambda s: events.append("iter_begin"))
    solver.register_callback_on_iter_end(lambda s: events.append("iter_end"))

    solver.train()

    assert events == [
        "epoch_begin",
        "iter_begin",
        "iter_end",
        "iter_begin",
        "iter_end",
        "epoch_end",
    ]


def test_solver_train_visualizes_and_plots_curve(tmp_path, device):
    from ppsci import visualize

    model = _make_model()
    visualizer = visualize.VisualizerScatter1D(
        {
            "x": np.random.rand(4, 1).astype("float32"),
            "y": np.random.rand(4, 1).astype("float32"),
        },
        ("x",),
        {"u": lambda out: out["u"]},
        prefix="visu",
    )
    solver = ppsci.solver.Solver(
        model,
        {"EQ": _make_interior_constraint()},
        output_dir=str(tmp_path),
        optimizer=_make_optimizer(model),
        validator={"sup": _make_supervised_validator()},
        visualizer={"visu": visualizer},
        epochs=1,
        iters_per_epoch=1,
        eval_during_train=True,
        eval_freq=1,
        log_freq=100,
        device=device,
    )
    assert solver.visualizer is not None

    # train with eval_during_train -> visualize() runs each eval
    solver.train()
    solver.plot_loss_history()


def test_solver_predict_handles_numpy_tensor_and_invalid_input(tmp_path, device):
    """`predict` accepts numpy and tensor inputs and rejects invalid input types."""
    model = _make_model()
    solver = ppsci.solver.Solver(model, output_dir=str(tmp_path), device=device)

    rng = np.random.default_rng(0)
    input_np = {
        "x": rng.random((7, 1), dtype="float32"),
        "y": rng.random((7, 1), dtype="float32"),
    }
    input_tensor = {k: paddle.to_tensor(v) for k, v in input_np.items()}

    out_np = solver.predict(input_np, batch_size=64, return_numpy=True)
    out_tensor = solver.predict(input_tensor, batch_size=64)
    assert tuple(out_np["u"].shape) == (7, 1)
    assert tuple(out_tensor["u"].shape) == (7, 1)

    # world_size==1 so padding is skipped; unsupported dtype is rejected by
    # to_tensor before reaching the padding branch, so assert the error path
    with pytest.raises(TypeError):
        solver.predict({"x": "not-an-array"}, batch_size=64)


def test_no_sync_context_manager_raises_for_non_dataparallel(tmp_path):
    model = _make_model()
    solver = ppsci.solver.Solver(model, output_dir=str(tmp_path), device="cpu")

    # disabled -> nullcontext, no type check
    with solver.no_sync_context_manager(False, model):
        pass

    # enabled but model is not DataParallel -> TypeError
    with pytest.raises(TypeError, match="no_sync interface is only for model"):
        solver.no_sync_context_manager(True, model)


def test_solver_plot_curve_writes_file(tmp_path, device):
    model = _make_model()
    solver = ppsci.solver.Solver(
        model,
        {"EQ": _make_interior_constraint()},
        output_dir=str(tmp_path),
        optimizer=_make_optimizer(model),
        epochs=1,
        iters_per_epoch=2,
        log_freq=100,
        device=device,
    )
    solver.train()
    solver.plot_loss_history(by_epoch=True)
    assert (tmp_path / "Epoch-Loss_curve.jpg").is_file()


def test_forward_backward_amp_branches(tmp_path, monkeypatch):
    """`_forward_backward` routes through the scaler when AMP is enabled."""
    from ppsci.solver import train as train_module

    model = _make_model()
    solver = ppsci.solver.Solver(
        model,
        {"EQ": _make_interior_constraint()},
        output_dir=str(tmp_path),
        optimizer=_make_optimizer(model),
        epochs=1,
        iters_per_epoch=1,
        log_freq=100,
        device="cpu",
    )

    import paddle.amp as amp

    scaled = []
    solver.use_amp = True
    solver.scaler = amp.GradScaler(True)
    real_scale = solver.scaler.scale

    def _spy_scale(loss):
        scaled.append(True)
        return real_scale(loss)

    monkeypatch.setattr(solver.scaler, "scale", _spy_scale)

    expr_dicts = tuple(c.output_expr for c in solver.constraint.values())
    input_dicts, label_dicts, weight_dicts, _ = train_module._fetch_batch(
        solver, train_module._StepTimer(solver.train_time_info)
    )
    total_loss, losses, total_scaled = train_module._forward_backward(
        solver,
        expr_dicts,
        input_dicts,
        label_dicts,
        weight_dicts,
        train_module._StepTimer(solver.train_time_info),
    )
    assert scaled == [True]
    assert total_scaled is not None


def test_solver_rejects_invalid_configurations(tmp_path):
    """Guard rails in `Solver.__init__` raise for unsupported combinations."""
    model = _make_model()
    optimizer = _make_optimizer(model)

    # multiple constraints with iters_per_epoch=-1
    with pytest.raises(NotImplementedError, match="Multiple"):
        ppsci.solver.Solver(
            model,
            {
                "A": _make_interior_constraint(),
                "B": _make_interior_constraint(),
            },
            output_dir=str(tmp_path),
            optimizer=optimizer,
            iters_per_epoch=-1,
            device="cpu",
        )

    # AGDA/PCGrad + AMP
    with pytest.raises(ValueError, match="AGDA, PCGrad"):
        ppsci.solver.Solver(
            model,
            {"EQ": _make_interior_constraint()},
            output_dir=str(tmp_path),
            optimizer=optimizer,
            use_amp=True,
            loss_aggregator=ppsci.loss.mtl.PCGrad(model),
            device="cpu",
        )

    # LBFGS + AMP
    lbfgs_opt = ppsci.optimizer.LBFGS()(model)
    with pytest.raises(ValueError, match="L-BFGS"):
        ppsci.solver.Solver(
            model,
            {"EQ": _make_interior_constraint()},
            output_dir=str(tmp_path),
            optimizer=lbfgs_opt,
            use_amp=True,
            device="cpu",
        )


def test_solver_resets_update_freq_for_lbfgs(tmp_path):
    model = _make_model()
    lbfgs_opt = ppsci.optimizer.LBFGS()(model)
    solver = ppsci.solver.Solver(
        model,
        {"EQ": _make_interior_constraint()},
        output_dir=str(tmp_path),
        optimizer=lbfgs_opt,
        update_freq=4,
        device="cpu",
    )
    assert solver.update_freq == 1
    assert solver.train_epoch_func.__name__ == "train_LBFGS_epoch_func"


def test_solver_iters_per_epoch_minus_one_uses_loader_length(tmp_path):
    solver = ppsci.solver.Solver(
        _make_model(),
        {"EQ": _make_interior_constraint(iters_per_epoch=2)},
        output_dir=str(tmp_path),
        optimizer=_make_optimizer(_make_model()),
        iters_per_epoch=-1,
        device="cpu",
    )
    assert solver.iters_per_epoch == len(
        next(iter(solver.constraint.values())).data_loader
    )


def test_solver_warns_on_explicit_lr_scheduler(tmp_path):
    model = _make_model()
    scheduler = ppsci.optimizer.lr_scheduler.Constant(learning_rate=1e-2)
    optimizer = ppsci.optimizer.Adam(scheduler)(model)
    # passing lr_scheduler explicitly is deprecated but still allowed
    solver = ppsci.solver.Solver(
        model,
        {"EQ": _make_interior_constraint()},
        output_dir=str(tmp_path),
        optimizer=optimizer,
        lr_scheduler=scheduler,
        device="cpu",
    )
    assert solver.lr_scheduler is scheduler


def test_solver_optimizer_list_builds_scheduler_list(tmp_path):
    model = _make_model()
    sched = ppsci.optimizer.lr_scheduler.Constant(learning_rate=1e-2)
    opt1 = ppsci.optimizer.Adam(sched)(model)
    opt2 = ppsci.optimizer.SGD(1e-3)(model)
    solver = ppsci.solver.Solver(
        model,
        {"EQ": _make_interior_constraint()},
        output_dir=str(tmp_path),
        optimizer=ppsci.optimizer.OptimizerList((opt1, opt2)),
        device="cpu",
    )
    assert isinstance(solver.lr_scheduler, ppsci.optimizer.lr_scheduler.SchedulerList)


def test_solver_cpu_fallback_when_device_unavailable(tmp_path, monkeypatch):
    """Requesting gpu on a cpu-only build falls back and warns."""
    monkeypatch.setattr(paddle.device, "get_device", lambda: "cpu")
    solver = ppsci.solver.Solver(_make_model(), output_dir=str(tmp_path), device="gpu")
    assert str(solver.device) == "Place(cpu)"


def test_solver_ema_model_is_built_from_cfg(tmp_path):
    """`TRAIN.ema.use_ema=True` builds an `ExponentialMovingAverage` model."""
    from ppsci.utils import ema as ema_module

    model = _make_model()
    cfg = _make_solver_cfg(str(tmp_path))
    cfg.TRAIN.ema.use_ema = True
    cfg.TRAIN.ema.decay = 0.99
    solver = ppsci.solver.Solver(
        model,
        {"EQ": _make_interior_constraint()},
        optimizer=_make_optimizer(model),
        cfg=cfg,
    )
    assert isinstance(solver.ema_model, ema_module.ExponentialMovingAverage)


def test_solver_best_model_saves_and_restores_ema(tmp_path, device):
    cfg = _make_solver_cfg(str(tmp_path), epochs=1, device=device)
    cfg.TRAIN.ema.use_ema = True
    cfg.TRAIN.ema.decay = 0.9
    cfg.TRAIN.ema.avg_freq = 1
    model = _make_model()
    solver = ppsci.solver.Solver(
        model,
        {"EQ": _make_interior_constraint()},
        optimizer=_make_optimizer(model),
        validator={"sup": _make_supervised_validator()},
        cfg=cfg,
    )
    solver.eval_during_train = True
    solver.eval_freq = 1
    solver.train()

    ckpt_dir = tmp_path / "checkpoints"
    assert (ckpt_dir / "best_model.pdparams").is_file()
    assert (ckpt_dir / "best_model_ema.pdparams").is_file()
    expected_ema = {
        name: tensor.numpy().copy()
        for name, tensor in solver.ema_model.state_dict().items()
    }

    resume_cfg = _make_solver_cfg(str(tmp_path), epochs=2, device=device)
    resume_cfg.TRAIN.ema.use_ema = True
    resume_cfg.TRAIN.ema.decay = 0.9
    resume_cfg.TRAIN.ema.avg_freq = 1
    resume_cfg.TRAIN.checkpoint_path = str(ckpt_dir / "best_model")
    resumed_model = _make_model()
    resumed = ppsci.solver.Solver(
        resumed_model,
        {"EQ": _make_interior_constraint()},
        optimizer=_make_optimizer(resumed_model),
        validator={"sup": _make_supervised_validator()},
        cfg=resume_cfg,
    )
    for name, tensor in resumed.ema_model.state_dict().items():
        np.testing.assert_allclose(
            tensor.numpy(), expected_ema[name], rtol=1e-6, atol=1e-6
        )


def test_solver_train_with_ema_updates_average_model(tmp_path, device):
    model = _make_model()
    cfg = _make_solver_cfg(str(tmp_path), device=device)
    cfg.TRAIN.ema.use_ema = True
    cfg.TRAIN.ema.decay = 0.9
    cfg.TRAIN.ema.avg_freq = 1
    cfg.TRAIN.epochs = 2
    solver = ppsci.solver.Solver(
        model,
        {"EQ": _make_interior_constraint()},
        optimizer=_make_optimizer(model),
        validator={"sup": _make_supervised_validator()},
        cfg=cfg,
    )
    solver.eval_during_train = True
    solver.eval_freq = 1
    solver.train()
    assert solver.global_step == 2


def test_lbfgs_inner_iters_handles_tensor_and_unknown_state():
    from ppsci.solver.train import _lbfgs_inner_iters

    class _OptTensor:
        def state_dict(self):
            return {"state": {"n_iter": paddle.to_tensor(7, dtype="int32")}}

    class _OptMissing:
        def state_dict(self):
            return {"state": {}}

    assert _lbfgs_inner_iters(_OptTensor()) == 7
    assert _lbfgs_inner_iters(_OptMissing()) is None


def test_sync_stop_flag_or_reduces_across_ranks(monkeypatch):
    from ppsci.solver import train as train_module

    solver = SimpleNamespace(world_size=2)
    seen = {}

    class _FakeTensor:
        def __init__(self, data, dtype=None):
            self.data = data

        def item(self):
            return self.data[0]

    def _all_reduce(tensor, op=None):
        seen["op"] = op

    monkeypatch.setattr(
        train_module,
        "dist",
        SimpleNamespace(
            is_initialized=lambda: True,
            all_reduce=_all_reduce,
            ReduceOp=SimpleNamespace(MAX="max"),
        ),
    )
    monkeypatch.setattr(
        train_module.paddle,
        "to_tensor",
        lambda data, dtype=None: _FakeTensor(data, dtype),
    )

    # any rank wanting to stop stops all ranks
    assert train_module._sync_stop_flag(solver, True) is True


def test_sync_stop_flag_single_process_passthrough(monkeypatch):
    from ppsci.solver import train as train_module

    solver = SimpleNamespace(world_size=1)
    monkeypatch.setattr(
        train_module,
        "dist",
        SimpleNamespace(
            is_initialized=lambda: False,
            all_reduce=lambda *a, **k: None,
            ReduceOp=SimpleNamespace(MAX="max"),
        ),
    )
    assert train_module._sync_stop_flag(solver, True) is True
    assert train_module._sync_stop_flag(solver, False) is False


def test_solver_pretrained_path_and_cfg_mode_variants(tmp_path):
    """cfg.mode selects which pretrained path is parsed."""
    for mode, section in (("eval", "EVAL"), ("export", "INFER")):
        cfg = _make_solver_cfg(str(tmp_path))
        cfg.mode = mode
        cfg[section].pretrained_model_path = None
        solver = ppsci.solver.Solver(_make_model(), cfg=cfg)
        assert solver.pretrained_model_path is None


def test_solver_swa_model_from_cfg(tmp_path):
    from ppsci.utils import ema as ema_module

    model = _make_model()
    cfg = _make_solver_cfg(str(tmp_path))
    cfg.TRAIN.swa.use_swa = True
    cfg.TRAIN.swa.avg_freq = 1
    solver = ppsci.solver.Solver(
        model,
        {"EQ": _make_interior_constraint()},
        optimizer=_make_optimizer(model),
        cfg=cfg,
    )
    assert isinstance(solver.ema_model, ema_module.StochasticWeightAverage)
    assert solver.avg_freq == 1


def test_solver_export_ignore_modules(tmp_path, monkeypatch):
    model = _make_model()
    solver = ppsci.solver.Solver(model, device="cpu")

    ignored = []
    monkeypatch.setattr(paddle.jit, "ignore_module", lambda mods: ignored.extend(mods))
    monkeypatch.setattr(paddle.jit, "enable_to_static", lambda flag: None)
    monkeypatch.setattr(paddle.jit, "to_static", lambda *a, **k: model)
    monkeypatch.setattr(paddle.jit, "save", lambda *a, **k: None)

    input_spec = [
        {
            key: paddle.static.InputSpec([None, 1], "float32", name=key)
            for key in model.input_keys
        }
    ]
    solver.export(input_spec, str(tmp_path / "infer" / "model"), ignore_modules=[np])
    assert np in ignored


def test_solver_predict_distributed_padding(tmp_path, monkeypatch, device):
    """world_size>1 pads inputs to a multiple of world size and strips padding."""
    model = _make_model()
    solver = ppsci.solver.Solver(model, output_dir=str(tmp_path), device=device)
    solver.world_size = 2
    solver.rank = 0

    # all_gather returns both ranks' outputs; here echo the same data twice so
    # the inverse-permutation reconstruction can be exercised end to end.
    monkeypatch.setattr(
        "ppsci.utils.misc.all_gather", lambda value: paddle.concat([value, value])
    )
    monkeypatch.setattr(solver, "no_sync_context_manager", lambda *a: nullcontext())

    rng = np.random.default_rng(0)
    input_np = {
        "x": rng.random((5, 1), dtype="float32"),
        "y": rng.random((5, 1), dtype="float32"),
    }
    out = solver.predict(input_np, batch_size=64, return_numpy=True)
    # 5 samples padded to 6, then stripped back to 5
    assert out["u"].shape[0] == 5


def test_solver_predict_rejects_unsupported_type(tmp_path):
    model = _make_model()
    solver = ppsci.solver.Solver(model, output_dir=str(tmp_path), device="cpu")
    with pytest.raises(TypeError):
        solver.predict({"x": object(), "y": object()}, batch_size=64)


def test_visualize_forwards_epoch_id(tmp_path):
    """`visualize` forwards explicit and default `epoch_id` to `visualize_func`."""
    model = _make_model()
    solver = ppsci.solver.Solver(model, output_dir=str(tmp_path), device="cpu")
    calls = []
    import ppsci.solver.visu as visu_module

    orig = visu_module.visualize_func
    visu_module.visualize_func = lambda solver_obj, epoch_id: calls.append(epoch_id)
    try:
        solver.visualize(epoch_id=3)
        assert calls == [3]
        solver.visualize()
        assert calls == [3, None]
    finally:
        visu_module.visualize_func = orig


def test_solver_validates_amp_and_cuda_graph_combinations(tmp_path):
    """AMP and CUDA-Graph constraints are validated at construction."""
    model = _make_model()
    for agg in (ppsci.loss.mtl.PCGrad(model), ppsci.loss.mtl.AGDA(model)):
        with pytest.raises(ValueError, match="AGDA, PCGrad"):
            ppsci.solver.Solver(
                model,
                {"EQ": _make_interior_constraint()},
                output_dir=str(tmp_path),
                optimizer=_make_optimizer(model),
                use_amp=True,
                loss_aggregator=agg,
                device="cpu",
            )

    # CUDA Graph + AMP O1 constructs cleanly; invalid amp_level & L-BFGS stay rejected
    cfg = _make_solver_cfg(str(tmp_path))
    cfg.cuda_graph = True
    cfg.use_amp = True
    cfg.amp_level = "O1"
    solver_amp = ppsci.solver.Solver(
        model,
        {"EQ": _make_interior_constraint()},
        optimizer=_make_optimizer(model),
        cfg=cfg,
    )
    assert solver_amp.cuda_graph is True
    assert solver_amp.use_amp is True
    assert solver_amp.scaler is not None

    for bad_level in ("O0", "OD"):
        bad_cfg = _make_solver_cfg(str(tmp_path))
        bad_cfg.cuda_graph = True
        bad_cfg.use_amp = True
        bad_cfg.amp_level = bad_level
        with pytest.raises(ValueError, match="O1 or O2"):
            ppsci.solver.Solver(
                model,
                {"EQ": _make_interior_constraint()},
                optimizer=_make_optimizer(model),
                cfg=bad_cfg,
            )

    with pytest.raises(
        ValueError, match="Auto Mix Precision is not supported for L-BFGS"
    ):
        ppsci.solver.Solver(
            model,
            {"EQ": _make_interior_constraint()},
            optimizer=ppsci.optimizer.LBFGS()(model),
            cfg=cfg,
        )

    # CUDA Graph + non-capturable aggregator
    cfg = _make_solver_cfg(str(tmp_path))
    cfg.cuda_graph = True
    cfg.use_amp = False
    with pytest.raises(ValueError, match="CUDA Graph supports only Sum, NTK, GradNorm"):
        ppsci.solver.Solver(
            model,
            {"EQ": _make_interior_constraint()},
            optimizer=_make_optimizer(model),
            loss_aggregator=ppsci.loss.mtl.AGDA(model),
            cfg=cfg,
        )


class _DummyAggregator(ppsci.loss.mtl.LossAggregator):
    def __call__(self, losses, step=0):
        return sum(losses.values())


@pytest.mark.parametrize(
    "aggregator_factory",
    [
        lambda m: ppsci.loss.mtl.AGDA(m),
        lambda m: ppsci.loss.mtl.PCGrad(m),
        lambda m: ppsci.loss.mtl.Relobralo(num_losses=1),
        lambda m: _DummyAggregator(m),
    ],
)
def test_solver_cuda_graph_rejects_unsupported_aggregators(
    tmp_path, aggregator_factory
):
    """Only Sum, NTK, and GradNorm are supported under CUDA Graph."""
    model = _make_model()
    cfg = _make_solver_cfg(str(tmp_path))
    cfg.cuda_graph = True
    cfg.use_amp = False
    with pytest.raises(ValueError, match="CUDA Graph supports only Sum, NTK, GradNorm"):
        ppsci.solver.Solver(
            model,
            {"EQ": _make_interior_constraint()},
            optimizer=_make_optimizer(model),
            loss_aggregator=aggregator_factory(model),
            cfg=cfg,
        )


@pytest.mark.parametrize(
    "aggregator_factory,expected_cls",
    [
        (lambda m: ppsci.loss.mtl.Sum(), ppsci.loss.mtl.Sum),
        (lambda m: ppsci.loss.mtl.NTK(m, num_losses=1), ppsci.loss.mtl.NTK),
        (lambda m: ppsci.loss.mtl.GradNorm(m, num_losses=1), ppsci.loss.mtl.GradNorm),
    ],
)
def test_solver_cuda_graph_accepts_supported_aggregators(
    tmp_path, aggregator_factory, expected_cls
):
    model = _make_model()
    cfg = _make_solver_cfg(str(tmp_path))
    cfg.cuda_graph = True
    cfg.use_amp = False
    solver = ppsci.solver.Solver(
        model,
        {"EQ": _make_interior_constraint()},
        optimizer=_make_optimizer(model),
        loss_aggregator=aggregator_factory(model),
        cfg=cfg,
    )
    assert isinstance(solver.loss_aggregator, expected_cls)


def test_solver_loads_pretrained_model_path(tmp_path, device):
    from ppsci.utils import save_load

    source = _make_model()
    save_load.save_checkpoint(
        source, _make_optimizer(source), output_dir=str(tmp_path), prefix="pre"
    )
    solver = ppsci.solver.Solver(
        _make_model(),
        output_dir=str(tmp_path),
        pretrained_model_path=str(tmp_path / "checkpoints" / "pre"),
        device=device,
    )
    assert solver.pretrained_model_path is not None


def test_solver_predict_world_size_padding_tensor_and_invalid(
    tmp_path, monkeypatch, device
):
    """world_size>1 pads tensor inputs and rejects unsupported data types."""
    model = _make_model()
    solver = ppsci.solver.Solver(model, output_dir=str(tmp_path), device=device)
    solver.world_size = 3
    solver.rank = 0
    monkeypatch.setattr(solver, "no_sync_context_manager", lambda *a: nullcontext())
    monkeypatch.setattr(
        "ppsci.utils.misc.all_gather",
        lambda value: paddle.concat([value, value, value]),
    )

    rng = np.random.default_rng(0)
    tensor_input = {
        "x": paddle.to_tensor(rng.random((4, 1), dtype="float32")),
        "y": paddle.to_tensor(rng.random((4, 1), dtype="float32")),
    }
    out = solver.predict(tensor_input, batch_size=64, return_numpy=True)
    assert out["u"].shape[0] == 4

    # unsupported ndarray-like types are rejected during padding
    class _Weird:
        ndim = 2

        def __len__(self):
            return 2

    with pytest.raises(ValueError, match="Unsupported data type"):
        solver.predict({"x": _Weird(), "y": _Weird()}, batch_size=64)


def test_no_sync_accepts_dataparallel_and_model_list(tmp_path):
    """The DataParallel / ModelList branches of `no_sync_context_manager`."""
    solver = ppsci.solver.Solver(_make_model(), output_dir=str(tmp_path), device="cpu")

    # plain DataParallel branch
    dp = paddle.DataParallel(paddle.nn.Linear(2, 4))
    solver.model = dp
    with solver.no_sync_context_manager(True, dp):
        pass

    # ModelList<DataParallel> branch wraps every member's no_sync in an ExitStack
    inner = ppsci.arch.MLP(("x", "y"), ("u",), 2, 8)
    inner_dp = paddle.DataParallel(inner)
    # DataParallel does not forward these attributes; ModelList reads them.
    inner_dp.input_keys = inner.input_keys
    inner_dp.output_keys = inner.output_keys
    ml = ppsci.arch.ModelList([inner_dp])
    solver.model = ml
    with solver.no_sync_context_manager(True, ml):
        pass

    # a plain (non-DataParallel) arch inside ModelList is rejected
    plain = ppsci.arch.MLP(("x",), ("u",), 1, 4)
    solver.model = ppsci.arch.ModelList([plain])
    with pytest.raises(TypeError, match="no_sync interface is only for model"):
        with solver.no_sync_context_manager(True, solver.model):
            pass


def test_solver_nvtx_flag_starts_profiler(tmp_path, monkeypatch, device):
    model = _make_model()
    solver = ppsci.solver.Solver(
        model,
        {"EQ": _make_interior_constraint()},
        output_dir=str(tmp_path),
        optimizer=_make_optimizer(model),
        epochs=1,
        iters_per_epoch=1,
        log_freq=100,
        device=device,
    )
    started = []
    monkeypatch.setattr(solver, "nvtx_flag", True)
    monkeypatch.setattr(
        paddle.framework.core, "nvprof_start", lambda: started.append("start")
    )
    monkeypatch.setattr(
        paddle.framework.core, "nvprof_enable_record_event", lambda: None
    )
    solver.train()
    assert started == ["start"]


@pytest.mark.parametrize("iters_per_epoch", [1, 5])
def test_solver_profiler_flag_writes_stage_trace(
    tmp_path, monkeypatch, device, iters_per_epoch
):
    """PROFILER=1 records the first epoch, exports one trace, and finishes training."""
    monkeypatch.setenv("PROFILER", "1")
    model = _make_model()
    solver = ppsci.solver.Solver(
        model,
        {"EQ": _make_interior_constraint(iters_per_epoch=iters_per_epoch)},
        output_dir=str(tmp_path),
        optimizer=_make_optimizer(model),
        epochs=2,
        iters_per_epoch=iters_per_epoch,
        log_freq=100,
        device=device,
    )
    solver.train()

    assert solver.global_step == 2 * iters_per_epoch
    assert solver._profiler is None
    assert not solver.forward_helper.profiler_flag
    trace_files = list((tmp_path / "profiler_log").glob("*.paddle_trace.json"))
    assert len(trace_files) == 1
    trace = json.loads(trace_files[0].read_text())
    events = [e for e in trace["traceEvents"] if e and e.get("ph") == "X"]
    stage_names = {
        e["name"].split("[")[0] for e in events if e.get("cat") == "PythonUserDefined"
    }
    assert {
        "Training iteration",
        "Data load",
        "Loss computation",
        "Constraint EQ",
        "Loss aggregator",
        "Loss backward",
        "Optimizer update",
    } <= stage_names


def test_lbfgs_epoch_func_steps_iter_scheduler_and_allreduces(
    tmp_path, monkeypatch, device
):
    """LBFGS path covers the online-scheduler step and DDP all-reduce call."""
    from ppsci.solver import train as train_module

    model = _make_model()
    scheduler = ppsci.optimizer.lr_scheduler.Step(
        epochs=1,
        iters_per_epoch=2,
        learning_rate=1.0,
        step_size=1,
        gamma=0.5,
        by_epoch=False,
    )()
    optimizer = ppsci.optimizer.LBFGS(max_iter=1)(model)
    solver = ppsci.solver.Solver(
        model,
        {"EQ": _make_interior_constraint()},
        output_dir=str(tmp_path),
        optimizer=optimizer,
        epochs=1,
        iters_per_epoch=2,
        log_freq=100,
        device=device,
    )

    solver.max_steps = solver.iters_per_epoch
    calls = []
    monkeypatch.setattr(solver, "world_size", 2)
    monkeypatch.setattr(solver, "no_sync_context_manager", lambda *a: nullcontext())
    monkeypatch.setattr(
        train_module.hpu,
        "fused_allreduce_gradients",
        lambda params, group: calls.append("allreduce"),
    )
    # keep the scheduler's by_epoch flag false so the per-step branch runs
    solver.lr_scheduler = scheduler

    train_module.train_LBFGS_epoch_func(solver, 1, 100)

    assert calls  # all-reduce happened at least once
    assert scheduler.get_lr() < 1.0


def test_solver_train_with_plain_paddle_scheduler(tmp_path, device):
    """A raw `paddle.optimizer.lr` scheduler has no `by_epoch` attribute.

    Regression test: the training loop used to read `lr_scheduler.by_epoch`
    unconditionally and raised AttributeError for un-wrapped schedulers.
    """
    model = _make_model()
    scheduler = paddle.optimizer.lr.StepDecay(
        learning_rate=1e-2, step_size=2, gamma=0.5
    )
    optimizer = ppsci.optimizer.Adam(scheduler)(model)
    solver = ppsci.solver.Solver(
        model,
        {"EQ": _make_interior_constraint()},
        output_dir=str(tmp_path),
        optimizer=optimizer,
        epochs=2,
        iters_per_epoch=2,
        log_freq=100,
        device=device,
    )

    solver.train()

    assert solver.global_step == 4
    # stepped once per iteration (treated as iter-based)
    assert scheduler.get_lr() < 1e-2


def test_compute_batch_size_branches():
    """Shape, `__len__` fallback, and the unsupported-type error."""
    from ppsci.solver.train import _compute_batch_size

    # shape-based (the normal tensor path)
    assert _compute_batch_size({"x": paddle.zeros([5, 2])}) == 5

    # sequence without `.shape`
    assert _compute_batch_size({"x": [1, 2, 3]}) == 3

    # neither shape nor len
    with pytest.raises(ValueError, match="Unsupported type"):
        _compute_batch_size({"x": 42})


def test_solver_train_cpu_and_latest_checkpoint(tmp_path):
    model = _make_model()
    optimizer = _make_optimizer(model)
    constraint = _make_interior_constraint()
    solver = ppsci.solver.Solver(
        model,
        {"EQ": constraint},
        output_dir=str(tmp_path),
        optimizer=optimizer,
        epochs=1,
        iters_per_epoch=2,
        log_freq=100,
        device="cpu",
    )

    before = {
        name: param.detach().numpy().copy() for name, param in model.named_parameters()
    }

    solver.train()

    assert solver.global_step == 2
    assert solver.max_steps == 2

    params_changed = any(
        not np.allclose(before[name], param.detach().numpy())
        for name, param in model.named_parameters()
    )
    assert params_changed

    ckpt_dir = tmp_path / "checkpoints"
    for suffix in (".pdparams", ".pdopt", ".pdstates"):
        assert (ckpt_dir / f"latest{suffix}").is_file()

    states = paddle.load(str(ckpt_dir / "latest.pdstates"))
    assert states["epoch"] == 1
    # No validator is used during plain training, so the metric stays infinite.
    assert math.isinf(states["metric"])


def _make_solver_cfg(output_dir, *, save_latest=None, epochs=1, device="cpu"):
    """Build a minimal DictConfig accepted by `Solver._parse_params_from_cfg`."""
    from omegaconf import OmegaConf

    from ppsci.utils.config import EvalConfig
    from ppsci.utils.config import InferConfig
    from ppsci.utils.config import SolverConfig
    from ppsci.utils.config import TrainConfig

    train_kwargs = {
        "epochs": epochs,
        "iters_per_epoch": 1,
        "ema": {"use_ema": False},
        "swa": {"use_swa": False},
    }
    if save_latest is not None:
        train_kwargs["save_latest"] = save_latest
    full = SolverConfig(
        mode="train",
        output_dir=output_dir,
        log_freq=100,
        device=device,
        TRAIN=TrainConfig(**train_kwargs),
        EVAL=EvalConfig(),
        INFER=InferConfig(),
    )
    return OmegaConf.create(full.model_dump())


def test_solver_skips_latest_checkpoint_when_disabled(tmp_path, device):
    """`TRAIN.save_latest=false` must not touch the disk at the end of an epoch."""
    model = _make_model()
    cfg = _make_solver_cfg(str(tmp_path), save_latest=False, epochs=2, device=device)
    solver = ppsci.solver.Solver(
        model,
        {"EQ": _make_interior_constraint()},
        optimizer=_make_optimizer(model),
        cfg=cfg,
    )

    solver.train()

    assert solver.save_latest is False
    assert solver.global_step == 2
    ckpt_dir = tmp_path / "checkpoints"
    assert not ckpt_dir.exists() or not any(ckpt_dir.iterdir())


def test_solver_saves_latest_checkpoint_by_default(tmp_path, device):
    model = _make_model()
    cfg = _make_solver_cfg(str(tmp_path), device=device)
    solver = ppsci.solver.Solver(
        model,
        {"EQ": _make_interior_constraint()},
        optimizer=_make_optimizer(model),
        cfg=cfg,
    )

    solver.train()

    assert solver.save_latest is True
    assert (tmp_path / "checkpoints" / "latest.pdparams").is_file()


def test_solver_save_latest_defaults_to_true_without_cfg(tmp_path):
    """Without `cfg`, `save_latest` is on and is not a constructor argument."""
    model = _make_model()
    solver = ppsci.solver.Solver(
        model,
        {"EQ": _make_interior_constraint()},
        output_dir=str(tmp_path),
        optimizer=_make_optimizer(model),
        epochs=1,
        iters_per_epoch=1,
        log_freq=100,
        device="cpu",
    )
    assert solver.save_latest is True

    with pytest.raises(TypeError):
        ppsci.solver.Solver(model, device="cpu", save_latest=False)


def test_solver_find_unused_parameters_from_cfg(tmp_path):
    """`find_unused_parameters` defaults to False and is only configurable via `cfg.TRAIN`."""
    model = _make_model()
    solver_default = ppsci.solver.Solver(model, output_dir=str(tmp_path), device="cpu")
    assert solver_default.find_unused_parameters is False

    with pytest.raises(TypeError):
        ppsci.solver.Solver(model, device="cpu", find_unused_parameters=True)

    cfg = _make_solver_cfg(str(tmp_path), device="cpu")
    assert cfg.TRAIN.find_unused_parameters is False
    solver_cfg_default = ppsci.solver.Solver(model, cfg=cfg)
    assert solver_cfg_default.find_unused_parameters is False

    cfg.TRAIN.find_unused_parameters = True
    solver_cfg = ppsci.solver.Solver(model, cfg=cfg)
    assert solver_cfg.find_unused_parameters is True


@pytest.mark.parametrize("agg_cls", [ppsci.loss.mtl.GradNorm, ppsci.loss.mtl.NTK])
def test_solver_rejects_grad_norm_and_ntk_with_to_static(tmp_path, agg_cls):
    model = _make_model()
    optimizer = _make_optimizer(model)
    constraint = _make_interior_constraint()

    with pytest.raises(
        NotImplementedError,
        match=rf"mtl\.{agg_cls.__name__} is currently incompatible with to_static=True/PIR",
    ):
        ppsci.solver.Solver(
            model,
            {"EQ": constraint},
            output_dir=str(tmp_path),
            optimizer=optimizer,
            device="cpu",
            to_static=True,
            loss_aggregator=agg_cls(model, num_losses=1),
        )


@pytest.mark.parametrize("max_iter", [1, 5])
def test_lbfgs_training_stops_early_after_convergence(tmp_path, max_iter):
    """A step that spends no inner L-BFGS iteration means convergence.

    `tolerance_grad` is set large enough that the very first optimality check
    passes, so `optimizer.step` returns without updating parameters. The outer
    loop must then stop early instead of running the full `epochs *
    iters_per_epoch` budget. `max_iter > 1` covers the inner iteration budget
    not being the limiting factor.
    """
    model = _make_model()
    optimizer = ppsci.optimizer.LBFGS(max_iter=max_iter, tolerance_grad=1e9)(model)
    constraint = _make_interior_constraint(iters_per_epoch=1, batch_size=8)
    solver = ppsci.solver.Solver(
        model,
        {"EQ": constraint},
        output_dir=str(tmp_path),
        optimizer=optimizer,
        epochs=5,
        iters_per_epoch=4,
        log_freq=100,
        device="cpu",
    )

    before = {
        name: param.detach().numpy().copy() for name, param in model.named_parameters()
    }
    solver.train()

    # the first outer iteration already detects convergence and stops training
    assert solver.global_step == 1
    assert solver.global_step < solver.max_steps
    # converged before any parameter update
    for name, param in model.named_parameters():
        np.testing.assert_array_equal(param.detach().numpy(), before[name])


@pytest.mark.parametrize("optimizer_name", ["Adam", "LBFGS"])
@pytest.mark.parametrize("world_size", [1, 2])
def test_single_batch_loader_restart_gc_policy(
    tmp_path, monkeypatch, optimizer_name, world_size
):
    """Skip full GC on one device, but preserve PR #1251's distributed order.

    The restart now lives in `InfiniteLoaderWrapper`, so only the distributed
    check and `misc.Synchronized` need mocking. Collectives are mocked: this
    tests the restart policy, not the original multi-GPU allocator failure.
    """
    model = _make_model()
    optimizer = getattr(ppsci.optimizer, optimizer_name)(1e-3)(model)
    constraint = _make_interior_constraint()
    solver = ppsci.solver.Solver(
        model,
        {"EQ": constraint},
        output_dir=str(tmp_path),
        optimizer=optimizer,
        epochs=1,
        iters_per_epoch=3,
        device="cpu",
    )
    from ppsci.data import dataloader as dataloader_module
    from ppsci.solver import train

    events = []

    class Synchronized:
        def __init__(self, enabled):
            self.enabled = enabled

        def __enter__(self):
            if self.enabled:
                events.append("barrier")

        def __exit__(self, *args):
            if self.enabled:
                events.append("barrier")

    def _make_dist(world_size):
        return SimpleNamespace(
            is_initialized=lambda: world_size > 1,
            get_world_size=lambda: world_size,
        )

    monkeypatch.setattr(dataloader_module, "dist", _make_dist(world_size))
    monkeypatch.setattr(dataloader_module.misc, "Synchronized", Synchronized)
    monkeypatch.setattr(dataloader_module.gc, "collect", lambda: events.append("gc"))
    monkeypatch.setattr(solver, "no_sync_context_manager", lambda *args: nullcontext())
    monkeypatch.setattr(train.hpu, "fused_allreduce_gradients", lambda *args: None)
    solver.max_steps = solver.iters_per_epoch
    train_fn = (
        train.train_LBFGS_epoch_func
        if optimizer_name == "LBFGS"
        else train.train_epoch_func
    )
    train_fn(solver, 1, 100)

    assert solver.global_step == 3
    # The iterable interior constraint yields one batch per epoch, so the
    # wrapper restarts twice over three steps: synchronized + collected on the
    # distributed path, a plain silent restart on one device.
    assert events == (["barrier", "gc", "barrier"] * 2 if world_size > 1 else [])


def test_infinite_dataloader_restarts_and_syncs(monkeypatch):
    """The wrapper must restart on exhaustion and only sync when distributed."""
    from ppsci.data import dataloader as dataloader_module

    events = []

    class Synchronized:
        def __init__(self, enabled):
            self.enabled = enabled

        def __enter__(self):
            if self.enabled:
                events.append("barrier")

        def __exit__(self, *args):
            if self.enabled:
                events.append("barrier")

    monkeypatch.setattr(dataloader_module.misc, "Synchronized", Synchronized)
    monkeypatch.setattr(dataloader_module.gc, "collect", lambda: events.append("gc"))

    class FiniteLoader:
        dataset = None

        def __init__(self):
            self.restarts = 0

        def __iter__(self):
            self.restarts += 1
            return iter([1, 2])

        def __len__(self):
            return 2

    # single device: restart, but no barrier and no process-wide GC
    loader = dataloader_module.InfiniteLoaderWrapper(FiniteLoader())
    it = iter(loader)
    assert [next(it) for _ in range(5)] == [1, 2, 1, 2, 1]
    assert loader.dataloader.restarts == 3
    assert events == []

    # distributed: restart goes through barrier -> gc -> barrier
    loader = dataloader_module.InfiniteLoaderWrapper(FiniteLoader())
    monkeypatch.setattr(
        dataloader_module,
        "dist",
        SimpleNamespace(is_initialized=lambda: True, get_world_size=lambda: 2),
    )
    it = iter(loader)
    assert [next(it) for _ in range(3)] == [1, 2, 1]
    assert events == ["barrier", "gc", "barrier"]


def test_infinite_dataloader_rejects_empty_loader(monkeypatch):
    """Never spin forever when the wrapped loader yields nothing."""
    from ppsci.data import dataloader as dataloader_module

    monkeypatch.setattr(
        dataloader_module.misc, "Synchronized", lambda enabled: nullcontext()
    )

    class EmptyLoader:
        dataset = None

        def __iter__(self):
            return iter(())

        def __len__(self):
            return 0

    loader = dataloader_module.InfiniteLoaderWrapper(EmptyLoader())
    with pytest.raises(RuntimeError, match="yielded no batch"):
        next(iter(loader))


def test_solver_predict_batch_modes_and_eval_mode_restore(tmp_path, device):
    model = _make_model()
    solver = ppsci.solver.Solver(model, output_dir=str(tmp_path), device=device)

    rng = np.random.default_rng(0)
    input_dict = {
        "x": rng.random((100, 1), dtype="float32"),
        "y": rng.random((100, 1), dtype="float32"),
    }

    model.train()
    out_full = solver.predict(input_dict, batch_size=None)
    assert model.training is True

    out_batched = solver.predict(input_dict, batch_size=64)
    assert model.training is True

    assert tuple(out_full["u"].shape) == (100, 1)
    assert tuple(out_batched["u"].shape) == (100, 1)
    np.testing.assert_allclose(
        out_full["u"].numpy(),
        out_batched["u"].numpy(),
        rtol=1e-6,
        atol=1e-6,
    )

    out_numpy = solver.predict(input_dict, batch_size=64, return_numpy=True)
    assert model.training is True
    assert isinstance(out_numpy["u"], np.ndarray)
    np.testing.assert_allclose(
        out_numpy["u"], out_batched["u"].numpy(), rtol=1e-6, atol=1e-6
    )


def test_solver_predict_with_expr_dict(tmp_path, device):
    model = _make_model()
    solver = ppsci.solver.Solver(model, output_dir=str(tmp_path), device=device)

    rng = np.random.default_rng(0)
    input_dict = {
        "x": rng.random((100, 1), dtype="float32"),
        "y": rng.random((100, 1), dtype="float32"),
    }

    output_dict = solver.predict(
        input_dict,
        expr_dict={"u2": lambda out: out["u"] * 2},
        batch_size=64,
    )

    assert set(output_dict) == {"u", "u2"}
    assert tuple(output_dict["u2"].shape) == (100, 1)
    np.testing.assert_allclose(
        output_dict["u2"].numpy(),
        output_dict["u"].numpy() * 2,
        rtol=1e-6,
        atol=1e-6,
    )


def test_solver_eval_with_supervised_validator(tmp_path, device):
    model = _make_model()
    validator = _make_supervised_validator()
    solver = ppsci.solver.Solver(
        model,
        validator={"sup": validator},
        output_dir=str(tmp_path),
        device=device,
    )

    model.train()
    cur_metric, metric_group = solver.eval()

    assert isinstance(cur_metric, float)
    assert math.isfinite(cur_metric)
    assert set(metric_group) == {"MSE"}
    assert set(metric_group["MSE"]) == {"u"}
    assert metric_group["MSE"]["u"] == pytest.approx(cur_metric, abs=0.0)
    # `eval` is decorated to restore the previous training state.
    assert model.training is True


@contextmanager
def _capture_ppsci_log(log_file):
    ppsci_logger = logging.getLogger("ppsci")
    previous_handlers = ppsci_logger.handlers[:]
    previous_level = ppsci_logger.level
    previous_propagate = ppsci_logger.propagate
    previous_logger = ppsci.utils.logger._logger
    try:
        ppsci.utils.logger.init_logger(log_file=str(log_file))
        yield log_file
    finally:
        for handler in ppsci_logger.handlers:
            if handler not in previous_handlers:
                handler.close()
        ppsci_logger.handlers = previous_handlers
        ppsci_logger.setLevel(previous_level)
        ppsci_logger.propagate = previous_propagate
        ppsci.utils.logger._logger = previous_logger


@pytest.mark.parametrize("compute_metric_by_batch", [False, True])
def test_solver_eval_logs_metrics_in_scientific_notation(
    tmp_path, compute_metric_by_batch
):
    """Eval logs format loss and metrics with `.4e` so tiny values stay visible."""
    model = _make_model()
    with paddle.no_grad():
        for param in model.parameters():
            param.zero_()

    num_samples = 12
    input_data = {
        "x": np.zeros((num_samples, 1), dtype="float32"),
        "y": np.zeros((num_samples, 1), dtype="float32"),
    }
    label_data = {"u": np.full((num_samples, 1), 1.5e-3, dtype="float32")}
    dataset = ppsci.data.dataset.NamedArrayDataset(input_data, label_data)
    validator = ppsci.validate.SupervisedValidator(
        {
            "dataset": dataset,
            "batch_size": 8,
            "sampler": {
                "name": "BatchSampler",
                "drop_last": False,
                "shuffle": False,
            },
        },
        ppsci.loss.MSELoss("mean"),
        {"u": lambda out: out["u"]},
        metric={"MSE": ppsci.metric.MSE(keep_batch=compute_metric_by_batch)},
        name="sup",
    )
    solver = ppsci.solver.Solver(
        model,
        validator={"sup": validator},
        output_dir=str(tmp_path),
        epochs=1,
        log_freq=1,
        compute_metric_by_batch=compute_metric_by_batch,
        device="cpu",
    )

    with _capture_ppsci_log(tmp_path / "eval.log") as log_file:
        cur_metric, _ = solver.eval(epoch_id=1)

    expected = f"{cur_metric:.4e}"
    assert expected == "2.2500e-06"

    lines = log_file.read_text().splitlines()
    iter_lines = [line for line in lines if "[Eval][Epoch 1/1][Iter " in line]
    avg_lines = [line for line in lines if "[Eval][Epoch 1][Avg] " in line]

    assert len(iter_lines) == 2
    for line in iter_lines:
        assert f"sup/loss: {expected}" in line
        assert re.search(r"batch_cost: \d+\.\d{5}s", line)
    assert len(avg_lines) == 1
    assert f"sup/loss: {expected}, sup/MSE.u: {expected}" in avg_lines[0]


def test_solver_train_logs_stay_fixed_point_while_eval_uses_scientific_notation(
    tmp_path,
):
    """Only eval logging uses `.4e`; train logging keeps `.5f`."""
    model = _make_model()
    validator = _make_supervised_validator(num_samples=8)
    solver = ppsci.solver.Solver(
        model,
        {"EQ": _make_interior_constraint(iters_per_epoch=1, batch_size=8)},
        output_dir=str(tmp_path),
        optimizer=_make_optimizer(model),
        validator={"sup": validator},
        epochs=1,
        iters_per_epoch=1,
        eval_during_train=True,
        eval_freq=1,
        log_freq=1,
        device="cpu",
    )

    with _capture_ppsci_log(tmp_path / "train.log") as log_file:
        solver.train()

    lines = log_file.read_text().splitlines()
    train_lines = [line for line in lines if "[Train][Epoch 1/1][Iter 1/1] " in line]
    eval_iter_lines = [line for line in lines if "[Eval][Epoch 1/1][Iter 1/1] " in line]
    eval_avg_lines = [line for line in lines if "[Eval][Epoch 1][Avg] " in line]

    assert len(train_lines) == 1
    assert re.search(
        r"lr: \d+\.\d{5}, loss: \d+\.\d{5}, EQ: \d+\.\d{5}", train_lines[0]
    )
    assert len(eval_iter_lines) == 1
    assert re.search(r"sup/loss: \d\.\d{4}e[+-]\d{2}", eval_iter_lines[0])
    assert len(eval_avg_lines) == 1
    assert re.search(
        r"sup/loss: \d\.\d{4}e[+-]\d{2}, sup/MSE\.u: \d\.\d{4}e[+-]\d{2}",
        eval_avg_lines[0],
    )


def test_solver_rejects_metric_keep_batch_mismatch(tmp_path):
    model = _make_model()
    # Default `compute_metric_by_batch` is False, so `keep_batch=True` is invalid.
    validator = _make_supervised_validator(keep_batch=True)

    with pytest.raises(ValueError, match="keep_batch"):
        ppsci.solver.Solver(
            model,
            validator={"sup": validator},
            output_dir=str(tmp_path),
            device="cpu",
        )


def test_solver_resume_restores_best_metric_and_epoch(tmp_path, device):
    output_dir = str(tmp_path)

    # Create an initial checkpoint at epoch 7 with a finite best metric.
    source_model = _make_model()
    source_optimizer = _make_optimizer(source_model)
    save_load.save_checkpoint(
        source_model,
        source_optimizer,
        {"metric": 0.123, "epoch": 7},
        output_dir=output_dir,
        prefix="resume",
    )
    expected_state = {
        name: param.detach().numpy().copy()
        for name, param in source_model.named_parameters()
    }

    model = _make_model()
    optimizer = _make_optimizer(model)
    constraint = _make_interior_constraint(iters_per_epoch=1, batch_size=8)
    solver = ppsci.solver.Solver(
        model,
        {"EQ": constraint},
        output_dir=output_dir,
        optimizer=optimizer,
        epochs=8,
        iters_per_epoch=1,
        log_freq=100,
        device=device,
        checkpoint_path=str(tmp_path / "checkpoints" / "resume"),
    )

    assert solver.best_metric == {"metric": 0.123, "epoch": 7}
    for name, param in model.named_parameters():
        np.testing.assert_allclose(
            param.detach().numpy(), expected_state[name], rtol=1e-6, atol=1e-6
        )

    # Training resumes at epoch 8 and runs exactly one iteration.
    solver.train()
    assert solver.global_step == 8
    assert solver.max_steps == 8

    states = paddle.load(str(tmp_path / "checkpoints" / "latest.pdstates"))
    assert states["epoch"] == 8


def test_solver_resume_restores_data_sequence(tmp_path, device):
    """A resumed run reads the same batches as an uninterrupted one.

    Each run happens in its own process: Paddle names layers globally per
    process, and loading optimizer state across differently named models in
    one process is not supported.
    """
    script = tmp_path / "run.py"
    script.write_text(
        """
import sys

import numpy as np

import paddle

paddle.device.set_device(sys.argv[4] if len(sys.argv) > 4 else "cpu")

import ppsci


def make_constraint(seen):
    rng = np.random.default_rng(0)
    dataset = ppsci.data.dataset.NamedArrayDataset(
        {"x": rng.random((24, 1), dtype="float32")},
        {"u": rng.random((24, 1), dtype="float32")},
    )
    original_getitem = dataset.__getitem__

    def record(idx):
        seen.extend(np.asarray(idx).ravel().tolist())
        return original_getitem(idx)

    dataset.__getitem__ = record
    return ppsci.constraint.SupervisedConstraint(
        {
            "dataset": dataset,
            "batch_size": 4,
            "num_workers": 0,
            "sampler": {
                "name": "DistributedBatchSampler",
                "shuffle": True,
                "drop_last": False,
                "seed": 0,
            },
        },
        ppsci.loss.MSELoss("mean"),
        {"u": lambda out: out["u"]},
        name="sup",
    )


def main(mode, output_dir, seen_path, device="cpu"):
    seen = []
    model = ppsci.arch.MLP(("x",), ("u",), 2, 8)
    solver = ppsci.solver.Solver(
        model,
        {"sup": make_constraint(seen)},
        output_dir=output_dir,
        optimizer=ppsci.optimizer.Adam(1e-3)(model),
        epochs=1 if mode == "part" else 2,
        iters_per_epoch=-1,
        log_freq=100,
        device=device,
        checkpoint_path=(
            output_dir + "/checkpoints/latest" if mode == "resume" else None
        ),
    )
    if mode == "resume":
        np.random.seed(1234)  # unrelated draws, like a new process
    solver.train()
    np.save(seen_path, np.array(seen))


if __name__ == "__main__":
    main(*sys.argv[1:])
        """
    )

    def run(mode, output_dir, seen_path):
        proc = subprocess.run(
            [sys.executable, str(script), mode, output_dir, seen_path, device],
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
        return np.load(seen_path).tolist()

    full = run("full", str(tmp_path / "full"), str(tmp_path / "full.npy"))
    run("part", str(tmp_path / "part"), str(tmp_path / "part.npy"))
    resumed = run("resume", str(tmp_path / "part"), str(tmp_path / "resumed.npy"))

    per_epoch = len(full) // 2
    assert resumed == full[per_epoch:]


def test_solver_resume_without_data_state_keeps_training(tmp_path, device):
    """Older checkpoints have no data state; resume must still work."""
    source_model = _make_model()
    save_load.save_checkpoint(
        source_model,
        _make_optimizer(source_model),
        {"metric": 0.5, "epoch": 1},
        output_dir=str(tmp_path),
        prefix="old",
    )

    model = _make_model()
    solver = ppsci.solver.Solver(
        model,
        {"EQ": _make_interior_constraint()},
        output_dir=str(tmp_path),
        optimizer=_make_optimizer(model),
        epochs=2,
        iters_per_epoch=1,
        log_freq=100,
        device=device,
        checkpoint_path=str(tmp_path / "checkpoints" / "old"),
    )

    solver.train()

    assert solver.global_step == 2


def test_solver_export_restores_static_mode_on_failure(tmp_path, monkeypatch):
    model = _make_model()
    solver = ppsci.solver.Solver(model, device="cpu")

    calls = []
    monkeypatch.setattr(paddle.jit, "enable_to_static", lambda flag: calls.append(flag))
    monkeypatch.setattr(paddle.jit, "to_static", lambda *args, **kwargs: model)

    def _fail(*args, **kwargs):
        raise RuntimeError("save failed")

    monkeypatch.setattr(paddle.jit, "save", _fail)

    input_spec = [
        {
            key: paddle.static.InputSpec([None, 1], "float32", name=key)
            for key in model.input_keys
        }
    ]
    with pytest.raises(RuntimeError, match="save failed"):
        solver.export(input_spec, str(tmp_path / "inference" / "model"))

    # Even if jit.save raises, enable_to_static(False) must still run.
    assert calls == [True, False]


def test_solver_to_static_with_symbolic_equation(tmp_path):
    core = paddle.framework.core
    if not (
        hasattr(core, "_set_prim_all_enabled") and hasattr(core, "_is_all_prim_enabled")
    ):
        pytest.skip("primitive op decomposition API is unavailable")

    prev_prim = core._is_all_prim_enabled()
    try:
        model = _make_model()
        optimizer = _make_optimizer(model)
        equation = ppsci.equation.Laplace(2)
        geom = ppsci.geometry.Rectangle((0, 0), (1, 1))
        constraint = ppsci.constraint.InteriorConstraint(
            equation.equations,
            {"laplace": 0},
            geom,
            {
                "dataset": "IterableNamedArrayDataset",
                "iters_per_epoch": 1,
                "batch_size": 8,
            },
            ppsci.loss.MSELoss("mean"),
            name="LAP",
        )
        solver = ppsci.solver.Solver(
            model,
            {"LAP": constraint},
            output_dir=str(tmp_path),
            optimizer=optimizer,
            epochs=1,
            iters_per_epoch=1,
            log_freq=1,
            device="cpu",
            equation={"laplace": equation},
            to_static=True,
        )

        solver.train()
        assert solver.global_step == 1
        assert core._is_all_prim_enabled()
    finally:
        core._set_prim_all_enabled(prev_prim)
        if hasattr(core, "set_prim_eager_enabled"):
            core.set_prim_eager_enabled(prev_prim)
        paddle.jit.enable_to_static(False)


def test_eval_by_batch_multi_batch_and_multi_validator(tmp_path):
    """_eval_by_batch must accumulate across batches and keep multi-validator metrics intact."""

    class _ZeroModel(paddle.nn.Layer):
        def __init__(self):
            super().__init__()
            self.input_keys = ("x",)
            self.output_keys = ("u",)
            self.p = self.create_parameter([1])

        def forward(self, x):
            return {"u": paddle.zeros_like(x["x"])}

    def _sup_val(labels, name, metric_key):
        return ppsci.validate.SupervisedValidator(
            {
                "dataset": {
                    "name": "NamedArrayDataset",
                    "input": {"x": np.zeros((4, 1), dtype="float32")},
                    "label": {"u": np.asarray(labels, dtype="float32").reshape(4, 1)},
                },
                "batch_size": 2,
                "sampler": {
                    "name": "BatchSampler",
                    "drop_last": False,
                    "shuffle": False,
                },
            },
            ppsci.loss.MSELoss("mean"),
            {"u": lambda out: out["u"]},
            metric={metric_key: ppsci.metric.MSE(keep_batch=True)},
            name=name,
        )

    # Batch 1 squared errors: [1, 1]; Batch 2 squared errors: [9, 9] -> overall mean 5.0
    # (old bug reset metric dict per batch and only reported batch 2 = 9.0, and crashed on v2)
    v1 = _sup_val([1.0, 1.0, 3.0, 3.0], "v1", "MSE1")
    v2 = _sup_val([2.0, 2.0, 4.0, 4.0], "v2", "MSE2")
    solver = ppsci.solver.Solver(
        _ZeroModel(),
        output_dir=str(tmp_path),
        validator={"v1": v1, "v2": v2},
        compute_metric_by_batch=True,
        device="cpu",
    )
    target_metric, metric_group = solver.eval()
    assert metric_group["MSE1"]["u"] == pytest.approx(5.0, rel=1e-5)
    assert metric_group["MSE2"]["u"] == pytest.approx(10.0, rel=1e-5)
    assert target_metric == pytest.approx(5.0, rel=1e-5)


@pytest.mark.parametrize("agg_cls", [ppsci.loss.mtl.AGDA, ppsci.loss.mtl.PCGrad])
def test_solver_rejects_agda_and_pcgrad_with_update_freq_gt_1(agg_cls, tmp_path):
    model = _make_model()
    with pytest.raises(ValueError, match="update_freq"):
        ppsci.solver.Solver(
            model,
            {"EQ": _make_interior_constraint()},
            output_dir=str(tmp_path),
            optimizer=_make_optimizer(model),
            update_freq=2,
            loss_aggregator=agg_cls(model),
            device="cpu",
        )


@pytest.mark.parametrize("compute_by_batch", [False, True])
@pytest.mark.parametrize("metric_arg", [None, {}])
def test_solver_eval_with_none_and_empty_metrics(
    compute_by_batch, metric_arg, tmp_path
):
    val = ppsci.validate.SupervisedValidator(
        {
            "dataset": {
                "name": "NamedArrayDataset",
                "input": {
                    "x": np.zeros((4, 1), dtype="float32"),
                    "y": np.zeros((4, 1), dtype="float32"),
                },
                "label": {"u": np.zeros((4, 1), dtype="float32")},
            },
            "batch_size": 2,
            "sampler": {"name": "BatchSampler", "drop_last": False, "shuffle": False},
        },
        ppsci.loss.MSELoss("mean"),
        {"u": lambda out: out["u"]},
        metric=metric_arg,
        name="no_metric_val",
    )
    solver = ppsci.solver.Solver(
        _make_model(),
        output_dir=str(tmp_path),
        validator={"v": val},
        compute_metric_by_batch=compute_by_batch,
        device="cpu",
    )
    target_metric, metric_group = solver.eval()
    assert target_metric == float("inf")
    assert metric_group == {}


def test_solver_ema_clones_pretrained(tmp_path):
    # EMA must initialize from pretrained weights, not random init
    src_model = _make_model()
    with paddle.no_grad():
        for p in src_model.parameters():
            p.set_value(paddle.full_like(p, 0.25))
    pretrain_prefix = str(tmp_path / "pretrain")
    paddle.save(src_model.state_dict(), f"{pretrain_prefix}.pdparams")

    cfg = _make_solver_cfg(str(tmp_path), device="cpu")
    cfg.TRAIN.ema.use_ema = True
    cfg.TRAIN.ema.decay = 0.99
    cfg.TRAIN.pretrained_model_path = pretrain_prefix
    dst_model = _make_model()
    solver = ppsci.solver.Solver(
        dst_model,
        {"EQ": _make_interior_constraint()},
        optimizer=_make_optimizer(dst_model),
        cfg=cfg,
    )
    for name, param in dst_model.named_parameters():
        np.testing.assert_allclose(
            solver.ema_model.params_shadow[name].numpy(),
            param.numpy(),
            atol=1e-6,
        )
        np.testing.assert_allclose(
            solver.ema_model.params_shadow[name].numpy(), 0.25, atol=1e-6
        )


def test_solver_scheduler_list_steps_by_epoch_independently(tmp_path):
    model1 = _make_model()
    model2 = _make_model()
    sch_iter = ppsci.optimizer.lr_scheduler.Linear(2, 3, 1e-2, by_epoch=False)()
    sch_epoch = ppsci.optimizer.lr_scheduler.Linear(2, 3, 1e-2, by_epoch=True)()
    opt1 = ppsci.optimizer.Adam(sch_iter)(model1)
    opt2 = ppsci.optimizer.Adam(sch_epoch)(model2)
    solver = ppsci.solver.Solver(
        model1,
        {"EQ": _make_interior_constraint(iters_per_epoch=3)},
        output_dir=str(tmp_path),
        optimizer=ppsci.optimizer.OptimizerList((opt1, opt2)),
        epochs=2,
        iters_per_epoch=3,
        log_freq=10,
        device="cpu",
    )
    solver.train()
    # 2 epochs * 3 iters = 6 iter steps for sch_iter, 2 epoch steps for sch_epoch
    assert sch_iter.last_epoch == 6
    assert sch_epoch.last_epoch == 2


def test_solver_preserves_wandb_config_without_cfg(tmp_path):
    solver = ppsci.solver.Solver(
        _make_model(),
        output_dir=str(tmp_path),
        use_wandb=False,
        wandb_config={"project": "my-proj", "name": "run-1"},
        device="cpu",
    )
    assert solver.wandb_config == {"project": "my-proj", "name": "run-1"}


@pytest.mark.skipif(
    not (paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0),
    reason="CUDA is required for AMP O2 EMA solver test",
)
def test_solver_amp_o2_with_ema_keeps_fp32_master_shadow(tmp_path):
    with paddle.device.device_guard("gpu:0"):
        model = _make_model()
        cfg = _make_solver_cfg(str(tmp_path), epochs=2, device="gpu")
        cfg.use_amp = True
        cfg.amp_level = "O2"
        cfg.TRAIN.ema.use_ema = True
        cfg.TRAIN.ema.decay = 0.999
        cfg.TRAIN.ema.avg_freq = 1
        cfg.TRAIN.eval_during_train = True
        cfg.TRAIN.eval_freq = 1

        solver = ppsci.solver.Solver(
            model,
            {"EQ": _make_interior_constraint()},
            optimizer=_make_optimizer(model),
            validator={"sup": _make_supervised_validator()},
            cfg=cfg,
        )
        assert solver.ema_model.model is solver.model
        assert any(p.dtype == paddle.float16 for p in solver.model.parameters())
        for shadow in solver.ema_model.params_shadow.values():
            assert shadow.dtype == paddle.float32

        shadow_before = {
            k: v.numpy().copy() for k, v in solver.ema_model.params_shadow.items()
        }

        # Shift FP16 weight measurably and confirm EMA updates without FP16 stalling
        first_name, first_param = next(
            (n, p)
            for n, p in solver.model.named_parameters()
            if p.dtype == paddle.float16
        )
        with paddle.no_grad():
            first_param.set_value(first_param + paddle.full_like(first_param, 0.1))

        solver.train()

        assert solver.global_step == 2
        assert first_param.dtype == paddle.float16
        for shadow in solver.ema_model.params_shadow.values():
            assert shadow.dtype == paddle.float32
        assert (
            np.max(
                np.abs(
                    solver.ema_model.params_shadow[first_name].numpy()
                    - shadow_before[first_name]
                )
            )
            > 5e-5
        )
        for name, tensor in solver.ema_model.state_dict().items():
            if name != "n_avg":
                assert tensor.dtype == paddle.float32
        ema_ckpt = paddle.load(str(tmp_path / "checkpoints" / "latest_ema.pdparams"))
        for name, tensor in ema_ckpt.items():
            if name != "n_avg":
                assert tensor.dtype == paddle.float32


def test_no_grad_context_manager_does_not_leak_solver_and_allows_nesting(tmp_path):
    """no_grad_context_manager must not retain Solver via lru_cache or corrupt nesting."""
    import gc
    import weakref

    model = _make_model()
    solver = ppsci.solver.Solver(
        model,
        {"EQ": _make_interior_constraint()},
        output_dir=str(tmp_path / "no_grad_gc"),
        optimizer=_make_optimizer(model),
        epochs=1,
        iters_per_epoch=1,
        device="cpu",
    )
    assert paddle.is_grad_enabled() is True
    with solver.no_grad_context_manager(True):
        assert paddle.is_grad_enabled() is False
        with solver.no_grad_context_manager(True):
            assert paddle.is_grad_enabled() is False
        assert paddle.is_grad_enabled() is False
    assert paddle.is_grad_enabled() is True

    with solver.no_grad_context_manager(False):
        assert paddle.is_grad_enabled() is True

    ref = weakref.ref(solver)
    del solver
    gc.collect()
    assert ref() is None


def test_eval_by_dataset_unpermutes_iterable_and_rejects_ddp_nontensor(
    tmp_path, monkeypatch
):
    """solver.eval restores IterableNamedArrayDataset order and fails fast on DDP non-tensors."""
    model = _make_model()
    expected = np.arange(6, dtype="float32").reshape(6, 1)
    val_ds = ppsci.data.dataset.IterableNamedArrayDataset(
        {"x": expected.copy(), "y": np.zeros((6, 1), dtype="float32")},
        {"u": expected.copy()},
    )
    val_ds.world_size_ = 2
    val_ds.rank_ = 0

    observed = {}

    class _OrderCheckingMetric(ppsci.metric.Metric):
        def __init__(self):
            super().__init__(keep_batch=False)

        def forward(self, output_dict, label_dict):
            observed["u"] = output_dict["u"].numpy().copy()
            observed["label_u"] = label_dict["u"].numpy().copy()
            return {"u": paddle.mean((output_dict["u"] - label_dict["u"]) ** 2)}

    validator = ppsci.validate.SupervisedValidator(
        {"dataset": val_ds},
        ppsci.loss.FunctionalLoss(
            lambda out, lbl, w: {"u": paddle.mean((out["u"] - lbl["u"]) ** 2)}
        ),
        {"u": lambda out: out["x"]},
        metric={"order": _OrderCheckingMetric()},
        name="iter_val",
    )
    solver = ppsci.solver.Solver(
        model,
        validator={"iter_val": validator},
        output_dir=str(tmp_path / "eval_iterable_ddp"),
        device="cpu",
    )

    monkeypatch.setattr(solver, "world_size", 2)
    monkeypatch.setattr(
        ppsci.utils.misc,
        "all_gather",
        lambda tensor: paddle.concat([tensor, tensor + 1.0], axis=0),
    )

    target_metric, _ = solver.eval()
    assert target_metric == 0.0
    np.testing.assert_allclose(observed["u"], expected, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(observed["label_u"], expected, rtol=0.0, atol=0.0)

    # Single-rank passes non-tensor output through; DDP routes it to misc.all_gather and fails fast.
    meta_validator = ppsci.validate.SupervisedValidator(
        {"dataset": val_ds},
        ppsci.loss.FunctionalLoss(
            lambda out, lbl, w: {"u": paddle.mean((out["u"] - lbl["u"]) ** 2)}
        ),
        {"u": lambda out: out["x"], "meta": lambda out: {"tag": "ok"}},
        name="meta_val",
    )
    meta_solver = ppsci.solver.Solver(
        model,
        validator={"meta_val": meta_validator},
        output_dir=str(tmp_path / "eval_meta"),
        device="cpu",
    )
    meta_solver.eval()
    monkeypatch.setattr(meta_solver, "world_size", 2)
    with pytest.raises(TypeError):
        meta_solver.eval()


def test_eval_by_batch_detaches_metric_tensors(tmp_path, monkeypatch):
    """solver.eval with compute_metric_by_batch detaches metrics when grad is enabled."""
    model = _make_model()
    captured = []

    class _RecordingMetric(ppsci.metric.Metric):
        def __init__(self):
            super().__init__(keep_batch=True)

        def forward(self, output_dict, label_dict):
            val = (output_dict["u"] - label_dict["u"]).abs().mean(axis=-1)
            assert val.stop_gradient is False
            captured.append(val)
            return {"u": val}

    val_ds = ppsci.data.dataset.NamedArrayDataset(
        {"x": np.ones((8, 1), "float32"), "y": np.ones((8, 1), "float32")},
        {"u": np.zeros((8, 1), "float32")},
    )
    validator = ppsci.validate.SupervisedValidator(
        {"dataset": val_ds, "batch_size": 4},
        ppsci.loss.MSELoss("mean"),
        {"u": lambda out: out["u"]},
        metric={"rec": _RecordingMetric()},
        name="rec_val",
    )
    solver = ppsci.solver.Solver(
        model,
        validator={"rec_val": validator},
        output_dir=str(tmp_path / "eval_detach"),
        compute_metric_by_batch=True,
        eval_with_no_grad=False,
        device="cpu",
    )

    orig_concat = paddle.concat
    detached_flags = []

    def _spy_concat(x, *args, **kwargs):
        if (
            not args
            and not kwargs
            and all(paddle.is_tensor(t) and t.ndim == 1 for t in x)
        ):
            detached_flags.extend(t.stop_gradient for t in x)
        return orig_concat(x, *args, **kwargs)

    monkeypatch.setattr(paddle, "concat", _spy_concat)
    solver.eval()

    assert len(captured) == 2
    assert len(detached_flags) == 2
    assert all(detached_flags)


def test_solver_handles_none_ema_and_swa_in_cfg(tmp_path):
    """cfg.TRAIN.ema=None and cfg.TRAIN.swa=None must not raise AttributeError."""
    from omegaconf import OmegaConf

    from ppsci.utils import ema as ema_module
    from ppsci.utils.config import EvalConfig
    from ppsci.utils.config import InferConfig
    from ppsci.utils.config import SolverConfig
    from ppsci.utils.config import TrainConfig

    cfg_none = OmegaConf.create(
        SolverConfig(
            mode="train",
            output_dir=str(tmp_path / "none"),
            device="cpu",
            TRAIN=TrainConfig(epochs=1, iters_per_epoch=1, ema=None, swa=None),
            EVAL=EvalConfig(),
            INFER=InferConfig(),
        ).model_dump()
    )
    assert cfg_none.TRAIN.ema is None
    assert cfg_none.TRAIN.swa is None
    solver_none = ppsci.solver.Solver(_make_model(), cfg=cfg_none)
    assert solver_none.ema_model is None
    assert solver_none.avg_range is None

    cfg_swa = OmegaConf.create(
        SolverConfig(
            mode="train",
            output_dir=str(tmp_path / "swa"),
            device="cpu",
            TRAIN=TrainConfig(
                epochs=4,
                iters_per_epoch=1,
                ema=None,
                swa={"use_swa": True, "avg_freq": 1, "avg_range": (2, 4)},
            ),
            EVAL=EvalConfig(),
            INFER=InferConfig(),
        ).model_dump()
    )
    solver_swa = ppsci.solver.Solver(_make_model(), cfg=cfg_swa)
    assert isinstance(solver_swa.ema_model, ema_module.StochasticWeightAverage)
    assert solver_swa.avg_range == (2, 4)

    cfg_ema = OmegaConf.create(
        SolverConfig(
            mode="train",
            output_dir=str(tmp_path / "ema"),
            device="cpu",
            TRAIN=TrainConfig(
                epochs=2,
                iters_per_epoch=1,
                ema={"use_ema": True, "decay": 0.9, "avg_freq": 1},
                swa=None,
            ),
            EVAL=EvalConfig(),
            INFER=InferConfig(),
        ).model_dump()
    )
    solver_ema = ppsci.solver.Solver(_make_model(), cfg=cfg_ema)
    assert isinstance(solver_ema.ema_model, ema_module.ExponentialMovingAverage)
    assert solver_ema.avg_range is None


class _ConstantParamModel(paddle.nn.Layer):
    """Single-parameter model outputting `u = w` for exact SWA/EMA assertions."""

    def __init__(self, init_val: float):
        super().__init__()
        self.input_keys = ("x", "y")
        self.output_keys = ("u",)
        self.w = self.create_parameter(
            shape=[1],
            dtype="float32",
            default_initializer=paddle.nn.initializer.Constant(init_val),
        )

    def forward(self, x):
        return {"u": x["x"] * 0.0 + self.w}


def _make_zero_target_validator():
    dataset = ppsci.data.dataset.NamedArrayDataset(
        {
            "x": np.zeros((4, 1), dtype="float32"),
            "y": np.zeros((4, 1), dtype="float32"),
        },
        {"u": np.zeros((4, 1), dtype="float32")},
    )
    return ppsci.validate.SupervisedValidator(
        {
            "dataset": dataset,
            "batch_size": 2,
            "sampler": {
                "name": "BatchSampler",
                "drop_last": False,
                "shuffle": False,
            },
        },
        ppsci.loss.MSELoss("mean"),
        {"u": lambda out: out["u"]},
        metric={"MSE": ppsci.metric.MSE(keep_batch=False)},
        name="val",
    )


def test_solver_swa_avg_range_gates_update_and_eval_without_epoch0_contamination(
    tmp_path, monkeypatch
):
    """SWA updates and evaluates only within inclusive avg_range, ignoring epoch-0 init."""
    model = _ConstantParamModel(init_val=100.0)
    cfg = _make_solver_cfg(str(tmp_path), epochs=5, device="cpu")
    cfg.TRAIN.eval_during_train = True
    cfg.TRAIN.eval_freq = 1
    cfg.TRAIN.swa.use_swa = True
    cfg.TRAIN.swa.avg_freq = 1
    cfg.TRAIN.swa.avg_range = [3, 4]

    solver = ppsci.solver.Solver(
        model,
        {"EQ": _make_interior_constraint(iters_per_epoch=1, batch_size=4)},
        optimizer=ppsci.optimizer.SGD(0.0)(model),
        validator={"val": _make_zero_target_validator()},
        cfg=cfg,
    )
    assert solver.avg_range == (3, 4)

    epoch_weights = {1: 10.0, 2: 20.0, 3: 2.0, 4: 4.0, 5: 50.0}
    current_epoch = [0]
    update_epochs = []
    eval_ema_epochs = []

    def _on_epoch_end(s):
        current_epoch[0] += 1
        with paddle.no_grad():
            s.model.w.set_value(
                paddle.to_tensor([epoch_weights[current_epoch[0]]], dtype="float32")
            )

    solver.register_callback_on_epoch_end(_on_epoch_end)

    orig_update = solver.ema_model.update
    orig_apply = solver.ema_model.apply_shadow

    def _spy_update():
        update_epochs.append(current_epoch[0])
        orig_update()

    def _spy_apply():
        eval_ema_epochs.append(current_epoch[0])
        orig_apply()

    monkeypatch.setattr(solver.ema_model, "update", _spy_update)
    monkeypatch.setattr(solver.ema_model, "apply_shadow", _spy_apply)

    solver.train()

    assert update_epochs == [3, 4]
    assert eval_ema_epochs == [3, 4]
    assert int(solver.ema_model.n_avg.item()) == 2
    np.testing.assert_allclose(
        solver.ema_model.params_shadow["w"].numpy(),
        np.array([3.0], dtype="float32"),
        rtol=0.0,
        atol=0.0,
    )


def test_solver_best_ema_model_does_not_clobber_best_model_ema_sidecar(tmp_path):
    """EMA-best writes best_ema_model.* without overwriting best_model_ema.pdparams."""
    model = _ConstantParamModel(init_val=4.0)
    cfg = _make_solver_cfg(str(tmp_path), epochs=2, device="cpu")
    cfg.TRAIN.eval_during_train = True
    cfg.TRAIN.eval_freq = 1
    cfg.TRAIN.ema.use_ema = True
    cfg.TRAIN.ema.decay = 0.5
    cfg.TRAIN.ema.avg_freq = 1

    solver = ppsci.solver.Solver(
        model,
        {"EQ": _make_interior_constraint(iters_per_epoch=1, batch_size=4)},
        optimizer=ppsci.optimizer.SGD(0.0)(model),
        validator={"val": _make_zero_target_validator()},
        cfg=cfg,
    )

    # Epoch 1: online w=2.0 (MSE=4.0 -> best_model), EMA shadow=0.5*4+0.5*2=3.0 (MSE=9.0).
    # Epoch 2: online w=-2.5 (MSE=6.25), EMA shadow=0.5*3+0.5*(-2.5)=0.25 (MSE=0.0625 -> best_ema_model).
    epoch_weights = [2.0, -2.5]
    idx = [0]

    def _set_weight(s):
        with paddle.no_grad():
            s.model.w.set_value(paddle.to_tensor([epoch_weights[idx[0]]], "float32"))
        idx[0] += 1

    solver.register_callback_on_epoch_end(_set_weight)
    solver.train()

    ckpt_dir = tmp_path / "checkpoints"
    best_online = paddle.load(str(ckpt_dir / "best_model.pdparams"))
    best_online_sidecar = paddle.load(str(ckpt_dir / "best_model_ema.pdparams"))
    best_ema = paddle.load(str(ckpt_dir / "best_ema_model.pdparams"))
    best_ema_states = paddle.load(str(ckpt_dir / "best_ema_model.pdstates"))

    np.testing.assert_allclose(
        best_online["w"].numpy(), np.array([2.0], "float32"), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        best_online_sidecar["w"].numpy(), np.array([3.0], "float32"), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        best_ema["w"].numpy(), np.array([0.25], "float32"), rtol=0.0, atol=0.0
    )
    assert best_ema_states["epoch"] == 2
    assert best_ema_states["metric"] == pytest.approx(0.0625, abs=0.0)

    # Resuming from best_model still restores epoch-1 online + epoch-1 EMA sidecar.
    resume_cfg = _make_solver_cfg(str(tmp_path), epochs=3, device="cpu")
    resume_cfg.TRAIN.ema.use_ema = True
    resume_cfg.TRAIN.ema.decay = 0.5
    resume_cfg.TRAIN.ema.avg_freq = 1
    resume_cfg.TRAIN.checkpoint_path = str(ckpt_dir / "best_model")
    resumed_model = _ConstantParamModel(init_val=0.0)
    resumed = ppsci.solver.Solver(
        resumed_model,
        {"EQ": _make_interior_constraint(iters_per_epoch=1, batch_size=4)},
        optimizer=ppsci.optimizer.SGD(0.0)(resumed_model),
        validator={"val": _make_zero_target_validator()},
        cfg=resume_cfg,
    )
    np.testing.assert_allclose(
        resumed.model.w.numpy(), np.array([2.0], "float32"), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        resumed.ema_model.params_shadow["w"].numpy(),
        np.array([3.0], "float32"),
        rtol=0.0,
        atol=0.0,
    )


def test_solver_ema_eval_restores_online_weights_on_exception(tmp_path, monkeypatch):
    """If EMA eval raises, try/finally still restores the online weights."""
    model = _ConstantParamModel(init_val=5.0)
    cfg = _make_solver_cfg(str(tmp_path), epochs=1, device="cpu")
    cfg.TRAIN.eval_during_train = True
    cfg.TRAIN.eval_freq = 1
    cfg.TRAIN.ema.use_ema = True
    cfg.TRAIN.ema.decay = 0.5
    cfg.TRAIN.ema.avg_freq = 1

    solver = ppsci.solver.Solver(
        model,
        {"EQ": _make_interior_constraint(iters_per_epoch=1, batch_size=4)},
        optimizer=ppsci.optimizer.SGD(0.0)(model),
        validator={"val": _make_zero_target_validator()},
        cfg=cfg,
    )

    def _set_online(s):
        with paddle.no_grad():
            s.model.w.set_value(paddle.to_tensor([1.0], dtype="float32"))

    solver.register_callback_on_epoch_end(_set_online)

    eval_calls = [0]

    def _failing_eval(epoch_id=None):
        eval_calls[0] += 1
        if eval_calls[0] == 1:
            return 1.0, {}
        # Second eval is the EMA eval: shadow = 0.5*5.0 + 0.5*1.0 = 3.0.
        np.testing.assert_allclose(
            solver.model.w.numpy(), np.array([3.0], "float32"), rtol=0.0, atol=0.0
        )
        raise RuntimeError("ema eval failed")

    monkeypatch.setattr(solver, "eval", _failing_eval)

    with pytest.raises(RuntimeError, match="ema eval failed"):
        solver.train()

    np.testing.assert_allclose(
        solver.model.w.numpy(), np.array([1.0], "float32"), rtol=0.0, atol=0.0
    )
    assert solver.ema_model.params_backup == {}


def test_no_sync_context_manager_uses_ddp_model_arg_and_is_lazy_for_model_list(
    tmp_path, monkeypatch
):
    """no_sync_context_manager validates ddp_model (not self.model) and enters lazily."""
    plain_solver_model = _make_model()
    solver = ppsci.solver.Solver(
        plain_solver_model, output_dir=str(tmp_path), device="cpu"
    )

    # Works when passing a DataParallel ddp_model even though solver.model is plain MLP.
    dp_single = paddle.DataParallel(paddle.nn.Linear(2, 4))
    with solver.no_sync_context_manager(True, dp_single):
        pass

    # ModelList of DataParallel models enters lazily on __enter__, not on call.
    inner1 = ppsci.arch.MLP(("x",), ("u",), 1, 4)
    inner2 = ppsci.arch.MLP(("x",), ("v",), 1, 4)
    dp1 = paddle.DataParallel(inner1)
    dp2 = paddle.DataParallel(inner2)
    dp1.input_keys, dp1.output_keys = inner1.input_keys, inner1.output_keys
    dp2.input_keys, dp2.output_keys = inner2.input_keys, inner2.output_keys
    ml = ppsci.arch.ModelList((dp1, dp2))

    events = []

    def _make_spy_no_sync(tag):
        @contextmanager
        def _cm():
            events.append(("enter", tag))
            try:
                yield
            finally:
                events.append(("exit", tag))

        return _cm

    monkeypatch.setattr(dp1, "no_sync", _make_spy_no_sync(0))
    monkeypatch.setattr(dp2, "no_sync", _make_spy_no_sync(1))

    cm = solver.no_sync_context_manager(True, ml)
    assert events == []

    with cm:
        assert events == [("enter", 0), ("enter", 1)]
    assert events == [("enter", 0), ("enter", 1), ("exit", 1), ("exit", 0)]

    # Exception inside the with-block still exits every child context.
    events.clear()
    with pytest.raises(RuntimeError, match="inner error"):
        with solver.no_sync_context_manager(True, ml):
            assert events == [("enter", 0), ("enter", 1)]
            raise RuntimeError("inner error")
    assert events == [("enter", 0), ("enter", 1), ("exit", 1), ("exit", 0)]

    # Eager TypeError validates ddp_model even when solver.model IS DataParallel.
    solver.model = dp_single
    with pytest.raises(TypeError, match="no_sync interface is only for model"):
        solver.no_sync_context_manager(True, plain_solver_model)
    bad_ml = ppsci.arch.ModelList((dp1, inner2))
    with pytest.raises(TypeError, match="no_sync interface is only for model"):
        solver.no_sync_context_manager(True, bad_ml)


@pytest.mark.parametrize("compute_metric_by_batch", [False, True])
def test_eval_duplicate_validator_metric_warns_and_locks_first_target(
    tmp_path, compute_metric_by_batch
):
    """Duplicate metric names warn in Solver.__init__ while target_metric stays locked on first validator."""

    class _ZeroModel(paddle.nn.Layer):
        def __init__(self):
            super().__init__()
            self.input_keys = ("x",)
            self.output_keys = ("u",)
            self.p = self.create_parameter([1])

        def forward(self, x):
            return {"u": paddle.zeros_like(x["x"])}

    def _make_val(label_val, name, metric_dict):
        return ppsci.validate.SupervisedValidator(
            {
                "dataset": {
                    "name": "NamedArrayDataset",
                    "input": {"x": np.zeros((4, 1), dtype="float32")},
                    "label": {"u": np.full((4, 1), label_val, dtype="float32")},
                },
                "batch_size": 2,
                "sampler": {
                    "name": "BatchSampler",
                    "drop_last": False,
                    "shuffle": False,
                },
            },
            ppsci.loss.MSELoss("mean"),
            {"u": lambda out: out["u"]},
            metric=metric_dict,
            name=name,
        )

    v_val = _make_val(
        1.0,
        "Val",
        {
            "MSE": ppsci.metric.MSE(keep_batch=compute_metric_by_batch),
            "ValOnlyMAE": ppsci.metric.MAE(keep_batch=compute_metric_by_batch),
        },
    )
    v_test = _make_val(
        3.0,
        "Test",
        {
            "MSE": ppsci.metric.MSE(keep_batch=compute_metric_by_batch),
            "TestOnlyMAE": ppsci.metric.MAE(keep_batch=compute_metric_by_batch),
        },
    )
    with _capture_ppsci_log(
        tmp_path / f"dup_{compute_metric_by_batch}.log"
    ) as log_file:
        solver = ppsci.solver.Solver(
            _ZeroModel(),
            output_dir=str(tmp_path / "duplicate"),
            validator={"Val": v_val, "Test": v_test},
            compute_metric_by_batch=compute_metric_by_batch,
            device="cpu",
        )
        target_metric, metric_group = solver.eval()

    log_text = log_file.read_text()
    assert "Metric name(MSE) is duplicated" in log_text
    assert set(metric_group.keys()) == {"MSE", "ValOnlyMAE", "TestOnlyMAE"}
    assert metric_group["ValOnlyMAE"]["u"] == pytest.approx(1.0, abs=0.0)
    assert metric_group["TestOnlyMAE"]["u"] == pytest.approx(3.0, abs=0.0)
    # target_metric stays locked on the first validator's MSE (1.0), not Test's (9.0).
    assert target_metric == pytest.approx(1.0, abs=0.0)

    # First validator without metrics is skipped; target_metric locks on second validator.
    v_empty = _make_val(5.0, "Empty", None)
    v_second = _make_val(
        2.0, "V2", {"MSE": ppsci.metric.MSE(keep_batch=compute_metric_by_batch)}
    )
    v_third = _make_val(
        4.0, "V3", {"MSE": ppsci.metric.MSE(keep_batch=compute_metric_by_batch)}
    )
    solver2 = ppsci.solver.Solver(
        _ZeroModel(),
        output_dir=str(tmp_path / "leading_empty"),
        validator={"Empty": v_empty, "V2": v_second, "V3": v_third},
        compute_metric_by_batch=compute_metric_by_batch,
        device="cpu",
    )
    target_metric2, metric_group2 = solver2.eval()
    assert target_metric2 == pytest.approx(4.0, abs=0.0)
    assert metric_group2["MSE"]["u"] == pytest.approx(16.0, abs=0.0)


@pytest.mark.parametrize(
    "aggregator_factory",
    [
        lambda m: ppsci.loss.mtl.AGDA(m),
        lambda m: ppsci.loss.mtl.PCGrad(m),
        lambda m: ppsci.loss.mtl.NTK(m, num_losses=1),
        lambda m: ppsci.loss.mtl.GradNorm(m, num_losses=1),
        lambda m: ppsci.loss.mtl.Relobralo(num_losses=1),
        lambda m: _DummyAggregator(m),
    ],
)
def test_solver_lbfgs_rejects_non_sum_loss_aggregators(tmp_path, aggregator_factory):
    """L-BFGS must reject any loss aggregator other than mtl.Sum."""
    model = _make_model()
    lbfgs_opt = ppsci.optimizer.LBFGS()(model)
    with pytest.raises(
        ValueError, match="L-BFGS optimizer only supports 'Sum' loss aggregator"
    ):
        ppsci.solver.Solver(
            model,
            {"EQ": _make_interior_constraint()},
            output_dir=str(tmp_path),
            optimizer=lbfgs_opt,
            loss_aggregator=aggregator_factory(model),
            device="cpu",
        )


def test_solver_lbfgs_accepts_sum_and_rejects_raw_paddle_lbfgs_non_sum(tmp_path):
    """L-BFGS accepts default/Sum aggregators and rejects raw Paddle LBFGS + non-Sum."""
    model = _make_model()
    for agg in (None, ppsci.loss.mtl.Sum()):
        solver = ppsci.solver.Solver(
            model,
            {"EQ": _make_interior_constraint()},
            output_dir=str(tmp_path),
            optimizer=ppsci.optimizer.LBFGS()(model),
            loss_aggregator=agg,
            device="cpu",
        )
        assert isinstance(solver.loss_aggregator, ppsci.loss.mtl.Sum)

    raw_lbfgs_factories = [
        lambda params: paddle.optimizer.LBFGS(parameters=params),
    ]
    if hasattr(paddle.incubate.optimizer, "LBFGS"):
        raw_lbfgs_factories.append(
            lambda params: paddle.incubate.optimizer.LBFGS(parameters=params)
        )
    for factory in raw_lbfgs_factories:
        with pytest.raises(
            ValueError, match="L-BFGS optimizer only supports 'Sum' loss aggregator"
        ):
            ppsci.solver.Solver(
                model,
                {"EQ": _make_interior_constraint()},
                output_dir=str(tmp_path),
                optimizer=factory(model.parameters()),
                loss_aggregator=ppsci.loss.mtl.NTK(model, num_losses=1),
                device="cpu",
            )


def test_solver_predict_no_grad_false_computes_tensor_derivatives(tmp_path, device):
    """Solver.predict(no_grad=False) must differentiate stop_gradient=True tensors without mutating them."""

    class _LinearArch(ppsci.arch.base.Arch):
        def __init__(self):
            super().__init__()
            self.input_keys = ("x", "y")
            self.output_keys = ("u",)
            self.w_x = paddle.to_tensor(3.0, dtype="float32")
            self.w_y = paddle.to_tensor(2.0, dtype="float32")

        def forward(self, x):
            return {"u": self.w_x * x["x"] + self.w_y * x["y"] + 1.0}

    model = _LinearArch()
    solver = ppsci.solver.Solver(model, output_dir=str(tmp_path), device=device)
    expr_dict = {
        "u": lambda out: out["u"],
        "du_dx": lambda out: ppsci.autodiff.jacobian(out["u"], out["x"]),
    }
    expected_grad = np.full((6, 1), 3.0, dtype=np.float32)

    for batch_size in (None, 4):
        x = paddle.randn([6, 1], dtype="float32")
        y = paddle.randn([6, 1], dtype="float32")
        assert x.stop_gradient is True
        assert y.stop_gradient is True
        ppsci.autodiff.clear()
        pred = solver.predict(
            {"x": x, "y": y},
            expr_dict=expr_dict,
            batch_size=batch_size,
            no_grad=False,
            return_numpy=True,
        )
        np.testing.assert_allclose(pred["du_dx"], expected_grad, rtol=0.0, atol=0.0)
        assert x.stop_gradient is True
        assert y.stop_gradient is True

    # Callers passing stop_gradient=False tensors keep their autograd graph intact.
    x_grad = paddle.randn([6, 1], dtype="float32")
    x_grad.stop_gradient = False
    y_const = paddle.randn([6, 1], dtype="float32")
    ppsci.autodiff.clear()
    pred_tensor = solver.predict(
        {"x": x_grad, "y": y_const},
        expr_dict=expr_dict,
        batch_size=None,
        no_grad=False,
        return_numpy=False,
    )
    np.testing.assert_allclose(
        pred_tensor["du_dx"].numpy(), expected_grad, rtol=0.0, atol=0.0
    )
    pred_tensor["u"].sum().backward()
    assert x_grad.grad is not None
    np.testing.assert_allclose(x_grad.grad.numpy(), expected_grad, rtol=0.0, atol=0.0)
    ppsci.autodiff.clear()


def test_solver_vdl_tbd_output_dir_rank_zero_and_import_chain(tmp_path, monkeypatch):
    import ppsci.solver.solver as solver_module

    model = _make_model()
    with pytest.raises(ValueError, match="output_dir"):
        ppsci.solver.Solver(model, output_dir=None, use_vdl=True, device="cpu")
    with pytest.raises(ValueError, match="output_dir"):
        ppsci.solver.Solver(model, output_dir="", use_tbd=True, device="cpu")

    created_dirs = []

    class _FakeLogWriter:
        def __init__(self, logdir):
            self._logdir = logdir
            created_dirs.append(logdir)

    fake_vdl = SimpleNamespace(LogWriter=_FakeLogWriter)
    monkeypatch.setitem(sys.modules, "visualdl", fake_vdl)

    monkeypatch.setattr(solver_module.dist, "get_rank", lambda: 1)
    solver_r1 = ppsci.solver.Solver(
        model, output_dir=str(tmp_path), use_vdl=True, device="cpu"
    )
    assert solver_r1.vdl_writer is None
    assert created_dirs == []

    monkeypatch.setattr(solver_module.dist, "get_rank", lambda: 0)
    solver_r0 = ppsci.solver.Solver(
        model, output_dir=str(tmp_path), use_vdl=True, device="cpu"
    )
    assert solver_r0.vdl_writer is not None
    assert created_dirs == [str(tmp_path / "vdl")]

    for mod_name, flag_name in (
        ("visualdl", "use_vdl"),
        ("wandb", "use_wandb"),
        ("tensorboardX", "use_tbd"),
    ):
        monkeypatch.setitem(sys.modules, mod_name, None)
        with pytest.raises(ModuleNotFoundError) as exc_info:
            ppsci.solver.Solver(
                model,
                output_dir=str(tmp_path),
                device="cpu",
                **{flag_name: True},
            )
        assert isinstance(exc_info.value.__cause__, ModuleNotFoundError)


def test_solver_callback_type_hints_resolve():
    for method_name in (
        "register_callback_on_epoch_begin",
        "register_callback_on_epoch_end",
        "register_callback_on_iter_begin",
        "register_callback_on_iter_end",
    ):
        hints = typing.get_type_hints(getattr(ppsci.solver.Solver, method_name))
        assert (
            hints["callback_fn"] == typing.Callable[[ppsci.solver.Solver], typing.Any]
        )


def test_solver_plot_loss_history_by_epoch_partial_and_empty_raises(
    tmp_path, monkeypatch
):
    model = _make_model()
    solver = ppsci.solver.Solver(
        model, output_dir=str(tmp_path), iters_per_epoch=4, device="cpu"
    )

    # Empty history fails fast via misc.plot_curve instead of silently skipping.
    with pytest.raises(ValueError):
        solver.plot_loss_history(by_epoch=True)

    recorded = []
    monkeypatch.setattr(
        ppsci.utils.misc, "plot_curve", lambda **kwargs: recorded.append(kwargs)
    )

    # Partial trailing epoch (6 steps with iters_per_epoch=4 -> 2 epoch points).
    solver.train_loss_info["loss"] = ppsci.utils.misc.AverageMeter("loss")
    solver.train_loss_info["empty"] = ppsci.utils.misc.AverageMeter("empty")
    for val in (1.0, 3.0, 5.0, 7.0, 10.0, 14.0):
        solver.train_loss_info["loss"].update(val)
    solver.plot_loss_history(by_epoch=True)
    assert len(recorded) == 1
    assert "empty" not in recorded[0]["data"]
    np.testing.assert_allclose(
        recorded[0]["data"]["loss"], [4.0, 12.0], rtol=0.0, atol=0.0
    )

    for bad_iters in (-1, 0):
        solver_bad = ppsci.solver.Solver(
            model, output_dir=str(tmp_path), iters_per_epoch=bad_iters, device="cpu"
        )
        solver_bad.train_loss_info["loss"] = ppsci.utils.misc.AverageMeter("loss")
        solver_bad.train_loss_info["loss"].update(1.0)
        with pytest.raises(ValueError, match="iters_per_epoch"):
            solver_bad.plot_loss_history(by_epoch=True)


def test_solver_visualize_epoch_id_zero_writes_epoch_0_dir(tmp_path):
    saved_paths = []

    class _FakeVisualizer:
        def __init__(self):
            self.input_dict = {
                "x": np.zeros((2, 1), dtype=np.float32),
                "y": np.zeros((2, 1), dtype=np.float32),
            }
            self.output_expr = {"u": lambda out: out["u"]}
            self.batch_size = 2
            self.num_timestamps = 1
            self.prefix = "visu"

        def save(self, path, data_dict):
            saved_paths.append(path)

    model = _make_model()
    solver = ppsci.solver.Solver(
        model,
        output_dir=str(tmp_path),
        visualizer={"v0": _FakeVisualizer()},
        device="cpu",
    )
    solver.visualize(epoch_id=0)
    assert saved_paths == [str(tmp_path / "visual" / "epoch_0" / "visu")]


def test_solver_keeps_int_input_stop_gradient_true_in_train_and_eval(tmp_path):
    """Integer and boolean input tensors must stay stop_gradient=True in train, eval, and predict."""
    seen_train_flags = []
    seen_eval_flags = []

    class _ProbeModel(ppsci.arch.MLP):
        def forward(self, x):
            rec = (x["x"].stop_gradient, x["idx"].stop_gradient, x["mask"].stop_gradient)
            if self.training:
                seen_train_flags.append(rec)
            else:
                seen_eval_flags.append(rec)
            return super().forward(x)

    model = _ProbeModel(("x", "y"), ("u",), 1, 4)
    data_in = {
        "x": np.linspace(0.0, 1.0, 4, dtype=np.float32).reshape(4, 1),
        "y": np.linspace(0.0, 1.0, 4, dtype=np.float32).reshape(4, 1),
        "idx": np.array([[2], [2], [2], [2]], dtype=np.int64),
        "mask": np.array([[True], [False], [True], [False]], dtype=np.bool_),
    }
    data_lbl = {"u": np.zeros((4, 1), dtype=np.float32)}
    cst = ppsci.constraint.SupervisedConstraint(
        {
            "dataset": {
                "name": "IterableNamedArrayDataset",
                "input": data_in,
                "label": data_lbl,
            }
        },
        ppsci.loss.MSELoss("mean"),
        {"u": lambda out: out["u"]},
        name="sup",
    )
    for by_batch in (False, True):
        val = ppsci.validate.SupervisedValidator(
            {
                "dataset": {
                    "name": "IterableNamedArrayDataset",
                    "input": data_in,
                    "label": data_lbl,
                }
            },
            ppsci.loss.MSELoss("mean"),
            {"u": lambda out: out["u"]},
            {"mse": ppsci.metric.MSE(keep_batch=by_batch)},
            name="val",
        )
        seen_train_flags.clear()
        seen_eval_flags.clear()
        solver = ppsci.solver.Solver(
            model,
            {"sup": cst},
            output_dir=str(tmp_path),
            optimizer=ppsci.optimizer.LBFGS(max_iter=2)(model),
            validator={"val": val},
            epochs=1,
            iters_per_epoch=1,
            eval_with_no_grad=False,
            compute_metric_by_batch=by_batch,
            device="cpu",
        )
        solver.train()
        solver.eval()
        assert seen_train_flags and all(
            (not float_sg) and int_sg and bool_sg
            for float_sg, int_sg, bool_sg in seen_train_flags
        )
        assert seen_eval_flags and all(
            (not float_sg) and int_sg and bool_sg
            for float_sg, int_sg, bool_sg in seen_eval_flags
        )

    # Also verify Solver.predict(..., no_grad=False) with both numpy and tensor inputs
    seen_eval_flags.clear()
    solver.predict(data_in, {"u": lambda out: out["u"]}, batch_size=4, no_grad=False)
    solver.predict(
        {k: paddle.to_tensor(v) for k, v in data_in.items()},
        {"u": lambda out: out["u"]},
        batch_size=4,
        no_grad=False,
    )
    assert len(seen_eval_flags) == 2 and all(
        (not float_sg) and int_sg and bool_sg
        for float_sg, int_sg, bool_sg in seen_eval_flags
    )


def test_solver_skips_input_stop_gradient_when_eval_with_no_grad(tmp_path):
    """eval and visualize must keep input stop_gradient=True when eval_with_no_grad=True."""
    seen_flags = []

    class _ProbeModel(ppsci.arch.MLP):
        def forward(self, x):
            seen_flags.append(tuple(v.stop_gradient for v in x.values()))
            return super().forward(x)

    class _ProbeVisualizer:
        def __init__(self, input_dict):
            self.input_dict = input_dict
            self.output_expr = {"u": lambda out: out["u"]}
            self.batch_size = 2
            self.num_timestamps = 1
            self.prefix = "visu"

        def save(self, path, data_dict):
            pass

    model = _ProbeModel(("x", "y"), ("u",), 1, 4)
    float_in = {
        "x": np.linspace(0.0, 1.0, 4, dtype=np.float32).reshape(4, 1),
        "y": np.linspace(0.0, 1.0, 4, dtype=np.float32).reshape(4, 1),
    }
    data_in = {
        **float_in,
        "z": (
            np.ones((4, 1), dtype=np.float32) + 1j * np.ones((4, 1), dtype=np.float32)
        ).astype(np.complex64),
    }
    data_lbl = {"u": np.zeros((4, 1), dtype=np.float32)}

    # 1. eval_func: both _eval_by_dataset (by_batch=False) and _eval_by_batch (by_batch=True)
    for by_batch in (False, True):
        val = ppsci.validate.SupervisedValidator(
            {
                "dataset": {
                    "name": "IterableNamedArrayDataset",
                    "input": data_in,
                    "label": data_lbl,
                }
            },
            ppsci.loss.MSELoss("mean"),
            {"u": lambda out: out["u"]},
            {"mse": ppsci.metric.MSE(keep_batch=by_batch)},
            name="val",
        )
        seen_flags.clear()
        solver = ppsci.solver.Solver(
            model,
            output_dir=str(tmp_path),
            validator={"val": val},
            eval_with_no_grad=True,
            compute_metric_by_batch=by_batch,
            device="cpu",
        )
        solver.eval()
        assert seen_flags and all(
            all(flags) for flags in seen_flags
        ), f"Expected all input stop_gradient=True in eval (by_batch={by_batch}), got {seen_flags}"

    # 2. visualize_func: numpy inputs and Tensor inputs with eval_with_no_grad=True vs False
    tensor_in = {k: paddle.to_tensor(v) for k, v in data_in.items()}
    for eval_with_no_grad in (True, False):
        for visu_in in (float_in, tensor_in):
            seen_flags.clear()
            solver = ppsci.solver.Solver(
                model,
                output_dir=str(tmp_path),
                visualizer={"v0": _ProbeVisualizer(visu_in)},
                eval_with_no_grad=eval_with_no_grad,
                device="cpu",
            )
            solver.visualize(epoch_id=0)
            assert len(seen_flags) == 2 and all(
                all(sg is eval_with_no_grad for sg in flags) for flags in seen_flags
            ), (
                f"Unexpected stop_gradient flags for eval_with_no_grad={eval_with_no_grad}: "
                f"{seen_flags}"
            )


if __name__ == "__main__":
    pytest.main()
