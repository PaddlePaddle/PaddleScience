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

import gc
import json
import logging
import math
import re
import subprocess
import sys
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
        epochs=2, iters_per_epoch=3, learning_rate=1e-3,
        step_size=1, gamma=0.5, by_epoch=True,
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
        epochs=1, iters_per_epoch=2, learning_rate=1e-3,
        step_size=1, gamma=0.5, by_epoch=False,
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


def test_solver_eval_during_train_updates_best_metric_and_ema(tmp_path, device):
    """Training with a validator records the best metric; EMA path also runs."""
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


def test_solver_predict_pads_and_splits_across_ranks(tmp_path, monkeypatch, device):
    """`predict` pads to a world-size multiple then strips the padding."""
    model = _make_model()
    solver = ppsci.solver.Solver(model, output_dir=str(tmp_path), device=device)

    rng = np.random.default_rng(0)
    input_np = {"x": rng.random((7, 1), dtype="float32"),
                "y": rng.random((7, 1), dtype="float32")}
    input_tensor = {k: paddle.to_tensor(v) for k, v in input_np.items()}

    out_np = solver.predict(input_np, batch_size=64, return_numpy=True)
    out_tensor = solver.predict(input_tensor, batch_size=64)
    assert tuple(out_np["u"].shape) == (7, 1)
    assert tuple(out_tensor["u"].shape) == (7, 1)

    # world_size==1 so padding is skipped; unsupported dtype is rejected by
    # to_tensor before reaching the padding branch, so assert the error path
    with pytest.raises(Exception):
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
        solver, expr_dicts, input_dicts, label_dicts, weight_dicts,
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
    assert isinstance(
        solver.lr_scheduler, ppsci.optimizer.lr_scheduler.SchedulerList
    )


def test_solver_cpu_fallback_when_device_unavailable(tmp_path, monkeypatch):
    """Requesting gpu on a cpu-only build falls back and warns."""
    monkeypatch.setattr(paddle.device, "get_device", lambda: "cpu")
    solver = ppsci.solver.Solver(
        _make_model(), output_dir=str(tmp_path), device="gpu"
    )
    assert str(solver.device) == "Place(cpu)"


def test_solver_ema_and_swa_models_are_built_from_cfg(tmp_path):
    from ppsci.utils import ema as ema_module

    model = _make_model()
    cfg = _make_solver_cfg(str(tmp_path))
    cfg.TRAIN.ema.use_ema = True
    cfg.TRAIN.ema.decay = 0.99
    solver = ppsci.solver.Solver(
        model, {"EQ": _make_interior_constraint()}, optimizer=_make_optimizer(model),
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
        model, {"EQ": _make_interior_constraint()}, optimizer=_make_optimizer(model),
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

    monkeypatch.setattr(train_module, "dist", SimpleNamespace(
        is_initialized=lambda: True,
        all_reduce=_all_reduce,
        ReduceOp=SimpleNamespace(MAX="max"),
    ))
    monkeypatch.setattr(train_module.paddle, "to_tensor",
                        lambda data, dtype=None: _FakeTensor(data, dtype))

    # any rank wanting to stop stops all ranks
    assert train_module._sync_stop_flag(solver, True) is True


def test_sync_stop_flag_single_process_passthrough(monkeypatch):
    from ppsci.solver import train as train_module

    solver = SimpleNamespace(world_size=1)
    monkeypatch.setattr(train_module, "dist", SimpleNamespace(
        is_initialized=lambda: False, all_reduce=lambda *a, **k: None,
        ReduceOp=SimpleNamespace(MAX="max"),
    ))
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
        model, {"EQ": _make_interior_constraint()}, optimizer=_make_optimizer(model),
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
        {key: paddle.static.InputSpec([None, 1], "float32", name=key)
         for key in model.input_keys}
    ]
    solver.export(
        input_spec, str(tmp_path / "infer" / "model"), ignore_modules=[np]
    )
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
    input_np = {"x": rng.random((5, 1), dtype="float32"),
                "y": rng.random((5, 1), dtype="float32")}
    out = solver.predict(input_np, batch_size=64, return_numpy=True)
    # 5 samples padded to 6, then stripped back to 5
    assert out["u"].shape[0] == 5


def test_solver_predict_rejects_unsupported_type(tmp_path):
    model = _make_model()
    solver = ppsci.solver.Solver(model, output_dir=str(tmp_path), device="cpu")
    with pytest.raises(Exception):
        solver.predict({"x": object(), "y": object()}, batch_size=64)


def test_visualize_logs_when_epoch_id_given(tmp_path):
    model = _make_model()
    solver = ppsci.solver.Solver(model, output_dir=str(tmp_path), device="cpu")
    calls = []
    monkeypatch_target = "ppsci.solver.visu.visualize_func"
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
            model, {"EQ": _make_interior_constraint()},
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
            model, {"EQ": _make_interior_constraint()},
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
        model, {"EQ": _make_interior_constraint()},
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


def test_solver_predict_world_size_padding_tensor_and_invalid(tmp_path, monkeypatch, device):
    """world_size>1 pads numpy and tensor inputs, and rejects other types."""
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
    import numpy as _np
    class _Weird:
        ndim = 2
        def __len__(self): return 2
    with pytest.raises((ValueError, TypeError)):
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
        model, {"EQ": _make_interior_constraint()},
        output_dir=str(tmp_path), optimizer=_make_optimizer(model),
        epochs=1, iters_per_epoch=1, log_freq=100, device=device,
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
        e["name"].split("[")[0]
        for e in events
        if e.get("cat") == "PythonUserDefined"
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


def test_lbfgs_epoch_func_steps_iter_scheduler_and_allreduces(tmp_path, monkeypatch, device):
    """LBFGS path covers the online-scheduler step and DDP all-reduce call."""
    from ppsci.solver import train as train_module

    model = _make_model()
    scheduler = ppsci.optimizer.lr_scheduler.Step(
        epochs=1, iters_per_epoch=2, learning_rate=1.0,
        step_size=1, gamma=0.5, by_epoch=False,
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
        train_module.hpu, "fused_allreduce_gradients",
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
    optimizer = ppsci.optimizer.LBFGS(
        max_iter=max_iter, tolerance_grad=1e9
    )(model)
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
        '''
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
        '''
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


if __name__ == "__main__":
    pytest.main()
