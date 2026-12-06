# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
"""CUDA update arithmetic, batching boundaries, overflow and checkpoint state."""
import copy
import shutil
import sys
from pathlib import Path

import numpy as np
import paddle
import pytest
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples/ucast"))
from ucast_config import normalize_config  # noqa: E402
from ucast_cuda import load_updates  # noqa: E402
from ucast_optimization import AdaptiveEMA  # noqa: E402
from ucast_optimization import HybridMuonAdamW  # noqa: E402


@pytest.fixture
def gpu():
    if (
        not paddle.is_compiled_with_cuda()
        or not paddle.device.cuda.device_count()
        or shutil.which("nvcc") is None
    ):
        pytest.skip("CUDA device and toolkit required")
    previous = paddle.get_device()
    paddle.set_device("gpu:0")
    try:
        yield
    finally:
        paddle.set_device(previous)


def assert_equal(a, b):
    if isinstance(a, paddle.Tensor):
        np.testing.assert_array_equal(a.numpy(), b.numpy())
    elif isinstance(a, dict):
        assert set(a) == set(b)
        for key in a:
            assert_equal(a[key], b[key])
    else:
        assert a == b


@pytest.mark.parametrize("count", [1, 65, 130])
def test_ema_batch_boundaries(gpu, count):
    lengths = [0, 1, 3, 4, 255, 1025, 65535, 65536, 65539]
    shadows = [paddle.randn([lengths[i % len(lengths)]]) for i in range(count)]
    values = [paddle.randn(x.shape) for x in shadows]
    for alpha in [0.0, 1.0, 0.0001, 9 / 11]:
        expected = [x - alpha * (x - y) for x, y in zip(shadows, values)]
        load_updates().ucast_multi_ema(shadows, values, alpha)
        for actual, reference in zip(shadows, expected):
            assert_equal(actual, reference)


def test_offset_views_and_muon_shapes(gpu):
    # Contiguous slices need not have float4-aligned addresses.
    for length in [0, 1, 3, 4, 7, 65539]:
        a = paddle.randn([length + 1])[1:]
        b = paddle.randn([length + 1])[1:]
        for scale in [1.0, 1.7320508075688772]:
            expected = a * (1 - 0.003 * 0.03) - 0.003 * (b * scale)
            load_updates().ucast_muon_finish(a, b, scale, 1 - 0.003 * 0.03, 0.003)
            assert_equal(a, expected)
        expected = a - 0.1 * (a - b)
        load_updates().ucast_multi_ema([a], [b], 0.1)
        assert_equal(a, expected)
    with pytest.raises((ValueError, RuntimeError, OSError), match="Matching"):
        load_updates().ucast_muon_finish(
            paddle.zeros([2]), paddle.zeros([3]), 1.0, 1.0, 1.0
        )


@pytest.mark.parametrize("use_cinn", [False, True])
def test_updates_and_resume(gpu, tmp_path, use_cinn):
    def model():
        return paddle.nn.Sequential(
            paddle.nn.Linear(8, 4), paddle.nn.LayerNorm(4), paddle.nn.Linear(4, 12)
        )

    original, optimized = model(), model()
    optimized.set_state_dict(original.state_dict())
    reference = HybridMuonAdamW(original, gradient_clip_norm=1.0)
    candidate = HybridMuonAdamW(
        optimized, gradient_clip_norm=1.0, ns_use_cinn=use_cinn, use_fused_update=True
    )
    ema_a, ema_b = AdaptiveEMA(original), AdaptiveEMA(optimized, use_fused_update=True)
    for step in range(10):
        for a, b in zip(original.parameters(), optimized.parameters()):
            grad = paddle.randn(a.shape)
            a.grad, b.grad = grad, grad.clone()
        reference.schedule(2, 20)
        candidate.schedule(2, 20)
        reference.step()
        candidate.step()
        ema_a.update(original)
        ema_b.update(optimized)
        assert_equal(original.state_dict(), optimized.state_dict())
        assert_equal(reference.state_dict(), candidate.state_dict())
        assert_equal(ema_a.state_dict(), ema_b.state_dict())
        if step == 4:
            checkpoint = str(tmp_path / "updates.pdopt")
            paddle.save(
                {"optimizer": candidate.state_dict(), "ema": ema_b.state_dict()},
                checkpoint,
            )
            saved = paddle.load(checkpoint)
            candidate = HybridMuonAdamW(
                optimized,
                gradient_clip_norm=1.0,
                ns_use_cinn=use_cinn,
                use_fused_update=True,
            )
            candidate.set_state_dict(saved["optimizer"])
            ema_b = AdaptiveEMA(optimized, use_fused_update=True)
            ema_b.set_state_dict(saved["ema"])
    parameters = {n: p.clone() for n, p in optimized.state_dict().items()}
    state = copy.deepcopy(candidate.state_dict())
    candidate._set_auxiliary_var("found_inf", paddle.to_tensor([True]))
    candidate.step()
    assert_equal(state, candidate.state_dict())
    assert_equal(parameters, optimized.state_dict())


def test_defaults_and_cpu_guards(monkeypatch):
    import ucast_cuda

    previous = paddle.get_device()
    paddle.set_device("cpu")
    try:

        def unexpected():
            raise AssertionError("Default path must not compile CUDA")

        monkeypatch.setattr(ucast_cuda, "load_updates", unexpected)
        model = paddle.nn.Linear(4, 3)
        optimizer, ema = HybridMuonAdamW(model), AdaptiveEMA(model)
        for p in model.parameters():
            p.grad = paddle.ones_like(p)
        optimizer.step()
        ema.update(model)
        with pytest.raises(ValueError, match="GPU"):
            HybridMuonAdamW(model, use_fused_update=True)
        with pytest.raises(ValueError, match="GPU"):
            AdaptiveEMA(model, use_fused_update=True)
        AdaptiveEMA(model, enabled=False, use_fused_update=True).update(model)
        cfg = OmegaConf.load(ROOT / "examples/ucast/conf/ucast.yaml")
        options = normalize_config(cfg).TRAIN.optimizer
        assert "ns_use_cinn" not in options and "use_fused_update" not in options
        cfg.TRAIN.optimizer.muon_use_cinn = True
        cfg.TRAIN.optimizer.use_fused_update = True
        cfg.TRAIN.ema.use_fused_update = True
        normalized = normalize_config(normalize_config(cfg))
        assert normalized.TRAIN.optimizer.ns_use_cinn
        assert normalized.TRAIN.optimizer.use_fused_update
        assert normalized.TRAIN.ema_use_fused_update
    finally:
        paddle.set_device(previous)
