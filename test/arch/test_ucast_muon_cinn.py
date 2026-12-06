# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
"""Muon NS compilation must preserve updates, overflow skips and saved state."""
import copy
import sys
from pathlib import Path

import numpy as np
import paddle
import pytest
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "ucast"))
from ucast_config import normalize_config  # noqa: E402
from ucast_optimization import HybridMuonAdamW  # noqa: E402
from ucast_optimization import _newton_schulz_tensor  # noqa: E402
from ucast_optimization import zeropower_newton_schulz  # noqa: E402


@pytest.fixture
def gpu():
    if not paddle.is_compiled_with_cuda() or not paddle.device.cuda.device_count():
        pytest.skip("Muon CINN requires a CUDA device")
    previous = paddle.get_device()
    paddle.set_device("gpu:0")
    try:
        yield
    finally:
        paddle.set_device(previous)


@pytest.mark.parametrize("ns_dtype", ["bfloat16", "float32"])
@pytest.mark.parametrize("shape", [(128, 128, 3, 3), (384, 128, 1, 1)])
def test_ns_compilation_preserves_rounding(gpu, ns_dtype, shape):
    compiled = paddle.jit.to_static(
        _newton_schulz_tensor, backend="CINN", full_graph=True
    )
    with paddle.no_grad():
        for gradient in (paddle.randn(shape), paddle.zeros(shape)):
            expected = zeropower_newton_schulz(gradient, ns_dtype=ns_dtype)
            actual = compiled(gradient, 5, ns_dtype)
            np.testing.assert_array_equal(actual.numpy(), expected.numpy())


def _assert_equal(expected, actual):
    if isinstance(expected, paddle.Tensor):
        np.testing.assert_array_equal(actual.numpy(), expected.numpy())
    elif isinstance(expected, dict):
        assert set(expected) == set(actual)
        for key in expected:
            _assert_equal(expected[key], actual[key])
    else:
        assert actual == expected


@pytest.mark.parametrize("ns_dtype", ["bfloat16", "float32"])
def test_muon_compilation_preserves_optimizer_resume(gpu, tmp_path, ns_dtype):
    class Model(paddle.nn.Layer):
        def __init__(self):
            super().__init__()
            self.hidden = paddle.nn.Conv2D(4, 8, 3)
            self.out_layer = paddle.nn.Linear(4, 3)

    eager, compiled = Model(), Model()
    compiled.set_state_dict(eager.state_dict())
    reference = HybridMuonAdamW(eager, ns_dtype=ns_dtype, gradient_clip_norm=1.0)
    candidate = HybridMuonAdamW(
        compiled, ns_dtype=ns_dtype, ns_use_cinn=True, gradient_clip_norm=1.0
    )
    for step in range(4):
        for a, b in zip(eager.parameters(), compiled.parameters()):
            gradient = paddle.randn(a.shape)
            a.grad, b.grad = gradient, gradient.clone()
        reference.schedule(2, 10)
        candidate.schedule(2, 10)
        reference.step()
        candidate.step()
        _assert_equal(eager.state_dict(), compiled.state_dict())
        _assert_equal(reference.state_dict(), candidate.state_dict())
        if step == 1:
            checkpoint = str(tmp_path / "optimizer.pdopt")
            paddle.save(candidate.state_dict(), checkpoint)
            candidate = HybridMuonAdamW(
                compiled,
                ns_dtype=ns_dtype,
                ns_use_cinn=True,
                gradient_clip_norm=1.0,
            )
            candidate.set_state_dict(paddle.load(checkpoint))
    snapshot = copy.deepcopy(candidate.state_dict())
    parameters = {k: v.clone() for k, v in compiled.state_dict().items()}
    candidate._set_auxiliary_var("found_inf", paddle.to_tensor([True]))
    candidate.step()
    _assert_equal(snapshot, candidate.state_dict())
    _assert_equal(parameters, compiled.state_dict())


def test_muon_cinn_default_preserves_checkpoint_signature():
    cfg = OmegaConf.load(
        Path(__file__).resolve().parents[2] / "examples/ucast/conf/ucast.yaml"
    )
    assert "ns_use_cinn" not in normalize_config(cfg).TRAIN.optimizer
    cfg.TRAIN.optimizer.muon_use_cinn = True
    assert normalize_config(cfg).TRAIN.optimizer.ns_use_cinn is True


def test_muon_cinn_rejects_cpu_parameters():
    previous = paddle.get_device()
    paddle.set_device("cpu")
    try:
        with pytest.raises(ValueError, match="GPU"):
            HybridMuonAdamW(paddle.nn.Linear(4, 3), ns_use_cinn=True)
    finally:
        paddle.set_device(previous)
