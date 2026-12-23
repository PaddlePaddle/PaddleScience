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

"""Focused unit tests for WeatherRF, STLDM, and Mosaic architecture fixes."""

import importlib.util
import sys
import types

import numpy as np
import paddle
import pytest
from omegaconf import OmegaConf

import ppsci
from ppsci.arch.mosaic import BottleneckConfig
from ppsci.arch.mosaic import ModelConfig
from ppsci.arch.mosaic import Mosaic
from ppsci.arch.mosaic import StageConfig
from ppsci.arch.stldm import STLDM
from ppsci.arch.weather_rf import AxialRoPE2D
from ppsci.arch.weather_rf import AxialRoPE3D
from ppsci.arch.weather_rf import Freud
from ppsci.arch.weather_rf import WeatherRF


def _make_fake_healpy():
    module = types.ModuleType("healpy")
    module.nside2npix = lambda nside: 12 * int(nside) * int(nside)

    def pix2ang(nside, ipix, nest=True):
        ipix = np.asarray(ipix, dtype=np.float64)
        npix = 12 * int(nside) * int(nside)
        z = 1.0 - 2.0 * (ipix + 0.5) / npix
        theta = np.arccos(np.clip(z, -1.0, 1.0))
        phi = np.mod(ipix * (np.pi * (3.0 - np.sqrt(5.0))), 2.0 * np.pi)
        return theta, phi

    module.pix2ang = pix2ang
    return module


@pytest.fixture
def ensure_healpy(monkeypatch):
    if importlib.util.find_spec("healpy") is None:
        monkeypatch.setitem(sys.modules, "healpy", _make_fake_healpy())


def _small_mosaic_dict():
    stage = {
        "nside": 2,
        "dim": 32,
        "num_heads": 4,
        "block_attn_size": 4,
        "sparse_block_size": 4,
        "sparse_block_count": 2,
        "encoder_depth": 2,
        "decoder_depth": 2,
        "mlp_ratio": 2.0,
        "gqa_ratio": 2,
    }
    bottleneck = {
        "nside": 1,
        "dim": 64,
        "num_heads": 4,
        "block_attn_size": 4,
        "sparse_block_size": 4,
        "sparse_block_count": 2,
        "depth": 1,
        "mlp_ratio": 2.0,
        "gqa_ratio": 2,
    }
    return {
        "dim": 32,
        "num_heads": 4,
        "k_neighbors": 3,
        "qk_norm": False,
        "rope": True,
        "rope_theta": 10000,
        "sparse_every": 2,
        "variables": ["u", "v"],
        "static_variables": ["orography"],
        "qkv_compress_ratio": 1,
        "cg_stage_cfgs": [stage],
        "bottleneck_cfg": bottleneck,
        "num_history_steps": 2,
        "noise_dim": 8,
    }


def _init_small_mosaic_geometry(model):
    longitude = paddle.arange(4, dtype="float32") * 90.0
    latitude = paddle.to_tensor([-60.0, 0.0, 60.0], dtype="float32")
    model.initialize_static_vars(paddle.zeros([4, 3, 1]), longitude, latitude)
    model.initialize_interpolation(longitude, latitude)


def test_weather_rf_rope_apply_does_not_shadow_layer_apply():
    paddle.seed(0)
    freud = Freud(sample_steps=2)
    visited_freud = []
    freud.apply(visited_freud.append)
    assert any(isinstance(layer, AxialRoPE2D) for layer in visited_freud)
    assert any(isinstance(layer, AxialRoPE3D) for layer in visited_freud)

    wrf = WeatherRF(context_frames=1, sample_steps=2, decoder_steps=2)
    visited_wrf = []
    wrf.apply(visited_wrf.append)
    assert any(isinstance(layer, AxialRoPE2D) for layer in visited_wrf)
    assert any(isinstance(layer, AxialRoPE3D) for layer in visited_wrf)

    x = paddle.randn([1, 4, 2, 16])
    theta = paddle.randn([1, 4, 2, 4])
    rot2d = AxialRoPE2D.apply_rotary(x, theta)
    rot3d = AxialRoPE3D.apply_rotary(x, theta)
    assert rot2d.shape == x.shape
    np.testing.assert_allclose(rot2d.numpy(), rot3d.numpy(), rtol=0.0, atol=0.0)


def test_freud_neighborhood_freeze_state_dict_and_eval_no_grad():
    paddle.seed(1)
    model = Freud(sample_steps=2)

    expected_frozen_keys = {
        f"unet.{level}.0.{idx}.self_attn.{param}"
        for level in ("down_levels", "up_levels")
        for idx in (0, 1)
        for param in ("scale", "qkv_proj.weight", "temporal_qkv_proj.weight")
    }
    state_keys = set(model.state_dict().keys())
    assert expected_frozen_keys.issubset(state_keys)

    named_params = dict(model.named_parameters())
    for key in expected_frozen_keys:
        assert named_params[key].stop_gradient is True
    assert named_params["unet.mid_level.0.self_attn.scale"].stop_gradient is False
    assert (
        named_params["unet.mid_level.0.self_attn.qkv_proj.weight"].stop_gradient
        is False
    )

    video = paddle.randn([1, 1, 2, 64, 64])
    model.train()
    out_train = model({"video": video})
    loss = out_train["loss"].mean()
    assert loss.stop_gradient is False
    loss.backward()

    missing_grads = [
        name
        for name, param in model.named_parameters()
        if not param.stop_gradient and param.grad is None
    ]
    assert missing_grads == []
    for name, param in model.named_parameters():
        if not param.stop_gradient:
            assert bool(paddle.isfinite(param.grad).all()), f"non-finite grad in {name}"

    # Eval-mode forward must not build an autograd graph even without outer no_grad.
    model.eval()
    eval_video = paddle.randn([1, 1, 2, 64, 64])
    eval_video.stop_gradient = False
    out_eval = model({"video": eval_video})
    assert out_eval["prediction"].shape == [1, 1, 2, 64, 64]
    assert out_eval["prediction"].stop_gradient is True
    assert bool(paddle.isfinite(out_eval["prediction"]).all())


def test_weather_rf_eval_no_grad_and_train_backward():
    paddle.seed(2)
    model = WeatherRF(context_frames=1, sample_steps=2, decoder_steps=2)

    video = paddle.randn([1, 1, 2, 64, 64])
    model.train()
    loss = model({"video": video})["loss"].mean()
    assert loss.stop_gradient is False
    loss.backward()

    missing_grads = [
        name
        for name, param in model.named_parameters()
        if not param.stop_gradient and param.grad is None
    ]
    assert missing_grads == []
    assert all(param.stop_gradient for param in model.first_stage.parameters())

    # Eval-mode forward and _forecast must not retain an autograd graph.
    model.eval()
    eval_video = paddle.randn([1, 1, 2, 64, 64])
    eval_video.stop_gradient = False
    pred = model({"video": eval_video})["prediction"]
    assert pred.shape == [1, 1, 2, 64, 64]
    assert pred.stop_gradient is True
    assert bool(paddle.isfinite(pred).all())


def test_stldm_last_condition_frozen_and_min_1x1_resolution():
    paddle.seed(3)
    model = STLDM(
        shape_in=(2, 1, 16, 16),
        shape_out=(2, 1, 16, 16),
        hidden_spatial=4,
        hidden_temporal=8,
        spatial_depth=2,
        temporal_depth=2,
        channel_multipliers=(1, 2, 4, 8),
        base_channels=4,
        patch_size=None,
        groups=2,
        heads=2,
        dim_head=4,
        mlp_ratio=2.0,
        timesteps=10,
        sampling_timesteps=2,
    )

    state_keys = set(model.state_dict().keys())
    for i in range(4):
        assert f"diff_unet.conditions.{i}.weight" in state_keys
        assert f"diff_unet.conditions.{i}.bias" in state_keys

    for param in model.diff_unet.conditions[-1].parameters():
        assert param.stop_gradient is True
    for conv in model.diff_unet.conditions[:-1]:
        for param in conv.parameters():
            assert param.stop_gradient is False

    frames = paddle.randn([1, 2, 1, 16, 16])
    targets = paddle.randn([1, 2, 1, 16, 16])
    model.train()
    losses = model.compute_losses(frames, targets)
    total_loss = sum(losses.values())
    assert bool(paddle.isfinite(total_loss).all())
    total_loss.backward()

    missing_denoiser_grads = [
        name
        for name, param in model.diff_unet.named_parameters()
        if not param.stop_gradient and param.grad is None
    ]
    assert missing_denoiser_grads == []

    model.eval()
    pred, baseline = model.sample(frames)
    assert pred.shape == [1, 2, 1, 16, 16]
    assert baseline.shape == [1, 2, 1, 16, 16]
    assert bool(paddle.isfinite(pred).all())


def test_mosaic_build_model_omegaconf_and_key_validation(ensure_healpy):
    paddle.seed(5)
    cfg = OmegaConf.create(
        {
            "name": "Mosaic",
            "config": _small_mosaic_dict(),
            "input_keys": ["state", "time"],
            "output_keys": ["forecast"],
            "num_noise_samples": 1,
        }
    )
    model = ppsci.arch.build_model(cfg)
    assert isinstance(model, Mosaic)
    assert isinstance(model.config, ModelConfig)
    assert isinstance(model.config.cg_stage_cfgs[0], StageConfig)
    assert isinstance(model.config.bottleneck_cfg, BottleneckConfig)
    assert model.input_keys == ("state", "time")
    assert model.output_keys == ("forecast",)

    _init_small_mosaic_geometry(model)
    inputs = {
        "state": paddle.randn([1, 1, 2, 4, 3, 2]),
        "time": paddle.rand([1, 1, 2]),
        "noise": paddle.randn([1, 8]),
    }
    out = model(inputs)
    assert out["forecast"].shape == [1, 1, 4, 3, 2]
    assert bool(paddle.isfinite(out["forecast"]).all())

    # Mapping with already-instantiated StageConfig and BottleneckConfig works.
    mixed = _small_mosaic_dict()
    mixed["cg_stage_cfgs"] = [StageConfig(**mixed["cg_stage_cfgs"][0])]
    mixed["bottleneck_cfg"] = BottleneckConfig(**mixed["bottleneck_cfg"])
    mixed_model = Mosaic(mixed, input_keys=["state", "time"], output_keys=["forecast"])
    assert isinstance(mixed_model.config.cg_stage_cfgs[0], StageConfig)
    assert isinstance(mixed_model.config.bottleneck_cfg, BottleneckConfig)
    assert mixed_model.input_keys == ("state", "time")
    assert mixed_model.output_keys == ("forecast",)

    # Invalid input_keys / output_keys raise descriptive ValueError.
    with pytest.raises(ValueError, match="input_keys"):
        Mosaic(_small_mosaic_dict(), input_keys=("state",))
    with pytest.raises(ValueError, match="input_keys"):
        Mosaic(_small_mosaic_dict(), input_keys=("a", "b", "c"))
    with pytest.raises(ValueError, match="output_keys"):
        Mosaic(_small_mosaic_dict(), output_keys=())
    with pytest.raises(ValueError, match="output_keys"):
        Mosaic(_small_mosaic_dict(), output_keys=("a", "b"))


def test_mosaic_recompute_frozen_preprocess_and_nonmutating_unet_stage(ensure_healpy):
    paddle.seed(6)
    model = Mosaic(_small_mosaic_dict(), num_noise_samples=1)
    _init_small_mosaic_geometry(model)

    # Freeze preprocess while keeping interp_to_hp trainable under recompute=True.
    for param in model.preprocess.parameters():
        param.stop_gradient = True
    for param in model.interp_to_hp.parameters():
        param.stop_gradient = False

    inputs = {
        "state": paddle.randn([1, 1, 2, 4, 3, 2]),
        "time": paddle.rand([1, 1, 2]),
        "noise": paddle.randn([1, 8]),
    }

    # Reference gradients without recompute.
    model.train()
    model.set_recompute(False)
    ref_out = model(inputs)["forecast"]
    ref_out.square().mean().backward()
    ref_grads = {
        name: param.grad.numpy().copy()
        for name, param in model.interp_to_hp.named_parameters()
    }
    model.clear_gradients()

    # Gradients with recompute enabled must still flow into interp_to_hp.
    model.set_recompute(True)
    rec_out = model(inputs)["forecast"]
    assert rec_out.stop_gradient is False
    np.testing.assert_allclose(rec_out.numpy(), ref_out.numpy(), rtol=0.0, atol=0.0)
    rec_out.square().mean().backward()
    assert all(param.grad is None for param in model.preprocess.parameters())
    for name, param in model.interp_to_hp.named_parameters():
        assert param.grad is not None, f"interp_to_hp.{name} lost gradient"
        assert bool(paddle.isfinite(param.grad).all())
        assert float(param.grad.abs().max()) > 0.0
        # Allow ~1e-6 FP32 tolerance in backward: CrossAttentionInterpolate uses
        # GPU gather_grad atomicAdd over shared neighbors (verified diff ~4e-9).
        np.testing.assert_allclose(
            param.grad.numpy(), ref_grads[name], rtol=1e-5, atol=1e-6
        )

    # _interpolate must not mutate caller's frozen tensor stop_gradient.
    model.clear_gradients()
    frozen_in = paddle.randn([12, 1, 32])
    frozen_in.stop_gradient = True
    interp_out = model._interpolate(model.interp_to_hp, frozen_in)
    assert frozen_in.stop_gradient is True
    assert interp_out.stop_gradient is False
    interp_out.square().mean().backward()
    assert all(param.grad is not None for param in model.interp_to_hp.parameters())

    # UNetStage.forward must not mutate caller's frozen tensor stop_gradient.
    stage = model.encoder_stages[0]
    stage.train()
    stage.enable_recompute = True
    stage.clear_gradients()
    stage_x = paddle.randn([12 * 2 * 2, 1, 32])
    stage_x.stop_gradient = True
    stage_z = paddle.randn([1, 8])
    stage_z.stop_gradient = True
    stage_out = stage(stage_x, stage_z)
    assert stage_x.stop_gradient is True
    assert stage_out.stop_gradient is False
    stage_out.square().mean().backward()
    assert all(
        param.grad is not None
        for param in stage.parameters()
        if not param.stop_gradient
    )

    # Fully frozen UNetStage keeps output detached and input untouched.
    for param in stage.parameters():
        param.stop_gradient = True
    frozen_stage_out = stage(stage_x, stage_z)
    assert stage_x.stop_gradient is True
    assert frozen_stage_out.stop_gradient is True
