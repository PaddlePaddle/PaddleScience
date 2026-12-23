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

"""Focused unit tests for Aurora, CVit, FactorizedSpectralConv, and PhysformerGPT2 fixes."""

from datetime import datetime

import numpy as np
import omegaconf
import paddle
import paddle.nn.functional as F
import pytest

from ppsci.arch.aurora.area import compute_patch_areas
from ppsci.arch.aurora.batch import Batch
from ppsci.arch.aurora.batch import Metadata
from ppsci.arch.aurora.model.aurora import Aurora
from ppsci.arch.aurora.model.aurora import AuroraV1p5
from ppsci.arch.aurora.model.aurora import AuroraV1p5Ensemble
from ppsci.arch.aurora.rollout import rollout
from ppsci.arch.cvit import CVit
from ppsci.arch.cvit import CVit1D
from ppsci.arch.fno_block import DomainPadding
from ppsci.arch.fno_block import FactorizedSpectralConv
from ppsci.arch.fno_block import FactorizedSpectralConv2d
from ppsci.arch.fno_block import FactorizedSpectralConv3d
from ppsci.arch.fno_block import FNOBlocks
from ppsci.arch.fno_block import SoftGating
from ppsci.arch.fno_block import resample
from ppsci.arch.fno_block import validate_scaling_factor
from ppsci.arch.physx_transformer import PhysformerGPT2


def _make_tiny_aurora_batch(height: int = 8, width: int = 8) -> Batch:
    return Batch(
        surf_vars={"2t": paddle.full([1, 2, height, width], 280.0, dtype="float32")},
        static_vars={"lsm": paddle.zeros([height, width], dtype="float32")},
        atmos_vars={
            "z": paddle.full([1, 2, 2, height, width], 50000.0, dtype="float32")
        },
        metadata=Metadata(
            lat=paddle.linspace(60.0, -60.0, height),
            lon=paddle.linspace(0.0, 270.0, width),
            time=(datetime(2024, 1, 1, 0, 0),),
            atmos_levels=(500, 700),
        ),
    )


def test_aurora_autocast_fresh_context_per_stage(device):
    """Aurora and AuroraV1p5 create fresh auto_cast contexts for encoder/backbone/decoder."""
    paddle.seed(31)
    common = dict(
        surf_vars=("2t",),
        static_vars=("lsm",),
        atmos_vars=("z",),
        window_size=(2, 2, 2),
        encoder_depths=(1, 1),
        encoder_num_heads=(2, 4),
        decoder_depths=(1, 1),
        decoder_num_heads=(4, 2),
        latent_levels=2,
        patch_size=2,
        embed_dim=16,
        num_heads=2,
        autocast=True,
        autocast_dtype=paddle.float16,
    )
    batch = _make_tiny_aurora_batch(8, 8)

    model = Aurora(**common, use_lora=False)
    model.autocast_encoder = True
    model.autocast_backbone = True
    model.autocast_decoder = True
    model.eval()
    with paddle.no_grad():
        pred1 = model(batch)
        pred2 = model(batch)
    for pred in (pred1, pred2):
        assert pred.surf_vars["2t"].shape == [1, 1, 8, 8]
        assert pred.atmos_vars["z"].shape == [1, 1, 2, 8, 8]
        assert np.all(np.isfinite(pred.surf_vars["2t"].numpy()))
        assert np.all(np.isfinite(pred.atmos_vars["z"].numpy()))

    # AuroraV1p5 enables autocast_encoder/backbone/decoder by default.
    model_v15 = AuroraV1p5(**common, output_only_surf_vars=())
    model_v15.eval()
    assert model_v15.autocast_encoder
    assert model_v15.autocast_backbone
    assert model_v15.autocast_decoder
    with paddle.no_grad():
        pred_v15 = model_v15(batch, lead_times=paddle.to_tensor([6.0]))
    assert pred_v15.surf_vars["2t"].shape == [1, 1, 8, 8]
    assert np.all(np.isfinite(pred_v15.surf_vars["2t"].numpy()))


def test_aurora_rollout_resets_noise_accumulation_on_exit(device):
    """rollout resets noise accumulation on normal completion, early break, and exception."""
    paddle.seed(32)
    model = AuroraV1p5Ensemble(
        surf_vars=("2t",),
        static_vars=("lsm",),
        atmos_vars=("z",),
        output_only_surf_vars=(),
        window_size=(2, 2, 2),
        encoder_depths=(1, 1),
        encoder_num_heads=(2, 4),
        decoder_depths=(1, 1),
        decoder_num_heads=(4, 2),
        latent_levels=2,
        patch_size=2,
        embed_dim=16,
        num_heads=2,
        autocast=False,
    )
    model.eval()
    batch = _make_tiny_aurora_batch(8, 8)

    with paddle.no_grad():
        # Normal completion
        preds = list(rollout(model, batch, steps=1, fine_lead_times=[3.0, 6.0]))
        assert len(preds) == 2
        assert not model.backbone._accumulate_noise
        assert model.backbone._noise_cache == []

        # Early exit via break
        for _ in rollout(model, batch, steps=2, fine_lead_times=[3.0, 6.0]):
            assert model.backbone._accumulate_noise
            assert len(model.backbone._noise_cache) == 2
            break
        assert not model.backbone._accumulate_noise
        assert model.backbone._noise_cache == []

        # Exception raised during active rollout
        gen = rollout(model, batch, steps=2, fine_lead_times=[3.0, 6.0])
        next(gen)
        assert model.backbone._accumulate_noise
        assert len(model.backbone._noise_cache) == 2
        with pytest.raises(RuntimeError, match="stop rollout"):
            gen.throw(RuntimeError("stop rollout"))
        assert not model.backbone._accumulate_noise
        assert model.backbone._noise_cache == []


def test_cvit1d_and_cvit_grid_softmax_stability_and_equivalence(device):
    """CVit1D and CVit grid embeddings avoid NaN on coarse/out-of-range coords and match exp/sum when stable."""
    paddle.seed(37)

    # 1D: coarse grid + out-of-range & midpoint coords must remain finite (no 0/0 NaN).
    model_1d = CVit1D(
        input_keys=["u", "y"],
        output_keys=["s"],
        spatial_dims=8,
        in_dim=2,
        coords_dim=1,
        patch_size=(4,),
        grid_size=(8,),
        latent_dim=8,
        emb_dim=16,
        depth=1,
        num_heads=2,
        dec_emb_dim=16,
        dec_num_heads=2,
        dec_depth=1,
        num_mlp_layers=1,
        out_dim=2,
        embedding_type="grid",
    )
    model_1d.eval()
    x_1d = paddle.randn([2, 8, 2], dtype="float32")
    coords_1d_far = paddle.to_tensor(
        [[-5.0], [-0.5], [0.5 / 7.0], [0.5], [2.5], [10.0]], dtype="float32"
    )
    with paddle.no_grad():
        out_1d_far = model_1d({"u": x_1d, "y": coords_1d_far})["s"]
    assert out_1d_far.shape == [2, 6, 2]
    assert np.all(np.isfinite(out_1d_far.numpy()))

    # 1D: close query points where exp(-1e5 * d2) does not underflow -> matches manual exp/sum.
    model_1d_fine = CVit1D(
        input_keys=["u", "y"],
        output_keys=["s"],
        spatial_dims=8,
        in_dim=2,
        coords_dim=1,
        patch_size=(4,),
        grid_size=(32,),
        latent_dim=8,
        emb_dim=16,
        depth=1,
        num_heads=2,
        dec_emb_dim=16,
        dec_num_heads=2,
        dec_depth=1,
        num_mlp_layers=1,
        out_dim=2,
        embedding_type="grid",
    )
    model_1d_fine.eval()
    grid_1d = model_1d_fine.grid
    coords_1d_close = paddle.stack(
        [
            0.5 * (grid_1d[0] + grid_1d[1]),
            0.48 * grid_1d[3] + 0.52 * grid_1d[4],
            grid_1d[10] + 1e-4,
        ]
    ).unsqueeze(-1)
    with paddle.no_grad():
        d2_1d = (coords_1d_close - grid_1d.unsqueeze(0)) ** 2
        exp_1d = paddle.exp(-1e5 * d2_1d)
        assert float(exp_1d.sum(axis=1).min().numpy()) > 0.0
        w_manual_1d = exp_1d / exp_1d.sum(axis=1, keepdim=True)
        expected_1d = paddle.einsum("ic,pi->pc", model_1d_fine.latents, w_manual_1d)

        captured_1d = []
        hook_1d = model_1d_fine.fc.register_forward_pre_hook(
            lambda layer, inp: captured_1d.append(inp[0].clone())
        )
        try:
            out_1d_close = model_1d_fine({"u": x_1d, "y": coords_1d_close})["s"]
        finally:
            hook_1d.remove()
        assert np.all(np.isfinite(out_1d_close.numpy()))
        # F.softmax shifts by max before exp; float32 rounding vs raw exp/sum is <= 1e-6.
        np.testing.assert_allclose(
            captured_1d[0].numpy(), expected_1d.numpy(), rtol=1e-6, atol=1e-6
        )

    # 2D: coarse grid + out-of-range & cell-center coords must remain finite (no 0/0 NaN).
    model_2d = CVit(
        input_keys=["u", "y"],
        output_keys=["s"],
        in_dim=2,
        coords_dim=2,
        spatial_dims=[2, 8, 8],
        patch_size=(1, 4, 4),
        grid_size=(8, 8),
        latent_dim=8,
        emb_dim=16,
        depth=1,
        num_heads=2,
        dec_emb_dim=16,
        dec_num_heads=2,
        dec_depth=1,
        num_mlp_layers=1,
        out_dim=2,
        embedding_type="grid",
    )
    model_2d.eval()
    x_2d = paddle.randn([2, 2, 8, 8, 2], dtype="float32")
    coords_2d_far = paddle.to_tensor(
        [
            [-4.0, -4.0],
            [-0.5, 1.5],
            [0.5 / 7.0, 0.5 / 7.0],
            [0.5, 0.5],
            [3.0, 8.0],
        ],
        dtype="float32",
    )
    with paddle.no_grad():
        out_2d_far = model_2d({"u": x_2d, "y": coords_2d_far})["s"]
    assert out_2d_far.shape == [2, 5, 2]
    assert np.all(np.isfinite(out_2d_far.numpy()))

    # 2D: close query points where exp(-1e5 * d2) does not underflow -> matches manual exp/sum.
    model_2d_fine = CVit(
        input_keys=["u", "y"],
        output_keys=["s"],
        in_dim=2,
        coords_dim=2,
        spatial_dims=[2, 8, 8],
        patch_size=(1, 4, 4),
        grid_size=(32, 32),
        latent_dim=8,
        emb_dim=16,
        depth=1,
        num_heads=2,
        dec_emb_dim=16,
        dec_num_heads=2,
        dec_depth=1,
        num_mlp_layers=1,
        out_dim=2,
        embedding_type="grid",
    )
    model_2d_fine.eval()
    grid_2d = model_2d_fine.grid
    coords_2d_close = paddle.stack(
        [
            0.5 * (grid_2d[0] + grid_2d[1]),
            0.48 * grid_2d[35] + 0.52 * grid_2d[36],
            grid_2d[100] + 1e-4,
        ]
    )
    with paddle.no_grad():
        d2_2d = ((coords_2d_close.unsqueeze(1) - grid_2d.unsqueeze(0)) ** 2).sum(axis=2)
        exp_2d = paddle.exp(-1e5 * d2_2d)
        assert float(exp_2d.sum(axis=1).min().numpy()) > 0.0
        w_manual_2d = exp_2d / exp_2d.sum(axis=1, keepdim=True)
        expected_2d = paddle.einsum("ic,pi->pc", model_2d_fine.latents, w_manual_2d)

        captured_2d = []
        hook_2d = model_2d_fine.fc.register_forward_pre_hook(
            lambda layer, inp: captured_2d.append(inp[0].clone())
        )
        try:
            out_2d_close = model_2d_fine({"u": x_2d, "y": coords_2d_close})["s"]
        finally:
            hook_2d.remove()
        assert np.all(np.isfinite(out_2d_close.numpy()))
        # F.softmax shifts by max before exp; float32 rounding vs raw exp/sum is <= 1e-6.
        np.testing.assert_allclose(
            captured_2d[0].numpy(), expected_2d.numpy(), rtol=1e-6, atol=1e-6
        )


def _make_identity_spectral_conv(
    channels: int,
    n_modes,
    *,
    max_n_modes=None,
    separable: bool = False,
    output_scaling_factor=None,
) -> FactorizedSpectralConv:
    conv = FactorizedSpectralConv(
        in_channels=channels,
        out_channels=channels,
        n_modes=n_modes,
        max_n_modes=max_n_modes,
        bias=False,
        separable=separable,
        output_scaling_factor=output_scaling_factor,
    )
    with paddle.no_grad():
        w = conv.weight[0]
        w.real.zero_()
        w.imag.zero_()
        if separable:
            w.real.fill_(1.0)
        else:
            for c in range(channels):
                w.real[c, c] = 1.0
    return conv


@pytest.mark.parametrize("separable", [False, True])
def test_factorized_spectral_conv_centered_modes_and_ifftshift(device, separable):
    """FactorizedSpectralConv preserves DC, low-frequency cosines, and full-spectrum signals across even/odd sizes and modes."""
    paddle.seed(41)

    # 1D: even and odd lengths (float32 rfft -> irfft round-trip error <= 1e-5)
    for width in (6, 7):
        conv_1d = _make_identity_spectral_conv(2, (width,), separable=separable)
        x_1d = paddle.randn([2, 2, width], dtype="float32")
        np.testing.assert_allclose(
            conv_1d(x_1d).numpy(), x_1d.numpy(), rtol=1e-5, atol=1e-5
        )

    # 2D: all even/odd (H, W) with even/odd (mh, mw)
    for height, width in ((6, 6), (7, 6), (6, 7), (7, 7), (8, 6)):
        # Full-spectrum reconstruction (float32 rfftn -> irfftn round-trip error <= 1e-5)
        conv_full = _make_identity_spectral_conv(
            2, (height, width), separable=separable
        )
        x_full = paddle.randn([2, 2, height, width], dtype="float32")
        np.testing.assert_allclose(
            conv_full(x_full).numpy(), x_full.numpy(), rtol=1e-5, atol=1e-5
        )

        # Truncated modes: DC constancy + cos(2*pi*y/H) preservation for mh >= 3
        for mh in (1, 3, 4):
            for mw in (2, 3, 4):
                conv = _make_identity_spectral_conv(2, (mh, mw), separable=separable)
                dc = paddle.full([1, 2, height, width], 3.25, dtype="float32")
                np.testing.assert_allclose(
                    conv(dc).numpy(), dc.numpy(), rtol=1e-5, atol=1e-5
                )
                if mh >= 3:
                    yy = paddle.arange(height, dtype="float32")
                    cos_y = (
                        paddle.cos(2.0 * np.pi * yy / height)
                        .reshape([1, 1, height, 1])
                        .expand([1, 2, height, width])
                    )
                    np.testing.assert_allclose(
                        conv(cos_y).numpy(), cos_y.numpy(), rtol=1e-5, atol=1e-5
                    )

    # 3D with odd spatial dims: full-spectrum exact reconstruction and cosine preservation
    for shape in ((5, 6, 7), (6, 5, 7)):
        conv_3d = _make_identity_spectral_conv(2, shape, separable=separable)
        x_3d = paddle.randn([1, 2, *shape], dtype="float32")
        np.testing.assert_allclose(
            conv_3d(x_3d).numpy(), x_3d.numpy(), rtol=1e-5, atol=1e-5
        )

        conv_3d_trunc = _make_identity_spectral_conv(2, (3, 3, 4), separable=separable)
        d0, d1, d2 = shape
        y0 = paddle.arange(d0, dtype="float32")
        cos_3d = (
            paddle.cos(2.0 * np.pi * y0 / d0)
            .reshape([1, 1, d0, 1, 1])
            .expand([1, 2, d0, d1, d2])
        )
        np.testing.assert_allclose(
            conv_3d_trunc(cos_3d).numpy(), cos_3d.numpy(), rtol=1e-5, atol=1e-5
        )

    # Dynamic narrowing (max_n_modes > n_modes) with odd/even combinations
    for max_modes in ((8, 8), (7, 7)):
        for narrowed in ((3, 3), (4, 5)):
            conv_dyn = _make_identity_spectral_conv(2, max_modes, separable=separable)
            conv_dyn.n_modes = narrowed
            for height, width in ((8, 8), (7, 9)):
                dc = paddle.full([1, 2, height, width], 2.5, dtype="float32")
                np.testing.assert_allclose(
                    conv_dyn(dc).numpy(), dc.numpy(), rtol=1e-5, atol=1e-5
                )
                yy = paddle.arange(height, dtype="float32")
                cos_y = (
                    paddle.cos(2.0 * np.pi * yy / height)
                    .reshape([1, 1, height, 1])
                    .expand([1, 2, height, width])
                )
                np.testing.assert_allclose(
                    conv_dyn(cos_y).numpy(), cos_y.numpy(), rtol=1e-5, atol=1e-5
                )

    # output_scaling_factor and explicit output_shape
    conv_scaled = _make_identity_spectral_conv(
        2, (3, 4), separable=separable, output_scaling_factor=0.5
    )
    x_in = paddle.randn([1, 2, 8, 8], dtype="float32")
    y_scaled = conv_scaled(x_in)
    assert y_scaled.shape == [1, 2, 4, 4]
    assert np.all(np.isfinite(y_scaled.numpy()))
    y_explicit = conv_scaled(x_in, output_shape=(5, 6))
    assert y_explicit.shape == [1, 2, 5, 6]
    assert np.all(np.isfinite(y_explicit.numpy()))


def test_physformer_gpt2_generate_uses_sliding_context_window(device):
    """PhysformerGPT2.generate attends over x[:, -num_ctx:] and matches direct forward_tensor."""
    paddle.seed(47)
    num_ctx = 4
    model = PhysformerGPT2(
        input_keys=("embeds",),
        output_keys=("pred_embeds",),
        num_layers=2,
        num_ctx=num_ctx,
        embed_size=16,
        num_heads=2,
    )
    model.eval()

    # Mutating an earlier token inside the context window must change generated predictions.
    x_ctx = paddle.randn([2, num_ctx, 16], dtype="float32")
    x_mut = x_ctx.clone()
    x_mut[:, 0, :] = -x_mut[:, 0, :] * 3.0 + paddle.randn([2, 16], dtype="float32")

    gen_base = model.generate(x_ctx, max_length=num_ctx + 3)
    gen_mut = model.generate(x_mut, max_length=num_ctx + 3)
    assert gen_base.shape == [2, num_ctx + 3, 16]
    assert (
        np.max(np.abs(gen_base[:, num_ctx:].numpy() - gen_mut[:, num_ctx:].numpy()))
        > 1e-3
    )

    # Single-step rollout matches direct forward_tensor(x[:, -num_ctx:]) bitwise.
    for seq_len in (1, 3, num_ctx, num_ctx + 2):
        x_seq = paddle.randn([2, seq_len, 16], dtype="float32")
        gen_one = model.generate(x_seq, max_length=seq_len + 1)
        with paddle.no_grad():
            direct = model.forward_tensor(x_seq[:, -num_ctx:])[0][:, -1:]
        np.testing.assert_allclose(
            gen_one[:, -1:].numpy(), direct.numpy(), rtol=0.0, atol=0.0
        )

    # Multi-step rollout starting from length 1 matches iterative sliding-window forward_tensor bitwise.
    x_start = paddle.randn([2, 1, 16], dtype="float32")
    gen_rollout = model.generate(x_start, max_length=num_ctx + 3)
    ref_seq = x_start
    with paddle.no_grad():
        for _ in range(num_ctx + 2):
            nxt = model.forward_tensor(ref_seq[:, -num_ctx:])[0][:, -1:]
            ref_seq = paddle.concat([ref_seq, nxt], axis=1)
    np.testing.assert_allclose(gen_rollout.numpy(), ref_seq.numpy(), rtol=0.0, atol=0.0)

    # Tokens older than num_ctx do not affect the next generated token, while the oldest
    # token still inside the window does.
    x_long = paddle.randn([2, num_ctx + 2, 16], dtype="float32")
    delta = paddle.randn([2, 16], dtype="float32") * 3.0
    x_long_old = x_long.clone()
    x_long_old[:, 0, :] = -x_long_old[:, 0, :] + delta
    x_long_in_window = x_long.clone()
    x_long_in_window[:, 2, :] = -x_long_in_window[:, 2, :] + delta

    step_ref = model.generate(x_long, max_length=num_ctx + 3)[:, -1:]
    step_old = model.generate(x_long_old, max_length=num_ctx + 3)[:, -1:]
    step_in_win = model.generate(x_long_in_window, max_length=num_ctx + 3)[:, -1:]
    np.testing.assert_allclose(step_old.numpy(), step_ref.numpy(), rtol=0.0, atol=0.0)
    assert np.max(np.abs(step_in_win.numpy() - step_ref.numpy())) > 1e-3


def test_aurora_batch_crop_2d_and_1d_lat_lon(device):
    """Batch.crop crops both 2D lat/lon grids and preserves 1D lon unchanged."""
    lat_1d = paddle.linspace(60.0, -60.0, 5, dtype="float32")
    lon_1d = paddle.linspace(0.0, 270.0, 4, dtype="float32")
    lat_2d, lon_2d = paddle.meshgrid(lat_1d, lon_1d)

    batch_2d = Batch(
        surf_vars={"2t": paddle.full([1, 2, 5, 4], 280.0, dtype="float32")},
        static_vars={"lsm": paddle.zeros([5, 4], dtype="float32")},
        atmos_vars={"z": paddle.full([1, 2, 2, 5, 4], 50000.0, dtype="float32")},
        metadata=Metadata(
            lat=lat_2d,
            lon=lon_2d,
            time=(datetime(2024, 1, 1, 0, 0),),
            atmos_levels=(500, 700),
        ),
    )
    cropped_2d = batch_2d.crop(patch_size=4)
    assert cropped_2d.spatial_shape == [4, 4]
    assert cropped_2d.metadata.lat.shape == [4, 4]
    assert cropped_2d.metadata.lon.shape == [4, 4]
    np.testing.assert_allclose(
        cropped_2d.metadata.lat.numpy(), lat_2d[:-1].numpy(), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        cropped_2d.metadata.lon.numpy(), lon_2d[:-1].numpy(), rtol=0.0, atol=0.0
    )
    areas = compute_patch_areas(cropped_2d.metadata.lat, cropped_2d.metadata.lon)
    assert areas.shape == [4, 4]
    assert bool(paddle.isfinite(areas).all())
    assert float(areas.min().numpy()) > 0.0

    batch_1d = _make_tiny_aurora_batch(height=5, width=4)
    cropped_1d = batch_1d.crop(patch_size=4)
    assert cropped_1d.spatial_shape == [4, 4]
    assert cropped_1d.metadata.lat.shape == [4]
    assert cropped_1d.metadata.lon.shape == [4]
    np.testing.assert_allclose(
        cropped_1d.metadata.lat.numpy(),
        batch_1d.metadata.lat[:-1].numpy(),
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        cropped_1d.metadata.lon.numpy(),
        batch_1d.metadata.lon.numpy(),
        rtol=0.0,
        atol=0.0,
    )


def test_domain_padding_mode_validation_and_scaling_factor(device):
    """DomainPadding validates padding_mode and accepts tuple/ListConfig scaling factors."""
    with pytest.raises(ValueError, match="symmetric.*one-sided"):
        DomainPadding(domain_padding=0.25, padding_mode="invalid")

    # validate_scaling_factor with n_layers=None vs n_layers!=None
    assert validate_scaling_factor((2, 3), n_dim=2, n_layers=None) == [2.0, 3.0]
    assert validate_scaling_factor(
        omegaconf.OmegaConf.create([2, 3]), n_dim=2, n_layers=None
    ) == [2.0, 3.0]
    assert validate_scaling_factor((2,), n_dim=2, n_layers=None) == [2.0, 2.0]
    assert validate_scaling_factor([2], n_dim=2, n_layers=None) == [2.0, 2.0]
    assert validate_scaling_factor((2, 3, 4), n_dim=2, n_layers=None) is None
    assert validate_scaling_factor([[2, 2]], n_dim=2, n_layers=None) is None
    assert validate_scaling_factor([0.5, 2.0], n_dim=2, n_layers=2) == [
        [0.5, 0.5],
        [2.0, 2.0],
    ]
    assert validate_scaling_factor([[0.5, 1.0], [2.0, 1.0]], n_dim=2, n_layers=2) == [
        [0.5, 1.0],
        [2.0, 1.0],
    ]

    # Scalar, list, tuple, and ListConfig output_scaling_factor behave identically in DomainPadding.
    x = paddle.randn([1, 2, 8, 8], dtype="float32")
    ref_dp = DomainPadding(
        domain_padding=0.25, padding_mode="symmetric", output_scaling_factor=[2, 2]
    )
    ref_padded = ref_dp.pad(x)
    scaled_padded = F.interpolate(ref_padded, scale_factor=2.0, mode="nearest")
    ref_unpadded = ref_dp.unpad(scaled_padded)
    assert ref_unpadded.shape == [1, 2, 16, 16]

    for scale in (2, (2, 2), omegaconf.OmegaConf.create([2, 2])):
        dp = DomainPadding(
            domain_padding=0.25, padding_mode="symmetric", output_scaling_factor=scale
        )
        padded = dp.pad(x)
        np.testing.assert_allclose(
            padded.numpy(), ref_padded.numpy(), rtol=0.0, atol=0.0
        )
        unpadded = dp.unpad(scaled_padded)
        np.testing.assert_allclose(
            unpadded.numpy(), ref_unpadded.numpy(), rtol=0.0, atol=0.0
        )


def test_fno_transform_equal_shape_and_resample_1d_3d(device):
    """FactorizedSpectralConv.transform short-circuits equal shapes and resample handles 1D and 3D odd/size-1 shapes."""
    paddle.seed(53)
    conv = FactorizedSpectralConv(
        in_channels=2, out_channels=2, n_modes=(4, 4), output_scaling_factor=1.0
    )
    x2d = paddle.randn([2, 2, 8, 8], dtype="float32")
    out_same = conv.transform(x2d)
    assert out_same is x2d
    out_explicit_same = conv.transform(x2d, output_shape=(8, 8))
    assert out_explicit_same is x2d

    # 1D resample uses NCW linear interpolation cleanly.
    x1d = paddle.randn([2, 3, 8], dtype="float32")
    y1d = resample(x1d, res_scale=1.5, axis=[2])
    expected_1d = F.interpolate(
        x1d, size=(12,), mode="linear", align_corners=True, data_format="NCW"
    )
    assert y1d.shape == [2, 3, 12]
    np.testing.assert_allclose(y1d.numpy(), expected_1d.numpy(), rtol=0.0, atol=0.0)
    y1d_explicit = resample(x1d, res_scale=1.0, axis=[2], output_shape=(12,))
    np.testing.assert_allclose(
        y1d_explicit.numpy(), expected_1d.numpy(), rtol=0.0, atol=0.0
    )

    # 3D resample: even & odd identity reconstruction (float32 rfftn->irfftn error <= 1e-5).
    for shape in ((6, 6, 6), (5, 5, 5), (5, 6, 7)):
        x3d = paddle.randn([1, 2, *shape], dtype="float32")
        y3d = resample(x3d, res_scale=1.0, axis=[2, 3, 4])
        assert y3d.shape == [1, 2, *shape]
        np.testing.assert_allclose(y3d.numpy(), x3d.numpy(), rtol=1e-5, atol=1e-5)

    # 3D resample with odd downsampling preserves low-frequency cosine along axis 2.
    y0 = paddle.arange(7, dtype="float32")
    cos_7 = (
        paddle.cos(2.0 * np.pi * y0 / 7.0)
        .reshape([1, 1, 7, 1, 1])
        .expand([1, 2, 7, 7, 7])
    )
    cos_5 = resample(cos_7, res_scale=1.0, axis=[2, 3, 4], output_shape=(5, 5, 5))
    y0_5 = paddle.arange(5, dtype="float32")
    expected_cos_5 = (
        paddle.cos(2.0 * np.pi * y0_5 / 5.0)
        .reshape([1, 1, 5, 1, 1])
        .expand([1, 2, 5, 5, 5])
    )
    assert cos_5.shape == [1, 2, 5, 5, 5]
    np.testing.assert_allclose(
        cos_5.numpy(), expected_cos_5.numpy(), rtol=1e-5, atol=1e-5
    )

    # 3D resample with size-1 spatial axis (m == 1) does not crash and preserves DC.
    dc_456 = paddle.full([1, 2, 4, 5, 6], 2.75, dtype="float32")
    y_to_1 = resample(dc_456, res_scale=1.0, axis=[2, 3, 4], output_shape=(1, 5, 6))
    assert y_to_1.shape == [1, 2, 1, 5, 6]
    np.testing.assert_allclose(
        y_to_1.numpy(),
        np.full((1, 2, 1, 5, 6), 2.75, dtype=np.float32),
        rtol=1e-5,
        atol=1e-5,
    )
    dc_156 = paddle.full([1, 2, 1, 5, 6], 2.75, dtype="float32")
    y_from_1 = resample(dc_156, res_scale=1.0, axis=[2, 3, 4], output_shape=(4, 5, 6))
    assert y_from_1.shape == [1, 2, 4, 5, 6]
    np.testing.assert_allclose(
        y_from_1.numpy(),
        np.full((1, 2, 4, 5, 6), 2.75, dtype=np.float32),
        rtol=1e-5,
        atol=1e-5,
    )


@pytest.mark.parametrize("separable", [False, True])
def test_factorized_spectral_conv_2d_3d_odd_modes_match_generic(device, separable):
    """FactorizedSpectralConv2d/3d handle even, odd, and size-1 n_modes and match FactorizedSpectralConv."""
    paddle.seed(59)
    x2d = paddle.randn([2, 2, 8, 8], dtype="float32")
    for n_modes in ((4, 4), (5, 5), (5, 4), (4, 5), (1, 1), (1, 4)):
        conv2d = FactorizedSpectralConv2d(
            in_channels=2,
            out_channels=2,
            n_modes=n_modes,
            bias=False,
            separable=separable,
        )
        ref = FactorizedSpectralConv(
            in_channels=2,
            out_channels=2,
            n_modes=n_modes,
            bias=False,
            separable=separable,
        )
        ref.set_state_dict(conv2d.state_dict())
        out2d = conv2d(x2d)
        out_ref = ref(x2d)
        assert out2d.shape == [2, 2, 8, 8]
        assert np.all(np.isfinite(out2d.numpy()))
        np.testing.assert_allclose(out2d.numpy(), out_ref.numpy(), rtol=0.0, atol=0.0)

    x3d = paddle.randn([1, 2, 6, 6, 6], dtype="float32")
    for n_modes in ((4, 4, 4), (3, 3, 3), (1, 3, 3), (3, 1, 3), (1, 1, 1)):
        conv3d = FactorizedSpectralConv3d(
            in_channels=2,
            out_channels=2,
            n_modes=n_modes,
            bias=False,
            separable=separable,
        )
        ref = FactorizedSpectralConv(
            in_channels=2,
            out_channels=2,
            n_modes=n_modes,
            bias=False,
            separable=separable,
        )
        ref.set_state_dict(conv3d.state_dict())
        out3d = conv3d(x3d)
        out_ref = ref(x3d)
        assert out3d.shape == [1, 2, 6, 6, 6]
        assert np.all(np.isfinite(out3d.numpy()))
        np.testing.assert_allclose(out3d.numpy(), out_ref.numpy(), rtol=0.0, atol=0.0)


def test_fno_blocks_invalid_norm_and_soft_gating_errors(device):
    """FNOBlocks lists ada_in (not layer_norm) for invalid norm; SoftGating formats error cleanly."""
    with pytest.raises(ValueError, match="ada_in") as exc_info:
        FNOBlocks(in_channels=2, out_channels=2, n_modes=(4, 4), norm="bad_norm")
    assert "layer_norm" not in str(exc_info.value)

    with pytest.raises(ValueError, match="out_features = 3 but"):
        SoftGating(in_features=2, out_features=3)
