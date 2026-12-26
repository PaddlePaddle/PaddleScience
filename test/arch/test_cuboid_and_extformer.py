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

"""Focused unit tests for CuboidTransformer and ExtFormerMoE fixes."""

import inspect
import typing
from typing import Any
from typing import Dict
from typing import Optional
from typing import Union

import numpy as np
import paddle
import paddle.nn as nn
import pytest

from ppsci.arch import climateformer
from ppsci.arch import crystalgraphconvnet
from ppsci.arch import cuboid_transformer
from ppsci.arch import cuboid_transformer_decoder
from ppsci.arch import cuboid_transformer_encoder
from ppsci.arch import cuboid_transformer_utils
from ppsci.arch import extformer_moe_cuboid
from ppsci.arch import extformer_moe_cuboid_decoder
from ppsci.arch import extformer_moe_cuboid_encoder
from ppsci.arch import extformer_moe_cuboid_utils
from ppsci.arch import extformer_moe_utils
from ppsci.arch import meteoformer
from ppsci.arch import preformer


@pytest.mark.parametrize(
    "utils_mod",
    [cuboid_transformer_utils, extformer_moe_cuboid_utils],
)
def test_round_to_multiples_and_non_multiples(utils_mod):
    cases = [
        (0, 4, 0),
        (1, 4, 4),
        (4, 4, 4),
        (5, 4, 8),
        (7, 4, 8),
        (8, 4, 8),
        (0, 3, 0),
        (1, 3, 3),
        (2, 3, 3),
        (3, 3, 3),
        (4, 3, 6),
        (6, 3, 6),
    ]
    for dat, c, expected in cases:
        assert utils_mod.round_to(dat, c) == expected


def _assert_all_leaky_relus_have_slope_0_1(layer: nn.Layer):
    leaky_layers = [m for m in layer.sublayers() if isinstance(m, nn.LeakyReLU)]
    assert len(leaky_layers) > 0
    probe = paddle.to_tensor([-1.0], dtype="float32")
    for act in leaky_layers:
        np.testing.assert_allclose(
            act(probe).numpy(), np.array([-0.1], dtype=np.float32), rtol=0.0, atol=0.0
        )


@pytest.mark.parametrize("initial_downsample_type", ["conv", "stack_conv"])
def test_default_activation_construction_and_forward(initial_downsample_type):
    common = dict(
        input_shape=(2, 4, 4, 1),
        target_shape=(2, 4, 4, 1),
        base_units=16,
        num_heads=2,
        enc_depth=[1, 1],
        dec_depth=[1, 1],
        num_global_vectors=2,
        initial_downsample_type=initial_downsample_type,
        checkpoint_level=0,
    )
    x = paddle.randn([1, 2, 4, 4, 1])

    ct_model = cuboid_transformer.CuboidTransformer(
        input_keys=("x",),
        output_keys=("y",),
        **common,
    )
    for sub in (
        ct_model.initial_encoder,
        ct_model.encoder,
        ct_model.decoder,
        ct_model.final_decoder,
    ):
        _assert_all_leaky_relus_have_slope_0_1(sub)
    with paddle.no_grad():
        ct_out = ct_model({"x": x})
    assert ct_out["y"].shape == [1, 2, 4, 4, 1]
    assert bool(paddle.isfinite(ct_out["y"]).all())

    moe_model = extformer_moe_cuboid.ExtFormerMoECuboid(
        input_keys=("x",),
        output_keys=("y", "aux_loss", "rank_loss"),
        **common,
    )
    for sub in (
        moe_model.initial_encoder,
        moe_model.encoder,
        moe_model.decoder,
        moe_model.final_decoder,
    ):
        _assert_all_leaky_relus_have_slope_0_1(sub)
    with paddle.no_grad():
        moe_out = moe_model({"x": x})
    assert moe_out["y"].shape == [1, 2, 4, 4, 1]
    assert bool(paddle.isfinite(moe_out["y"]).all())


@pytest.mark.parametrize(
    "enc_mod,dec_mod",
    [
        (cuboid_transformer_encoder, cuboid_transformer_decoder),
        (extformer_moe_cuboid_encoder, extformer_moe_cuboid_decoder),
    ],
)
def test_encoder_decoder_blocks_default_activation(enc_mod, dec_mod):
    self_block = enc_mod.StackCuboidSelfAttentionBlock(
        dim=16,
        num_heads=2,
        block_cuboid_size=[(2, 2, 2)],
        block_shift_size=[(0, 0, 0)],
        block_strategy=[("l", "l", "l")],
        checkpoint_level=0,
    )
    _assert_all_leaky_relus_have_slope_0_1(self_block)

    cross_block = dec_mod.StackCuboidCrossAttentionBlock(
        dim=16,
        num_heads=2,
        block_cuboid_hw=[(2, 2)],
        block_shift_hw=[(0, 0)],
        block_n_temporal=[1],
        block_strategy=[("l", "l", "l")],
        checkpoint_level=0,
    )
    _assert_all_leaky_relus_have_slope_0_1(cross_block)

    encoder = enc_mod.CuboidTransformerEncoder(
        input_shape=(2, 4, 4, 16),
        base_units=16,
        depth=[1],
        block_cuboid_size=[(2, 2, 2)],
        block_shift_size=[(0, 0, 0)],
        block_strategy=[("l", "l", "l")],
        num_heads=2,
        checkpoint_level=0,
    )
    _assert_all_leaky_relus_have_slope_0_1(encoder)

    decoder = dec_mod.CuboidTransformerDecoder(
        target_temporal_length=2,
        mem_shapes=encoder.get_mem_shapes(),
        depth=[1],
        block_self_cuboid_size=[(2, 2, 2)],
        block_self_shift_size=[(0, 0, 0)],
        block_self_cuboid_strategy=[("l", "l", "l")],
        block_cross_cuboid_hw=[(2, 2)],
        block_cross_shift_hw=[(0, 0)],
        block_cross_n_temporal=[1],
        block_cross_cuboid_strategy=[("l", "l", "l")],
        num_heads=2,
        checkpoint_level=0,
    )
    _assert_all_leaky_relus_have_slope_0_1(decoder)


@pytest.mark.parametrize("initial_downsample_type", ["conv", "stack_conv"])
def test_leaky_relu_uses_slope_0_1(initial_downsample_type):
    act_name = "leaky_relu"
    common = dict(
        input_shape=(2, 4, 4, 1),
        target_shape=(2, 4, 4, 1),
        base_units=16,
        num_heads=2,
        enc_depth=[1],
        dec_depth=[1],
        num_global_vectors=0,
        initial_downsample_type=initial_downsample_type,
        initial_downsample_activation=act_name,
        ffn_activation=act_name,
        checkpoint_level=0,
    )
    ct_model = cuboid_transformer.CuboidTransformer(
        input_keys=("x",),
        output_keys=("y",),
        **common,
    )
    _assert_all_leaky_relus_have_slope_0_1(ct_model)

    moe_model = extformer_moe_cuboid.ExtFormerMoECuboid(
        input_keys=("x",),
        output_keys=("y", "aux_loss", "rank_loss"),
        **common,
    )
    _assert_all_leaky_relus_have_slope_0_1(moe_model)

    for enc_mod in (cuboid_transformer_encoder, extformer_moe_cuboid_encoder):
        ffn = enc_mod.PositionwiseFFN(units=8, hidden_size=16, activation=act_name)
        _assert_all_leaky_relus_have_slope_0_1(ffn)


@pytest.mark.parametrize("aux_loss_style", ["cell", "all"])
@pytest.mark.parametrize(
    "collapsed_logits",
    [
        [10.0, 10.0, -10.0, -10.0],
        [10.0, 10.0, 5.0, 5.0],
    ],
)
def test_gating_net_collapsed_routing_positive_load_loss(
    aux_loss_style, collapsed_logits
):
    paddle.seed(0)
    moe_config = {
        "num_experts": 4,
        "out_planes": 2,
        "aux_loss_style": aux_loss_style,
        "importance_weight": 0.0,
        "load_weight": 1.0,
    }
    gate = extformer_moe_utils.SpatialLatentGatingNet(
        moe_config=moe_config,
        input_shape=(2, 2, 2, 4),
        in_channels=4,
    )
    gate.train()
    with paddle.no_grad():
        gate.noise_lin.weight.zero_()
        w = (
            paddle.to_tensor(collapsed_logits, dtype="float32")
            .reshape([1, 1, 4])
            .expand([2, 2, 4])
        )
        gate.routing_weights.set_value(w)

    x = paddle.randn([4, 2, 2, 2, 4])
    _, _, _, load_loss = gate(x)
    assert load_loss is not None
    assert bool(paddle.isfinite(load_loss))
    assert float(load_loss) > 1.0


@pytest.mark.parametrize("aux_loss_style", ["cell", "all"])
def test_gating_net_out_planes_equals_num_experts_zero_load_loss(aux_loss_style):
    paddle.seed(0)
    moe_config = {
        "num_experts": 4,
        "out_planes": 4,
        "aux_loss_style": aux_loss_style,
        "importance_weight": 0.0,
        "load_weight": 1.0,
    }
    gate = extformer_moe_utils.SpatialLatentGatingNet(
        moe_config=moe_config,
        input_shape=(2, 2, 2, 4),
        in_channels=4,
    )
    gate.train()
    x = paddle.randn([3, 2, 2, 2, 4])
    _, top_k_gates, top_k_indices, load_loss = gate(x)
    assert top_k_gates.shape == [3, 2, 2, 2, 4]
    assert top_k_indices.shape == [3, 2, 2, 2, 4]
    np.testing.assert_allclose(
        load_loss.numpy(),
        np.array(0.0, dtype=np.float32),
        rtol=0.0,
        atol=0.0,
    )
    # Softmax renormalization over 4 float32 weights has ~1e-7 rounding error.
    np.testing.assert_allclose(
        top_k_gates.sum(axis=-1).numpy(),
        np.ones((3, 2, 2, 2), dtype=np.float32),
        rtol=1e-6,
        atol=1e-6,
    )


def test_gating_net_eval_routing_weights_match_softmax_topk():
    moe_config = {
        "num_experts": 4,
        "out_planes": 2,
        "aux_loss_style": "cell",
        "importance_weight": 0.1,
        "load_weight": 0.1,
    }
    gate = extformer_moe_utils.SpatialLatentGatingNet(
        moe_config=moe_config,
        input_shape=(2, 2, 2, 4),
        in_channels=4,
    )
    gate.eval()
    raw = np.array([0.2, 1.5, -0.7, 2.3], dtype=np.float32)
    with paddle.no_grad():
        w = paddle.to_tensor(raw).reshape([1, 1, 4]).expand([2, 2, 4])
        gate.routing_weights.set_value(w)

    x = paddle.randn([2, 2, 2, 2, 4])
    routing_weights, top_k_gates, top_k_indices, loss = gate(x, dense_routing=True)
    assert loss is None

    # Exact softmax top-k normalization reference
    exp_raw = np.exp(raw - raw.max())
    probs_ref = exp_raw / exp_raw.sum()
    top_idx_ref = np.array([3, 1], dtype=np.int64)
    top_probs_ref = probs_ref[top_idx_ref]
    top_gates_ref = top_probs_ref / top_probs_ref.sum()

    expected_indices = np.broadcast_to(top_idx_ref, (2, 2, 2, 2, 2))
    expected_gates = np.broadcast_to(top_gates_ref, (2, 2, 2, 2, 2))
    np.testing.assert_array_equal(top_k_indices.numpy(), expected_indices)
    # Compare Paddle GPU/CPU float32 softmax against NumPy float32 reference (~1e-7 ULP diff).
    np.testing.assert_allclose(
        top_k_gates.numpy(), expected_gates, rtol=1e-6, atol=1e-6
    )

    dense_ref = np.zeros(4, dtype=np.float32)
    dense_ref[top_idx_ref] = top_gates_ref
    expected_dense = np.broadcast_to(dense_ref, (2, 2, 2, 2, 4))
    np.testing.assert_allclose(
        routing_weights.numpy(), expected_dense, rtol=1e-6, atol=1e-6
    )


@pytest.mark.parametrize(
    "enc_mod",
    [cuboid_transformer_encoder, extformer_moe_cuboid_encoder],
)
@pytest.mark.parametrize("use_global_self_attn", [False, True])
@pytest.mark.parametrize(
    "shift_size,strategy",
    [
        ((0, 0, 0), ("l", "l", "l")),
        ((0, 1, 1), ("l", "l", "l")),
        ((0, 0, 0), ("d", "d", "d")),
    ],
)
def test_cuboid_self_attention_g2l_mask_alignment(
    enc_mod, use_global_self_attn, shift_size, strategy
):
    layer = enc_mod.CuboidSelfAttentionLayer(
        dim=4,
        num_heads=2,
        cuboid_size=(2, 2, 2),
        shift_size=shift_size,
        strategy=strategy,
        padding_type="ignore",
        use_global_vector=True,
        use_global_self_attn=use_global_self_attn,
        use_final_proj=False,
    )
    layer.eval()

    # Set q=k=0 and v=I so every unmasked position gets uniform attention weight.
    # Real tokens have normalized value u while padded tokens are zero-padded.
    # Any leakage onto padded tokens dilutes new_global_vector away from u.
    with paddle.no_grad():
        w_qkv = paddle.zeros([4, 12], dtype="float32")
        w_qkv[:, 8:] = paddle.eye(4, dtype="float32")
        layer.qkv.weight.set_value(w_qkv)
        layer.global_qkv.weight.set_value(w_qkv)

    u = paddle.to_tensor([1.0, -1.0, 1.0, -1.0], dtype="float32")
    x = u.reshape([1, 1, 1, 1, 4]).expand([1, 2, 3, 3, 4]).clone()
    gv = u.reshape([1, 1, 4]).expand([1, 2, 4]).clone()
    expected_u = layer.norm(u.unsqueeze(0)).squeeze(0)

    out, new_gv = layer(x, gv)
    assert out.shape == [1, 2, 3, 3, 4]
    assert new_gv.shape == [1, 2, 4]
    assert bool(paddle.isfinite(out).all())
    assert bool(paddle.isfinite(new_gv).all())
    # Averaging 18 uniform normalized vectors in float32 introduces ~1e-7 accumulation error.
    np.testing.assert_allclose(
        new_gv.numpy(),
        np.broadcast_to(expected_u.numpy(), (1, 2, 4)),
        rtol=1e-6,
        atol=1e-6,
    )

    # Verify every real token in (2, 3, 3) contributes to new_global_vector
    # (no real token is wrongly masked by raster-vs-cuboid ordering).
    paddle.seed(0)
    x_rand = paddle.randn([1, 2, 3, 3, 4])
    x_rand.stop_gradient = False
    gv_rand = paddle.randn([1, 2, 4])
    _, new_gv_rand = layer(x_rand, gv_rand)
    probe = paddle.to_tensor([1.0, 2.0, -3.0, 0.5], dtype="float32")
    (new_gv_rand * probe).sum().backward()
    token_grad_norm = x_rand.grad.abs().sum(axis=-1)
    assert float(token_grad_norm.min()) > 1e-4


@pytest.mark.parametrize("mod", [cuboid_transformer, extformer_moe_cuboid])
def test_stack_patch_merging_and_upsampling_default_num_conv_none(mod):
    paddle.seed(0)
    enc = mod.InitialStackPatchMergingEncoder(
        num_merge=2,
        in_dim=4,
        out_dim_list=(4, 8),
        downsample_scale_list=(2, 2),
    )
    assert enc.num_conv_per_merge_list == (2, 2)

    x = paddle.randn([1, 2, 8, 8, 4], dtype="float32")
    with paddle.no_grad():
        enc_out = enc(x)
    assert enc_out.shape == [1, 2, 2, 2, 8]
    assert bool(paddle.isfinite(enc_out).all())

    enc_out_shapes = enc.get_out_shape_list((2, 8, 8, 4))
    dec_target_shapes, dec_in_dim = mod.FinalStackUpsamplingDecoder.get_init_params(
        (2, 8, 8, 4), enc_out_shapes
    )
    dec = mod.FinalStackUpsamplingDecoder(
        target_shape_list=dec_target_shapes,
        in_dim=dec_in_dim,
    )
    assert dec.num_conv_per_up_list == (2, 2)

    with paddle.no_grad():
        dec_out = dec(enc_out)
    assert dec_out.shape == [1, 2, 8, 8, 4]
    assert bool(paddle.isfinite(dec_out).all())


@pytest.mark.parametrize(
    "dec_mod",
    [cuboid_transformer_decoder, extformer_moe_cuboid_decoder],
)
def test_decoder_last_frame_dst_raises_not_implemented(dec_mod):
    with pytest.raises(NotImplementedError, match="last_frame_dst"):
        dec_mod.CuboidTransformerDecoder(
            target_temporal_length=2,
            mem_shapes=[(2, 4, 4, 16)],
            depth=[1],
            block_self_cuboid_size=[(2, 2, 2)],
            block_self_shift_size=[(0, 0, 0)],
            block_self_cuboid_strategy=[("l", "l", "l")],
            block_cross_attn_patterns="last_frame_dst",
            num_heads=2,
            checkpoint_level=0,
        )


def test_forward_type_hints_cuboid_extformer_cgcnn():
    ct_hints = typing.get_type_hints(cuboid_transformer.CuboidTransformer.forward)
    assert ct_hints == {
        "x": Dict[str, paddle.Tensor],
        "verbose": bool,
        "return": Dict[str, paddle.Tensor],
    }

    moe_hints = typing.get_type_hints(extformer_moe_cuboid.ExtFormerMoECuboid.forward)
    assert moe_hints == {
        "x": Dict[str, paddle.Tensor],
        "verbose": bool,
        "return": Dict[str, Optional[paddle.Tensor]],
    }

    cgcnn_hints = typing.get_type_hints(crystalgraphconvnet.CrystalGraphConvNet.forward)
    assert cgcnn_hints == {
        "input": Dict[str, Any],
        "return": Dict[str, paddle.Tensor],
    }


@pytest.mark.parametrize("mod", [meteoformer, preformer, climateformer])
def test_former_attention_and_block_type_hints(mod):
    for cls in (mod.Attention, mod.Block):
        hints = typing.get_type_hints(cls.__init__)
        assert hints["qkv_bias"] == Optional[Union[bool, paddle.ParamAttr]]
        assert hints["qk_scale"] == Optional[float]
        assert hints["sr_ratio"] is int
        default_sr = inspect.signature(cls.__init__).parameters["sr_ratio"].default
        assert default_sr == 1 and type(default_sr) is int

    block = mod.Block(dim=8, num_heads=2, drop_path=0.1)
    assert isinstance(block.drop_path, nn.Identity)


if __name__ == "__main__":
    pytest.main()
