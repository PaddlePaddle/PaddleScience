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

"""Focused unit tests for arch fixes (VGG, exports, TFNO, AMGNet, PiraKanNet)."""

import math
import typing
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Callable
from typing import Dict
from typing import Optional
from typing import Tuple
from typing import Type
from typing import Union

import numpy as np
import paddle
import paddle.nn as nn
import pytest
from omegaconf import OmegaConf
from paddle.base import framework

import ppsci
from ppsci.arch import amgnet
from ppsci.arch import base
from ppsci.arch import fno_block
from ppsci.arch import nowcastnet
from ppsci.arch.afno import AFNONet
from ppsci.arch.afno import PrecipNet
from ppsci.arch.chip_deeponets import ChipDeepONets
from ppsci.arch.climateformer import Climateformer
from ppsci.arch.climax import ClimaX
from ppsci.arch.embedding_koopman import CylinderEmbedding
from ppsci.arch.kan import KAN_Fourier
from ppsci.arch.kan import KAN_Laplace
from ppsci.arch.kan import KANLinear
from ppsci.arch.kan import PiraKanNet
from ppsci.arch.lno import LNO
from ppsci.arch.paddle_harmonics.legendre import clm
from ppsci.arch.phycrnet import ConvLSTMCell
from ppsci.arch.phycrnet import PhyCRNet
from ppsci.arch.phylstm import DeepPhyLSTM
from ppsci.arch.regdgcnn import RegDGCNN
from ppsci.arch.sfnonet import SHT
from ppsci.arch.sfnonet import SphericalConv
from ppsci.arch.spinn import SPINN
from ppsci.arch.tfnonet import FNONet
from ppsci.arch.tfnonet import TFNO1dNet
from ppsci.arch.tfnonet import TFNO2dNet
from ppsci.arch.tfnonet import TFNO3dNet
from ppsci.arch.transformer import MultiHeadAttention
from ppsci.arch.transformer import Transformer
from ppsci.arch.ucast import UCast
from ppsci.arch.unonet import UNONet
from ppsci.arch.vgg import VGG

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_vgg_eager_classifier_and_input_length():
    model = VGG(in_channel=1, num_classes=2, config="vgg16", input_length=101)
    assert model.classifier is not None
    # 101 -> 50 -> 25 -> 12 -> 6 -> 3 across 5 MaxPool1D layers => 512 * 3 = 1536
    assert model.classifier[0].weight.shape == [1536, 1024]
    assert any(name.startswith("classifier.") for name in model.state_dict())

    x = paddle.zeros([1, 1, 101])
    with paddle.no_grad():
        feat_dim = paddle.flatten(model.features(x), 1).shape[1]
        assert feat_dim == 1536
        out = model(x)
    assert out["logits"].shape == [1, 2]
    assert out["feat"].shape == [1, 1536]

    with pytest.raises(ValueError, match="input_length"):
        VGG(in_channel=1, num_classes=2, config="vgg16", input_length=16)

    with pytest.raises(ValueError, match="input_length"):
        VGG(in_channel=1, num_classes=2, config="vgg16", input_length=0)


def test_vgg_lazy_forward_does_not_overwrite_loaded_feature_weights():
    model = VGG(in_channel=1, num_classes=3, config="vgg11")
    assert model.classifier is None

    sd = model.state_dict()
    sentinel = paddle.full_like(sd["features.0.weight"], 0.25)
    sd["features.0.weight"] = sentinel
    model.set_state_dict(sd)

    out = model(paddle.ones([2, 1, 64]))
    assert model.classifier is not None
    assert out["logits"].shape == [2, 3]
    np.testing.assert_allclose(
        model.state_dict()["features.0.weight"].numpy(),
        sentinel.numpy(),
    )

    # Eager model also preserves all loaded weights across forward
    eager = VGG(in_channel=1, num_classes=3, config="vgg11", input_length=64)
    sd_eager = eager.state_dict()
    sd_eager["features.0.weight"] = paddle.full_like(sd_eager["features.0.weight"], 0.5)
    sd_eager["classifier.0.weight"] = paddle.full_like(
        sd_eager["classifier.0.weight"], 0.125
    )
    eager.set_state_dict(sd_eager)
    _ = eager(paddle.ones([2, 1, 64]))
    np.testing.assert_allclose(eager.state_dict()["features.0.weight"].numpy(), 0.5)
    np.testing.assert_allclose(eager.state_dict()["classifier.0.weight"].numpy(), 0.125)


def test_arch_exports_and_build_model():
    for name in ("FNONet", "KAN", "PiraKanNet", "TGCN"):
        assert name in ppsci.arch.__all__
        assert hasattr(ppsci.arch, name)

    fno = ppsci.arch.build_model(
        {
            "name": "FNONet",
            "input_keys": ("x",),
            "output_keys": ("y",),
            "n_modes": (4, 4),
            "hidden_channels": 8,
            "lifting_channels": 8,
            "projection_channels": 8,
            "n_layers": 1,
        }
    )
    assert isinstance(fno, ppsci.arch.FNONet)

    kan = ppsci.arch.build_model(
        {
            "name": "KAN",
            "layers_hidden": (2, 4, 1),
            "input_keys": ("x", "y"),
            "output_keys": ("z",),
            "grid_size": 3,
            "spline_order": 2,
        }
    )
    assert isinstance(kan, ppsci.arch.KAN)

    pirakan = ppsci.arch.build_model(
        {
            "name": "PiraKanNet",
            "input_keys": ("x", "y"),
            "output_keys": ("u",),
            "num_blocks": 1,
            "hidden_size": 8,
            "kan_grid_size": 3,
        }
    )
    assert isinstance(pirakan, ppsci.arch.PiraKanNet)

    tgcn = ppsci.arch.build_model(
        {
            "name": "TGCN",
            "input_keys": ("input",),
            "output_keys": ("label",),
            "adj": np.eye(4, dtype=np.float32),
            "in_dim": 1,
            "emb_dim": 4,
            "hidden": 4,
            "gc_layer": 1,
            "tc_layer": 1,
            "k_s": 3,
            "dropout": 0.0,
            "alpha": 0.1,
            "input_len": 4,
            "label_len": 2,
        }
    )
    assert isinstance(tgcn, ppsci.arch.TGCN)


def test_tfno_skip_and_fno_skip_behavior():
    cfg = OmegaConf.load(
        REPO_ROOT / "examples/neuraloperator/conf/tfno_darcyflow_pretrain.yaml"
    )
    model_cfg = TFNO2dNet(**cfg.MODEL)
    assert all(isinstance(layer, nn.Conv2D) for layer in model_cfg.fno_blocks.fno_skips)

    cases = [
        (TFNO1dNet, {"n_modes_height": 4}, nn.Conv1D),
        (TFNO2dNet, {"n_modes_height": 4, "n_modes_width": 4}, nn.Conv2D),
        (
            TFNO3dNet,
            {"n_modes_height": 4, "n_modes_width": 4, "n_modes_depth": 4},
            nn.Conv3D,
        ),
    ]
    for cls, mode_kwargs, conv_cls in cases:
        common = dict(
            input_keys=("x",),
            output_keys=("y",),
            hidden_channels=4,
            lifting_channels=4,
            projection_channels=4,
            n_layers=2,
            **mode_kwargs,
        )
        m_default = cls(**common)
        assert all(
            isinstance(layer, conv_cls) for layer in m_default.fno_blocks.fno_skips
        )

        m_soft = cls(**common, skip="soft-gating")
        assert all(
            isinstance(layer, fno_block.SoftGating)
            for layer in m_soft.fno_blocks.fno_skips
        )

        m_id = cls(**common, fno_skip="identity")
        assert all(
            isinstance(layer, nn.Identity) for layer in m_id.fno_blocks.fno_skips
        )

        m_override = cls(**common, skip="soft-gating", fno_skip="identity")
        assert all(
            isinstance(layer, nn.Identity) for layer in m_override.fno_blocks.fno_skips
        )


def test_amgnet_speed_norm_vs_fast(monkeypatch):
    cfg = OmegaConf.load(REPO_ROOT / "examples/amgnet/conf/amgnet_airfoil.yaml")
    model_norm = amgnet.AMGNet(**cfg.MODEL)
    assert model_norm.processor.model_1 is None
    assert model_norm.processor.model_2 is None
    assert not any("model_1" in k or "model_2" in k for k in model_norm.state_dict())

    fast_cfg = OmegaConf.to_container(cfg.MODEL, resolve=True)
    fast_cfg["speed"] = "fast"
    model_fast = amgnet.AMGNet(**fast_cfg)
    assert model_fast.processor.model_1 is not None
    assert model_fast.processor.model_2 is not None
    sd_fast = model_fast.state_dict()
    assert any(k.startswith("processor.model_1.") for k in sd_fast)
    assert any(k.startswith("processor.model_2.") for k in sd_fast)
    param_names = {n for n, _ in model_fast.named_parameters()}
    assert any(n.startswith("processor.model_1.") for n in param_names)
    assert any(n.startswith("processor.model_2.") for n in param_names)

    # Verify faster_graph_connectivity uses passed persistent models deterministically
    edge_index = paddle.to_tensor(
        [
            [0, 1, 1, 2, 2, 3, 3, 0, 0, 2, 1, 3],
            [1, 0, 2, 1, 3, 2, 0, 3, 2, 0, 3, 1],
        ],
        dtype="int64",
    )
    edge_weight = paddle.ones([12, 128], dtype="float32") * 0.5
    score = edge_weight[:, 0]
    pos = paddle.rand([4, 2], dtype="float32")
    perm = paddle.to_tensor([0, 2], dtype="int64")
    norm_layer = nn.LayerNorm(128)

    e1, w1, p1 = amgnet.faster_graph_connectivity(
        perm,
        edge_index,
        edge_weight,
        score,
        pos,
        4,
        norm_layer,
        model_1=model_fast.processor.model_1,
        model_2=model_fast.processor.model_2,
    )
    e2, w2, p2 = amgnet.faster_graph_connectivity(
        perm,
        edge_index,
        edge_weight,
        score,
        pos,
        4,
        norm_layer,
        model_1=model_fast.processor.model_1,
        model_2=model_fast.processor.model_2,
    )
    np.testing.assert_array_equal(e1.numpy(), e2.numpy())
    np.testing.assert_allclose(w1.numpy(), w2.numpy())
    np.testing.assert_allclose(p1.numpy(), p2.numpy())
    assert w1.shape[-1] == 128

    # Backward-compatible call with model_1=None, model_2=None still works
    e_fb, w_fb, _ = amgnet.faster_graph_connectivity(
        perm, edge_index, edge_weight, score, pos, 4, norm_layer
    )
    assert e_fb.shape[0] == 2
    assert w_fb.shape[-1] == 128

    # Verify Processor.forward forwards self.model_1 and self.model_2
    seen = {}

    class _FakeGraph:
        def __init__(self, num_nodes, edges):
            self.num_nodes = num_nodes
            self.edges = edges

    def _spy_faster(**kwargs):
        seen["model_1"] = kwargs["model_1"]
        seen["model_2"] = kwargs["model_2"]
        return edge_index, edge_weight, pos[:2]

    monkeypatch.setattr(amgnet, "pgl", SimpleNamespace(Graph=_FakeGraph), raising=False)
    monkeypatch.setattr(amgnet, "_get_corse_node", lambda g: perm)
    monkeypatch.setattr(amgnet, "faster_graph_connectivity", _spy_faster)

    proc = amgnet.Processor(
        make_mlp=model_fast._make_mlp,
        output_dim=128,
        message_passing_steps=1,
        message_passing_aggregator="sum",
        speed="fast",
    )
    proc.min_nodes = 2
    g = _FakeGraph(num_nodes=4, edges=edge_index)
    g.x = paddle.ones([4, 128], dtype="float32")
    g.edge_attr = edge_weight
    g.pos = pos
    g.edge_index = edge_index
    proc(g, speed="fast")
    assert seen["model_1"] is proc.model_1
    assert seen["model_2"] is proc.model_2

    # Processor initialized with speed='norm' must reject speed='fast' explicitly
    proc_norm = amgnet.Processor(
        make_mlp=model_fast._make_mlp,
        output_dim=128,
        message_passing_steps=1,
        message_passing_aggregator="sum",
        speed="norm",
    )
    proc_norm.min_nodes = 2
    with pytest.raises(ValueError, match="speed!='fast'"):
        proc_norm(g, speed="fast")


def test_pirakannet_fourier_none_and_enabled():
    # fourier=None with input_dim != hidden_size
    model_no_fourier = PiraKanNet(
        input_keys=("x", "y"),
        output_keys=("u",),
        num_blocks=2,
        hidden_size=16,
        kan_grid_size=4,
        fourier=None,
    )
    assert hasattr(model_no_fourier, "linear_emb")
    assert model_no_fourier.linear_emb.weight.shape == [2, 16]
    inp = {"x": paddle.rand([4, 1]), "y": paddle.rand([4, 1])}
    out = model_no_fourier(inp)
    assert out["u"].shape == [4, 1]
    assert bool(paddle.isfinite(out["u"]).all())

    # fourier enabled
    model_fourier = PiraKanNet(
        input_keys=("x", "y"),
        output_keys=("u",),
        num_blocks=2,
        hidden_size=32,
        kan_grid_size=4,
        fourier={"dim": 32, "scale": 1.0},
    )
    assert hasattr(model_fourier, "fourier_emb")
    assert not hasattr(model_fourier, "linear_emb")
    out_f = model_fourier(inp)
    assert out_f["u"].shape == [4, 1]
    assert bool(paddle.isfinite(out_f["u"]).all())


@pytest.mark.parametrize(
    ("shape", "grid_size", "addbias"),
    [((5,), 1, False), ((6, 5), 4, True), ((2, 3, 5), 4, False)],
)
def test_kan_fourier_and_laplace_forward_and_second_order_grad(
    shape, grid_size, addbias
):
    prev_dtype = paddle.get_default_dtype()
    paddle.set_default_dtype("float64")
    try:
        paddle.seed(0)
        rng = np.random.default_rng(0)
        x_np = rng.standard_normal(shape)
        x_4d = x_np.reshape((-1, 1, 5, 1))

        fourier = KAN_Fourier(5, 7, grid_size, addbias=addbias)
        if addbias:
            bias_f_np = rng.standard_normal((1, 7))
            paddle.assign(paddle.to_tensor(bias_f_np, dtype="float64"), fourier.bias)
        x = paddle.to_tensor(x_np, dtype="float64")
        x.stop_gradient = False
        y = fourier(x)
        assert tuple(y.shape) == shape[:-1] + (7,)

        k_np = np.arange(1, grid_size + 1, dtype=np.float64).reshape((1, 1, 1, -1))
        coeffs_f = fourier.fourier_coeffs.numpy()[:, :, :, :grid_size]
        cos_kx = np.cos(k_np * x_4d)
        sin_kx = np.sin(k_np * x_4d)
        expected_f = np.sum(cos_kx * coeffs_f[0:1], axis=(-2, -1)) + np.sum(
            sin_kx * coeffs_f[1:2], axis=(-2, -1)
        )
        if addbias:
            expected_f = expected_f + fourier.bias.numpy()
        # Allow float64 reduction-order and transcendental ULP drift between NumPy sum and Paddle matmul.
        np.testing.assert_allclose(
            y.numpy(), expected_f.reshape(y.shape), rtol=1e-13, atol=1e-14
        )

        g1_f = paddle.grad([y.sum()], [x], create_graph=True)[0]
        g2_f = paddle.grad([g1_f.sum()], [x], create_graph=True)[0]
        c_sum = coeffs_f[0].sum(axis=0)[None, :, :]
        s_sum = coeffs_f[1].sum(axis=0)[None, :, :]
        k_3d = k_np[:, 0, :, :]
        expected_g1_f = np.sum(
            k_3d * (-c_sum * sin_kx[:, 0] + s_sum * cos_kx[:, 0]), axis=-1
        ).reshape(shape)
        expected_g2_f = np.sum(
            (k_3d**2) * (-c_sum * cos_kx[:, 0] - s_sum * sin_kx[:, 0]), axis=-1
        ).reshape(shape)
        np.testing.assert_allclose(g1_f.numpy(), expected_g1_f, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(g2_f.numpy(), expected_g2_f, rtol=1e-13, atol=1e-14)

        ((y * y).sum() + (g2_f * g2_f).sum()).backward()
        assert fourier.fourier_coeffs.grad is not None
        assert bool(paddle.isfinite(fourier.fourier_coeffs.grad).all())
        if addbias:
            assert fourier.bias.grad is not None
            expected_bias_grad_f = 2.0 * expected_f.sum(axis=0, keepdims=True)
            np.testing.assert_allclose(
                fourier.bias.grad.numpy(), expected_bias_grad_f, rtol=1e-13, atol=1e-14
            )

        laplace = KAN_Laplace(5, 7, grid_size, addbias=addbias)
        if addbias:
            bias_l_np = rng.standard_normal((1, 7))
            paddle.assign(paddle.to_tensor(bias_l_np, dtype="float64"), laplace.bias)
        x_l = paddle.to_tensor(x_np, dtype="float64")
        x_l.stop_gradient = False
        y_l = laplace(x_l)
        assert tuple(y_l.shape) == shape[:-1] + (7,)

        lam_np = np.linspace(0.1, 1.0, num=grid_size, dtype=np.float64).reshape(
            (1, 1, 1, -1)
        )
        coeffs_l = laplace.laplace_coeffs.numpy()[:, :, :, :grid_size]
        exp_neg = np.exp(-lam_np * x_4d)
        exp_pos = np.exp(lam_np * x_4d)
        expected_l = np.sum(exp_neg * coeffs_l[0:1], axis=(-2, -1)) + np.sum(
            exp_pos * coeffs_l[1:2], axis=(-2, -1)
        )
        if addbias:
            expected_l = expected_l + laplace.bias.numpy()
        # Allow float64 reduction-order and exp ULP drift between NumPy sum and Paddle matmul.
        np.testing.assert_allclose(
            y_l.numpy(), expected_l.reshape(y_l.shape), rtol=1e-13, atol=1e-14
        )

        g1_l = paddle.grad([y_l.sum()], [x_l], create_graph=True)[0]
        g2_l = paddle.grad([g1_l.sum()], [x_l], create_graph=True)[0]
        a_sum = coeffs_l[0].sum(axis=0)[None, :, :]
        d_sum = coeffs_l[1].sum(axis=0)[None, :, :]
        lam_3d = lam_np[:, 0, :, :]
        expected_g1_l = np.sum(
            lam_3d * (-a_sum * exp_neg[:, 0] + d_sum * exp_pos[:, 0]), axis=-1
        ).reshape(shape)
        expected_g2_l = np.sum(
            (lam_3d**2) * (a_sum * exp_neg[:, 0] + d_sum * exp_pos[:, 0]), axis=-1
        ).reshape(shape)
        np.testing.assert_allclose(g1_l.numpy(), expected_g1_l, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(g2_l.numpy(), expected_g2_l, rtol=1e-13, atol=1e-14)

        ((y_l * y_l).sum() + (g2_l * g2_l).sum()).backward()
        assert laplace.laplace_coeffs.grad is not None
        assert bool(paddle.isfinite(laplace.laplace_coeffs.grad).all())
        if addbias:
            assert laplace.bias.grad is not None
            expected_bias_grad_l = 2.0 * expected_l.sum(axis=0, keepdims=True)
            np.testing.assert_allclose(
                laplace.bias.grad.numpy(), expected_bias_grad_l, rtol=1e-13, atol=1e-14
            )
    finally:
        paddle.set_default_dtype(prev_dtype)


@pytest.mark.parametrize("layer_cls", [KAN_Fourier, KAN_Laplace])
def test_kan_sliced_grid_fp16_and_static_dynamic_batch(layer_cls):
    paddle.seed(0)
    layer = layer_cls(5, 7, initial_grid_size=4, addbias=True)
    layer.grid_size = 2

    # Non-contiguous sliced-weight path in static graph with dynamic batch size
    static_fn = paddle.jit.to_static(
        layer,
        input_spec=[paddle.static.InputSpec(shape=[None, 5], dtype="float32")],
        full_graph=True,
        backend=None,
    )
    for batch_size in (3, 7):
        x = paddle.randn([batch_size, 5], dtype="float32")
        np.testing.assert_allclose(
            static_fn(x).numpy(), layer(x).numpy(), rtol=0.0, atol=0.0
        )

    # Non-default dtype execution outside auto_cast must match input/weight dtype
    layer_fp64 = layer_cls(5, 7, initial_grid_size=3, addbias=True).to(dtype="float64")
    x_fp64 = paddle.randn([4, 5], dtype="float64")
    y_fp64 = layer_fp64(x_fp64)
    assert y_fp64.dtype == paddle.float64
    assert y_fp64.shape == [4, 7]
    assert bool(paddle.isfinite(y_fp64).all())

    if paddle.device.get_device().startswith("gpu"):
        layer_fp16 = layer_cls(5, 7, initial_grid_size=3, addbias=True).to(
            dtype="float16"
        )
        x_fp16 = paddle.randn([4, 5], dtype="float16")
        y_fp16 = layer_fp16(x_fp16)
        assert y_fp16.dtype == paddle.float16
        assert y_fp16.shape == [4, 7]
        assert bool(paddle.isfinite(y_fp16).all())


def test_precipnet_freezes_wind_model_and_preserves_train_mode():
    wind_model = AFNONet(
        input_keys=("input",),
        output_keys=("output",),
        img_size=(16, 16),
        patch_size=(4, 4),
        in_channels=2,
        out_channels=2,
        embed_dim=16,
        depth=1,
        num_blocks=2,
        drop_rate=0.5,
        drop_path_rate=0.5,
    )
    wind_model.train()

    precip = PrecipNet(
        input_keys=("input",),
        output_keys=("output",),
        wind_model=wind_model,
        img_size=(16, 16),
        patch_size=(4, 4),
        in_channels=2,
        out_channels=1,
        embed_dim=16,
        depth=1,
        num_blocks=2,
    )
    assert framework._dygraph_tracer()._train_mode is True

    wind_param_ids = {id(p) for p in precip.wind_model.parameters()}
    own_params = [p for p in precip.parameters() if id(p) not in wind_param_ids]
    assert wind_param_ids
    assert own_params
    assert all(p.stop_gradient for p in precip.wind_model.parameters())
    assert all(not p.stop_gradient for p in own_params)

    wind_sublayers = set(precip.wind_model.sublayers(include_self=True))
    own_sublayers = [
        layer
        for layer in precip.sublayers(include_self=True)
        if layer not in wind_sublayers
    ]
    assert own_sublayers

    assert precip.eval() is precip
    assert all(not layer.training for layer in own_sublayers)
    assert framework._dygraph_tracer()._train_mode is False
    assert precip.train() is precip
    assert framework._dygraph_tracer()._train_mode is True
    assert all(not layer.training for layer in wind_sublayers)
    assert all(layer.training for layer in own_sublayers)

    x = paddle.randn([2, 2, 16, 16], dtype="float32")
    out1 = precip({"input": x})["output"]
    out2 = precip({"input": x})["output"]
    np.testing.assert_allclose(out1.numpy(), out2.numpy(), rtol=0.0, atol=0.0)

    sd = precip.state_dict()
    precip.set_state_dict(sd)
    assert all(p.stop_gradient for p in precip.wind_model.parameters())
    assert all(not p.stop_gradient for p in own_params)


def test_climax_forward_encoder_to_static_full_graph():
    paddle.seed(0)
    model = ClimaX(
        input_keys=("x", "lead_times"),
        output_keys=("out",),
        default_vars=("v0", "v1"),
        img_size=(8, 8),
        patch_size=4,
        embed_dim=16,
        depth=1,
        decoder_depth=1,
        num_heads=2,
        parallel_patch_embed=False,
    )
    model.eval()
    x = paddle.randn([2, 2, 8, 8], dtype="float32")
    lead_times = paddle.to_tensor([6.0, 12.0], dtype="float32")
    variables = ("v1", "v0")

    with paddle.no_grad():
        eager_out = model.forward_encoder(x, lead_times, variables)

        @paddle.jit.to_static(full_graph=True, backend=None)
        def _encode(x_, lt_):
            return model.forward_encoder(x_, lt_, variables)

        static_out = _encode(x, lead_times)

    assert tuple(static_out.shape) == (2, 4, 16)
    np.testing.assert_allclose(
        static_out.numpy(), eager_out.numpy(), rtol=0.0, atol=0.0
    )


def test_climateformer_output_transform_receives_input_dict():
    paddle.seed(0)
    model = Climateformer(
        input_keys=("input",),
        output_keys=("output",),
        shape_in=(2, 2, 32, 32),
        num_classes=2,
        hid_S=8,
        hid_T=16,
        N_S=4,
        N_T=2,
        groups=4,
    )
    model.eval()
    x = paddle.randn([2, 2, 2, 32, 32], dtype="float32")
    seen_inputs = []
    seen_raw_out = []

    def _out_transform(inp, out):
        seen_inputs.append(inp)
        seen_raw_out.append(out["output"])
        return {"output": out["output"] + inp["input"]}

    model.register_output_transform(_out_transform)
    with paddle.no_grad():
        transformed_out = model({"input": x})["output"]

    assert len(seen_inputs) == 1
    assert isinstance(seen_inputs[0], dict)
    assert seen_inputs[0]["input"] is x
    np.testing.assert_allclose(
        transformed_out.numpy(),
        (seen_raw_out[0] + x).numpy(),
        rtol=0.0,
        atol=0.0,
    )


def test_lno_no_retained_graph_and_float64_support():
    orig_dtype = paddle.get_default_dtype()
    try:
        for dtype_str, expected_dtype in (
            ("float32", paddle.float32),
            ("float64", paddle.float64),
        ):
            paddle.set_default_dtype(dtype_str)
            paddle.seed(0)
            t = paddle.linspace(0.0, 1.0, 8, dtype=dtype_str).reshape([1, 8])
            model = LNO(
                input_keys=("x",),
                output_keys=("y",),
                width=4,
                modes=(2,),
                T=t,
                in_features=1,
                hidden_features=4,
                use_norm=False,
            )
            x = paddle.randn([2, 8, 1], dtype=dtype_str)
            out = model({"x": x})["y"]
            assert out.dtype == expected_dtype
            assert tuple(out.shape) == (2, 8, 1)
            assert not hasattr(model.laplace, "weights_pole")
            out.mean().backward()
            assert model.laplace.weights_pole_real[0].grad is not None
            assert bool(paddle.isfinite(out).all())
    finally:
        paddle.set_default_dtype(orig_dtype)


def test_transformer_mha_computes_projections_and_attention_once(monkeypatch):
    paddle.seed(0)
    mha = MultiHeadAttention(heads=4, d_model=16)
    mha.eval()

    counts = {"W_Q": 0, "W_K": 0, "W_V": 0, "W_O": 0, "sdpa": 0}
    for name in ("W_Q", "W_K", "W_V", "W_O"):
        layer = getattr(mha, name)

        def _count_call(_layer, _inputs, key=name):
            counts[key] += 1

        layer.register_forward_pre_hook(_count_call)

    orig_sdpa = mha.scaled_dot_product_attention

    def _counted_sdpa(q, k, v, mask=None):
        counts["sdpa"] += 1
        return orig_sdpa(q, k, v, mask)

    monkeypatch.setattr(mha, "scaled_dot_product_attention", _counted_sdpa)

    q = paddle.randn([2, 5, 16], dtype="float32")
    k = paddle.randn([2, 7, 16], dtype="float32")
    v = paddle.randn([2, 7, 16], dtype="float32")
    mask = paddle.zeros([2, 1, 5, 7], dtype="bool")
    mask[:, :, :, -1] = True

    with paddle.no_grad():
        out = mha(q, k, v, mask=mask)

    assert counts == {"W_Q": 1, "W_K": 1, "W_V": 1, "W_O": 1, "sdpa": 1}

    with paddle.no_grad():
        q_ref = mha.W_Q(q).reshape([2, 5, 4, 4]).transpose([0, 2, 1, 3])
        k_ref = mha.W_K(k).reshape([2, 7, 4, 4]).transpose([0, 2, 1, 3])
        v_ref = mha.W_V(v).reshape([2, 7, 4, 4]).transpose([0, 2, 1, 3])
        sdpa_ref = orig_sdpa(q_ref, k_ref, v_ref, mask).transpose([0, 2, 1, 3])
        expected = mha.W_O(sdpa_ref.reshape([2, 5, 16]))

    np.testing.assert_allclose(out.numpy(), expected.numpy(), rtol=0.0, atol=0.0)


def test_regdgcnn_forward_does_not_call_empty_cache(monkeypatch):
    paddle.seed(0)
    calls = []
    monkeypatch.setattr(
        paddle.device, "empty_cache", lambda: calls.append("empty_cache")
    )
    model = RegDGCNN(
        input_keys=("vertices",),
        label_keys=("cd",),
        weight_keys=("weight",),
        args={"k": 4, "emb_dims": 16, "dropout": 0.0},
    )
    x = paddle.randn([2, 12, 3], dtype="float32")
    out = model({"vertices": x})["cd"]
    assert calls == []
    assert tuple(out.shape) == (2, 1)
    assert bool(paddle.isfinite(out).all())
    out.mean().backward()


def test_phylstm_model_type_3_respects_input_size():
    paddle.seed(0)
    for input_size in (1, 6):
        model = DeepPhyLSTM(
            input_size=input_size, output_size=2, hidden_size=8, model_type=3
        )
        assert model.lstm_model[0].input_size == input_size
        out = model(
            {
                "ag": paddle.randn([2, 5, input_size], dtype="float32"),
                "ag_c": paddle.randn([2, 5, input_size], dtype="float32"),
                "phi": paddle.randn([1, 5, 5], dtype="float32"),
            }
        )
        assert set(out.keys()) == set(model.output_keys)
        for v in out.values():
            assert tuple(v.shape) == (2, 5, 2)
            assert bool(paddle.isfinite(v).all())
        sum(v.mean() for v in out.values()).backward()


def test_spinn_periods_filtered_per_branch_and_validates_args():
    paddle.seed(0)
    partial = SPINN(
        input_keys=("x", "y"),
        output_keys=("u",),
        r=4,
        num_layers=2,
        hidden_size=8,
        periods={"x": (2.0, False)},
    )
    full = SPINN(
        input_keys=("x", "y"),
        output_keys=("u",),
        r=4,
        num_layers=2,
        hidden_size=8,
        periods={"x": (2.0, False), "y": (3.0, True)},
    )

    x = paddle.randn([3, 1], dtype="float32")
    y = paddle.randn([4, 1], dtype="float32")
    inp = {"x": x, "y": y}

    with paddle.no_grad():
        partial_base = partial(inp)["u"]
        partial_shift_x = partial({"x": x + 2.0, "y": y})["u"]
        partial_shift_y = partial({"x": x, "y": y + 2.0})["u"]
        full_base = full(inp)["u"]
        full_shift_xy = full({"x": x + 2.0, "y": y + 3.0})["u"]

    # Shifting by one period introduces small float32 cos/sin argument rounding.
    np.testing.assert_allclose(
        partial_shift_x.numpy(), partial_base.numpy(), rtol=1e-5, atol=1e-5
    )
    assert not np.allclose(
        partial_shift_y.numpy(), partial_base.numpy(), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        full_shift_xy.numpy(), full_base.numpy(), rtol=1e-5, atol=1e-5
    )

    for model in (partial, full):
        out = model(inp)["u"]
        assert tuple(out.shape) == (3, 4, 1)
        assert bool(paddle.isfinite(out).all())
        out.mean().backward()

    with pytest.raises(ValueError, match="input_keys"):
        SPINN(
            input_keys=("x", "y"),
            output_keys=("u",),
            r=4,
            num_layers=2,
            hidden_size=8,
            periods={"z": (1.0, False)},
        )

    with pytest.raises(ValueError, match="hidden_size"):
        SPINN(
            input_keys=("x", "y"),
            output_keys=("u",),
            r=4,
            num_layers=2,
            hidden_size=(8, 8),
        )


def test_unonet_domain_padding_scaling_and_1d_uno_scalings():
    paddle.seed(0)
    model_2d_half = UNONet(
        input_keys=("x",),
        output_keys=("y",),
        in_channels=3,
        out_channels=1,
        hidden_channels=8,
        lifting_channels=8,
        projection_channels=8,
        n_layers=3,
        uno_out_channels=[8, 8, 8],
        uno_n_modes=[[4, 4], [4, 4], [4, 4]],
        uno_scalings=[[1.0, 1.0], [0.5, 0.5], [1.0, 1.0]],
        domain_padding=0.2,
    )
    x_2d = paddle.randn([1, 3, 16, 16], dtype="float32")
    out_half = model_2d_half({"x": x_2d})["y"]
    assert tuple(out_half.shape) == (1, 1, 8, 8)
    assert bool(paddle.isfinite(out_half).all())

    model_2d_scalar = UNONet(
        input_keys=("x",),
        output_keys=("y",),
        in_channels=3,
        out_channels=1,
        hidden_channels=8,
        lifting_channels=8,
        projection_channels=8,
        n_layers=3,
        uno_out_channels=[8, 8, 8],
        uno_n_modes=[[4, 4], [4, 4], [4, 4]],
        uno_scalings=[1.0, 0.5, 2.0],
        domain_padding=0.2,
    )
    assert model_2d_scalar.end_to_end_scaling_factor == [1.0, 1.0]
    out_scalar = model_2d_scalar({"x": x_2d})["y"]
    assert tuple(out_scalar.shape) == (1, 1, 16, 16)
    assert bool(paddle.isfinite(out_scalar).all())

    model_2d_double = UNONet(
        input_keys=("x",),
        output_keys=("y",),
        in_channels=3,
        out_channels=1,
        hidden_channels=8,
        lifting_channels=8,
        projection_channels=8,
        n_layers=3,
        uno_out_channels=[8, 8, 8],
        uno_n_modes=[[4, 4], [4, 4], [4, 4]],
        uno_scalings=[1.0, 2.0, 1.0],
        domain_padding=0.2,
    )
    assert model_2d_double.end_to_end_scaling_factor == [2.0, 2.0]
    out_double = model_2d_double({"x": x_2d})["y"]
    assert tuple(out_double.shape) == (1, 1, 32, 32)
    assert bool(paddle.isfinite(out_double).all())

    for invalid_scalings in (
        [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
        [[1.0], [1.0]],
    ):
        with pytest.raises(ValueError, match="uno_scalings"):
            UNONet(
                input_keys=("x",),
                output_keys=("y",),
                in_channels=3,
                out_channels=1,
                hidden_channels=8,
                lifting_channels=8,
                projection_channels=8,
                n_layers=2,
                uno_out_channels=[8, 8],
                uno_n_modes=[[4, 4], [4, 4]],
                uno_scalings=invalid_scalings,
            )


def test_sfnonet_spherical_conv_transform_and_sht_cache_dtype():
    paddle.seed(0)
    conv = SphericalConv(
        in_channels=4,
        out_channels=4,
        n_modes=(16, 32),
        output_scaling_factor=0.5,
    )
    x = paddle.randn([1, 4, 16, 32], dtype="float32")
    out = conv.transform(x)
    assert tuple(out.shape) == (1, 4, 8, 16)
    assert bool(paddle.isfinite(out).all())

    sht_handle = SHT(dtype=paddle.float32, max_cache_size=2)
    for nlat, nlon in ((8, 16), (10, 20), (12, 24)):
        t = paddle.randn([1, 2, nlat, nlon], dtype="float32")
        coefs = sht_handle.sht(t, s=(nlat, nlon // 2))
        rec = sht_handle.isht(coefs, s=(nlat, nlon))
        assert tuple(rec.shape) == (1, 2, nlat, nlon)
        assert bool(paddle.isfinite(rec).all())

    assert len(sht_handle._SHT_cache) == 2
    assert len(sht_handle._iSHT_cache) == 2
    for layer in sht_handle._SHT_cache.values():
        assert layer.weights.dtype == paddle.float32
    for layer in sht_handle._iSHT_cache.values():
        assert layer.pct.dtype == paddle.float32


def test_chip_deeponets_no_unused_act_params_and_legacy_state_dict():
    common = dict(
        branch_input_keys=("u",),
        BCtype_input_keys=("bc",),
        BC_input_keys=("bc_data",),
        trunk_input_keys=("x", "y"),
        output_keys=("T",),
        num_loc=6,
        bctype_loc=1,
        BC_num_loc=4,
        num_features=8,
        branch_num_layers=2,
        BC_num_layers=2,
        trunk_num_layers=2,
        branch_hidden_size=8,
        BC_hidden_size=8,
        trunk_hidden_size=8,
        branch_activation="swish",
        BC_activation="swish",
        trunk_activation="swish",
        use_bias=True,
    )
    paddle.seed(11)
    model = ChipDeepONets(**common)
    assert not hasattr(model, "bc_act")
    assert not hasattr(model, "branch_act")
    assert hasattr(model, "trunk_act")

    param_names = [name for name, _ in model.named_parameters()]
    assert not any(name.startswith(("bc_act.", "branch_act.")) for name in param_names)
    assert "trunk_act.beta" in param_names

    inp = {
        "u": paddle.randn([4, 6], dtype="float32"),
        "bc": paddle.randn([4, 1], dtype="float32"),
        "bc_data": paddle.randn([4, 4], dtype="float32"),
        "x": paddle.randn([4, 1], dtype="float32"),
        "y": paddle.randn([4, 1], dtype="float32"),
    }
    out = model(inp)["T"]
    assert tuple(out.shape) == (4, 1)
    assert bool(paddle.isfinite(out).all())
    out.pow(2).mean().backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing grad for {name}"
        assert bool(paddle.isfinite(param.grad).all()), f"Non-finite grad for {name}"

    legacy_sd = {k: v.clone() for k, v in model.state_dict().items()}
    legacy_sd["bc_act.beta"] = paddle.to_tensor(1.5, dtype="float32")
    legacy_sd["branch_act.beta"] = paddle.to_tensor(2.5, dtype="float32")

    paddle.seed(99)
    reloaded = ChipDeepONets(**common)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        reloaded.set_state_dict(legacy_sd)
    assert caught == []

    model.eval()
    reloaded.eval()
    with paddle.no_grad():
        ref_out = model(inp)["T"]
        reloaded_out = reloaded(inp)["T"]
    np.testing.assert_allclose(
        reloaded_out.numpy(), ref_out.numpy(), rtol=0.0, atol=0.0
    )


def test_climax_aggregate_variables_single_batch_single_patch():
    paddle.seed(7)
    model = ClimaX(
        input_keys=("x", "lead_times"),
        output_keys=("out",),
        default_vars=("v0", "v1"),
        img_size=(4, 4),
        patch_size=4,
        embed_dim=8,
        depth=1,
        decoder_depth=1,
        num_heads=2,
        drop_rate=0.0,
        drop_path=0.0,
    )
    model.eval()

    x_single = paddle.randn([1, 2, 1, 8], dtype="float32")
    x_other = paddle.randn([1, 2, 1, 8], dtype="float32")
    x_multi = paddle.concat([x_single, x_other], axis=2)

    with paddle.no_grad():
        agg_single = model.aggregate_variables(x_single)
        agg_multi = model.aggregate_variables(x_multi)
        x_single_flat = x_single.transpose([0, 2, 1, 3]).flatten(0, 1)
        direct_single, _ = model.var_agg(model.var_query, x_single_flat, x_single_flat)
        full_out = model(
            {
                "x": paddle.randn([1, 2, 4, 4], dtype="float32"),
                "lead_times": paddle.to_tensor([6.0], dtype="float32"),
            }
        )["out"]

    assert tuple(agg_single.shape) == (1, 1, 8)
    assert tuple(agg_multi.shape) == (1, 2, 8)
    assert tuple(full_out.shape) == (1, 2, 4, 4)
    assert bool(paddle.isfinite(agg_single).all())
    assert bool(paddle.isfinite(full_out).all())
    np.testing.assert_allclose(
        agg_single.numpy(), direct_single.numpy(), rtol=0.0, atol=0.0
    )
    # cuBLAS uses a different float32 GEMM/GEMV reduction order for B*L=1 vs B*L=2 (~1 ULP).
    np.testing.assert_allclose(
        agg_single.numpy(), agg_multi[:, :1, :].numpy(), rtol=1e-5, atol=1e-6
    )


def test_cylinder_embedding_diag_idx_buffer_and_koopman_parity(monkeypatch):
    paddle.seed(5)
    model = CylinderEmbedding(
        input_keys=("states", "visc"),
        output_keys=("pred_states", "recover_states", "k_matrix"),
        embed_size=128,
    )
    assert "diag_idx" in dict(model.named_buffers())
    assert "diag_idx" not in model.state_dict()

    g = paddle.randn([3, 128], dtype="float32")
    visc = paddle.rand([3, 1], dtype="float32")

    # Compute independent NumPy ground truth.
    with paddle.no_grad():
        xidx_np = model.xidx.numpy()
        yidx_np = model.yidx.numpy()
        diag_np = np.arange(128, dtype=np.int64)
        k_ref = np.zeros((3, 128, 128), dtype=np.float32)
        k_ref[:, xidx_np, yidx_np] = model.k_ut_net(100 * visc).numpy()
        k_ref[:, yidx_np, xidx_np] = model.k_lt_net(100 * visc).numpy()
        k_ref[:, diag_np, diag_np] = model.k_diag_net(100 * visc).numpy()

    def _forbid_diag_indices(*args, **kwargs):
        raise AssertionError("np.diag_indices must not be called")

    monkeypatch.setattr(np, "diag_indices", _forbid_diag_indices)

    # Compute independent analytical gradient reference without index_put.
    grad_weight = paddle.randn([3, 128, 128], dtype="float32")
    w_np = grad_weight.numpy()
    loss_ref = (
        (model.k_ut_net(100 * visc) * paddle.to_tensor(w_np[:, xidx_np, yidx_np])).sum()
        + (
            model.k_lt_net(100 * visc) * paddle.to_tensor(w_np[:, yidx_np, xidx_np])
        ).sum()
        + (
            model.k_diag_net(100 * visc) * paddle.to_tensor(w_np[:, diag_np, diag_np])
        ).sum()
    )
    loss_ref.backward()
    ref_grads = {}
    for net_name, net in (
        ("k_diag_net", model.k_diag_net),
        ("k_ut_net", model.k_ut_net),
        ("k_lt_net", model.k_lt_net),
    ):
        for p_name, param in net.named_parameters():
            assert param.grad is not None
            assert bool(paddle.isfinite(param.grad).all())
            ref_grads[f"{net_name}.{p_name}"] = param.grad.numpy().copy()

    model.clear_gradients()
    k_out = model.get_koopman_matrix(g, visc)
    assert tuple(k_out.shape) == (3, 128, 128)
    np.testing.assert_allclose(k_out.numpy(), k_ref, rtol=0.0, atol=0.0)

    (k_out * grad_weight).sum().backward()
    for net_name, net in (
        ("k_diag_net", model.k_diag_net),
        ("k_ut_net", model.k_ut_net),
        ("k_lt_net", model.k_lt_net),
    ):
        for p_name, param in net.named_parameters():
            assert param.grad is not None
            np.testing.assert_allclose(
                param.grad.numpy(),
                ref_grads[f"{net_name}.{p_name}"],
                rtol=0.0,
                atol=0.0,
            )

    model.clear_gradients()
    static_fn = paddle.jit.to_static(
        model.get_koopman_matrix, full_graph=True, backend=None
    )
    k_static = static_fn(g, visc)
    np.testing.assert_allclose(k_static.numpy(), k_ref, rtol=0.0, atol=0.0)
    (k_static * grad_weight).sum().backward()
    for net_name, net in (
        ("k_diag_net", model.k_diag_net),
        ("k_ut_net", model.k_ut_net),
        ("k_lt_net", model.k_lt_net),
    ):
        for p_name, param in net.named_parameters():
            assert param.grad is not None
            np.testing.assert_allclose(
                param.grad.numpy(),
                ref_grads[f"{net_name}.{p_name}"],
                rtol=0.0,
                atol=0.0,
            )

    # Verify non-default float64 dtype matches parameter dtype under float32 default.
    model_f64 = model.to(dtype="float64")
    g_f64 = g.astype("float64")
    visc_f64 = visc.astype("float64")
    with paddle.no_grad():
        k_ref_f64 = np.zeros((3, 128, 128), dtype=np.float64)
        k_ref_f64[:, xidx_np, yidx_np] = model_f64.k_ut_net(100 * visc_f64).numpy()
        k_ref_f64[:, yidx_np, xidx_np] = model_f64.k_lt_net(100 * visc_f64).numpy()
        k_ref_f64[:, diag_np, diag_np] = model_f64.k_diag_net(100 * visc_f64).numpy()
        k_out_f64 = model_f64.get_koopman_matrix(g_f64, visc_f64)
    assert k_out_f64.dtype == paddle.float64
    np.testing.assert_allclose(k_out_f64.numpy(), k_ref_f64, rtol=0.0, atol=0.0)


def test_kan_linear_curve2coeff_single_bspline_and_update_grid(monkeypatch):
    paddle.seed(42)
    layer = KANLinear(in_features=4, out_features=3, grid_size=5, spline_order=3)
    x = paddle.randn([16, 4], dtype="float32")
    y = paddle.randn([16, 4, 3], dtype="float32")

    orig_b_splines = layer.b_splines
    calls = {"b_splines": 0}

    def _counted_b_splines(inp):
        calls["b_splines"] += 1
        return orig_b_splines(inp)

    monkeypatch.setattr(layer, "b_splines", _counted_b_splines)

    with paddle.no_grad():
        A_ref = orig_b_splines(x).transpose(perm=[1, 0, 2])
        B_ref = y.transpose(perm=[1, 0, 2])
        coeff_ref = paddle.linalg.lstsq(x=A_ref, y=B_ref)[0].transpose([2, 0, 1])

        coeff = layer.curve2coeff(x, y)

    assert calls["b_splines"] == 1
    np.testing.assert_allclose(coeff.numpy(), coeff_ref.numpy(), rtol=0.0, atol=0.0)

    def _forbid_argsort(*args, **kwargs):
        raise AssertionError("paddle.argsort must not be called in update_grid")

    monkeypatch.setattr(paddle, "argsort", _forbid_argsort)

    with paddle.no_grad():
        orig_splines = orig_b_splines(x).transpose(perm=[1, 0, 2])
        orig_spline_out = paddle.bmm(
            x=orig_splines,
            y=layer.scaled_spline_weight.transpose(perm=[1, 2, 0]),
        ).transpose(perm=[1, 0, 2])

    x_np = x.numpy()
    x_sorted_np = np.sort(x_np, axis=0)
    idx_np = np.linspace(0, x_np.shape[0] - 1, layer.grid_size + 1).astype(np.int64)
    grid_adaptive_np = x_sorted_np[idx_np]
    margin = np.float32(0.01)
    uniform_step_np = (
        x_sorted_np[-1] - x_sorted_np[0] + np.float32(2.0) * margin
    ) / np.float32(layer.grid_size)
    grid_uniform_np = (
        np.arange(layer.grid_size + 1, dtype=np.float32)[:, None] * uniform_step_np
        + x_sorted_np[0]
        - margin
    )
    eps = np.float32(layer.grid_eps)
    grid_core_np = eps * grid_uniform_np + (np.float32(1.0) - eps) * grid_adaptive_np
    left_np = (
        grid_core_np[:1]
        - uniform_step_np
        * np.arange(layer.spline_order, 0, -1, dtype=np.float32)[:, None]
    )
    right_np = (
        grid_core_np[-1:]
        + uniform_step_np
        * np.arange(1, layer.spline_order + 1, dtype=np.float32)[:, None]
    )
    expected_grid_np = np.concatenate([left_np, grid_core_np, right_np], axis=0).T

    calls["b_splines"] = 0
    layer.update_grid(x)

    assert calls["b_splines"] == 2
    np.testing.assert_allclose(layer.grid.numpy(), expected_grid_np, rtol=0.0, atol=0.0)
    with paddle.no_grad():
        A_new = orig_b_splines(x).transpose(perm=[1, 0, 2])
        B_new = orig_spline_out.transpose(perm=[1, 0, 2])
        expected_weight = paddle.linalg.lstsq(x=A_new, y=B_new)[0].transpose([2, 0, 1])
    np.testing.assert_allclose(
        layer.spline_weight.numpy(), expected_weight.numpy(), rtol=0.0, atol=0.0
    )


def test_nowcastnet_dead_code_commented_out():
    for symbol in ("l2normalize", "spectral_norm", "create_param"):
        assert not hasattr(nowcastnet, symbol)


def test_transformer_act_propagates_and_default_unchanged():
    common = dict(
        input_keys=("input", "target_seq"),
        output_keys=("output",),
        num_var_max=3,
        vocab_size=8,
        seq_length=5,
        d_model=16,
        heads=2,
        num_layers_enc=2,
        num_layers_dec=2,
    )
    paddle.seed(0)
    model_gelu = Transformer(**common, act="gelu")
    model_gelu.eval()

    mlps_gelu = [
        model_gelu.encoder.first_mlp,
        *[layer.mlp for layer in model_gelu.encoder.layers],
        model_gelu.encoder.last_mlp,
        *[layer.mlp for layer in model_gelu.decoder.layers],
    ]
    for mlp in mlps_gelu:
        acts = [
            layer
            for layer in mlp.layers
            if not isinstance(layer, (nn.Linear, nn.Dropout))
        ]
        assert acts
        assert all(isinstance(layer, nn.GELU) for layer in acts)

    paddle.seed(0)
    model_default = Transformer(**common)
    model_default.eval()
    paddle.seed(0)
    model_relu = Transformer(**common, act="relu")
    model_relu.eval()

    mlps_default = [
        model_default.encoder.first_mlp,
        *[layer.mlp for layer in model_default.encoder.layers],
        model_default.encoder.last_mlp,
        *[layer.mlp for layer in model_default.decoder.layers],
    ]
    for mlp in mlps_default:
        acts = [
            layer
            for layer in mlp.layers
            if not isinstance(layer, (nn.Linear, nn.Dropout))
        ]
        assert acts
        assert all(isinstance(layer, nn.ReLU) for layer in acts)

    inp = {
        "input": paddle.randn([2, 4, 3, 1], dtype="float32"),
        "target_seq": paddle.randint(0, 8, [2, 5], dtype="int64"),
    }
    with paddle.no_grad():
        out_gelu = model_gelu(inp)["output"]
        out_default = model_default(inp)["output"]
        out_relu = model_relu(inp)["output"]

    assert tuple(out_gelu.shape) == (2, 5, 8)
    assert bool(paddle.isfinite(out_gelu).all())
    np.testing.assert_allclose(
        out_default.numpy(), out_relu.numpy(), rtol=0.0, atol=0.0
    )


def test_vgg_no_weight_decay_includes_batchnorm_and_biases():
    model = VGG(in_channel=1, num_classes=3, config="vgg11", input_length=64)
    nwd = model.no_weight_decay()
    assert len(nwd) == len(set(nwd))

    nwd_set = set(nwd)
    expected_order = [n for n, _ in model.named_parameters() if n in nwd_set]
    assert nwd == expected_order

    bn_count = 0
    for layer_name, layer in model.named_sublayers():
        if isinstance(layer, nn.BatchNorm1D):
            bn_count += 1
            for param_name, _ in layer.named_parameters():
                assert f"{layer_name}.{param_name}" in nwd_set
        elif isinstance(layer, (nn.Conv1D, nn.Linear)):
            assert f"{layer_name}.weight" not in nwd_set
            assert f"{layer_name}.bias" in nwd_set
    assert bn_count == 8


def test_regdgcnn_arch_contract_state_dict_and_transforms():
    assert issubclass(RegDGCNN, base.Arch)
    hints = typing.get_type_hints(RegDGCNN.forward)
    assert hints["x"] == Dict[str, paddle.Tensor]
    assert hints["return"] == Dict[str, paddle.Tensor]

    paddle.seed(7)
    model = RegDGCNN(
        input_keys=("vertices",),
        label_keys=("cd",),
        weight_keys=("weight",),
        args={"k": 4, "emb_dims": 16, "dropout": 0.0},
    )
    assert isinstance(model, base.Arch)
    assert model.output_keys == ("cd",)
    assert model.label_keys == ("cd",)

    sd = model.state_dict()
    assert len(sd) == 50
    assert len({id(v) for v in sd.values()}) == 50
    for i in range(1, 6):
        assert f"conv{i}.0.weight" in sd
        assert not any(k.startswith(f"conv{i}.1.") for k in sd)
        for suffix in ("weight", "bias", "_mean", "_variance"):
            assert f"bn{i}.{suffix}" in sd

    paddle.seed(99)
    reloaded = RegDGCNN(
        input_keys=("vertices",),
        label_keys=("cd",),
        weight_keys=("weight",),
        args={"k": 4, "emb_dims": 16, "dropout": 0.0},
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        reloaded.set_state_dict(sd)
    assert caught == []

    model.eval()
    reloaded.eval()
    x = paddle.randn([2, 12, 3], dtype="float32")
    with paddle.no_grad():
        ref_out = model({"vertices": x})["cd"]
        reloaded_out = reloaded({"vertices": x})["cd"]
        scaled_ref = model({"vertices": x * 2.0})["cd"]
    np.testing.assert_allclose(
        reloaded_out.numpy(), ref_out.numpy(), rtol=0.0, atol=0.0
    )

    seen_input_dicts = []
    reloaded.register_input_transform(lambda d: {"vertices": d["vertices"] * 2.0})

    def _out_transform(inp_dict, out_dict):
        seen_input_dicts.append(inp_dict)
        return {"cd": out_dict["cd"] + 1.5}

    reloaded.register_output_transform(_out_transform)
    with paddle.no_grad():
        transformed_out = reloaded({"vertices": x})["cd"]

    assert len(seen_input_dicts) == 1
    assert isinstance(seen_input_dicts[0], dict)
    np.testing.assert_allclose(
        seen_input_dicts[0]["vertices"].numpy(), (x * 2.0).numpy(), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        transformed_out.numpy(), (scaled_ref + 1.5).numpy(), rtol=0.0, atol=0.0
    )


def test_legendre_clm_values_and_no_deprecation_warning():
    pairs = [(0, 0), (1, 0), (1, 1), (3, 2), (6, 4)]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        values = [clm(l, m) for l, m in pairs]
    assert caught == []

    expected = [
        np.sqrt((2 * l + 1) / 4 / np.pi)
        * np.sqrt(math.factorial(l - m) / math.factorial(l + m))
        for l, m in pairs
    ]
    np.testing.assert_allclose(values, expected, rtol=0.0, atol=0.0)


def test_tfno_type_hints_kwargs_forwarding_and_compat():
    for cls in (FNONet, TFNO1dNet, TFNO2dNet, TFNO3dNet):
        hints = typing.get_type_hints(cls.__init__)
        assert hints["non_linearity"] is Callable
        assert hints["SpectralConv"] == Type[nn.Layer]
        assert hints["norm"] == Optional[str]
        assert hints["factorization"] == Optional[str]

    assert typing.get_type_hints(TFNO1dNet.__init__)["n_modes_height"] is int
    fno_hints = typing.get_type_hints(FNONet.__init__)
    assert fno_hints["max_n_modes"] == Optional[Union[int, Tuple[int, ...]]]
    assert fno_hints["stabilizer"] == Optional[str]

    cases = [
        (TFNO1dNet, {"n_modes_height": 4}, (4,)),
        (TFNO2dNet, {"n_modes_height": 4, "n_modes_width": 4}, (4, 4)),
        (
            TFNO3dNet,
            {"n_modes_height": 4, "n_modes_width": 4, "n_modes_depth": 4},
            (4, 4, 4),
        ),
    ]
    for cls, mode_kwargs, max_modes in cases:
        model = cls(
            input_keys=("x",),
            output_keys=("y",),
            hidden_channels=4,
            lifting_channels=4,
            projection_channels=4,
            n_layers=2,
            use_mlp=True,
            mlp={"expansion": 0.5, "dropout": 0.0},
            mlp_skip="identity",
            stabilizer="tanh",
            max_n_modes=max_modes,
            fixed_rank_modes=None,
            **mode_kwargs,
        )
        assert model.stabilizer == "tanh"
        assert model.fno_blocks.stabilizer == "tanh"
        assert model.fno_blocks.max_n_modes == max_modes
        assert all(
            isinstance(layer, nn.Identity) for layer in model.fno_blocks.mlp_skips
        )

    paddle.seed(0)
    model_2d = TFNO2dNet(
        input_keys=("x",),
        output_keys=("y",),
        n_modes_height=4,
        n_modes_width=4,
        hidden_channels=4,
        in_channels=2,
        out_channels=1,
        lifting_channels=4,
        projection_channels=4,
        n_layers=2,
        use_mlp=True,
        mlp={"expansion": 0.5, "dropout": 0.0},
        fno_skip="identity",
        mlp_skip="identity",
        stabilizer="tanh",
        max_n_modes=(4, 4),
        fixed_rank_modes=None,
    )
    assert all(
        isinstance(layer, nn.Identity) for layer in model_2d.fno_blocks.fno_skips
    )
    out = model_2d({"x": paddle.randn([1, 2, 8, 8], dtype="float32")})["y"]
    assert tuple(out.shape) == (1, 1, 8, 8)
    assert bool(paddle.isfinite(out).all())


def test_phycrnet_no_initial_state_retention_and_convlstm_padding():
    paddle.seed(0)
    model = PhyCRNet(
        input_channels=2,
        hidden_channels=(4, 8),
        input_kernel_size=(4, 3),
        input_stride=(2, 1),
        input_padding=(1, 1),
        dt=0.01,
        num_layers=(1, 1),
        upscale_factor=2,
        step=2,
        effective_step=(0, 1),
    )
    x = paddle.randn([1, 2, 8, 8], dtype="float32")
    h0 = paddle.zeros([1, 8, 4, 4], dtype="float32")
    c0 = paddle.zeros([1, 8, 4, 4], dtype="float32")
    out = model({"input": x, "initial_state": [(h0, c0)]})
    assert not hasattr(model, "initial_state")
    assert len(out["outputs"]) == 2
    assert tuple(out["outputs"][-1].shape) == (1, 2, 8, 8)
    assert bool(paddle.isfinite(out["outputs"][-1]).all())

    cell3 = ConvLSTMCell(4, 4, 3, 1, 1, hidden_kernel_size=3)
    assert cell3.padding == 1
    assert all(
        conv._padding == 1 for conv in (cell3.Whi, cell3.Whf, cell3.Whc, cell3.Who)
    )

    cell5 = ConvLSTMCell(4, 4, 3, 1, 1, hidden_kernel_size=5)
    assert cell5.padding == 2
    assert all(
        conv._padding == 2 for conv in (cell5.Whi, cell5.Whf, cell5.Whc, cell5.Who)
    )
    x_c = paddle.randn([2, 4, 8, 8], dtype="float32")
    h_c = paddle.randn([2, 4, 8, 8], dtype="float32")
    c_c = paddle.randn([2, 4, 8, 8], dtype="float32")
    ch, cc = cell5(x_c, h_c, c_c)
    assert tuple(ch.shape) == (2, 4, 8, 8)
    assert tuple(cc.shape) == (2, 4, 8, 8)
    assert bool(paddle.isfinite(ch).all())
    assert bool(paddle.isfinite(cc).all())


def test_ucast_dropout_mode_preservation_and_restore(monkeypatch):
    paddle.seed(0)
    model = UCast(
        input_keys=("x",),
        output_keys=("y",),
        in_channels=2,
        out_channels=2,
        model_channels=4,
        channel_mult=(1,),
        num_blocks=1,
        attn_levels=(),
        channels_per_head=4,
        dropout=0.5,
        image_resolution=8,
        training_ensemble_size=2,
        eval_ensemble_size=2,
    )
    dropouts = [layer for layer in model.sublayers() if isinstance(layer, nn.Dropout)]
    assert len(dropouts) >= 2
    x = paddle.randn([1, 2, 8, 8], dtype="float32")

    # (a) enable_mc_dropout() remains active after forward.
    model.enable_mc_dropout()
    assert not model.training
    assert all(layer.training for layer in dropouts)
    with paddle.no_grad():
        out_mc = model({"x": x})["y"]
    assert tuple(out_mc.shape) == (2, 1, 2, 8, 8)
    assert not model.training
    assert all(layer.training for layer in dropouts)

    # (b) Plain model.eval() activates dropout during ensemble and restores eval() afterward.
    orig_forward_tensor = model.forward_tensor
    states_during_forward = []

    def _spy_forward_tensor(inputs):
        states_during_forward.append([layer.training for layer in dropouts])
        return orig_forward_tensor(inputs)

    monkeypatch.setattr(model, "forward_tensor", _spy_forward_tensor)

    model.eval()
    assert all(not layer.training for layer in dropouts)
    with paddle.no_grad():
        _ = model({"x": x})
    assert states_during_forward[-1] == [True] * len(dropouts)
    assert not model.training
    assert all(not layer.training for layer in dropouts)

    # (c) model.train() leaves dropout layers untouched.
    model.train()
    dropouts[0].eval()
    with paddle.no_grad():
        _ = model({"x": x})
    assert states_during_forward[-1] == [False] + [True] * (len(dropouts) - 1)
    assert model.training
    assert dropouts[0].training is False
    assert all(layer.training for layer in dropouts[1:])

    # (d) Exception mid-forward restores only previously-eval dropout layers.
    model.eval()
    dropouts[0].train()

    def _failing_forward_tensor(_inputs):
        assert all(layer.training for layer in dropouts)
        raise RuntimeError("simulated forward error")

    monkeypatch.setattr(model, "forward_tensor", _failing_forward_tensor)
    with pytest.raises(RuntimeError, match="simulated forward error"):
        model({"x": x})
    assert not model.training
    assert dropouts[0].training is True
    assert all(not layer.training for layer in dropouts[1:])


if __name__ == "__main__":
    pytest.main()
