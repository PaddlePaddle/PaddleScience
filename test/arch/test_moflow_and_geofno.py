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

"""Unit tests for MoFlow and GeoFNO sync-free forward paths and checkpointing."""

import typing
from types import SimpleNamespace
from typing import Any
from typing import Tuple

import numpy as np
import paddle
import paddle.nn as nn
import pytest

from ppsci.arch.geofno import FNO1d
from ppsci.arch.model_list import ModelList
from ppsci.arch.moflow_basic import ActNorm
from ppsci.arch.moflow_basic import ActNorm2D
from ppsci.arch.moflow_glow import GraphAffineCoupling
from ppsci.arch.moflow_net import MoFlowNet
from ppsci.arch.moflow_net import MoFlowProp
from ppsci.arch.moflow_net import rescale_adj


def _small_moflow_hparams():
    return SimpleNamespace(
        b_n_type=4,
        b_n_flow=1,
        b_n_block=1,
        b_n_squeeze=2,
        b_hidden_ch=[8],
        b_affine=True,
        b_conv_lu=1,
        a_n_node=4,
        a_n_type=3,
        a_hidden_gnn=[8],
        a_hidden_lin=[8],
        a_n_flow=1,
        a_n_block=1,
        mask_row_size_list=[1],
        mask_row_stride_list=[1],
        a_affine=True,
        noise_scale=0.6,
        learn_dist=True,
    )


def _make_actnorm(layer_cls):
    return layer_cls(in_channel=3) if layer_cls is ActNorm else layer_cls(in_dim=3)


@pytest.mark.parametrize(
    "layer_cls,shape",
    [
        (ActNorm, [4, 3, 2, 2]),
        (ActNorm2D, [4, 3, 2]),
    ],
)
def test_actnorm_checkpoint_preserves_params_and_skips_repeat_init(
    device, layer_cls, shape
):
    """ActNorm/ActNorm2D keep uint8 buffer contract, skip repeat init, and respect checkpoints."""
    paddle.seed(11)
    src = _make_actnorm(layer_cls)
    assert src.initialized.shape == []
    assert src.initialized.dtype == paddle.uint8
    assert int(src.initialized) == 0

    # Step-0 init preserves leaf parameters and gradient flow to loc/scale
    x0 = paddle.randn(shape) * 3.0 + 5.0
    out0, logdet0 = src(x0)
    assert int(src.initialized) == 1
    (out0.square().mean() + logdet0).backward()
    assert src.loc.grad is not None and np.all(np.isfinite(src.loc.grad.numpy()))
    assert src.scale.grad is not None and np.all(np.isfinite(src.scale.grad.numpy()))
    assert np.any(src.loc.grad.numpy() != 0.0)
    assert np.any(src.scale.grad.numpy() != 0.0)
    src.clear_gradients()

    trained_loc = src.loc.numpy().copy()
    trained_scale = src.scale.numpy().copy()
    trained_sd = {k: v.clone() for k, v in src.state_dict().items()}

    # Second forward with very different input must not re-initialize or touch loc/scale
    x1 = paddle.randn(shape) * 10.0 - 20.0
    src(x1)
    np.testing.assert_allclose(src.loc.numpy(), trained_loc, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(src.scale.numpy(), trained_scale, rtol=0.0, atol=0.0)

    # Pretrained checkpoint via set_state_dict (default/assign/unstructured),
    # load_state_dict, and external wrapper set_state_dict
    for mode in (
        "set_state_dict",
        "set_state_dict_assign",
        "set_state_dict_unstructured",
        "load_state_dict",
        "wrapper_set_state_dict",
    ):
        dst = _make_actnorm(layer_cls)
        if mode == "set_state_dict":
            dst.set_state_dict(trained_sd)
        elif mode == "set_state_dict_assign":
            dst.set_state_dict(
                {k: v.clone() for k, v in trained_sd.items()}, assign=True
            )
        elif mode == "set_state_dict_unstructured":
            unstructured_sd = {
                dst.loc.name: trained_sd["loc"].clone(),
                dst.scale.name: trained_sd["scale"].clone(),
                dst.initialized.name: trained_sd["initialized"].clone(),
            }
            dst.set_state_dict(unstructured_sd, use_structured_name=False)
        elif mode == "load_state_dict":
            dst.load_state_dict(trained_sd)
        else:
            wrapper = nn.LayerList([dst])
            wrapper.set_state_dict({f"0.{k}": v for k, v in trained_sd.items()})
        dst.eval()
        out_eval, _ = dst(x0)
        np.testing.assert_allclose(dst.loc.numpy(), trained_loc, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(dst.scale.numpy(), trained_scale, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(out_eval.numpy(), out0.numpy(), rtol=0.0, atol=0.0)

    # Reloading an uninitialized checkpoint (initialized=0) on an already-initialized
    # layer resets and re-initializes across direct, load_state_dict, and wrapper paths
    fresh = _make_actnorm(layer_cls)
    uninit_sd = {k: v.clone() for k, v in fresh.state_dict().items()}
    for reload_mode in (
        "set_state_dict",
        "wrapper_load_state_dict",
        "wrapper_set_state_dict",
    ):
        layer = _make_actnorm(layer_cls)
        layer.set_state_dict(trained_sd)
        layer(x0)

        if reload_mode == "set_state_dict":
            layer.set_state_dict(uninit_sd)
        elif reload_mode == "wrapper_load_state_dict":
            wrapper = nn.LayerList([layer])
            wrapper.load_state_dict({f"0.{k}": v.clone() for k, v in uninit_sd.items()})
        else:
            wrapper = nn.LayerList([layer])
            wrapper.set_state_dict({f"0.{k}": v.clone() for k, v in uninit_sd.items()})

        assert int(layer.initialized) == 0
        layer(x1)
        assert int(layer.initialized) == 1
        assert not np.allclose(layer.loc.numpy(), 0.0)
        assert not np.allclose(layer.loc.numpy(), trained_loc)


def test_moflow_net_and_prop_checkpoint_syncs_actnorm(device):
    """MoFlowNet, MoFlowProp, and ModelList preserve/reset ActNorm on checkpoint load."""
    paddle.seed(13)
    hparams = _small_moflow_hparams()
    net = MoFlowNet(("nodes", "edges"), ("output", "sum_log_det"), hparams)
    uninit_sd = {k: v.clone() for k, v in net.state_dict().items()}

    nodes0 = paddle.randn([4, 4, 3]) * 2.0 + 4.0
    edges0 = paddle.abs(paddle.randn([4, 4, 4, 4])) + 0.1
    net.eval()
    ref_out = net({"nodes": nodes0, "edges": edges0})
    trained_sd = {k: v.clone() for k, v in net.state_dict().items()}

    def _actnorms(moflow_net):
        return (
            moflow_net.bond_model.blocks[0].flows[0].actnorm,
            moflow_net.atom_model.blocks[0].flows[0].actnorm,
        )

    # Load into fresh MoFlowNet via set_state_dict -> matches bitwise
    net2 = MoFlowNet(("nodes", "edges"), ("output", "sum_log_det"), hparams)
    net2.set_state_dict(trained_sd)
    net2.eval()
    got_out = net2({"nodes": nodes0, "edges": edges0})
    for r, g in zip(ref_out["output"], got_out["output"]):
        np.testing.assert_allclose(g.numpy(), r.numpy(), rtol=0.0, atol=0.0)

    # Load into MoFlowProp via set_state_dict -> matches bitwise
    prop = MoFlowProp(("nodes", "edges"), ("output", "sum_log_det"), net2, [8])
    prop_sd = {k: v.clone() for k, v in prop.state_dict().items()}
    prop_ref = prop({"nodes": nodes0, "edges": edges0})

    net3 = MoFlowNet(("nodes", "edges"), ("output", "sum_log_det"), hparams)
    prop2 = MoFlowProp(("nodes", "edges"), ("output", "sum_log_det"), net3, [8])
    uninit_prop_sd = {k: v.clone() for k, v in prop2.state_dict().items()}
    prop2.set_state_dict(prop_sd)
    prop_got = prop2({"nodes": nodes0, "edges": edges0})
    np.testing.assert_allclose(
        prop_got["output"][1].numpy(), prop_ref["output"][1].numpy(), rtol=0.0, atol=0.0
    )

    # Reloading uninitialized state on already-initialized MoFlowNet, ModelList, and
    # MoFlowProp resets both bond (ActNorm) and atom (ActNorm2D) and re-initializes them
    shifted = {"nodes": nodes0 * 5.0 - 10.0, "edges": edges0 * 3.0 + 2.0}

    # 1) Direct MoFlowNet.set_state_dict(uninit_sd)
    locs_before = [an.loc.numpy().copy() for an in _actnorms(net2)]
    net2.set_state_dict(uninit_sd)
    for an in _actnorms(net2):
        assert int(an.initialized) == 0
    net2(shifted)
    for an, loc_before in zip(_actnorms(net2), locs_before):
        assert int(an.initialized) == 1
        assert not np.allclose(an.loc.numpy(), 0.0)
        assert not np.allclose(an.loc.numpy(), loc_before)

    # 2) External ModelList wrapper set_state_dict(uninit_sd)
    model_list = ModelList((net2,))
    locs_before = [an.loc.numpy().copy() for an in _actnorms(net2)]
    model_list.set_state_dict(
        {f"model_list.0.{k}": v.clone() for k, v in uninit_sd.items()}
    )
    for an in _actnorms(net2):
        assert int(an.initialized) == 0
    model_list({"nodes": nodes0 * 2.0 + 7.0, "edges": edges0 * 2.0 + 5.0})
    for an, loc_before in zip(_actnorms(net2), locs_before):
        assert int(an.initialized) == 1
        assert not np.allclose(an.loc.numpy(), 0.0)
        assert not np.allclose(an.loc.numpy(), loc_before)

    # 3) MoFlowProp.set_state_dict(uninit_prop_sd)
    locs_before = [an.loc.numpy().copy() for an in _actnorms(prop2.model)]
    prop2.set_state_dict(uninit_prop_sd)
    for an in _actnorms(prop2.model):
        assert int(an.initialized) == 0
    prop2(shifted)
    for an, loc_before in zip(_actnorms(prop2.model), locs_before):
        assert int(an.initialized) == 1
        assert not np.allclose(an.loc.numpy(), 0.0)
        assert not np.allclose(an.loc.numpy(), loc_before)


def test_moflow_rescale_adj_and_log_prob_loss_no_print(device, capsys):
    """rescale_adj replaces inf cleanly and log_prob_loss emits no debug stdout."""
    adj = paddle.zeros([2, 4, 3, 3], dtype="float32")
    adj[0, 0, 0, 1] = 2.0
    adj[1, 1, 2, 0] = 4.0

    expected = np.zeros((2, 4, 3, 3), dtype="float32")
    expected[0, 0, 0, 1] = 1.0
    expected[1, 1, 2, 0] = 1.0
    for mode in ("all", "view"):
        res = rescale_adj(adj, type=mode).numpy()
        assert np.all(np.isfinite(res))
        np.testing.assert_allclose(res, expected, rtol=0.0, atol=0.0)

    # Force negative nll_x via large positive logdet -> no print or .item() error
    hparams = _small_moflow_hparams()
    net = MoFlowNet(("nodes", "edges"), ("output", "sum_log_det"), hparams)
    fake_out = {
        "output": [paddle.zeros([2, 4, 3]), paddle.zeros([2, 4, 4, 4])],
        "sum_log_det": [paddle.full([2], 1e4), paddle.zeros([2])],
    }
    loss_dict = net.log_prob_loss(fake_out)
    assert float(loss_dict["total_loss"]) < 0.0
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("padding", [4, 0])
def test_fno1d_forward_padding(device, padding):
    """FNO1d.forward runs cleanly with and without padding on CPU and GPU."""
    paddle.seed(17)
    model = FNO1d(modes=4, width=8, padding=padding, input_channel=2, output_np=16)
    x = paddle.randn([2, 16, 2], dtype="float32")
    out = model({"input": x})["output"]
    assert out.shape == [2, 16, 1]
    assert np.all(np.isfinite(out.numpy()))


@pytest.mark.parametrize("masked_row", [[0], [0, 2]])
def test_graph_affine_coupling_logdet_matches_jacobian(device, masked_row):
    """GraphAffineCoupling logdet matches numerical Jacobian slogdet and reverses cleanly."""
    paddle.seed(23)
    batch_size, n_node, in_dim = 2, 4, 3
    layer = GraphAffineCoupling(
        n_node=n_node,
        in_dim=in_dim,
        hidden_dim_dict={"gnn": [8], "linear": [8]},
        masked_row=masked_row,
        affine=True,
    )
    adj = paddle.abs(paddle.randn([batch_size, 4, n_node, n_node], dtype="float32"))
    x = paddle.randn([batch_size, n_node, in_dim], dtype="float32")

    # Warm up BatchNorm running stats, then switch to eval so each sample maps independently.
    layer.train()
    _ = layer(adj, x)
    layer.eval()

    with paddle.no_grad():
        out, logdet = layer(adj, x)
        x_rec = layer.reverse(adj, out)

    assert out.shape == [batch_size, n_node, in_dim]
    assert logdet.shape == [batch_size]
    # Affine forward -> reverse round-trip in float32 divides by s and subtracts t (~1e-6 error).
    np.testing.assert_allclose(x_rec.numpy(), x.numpy(), rtol=1e-5, atol=1e-5)

    # Unchanged rows (mask == 1) must pass through identically.
    mask_np = layer.mask.numpy().astype(bool)
    np.testing.assert_allclose(
        out.numpy()[:, mask_np], x.numpy()[:, mask_np], rtol=0.0, atol=0.0
    )

    # Central-difference Jacobian slogdet for every batch element.
    dim = n_node * in_dim
    eps = 1e-3
    x_np = x.numpy()
    with paddle.no_grad():
        for b in range(batch_size):
            adj_b = adj[b : b + 1]
            jac = np.zeros((dim, dim), dtype=np.float64)
            for j in range(dim):
                x_plus = x_np[b : b + 1].copy().reshape(-1)
                x_minus = x_np[b : b + 1].copy().reshape(-1)
                x_plus[j] += eps
                x_minus[j] -= eps
                y_plus, _ = layer(
                    adj_b,
                    paddle.to_tensor(
                        x_plus.reshape(1, n_node, in_dim), dtype="float32"
                    ),
                )
                y_minus, _ = layer(
                    adj_b,
                    paddle.to_tensor(
                        x_minus.reshape(1, n_node, in_dim), dtype="float32"
                    ),
                )
                jac[:, j] = (
                    y_plus.numpy().reshape(-1).astype(np.float64)
                    - y_minus.numpy().reshape(-1).astype(np.float64)
                ) / (2.0 * eps)
            sign, expected_logdet = np.linalg.slogdet(jac)
            assert sign > 0.0
            # Central-difference Jacobian in float32 with eps=1e-3 has O(eps^2 + roundoff/eps) ~1e-3 error.
            np.testing.assert_allclose(
                float(logdet[b].numpy()), expected_logdet, rtol=1e-3, atol=1e-3
            )

    # Additive mode (affine=False) returns logdet=None and reverses cleanly.
    add_layer = GraphAffineCoupling(
        n_node=n_node,
        in_dim=in_dim,
        hidden_dim_dict={"gnn": [8], "linear": [8]},
        masked_row=masked_row,
        affine=False,
    )
    add_layer.eval()
    with paddle.no_grad():
        add_out, add_logdet = add_layer(adj, x)
        add_rec = add_layer.reverse(adj, add_out)
    assert add_logdet is None
    # Additive forward -> reverse round-trip in float32 adds/subtracts t (~1e-6 error).
    np.testing.assert_allclose(add_rec.numpy(), x.numpy(), rtol=1e-5, atol=1e-5)


def test_moflow_net_init_type_hints():
    """MoFlowNet.__init__ annotates hyper_params as Any instead of None."""
    hints = typing.get_type_hints(MoFlowNet.__init__)
    assert hints["hyper_params"] is Any
    assert hints["input_keys"] == Tuple[str, ...]
    assert hints["output_keys"] == Tuple[str, ...]
