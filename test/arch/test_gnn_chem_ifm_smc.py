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

"""Focused unit tests for Batch B arch fixes (AMGNet, CFDGCN, NoamLR, IFMMLP, SuzukiMiyauraModel)."""

from types import SimpleNamespace
from typing import Any
from typing import Dict
from typing import List
from typing import Optional
from typing import Sequence
from typing import get_type_hints

import numpy as np
import paddle
import paddle.nn as nn
import pytest

from ppsci.arch import amgnet
from ppsci.arch import cfdgcn
from ppsci.arch import chemprop_molecule
from ppsci.arch import chemprop_molecule_utils
from ppsci.arch.base import Arch
from ppsci.arch.ifm_mlp import IFMMLP
from ppsci.arch.smc_reac import SuzukiMiyauraModel


class _FakeGraph:
    """Minimal stand-in for pgl.Graph when optional pgl dependency is absent."""

    def __init__(self, num_nodes, edges):
        self.num_nodes = num_nodes
        self.edges = edges


def _make_small_connected_graph(num_nodes=6, input_dim=5):
    # Bidirectional ring + triangle chords on {0, 2, 4} so coarsening to [0, 2, 4]
    # produces a 3-node coarse graph with non-empty non-self-loop edges for kNN (k=3).
    undirected = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (4, 5),
        (5, 0),
        (0, 2),
        (2, 4),
        (4, 0),
    ]
    src = []
    dst = []
    for u, v in undirected:
        src.extend([u, v])
        dst.extend([v, u])
    edge_index = paddle.to_tensor([src, dst], dtype="int64")
    pos = paddle.to_tensor(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [2.0, 0.0],
            [2.0, 1.0],
            [1.0, 1.0],
            [0.0, 1.0],
        ][:num_nodes],
        dtype="float32",
    )
    g = _FakeGraph(num_nodes=num_nodes, edges=edge_index)
    g.x = paddle.randn([num_nodes, input_dim], dtype="float32")
    g.edge_attr = paddle.rand([edge_index.shape[1], 1], dtype="float32") + 0.1
    g.pos = pos
    g.edge_index = edge_index
    return g


# ---------------------------------------------------------------------------
# P0-31: AMGNet latent_dim parameterization
# ---------------------------------------------------------------------------


def test_amgnet_parameter_shapes_for_default_and_custom_latent_dim():
    # latent_dim=128 preserves exact legacy parameter names and shapes.
    model_128 = amgnet.AMGNet(
        input_keys=("input",),
        output_keys=("pred",),
        input_dim=5,
        output_dim=3,
        latent_dim=128,
        num_layers=2,
        message_passing_aggregator="sum",
        message_passing_steps=2,
        speed="norm",
    )
    sd_128 = model_128.state_dict()
    assert sd_128["processor.normalization.weight"].shape == [128]
    assert sd_128[
        "processor.graphnet_blocks.0.edge_model.0.layers.linear_0.weight"
    ].shape == [384, 128]
    assert sd_128[
        "processor.graphnet_blocks.0.node_model.0.layers.linear_0.weight"
    ].shape == [256, 128]
    assert sd_128["post_processor.0.layers.linear_0.weight"].shape == [128, 128]
    assert sd_128["decoder.model.layers.linear_0.weight"].shape == [128, 128]

    # Backward-compatible Decoder default latent_dim=128 still works directly.
    dec_default = amgnet.Decoder(
        make_mlp=lambda out_dim, in_dim: amgnet.FullyConnectedLayer(in_dim, (out_dim,)),
        output_dim=3,
    )
    assert dec_default.model.layers["linear_0"].weight.shape == [128, 3]

    # Custom latent_dim values scale all blocks consistently.
    for latent_dim in (64, 32):
        model = amgnet.AMGNet(
            input_keys=("input",),
            output_keys=("pred",),
            input_dim=5,
            output_dim=3,
            latent_dim=latent_dim,
            num_layers=2,
            message_passing_aggregator="sum",
            message_passing_steps=2,
            speed="norm",
        )
        sd = model.state_dict()
        assert sd["processor.normalization.weight"].shape == [latent_dim]
        assert sd[
            "processor.graphnet_blocks.0.edge_model.0.layers.linear_0.weight"
        ].shape == [3 * latent_dim, latent_dim]
        assert sd[
            "processor.graphnet_blocks.0.node_model.0.layers.linear_0.weight"
        ].shape == [2 * latent_dim, latent_dim]
        assert sd["post_processor.0.layers.linear_0.weight"].shape == [
            latent_dim,
            latent_dim,
        ]
        assert sd["decoder.model.layers.linear_0.weight"].shape == [
            latent_dim,
            latent_dim,
        ]


@pytest.mark.parametrize("latent_dim", [64, 32])
def test_amgnet_norm_graph_connectivity_custom_latent_dim(latent_dim):
    g = _make_small_connected_graph(num_nodes=6, input_dim=5)
    num_edges = g.edge_index.shape[1]
    edge_weight = paddle.rand([num_edges, latent_dim], dtype="float32") + 0.1
    perm = paddle.to_tensor([0, 2, 4], dtype="int64")
    norm_layer = nn.LayerNorm(latent_dim)

    sub_edge_index, sub_edge_weight, sub_pos = amgnet.norm_graph_connectivity(
        perm=perm,
        edge_index=g.edge_index,
        edge_weight=edge_weight,
        score=edge_weight[:, 0],
        pos=g.pos,
        N=6,
        norm_layer=norm_layer,
    )
    assert sub_edge_index.shape[0] == 2
    assert sub_edge_index.shape[1] > 0
    assert sub_edge_weight.shape == [sub_edge_index.shape[1], latent_dim]
    assert sub_pos.shape == [3, 2]
    assert bool(paddle.isfinite(sub_edge_weight).all())


@pytest.mark.parametrize("latent_dim", [64, 32])
@pytest.mark.parametrize("speed", ["norm", "fast"])
def test_amgnet_forward_backward_custom_latent_dim(monkeypatch, latent_dim, speed):
    # Optional pgl and pyamg packages are not installed in this environment;
    # stub only Graph construction and RS coarsening to exercise full AMGNet flow.
    perm = paddle.to_tensor([0, 2, 4], dtype="int64")
    monkeypatch.setattr(amgnet, "pgl", SimpleNamespace(Graph=_FakeGraph), raising=False)
    monkeypatch.setattr(amgnet, "_get_corse_node", lambda graph: perm)

    paddle.seed(42)
    model = amgnet.AMGNet(
        input_keys=("input",),
        output_keys=("pred",),
        input_dim=5,
        output_dim=3,
        latent_dim=latent_dim,
        num_layers=2,
        message_passing_aggregator="sum",
        message_passing_steps=2,
        speed=speed,
    )
    # Trigger coarsening on step 0 (6 > 4) and fine message passing on step 1 (3 <= 4).
    model.processor.min_nodes = 4

    g = _make_small_connected_graph(num_nodes=6, input_dim=5)
    out = model({"input": g})["pred"]
    assert out.shape == [6, 3]
    assert bool(paddle.isfinite(out).all())

    loss = out.pow(2).mean()
    loss.backward()

    for name in (
        "encoder.node_model.0.layers.linear_0.weight",
        "processor.graphnet_blocks.0.node_model.0.layers.linear_0.weight",
        "processor.pool_blocks.0.node_model.0.layers.linear_0.weight",
        "post_processor.0.layers.linear_0.weight",
        "decoder.model.layers.linear_0.weight",
    ):
        param = dict(model.named_parameters())[name]
        assert param.grad is not None, f"Missing grad for {name}"
        assert bool(paddle.isfinite(param.grad).all()), f"Non-finite grad for {name}"


# ---------------------------------------------------------------------------
# P0-33: CFDGCN self.nodes parameter registration
# ---------------------------------------------------------------------------


def _write_minimal_su2_mesh(path):
    # Single CCW quad split by quad2tri into two valid CCW triangles.
    content = (
        "NDIME=2\n"
        "NPOIN=4\n"
        "0.0 0.0 0\n"
        "1.0 0.0 1\n"
        "1.0 1.0 2\n"
        "0.0 1.0 3\n"
        "NELEM=1\n"
        "9 0 1 2 3\n"
        "NMARK=1\n"
        "MARKER_TAG=airfoil\n"
        "MARKER_ELEMS=2\n"
        "3 0 1\n"
        "3 1 2\n"
    )
    path.write_text(content, encoding="utf-8")


class _DummySU2Module(nn.Layer):
    def __init__(self, config_file, mesh_file):
        super().__init__()
        self.config_file = config_file
        self.mesh_file = mesh_file

    def forward(self, *args, **kwargs):
        return args


@pytest.mark.parametrize("freeze_mesh", [False, True])
def test_cfdgcn_nodes_registered_as_parameter(tmp_path, monkeypatch, freeze_mesh):
    monkeypatch.chdir(tmp_path)
    mesh_path = tmp_path / "coarse.su2"
    _write_minimal_su2_mesh(mesh_path)

    model = cfdgcn.CFDGCN(
        input_keys=("input",),
        output_keys=("pred",),
        config_file="dummy.cfg",
        coarse_mesh=str(mesh_path),
        fine_marker_dict={"airfoil": [[0, 1], [1, 2]]},
        freeze_mesh=freeze_mesh,
        num_convs=0,
        num_end_convs=0,
        su2_module=_DummySU2Module,
    )

    assert any(p is model.nodes for p in model.parameters())
    assert "nodes" in model.state_dict()
    assert model.nodes.stop_gradient is freeze_mesh
    assert (tmp_path / model.mesh_file).is_file()

    expected_nodes = np.array(
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32
    )
    np.testing.assert_allclose(model.nodes.numpy(), expected_nodes, rtol=0.0, atol=0.0)

    if not freeze_mesh:
        opt = paddle.optimizer.Adam(learning_rate=0.1, parameters=model.parameters())
        loss = (model.get_nodes() ** 2).sum()
        loss.backward()
        assert model.nodes.grad is not None
        assert bool(paddle.isfinite(model.nodes.grad).all())
        np.testing.assert_allclose(
            model.nodes.grad.numpy(), 2.0 * expected_nodes, rtol=0.0, atol=0.0
        )
        opt.step()
        opt.clear_grad()
        assert not np.allclose(model.nodes.numpy(), expected_nodes)

        # state_dict round-trip preserves updated mesh coordinates exactly.
        saved_sd = {k: v.clone() for k, v in model.state_dict().items()}
        restored = cfdgcn.CFDGCN(
            input_keys=("input",),
            output_keys=("pred",),
            config_file="dummy.cfg",
            coarse_mesh=str(mesh_path),
            fine_marker_dict={"airfoil": [[0, 1], [1, 2]]},
            freeze_mesh=False,
            num_convs=0,
            num_end_convs=0,
            su2_module=_DummySU2Module,
        )
        restored.set_state_dict(saved_sd)
        np.testing.assert_allclose(
            restored.nodes.numpy(), model.nodes.numpy(), rtol=0.0, atol=0.0
        )
    else:
        assert model.nodes.grad is None


# ---------------------------------------------------------------------------
# P0-35: NoamLR deduplication & Paddle LRScheduler contract
# ---------------------------------------------------------------------------


def _expected_noam_lrs(
    warmup_epochs, total_epochs, steps_per_epoch, init_lr, max_lr, final_lr, num_steps
):
    warmup_steps = int(warmup_epochs * steps_per_epoch)
    total_steps = int(total_epochs * steps_per_epoch)
    linear_inc = (max_lr - init_lr) / warmup_steps
    gamma = (final_lr / max_lr) ** (1.0 / (total_steps - warmup_steps))
    expected = []
    for step in range(num_steps):
        if step <= 0:
            expected.append(float(init_lr))
        elif step < warmup_steps:
            expected.append(float(init_lr + step * linear_inc))
        elif step == warmup_steps:
            expected.append(float(max_lr))
        elif step < total_steps:
            expected.append(float(max_lr * (gamma ** (step - warmup_steps))))
        else:
            expected.append(float(final_lr))
    return expected


def test_noam_lr_duplicate_removed_from_utils():
    assert not hasattr(chemprop_molecule_utils, "NoamLR")


def test_noam_lr_standard_and_legacy_modes_with_real_adam():
    warmup_epochs = 2
    total_epochs = 6
    steps_per_epoch = 2  # warmup_steps=4, total_steps=12
    init_lr = 0.01
    max_lr = 0.05
    final_lr = 0.005
    num_steps = 14

    expected_lrs = _expected_noam_lrs(
        warmup_epochs,
        total_epochs,
        steps_per_epoch,
        init_lr,
        max_lr,
        final_lr,
        num_steps,
    )

    # Mode 1: standard Paddle Adam(learning_rate=NoamLR(...))
    w_std = paddle.create_parameter(
        shape=[1],
        dtype="float32",
        default_initializer=nn.initializer.Constant(10.0),
    )
    sched_std = chemprop_molecule.NoamLR(
        warmup_epochs=warmup_epochs,
        total_epochs=total_epochs,
        steps_per_epoch=steps_per_epoch,
        init_lr=init_lr,
        max_lr=max_lr,
        final_lr=final_lr,
    )
    opt_std = paddle.optimizer.Adam(learning_rate=sched_std, parameters=[w_std])

    # Mode 2: optimizer-attached NoamLR(..., optimizer=opt) with 1-element list inputs
    w_leg = paddle.create_parameter(
        shape=[1],
        dtype="float32",
        default_initializer=nn.initializer.Constant(10.0),
    )
    w_leg_aux = paddle.create_parameter(
        shape=[1],
        dtype="float32",
        default_initializer=nn.initializer.Constant(5.0),
    )
    opt_leg = paddle.optimizer.Adam(learning_rate=0.999, parameters=[w_leg, w_leg_aux])
    init_lr_list = [init_lr]
    max_lr_list = [max_lr]
    final_lr_list = [final_lr]
    sched_leg = chemprop_molecule.NoamLR(
        [warmup_epochs],
        [total_epochs],
        steps_per_epoch,
        init_lr_list,
        max_lr_list,
        final_lr_list,
        optimizer=opt_leg,
    )

    assert sched_std.last_epoch == 0
    assert sched_leg.last_epoch == 0
    assert isinstance(sched_std.get_lr(), float)
    assert isinstance(sched_leg.get_lr(), float)

    deltas_std = []
    deltas_leg = []
    for step, exp_lr in enumerate(expected_lrs):
        assert sched_std.last_epoch == step
        assert sched_leg.last_epoch == step
        assert sched_std.get_lr() == pytest.approx(exp_lr, rel=0.0, abs=0.0)
        assert sched_leg.get_lr() == pytest.approx(exp_lr, rel=0.0, abs=0.0)
        assert opt_std.get_lr() == pytest.approx(exp_lr, rel=0.0, abs=0.0)
        assert opt_leg.get_lr() == pytest.approx(exp_lr, rel=0.0, abs=0.0)

        w_std_before = float(w_std.numpy()[0])
        (w_std * 1.0).backward()
        opt_std.step()
        opt_std.clear_grad()
        delta_std = w_std_before - float(w_std.numpy()[0])
        deltas_std.append(delta_std)

        w_leg_before = float(w_leg.numpy()[0])
        (w_leg + w_leg_aux).backward()
        opt_leg.step()
        opt_leg.clear_grad()
        delta_leg = w_leg_before - float(w_leg.numpy()[0])
        deltas_leg.append(delta_leg)

        # Constant unit gradient gives exact Adam step = lr / (1 + epsilon).
        # Allow float32 rounding (1e-5) for subtracting ~10.0 - ~9.95 in float32.
        np.testing.assert_allclose(delta_std, exp_lr, rtol=1e-4, atol=1e-5)
        np.testing.assert_allclose(delta_leg, delta_std, rtol=0.0, atol=0.0)

        sched_std.step()
        sched_leg.step()

    # Caller's init_lr list must remain unmutated.
    assert init_lr_list == [init_lr]
    assert max_lr_list == [max_lr]
    assert final_lr_list == [final_lr]
    # Weight update at peak (step 4) must reflect max_lr (5x init_lr), not frozen init_lr.
    assert deltas_std[4] > 4.0 * deltas_std[0]
    assert deltas_leg[4] > 4.0 * deltas_leg[0]
    # Weight update at end (step 12) must reflect final_lr (0.5x init_lr).
    assert deltas_std[12] < 0.6 * deltas_std[0]
    assert deltas_leg[12] < 0.6 * deltas_leg[0]

    # Explicit step jump supports both positional and keyword `epoch`.
    sched_leg.step(4)
    assert sched_leg.last_epoch == 4
    assert opt_leg.get_lr() == pytest.approx(max_lr, rel=0.0, abs=0.0)
    sched_leg.step(epoch=0)
    assert sched_leg.last_epoch == 0
    assert opt_leg.get_lr() == pytest.approx(init_lr, rel=0.0, abs=0.0)


def test_noam_lr_validation_and_multi_group_rejection():
    with pytest.raises(ValueError, match="steps_per_epoch"):
        chemprop_molecule.NoamLR(
            warmup_epochs=1,
            total_epochs=5,
            steps_per_epoch=0,
            init_lr=1e-4,
            max_lr=1e-3,
            final_lr=1e-4,
        )

    with pytest.raises(ValueError, match="warmup_steps"):
        chemprop_molecule.NoamLR(
            warmup_epochs=0,
            total_epochs=5,
            steps_per_epoch=10,
            init_lr=1e-4,
            max_lr=1e-3,
            final_lr=1e-4,
        )

    with pytest.raises(ValueError, match="warmup_steps"):
        chemprop_molecule.NoamLR(
            warmup_epochs=0.1,
            total_epochs=5,
            steps_per_epoch=5,
            init_lr=1e-4,
            max_lr=1e-3,
            final_lr=1e-4,
        )

    with pytest.raises(ValueError, match="total_steps"):
        chemprop_molecule.NoamLR(
            warmup_epochs=5,
            total_epochs=5,
            steps_per_epoch=4,
            init_lr=1e-4,
            max_lr=1e-3,
            final_lr=1e-4,
        )

    with pytest.raises(ValueError, match="total_steps"):
        chemprop_molecule.NoamLR(
            warmup_epochs=6,
            total_epochs=5,
            steps_per_epoch=4,
            init_lr=1e-4,
            max_lr=1e-3,
            final_lr=1e-4,
        )

    with pytest.raises(ValueError, match="final_lr > 0"):
        chemprop_molecule.NoamLR(
            warmup_epochs=1,
            total_epochs=5,
            steps_per_epoch=4,
            init_lr=1e-4,
            max_lr=1e-3,
            final_lr=0.0,
        )

    with pytest.raises(
        NotImplementedError, match="single scalar learning rate schedule"
    ):
        chemprop_molecule.NoamLR(
            warmup_epochs=[2, 2],
            total_epochs=[10, 10],
            steps_per_epoch=5,
            init_lr=[1e-4, 2e-4],
            max_lr=[1e-3, 2e-3],
            final_lr=[1e-4, 2e-4],
        )


# ---------------------------------------------------------------------------
# P0-45: IFMMLP buffer persistence (GM) and device placement (SIM)
# ---------------------------------------------------------------------------


def test_ifmmlp_gm_state_dict_round_trip_and_sim_forward():
    common = dict(
        input_keys=("x",),
        output_keys=("y",),
        hidden_units=[16, 16, 8],
        inputs=4,
        outputs=2,
        d_out=6,
        sigma=1.5,
        dp_ratio=0.0,
        reg=False,
        first_omega_0=30.0,
        hidden_omega_0=30.0,
    )

    paddle.seed(1)
    gm_src = IFMMLP(embed_name="GM", **common)
    gm_src.eval()
    sd_src = gm_src.state_dict()
    assert "model.embedding.B" in sd_src

    paddle.seed(2)
    gm_dst = IFMMLP(embed_name="GM", **common)
    gm_dst.eval()
    assert not np.allclose(
        gm_src.state_dict()["model.embedding.B"].numpy(),
        gm_dst.state_dict()["model.embedding.B"].numpy(),
    )

    gm_dst.set_state_dict(sd_src)
    x = paddle.randn([5, 4], dtype="float32")
    with paddle.no_grad():
        out_src = gm_src({"x": x})["y"]
        out_dst = gm_dst({"x": x})["y"]
    np.testing.assert_allclose(out_src.numpy(), out_dst.numpy(), rtol=0.0, atol=0.0)

    # SIM_encoding registers non-persistable buffer coeffs and runs cleanly.
    sim_model = IFMMLP(embed_name="SIM", **common)
    sim_model.eval()
    assert "model.embedding.coeffs" not in sim_model.state_dict()
    assert "coeffs" in dict(sim_model.model.embedding.named_buffers())
    sim_out = sim_model({"x": x})["y"]
    assert sim_out.shape == [5, 2]
    assert bool(paddle.isfinite(sim_out).all())

    # Module-level .to("cpu") moves both GM and SIM buffers consistently.
    gm_src.to("cpu")
    sim_model.to("cpu")
    x_cpu = x.cpu()
    with paddle.no_grad():
        assert bool(paddle.isfinite(gm_src({"x": x_cpu})["y"]).all())
        assert bool(paddle.isfinite(sim_model({"x": x_cpu})["y"]).all())


# ---------------------------------------------------------------------------
# P0-48: SuzukiMiyauraModel trainable fusion weights
# ---------------------------------------------------------------------------


def test_smc_reac_weights_gradient_update_and_forward_mean():
    paddle.seed(123)
    model = SuzukiMiyauraModel(
        input_dim=4,
        hidden_dim=8,
        hidden_dim2=8,
        hidden_dim3=6,
        hidden_dim4=8,
        output_dim=2,
    )
    init_weights = np.full((5,), 0.2, dtype=np.float32)
    np.testing.assert_allclose(model.weights.numpy(), init_weights, rtol=0.0, atol=0.0)

    x = paddle.randn([4, 20], dtype="float32")
    splits = paddle.split(x, num_or_sections=5, axis=1)
    branch_features = [
        model.r1_fc(splits[0]),
        model.r2_fc(splits[1]),
        model.ligand_fc(splits[2]),
        model.base_fc(splits[3]),
        model.solvent_fc(splits[4]),
    ]

    # Exact equality with the branch weighted average on initial [0.2] * 5 weights.
    w0 = paddle.to_tensor([0.2, 0.2, 0.2, 0.2, 0.2], dtype="float32")
    expected_combined = sum(f * w for f, w in zip(branch_features, w0)) / w0.sum()
    expected_out = model.fc_combined(expected_combined)

    out = model({"v": x})["u"]
    np.testing.assert_allclose(out.numpy(), expected_out.numpy(), rtol=0.0, atol=0.0)

    # Comparing sum(f * 0.2f) / 1.0f against sum(f) / 5.0f can differ by ~1 ULP
    # in float32 because 0.2 is non-dyadic; verify exact equality on dyadic features
    # and tight float32 tolerance on random branch features.
    exact_mean = paddle.stack(branch_features, axis=0).mean(axis=0)
    combined_live = model.weighted_average(branch_features, model.weights)
    np.testing.assert_allclose(
        combined_live.numpy(), exact_mean.numpy(), rtol=1e-6, atol=1e-7
    )
    uniform_features = [paddle.full([4, 6], 5.0, dtype="float32") for _ in range(5)]
    np.testing.assert_allclose(
        model.weighted_average(uniform_features, model.weights).numpy(),
        paddle.full([4, 6], 5.0, dtype="float32").numpy(),
        rtol=0.0,
        atol=0.0,
    )

    # Backward + optimizer step must populate model.weights.grad and update weights.
    opt = paddle.optimizer.Adam(learning_rate=0.05, parameters=model.parameters())
    loss = out.pow(2).mean()
    loss.backward()

    assert model.weights.grad is not None
    assert bool(paddle.isfinite(model.weights.grad).all())
    assert float(model.weights.grad.abs().max()) > 0.0

    opt.step()
    opt.clear_grad()
    assert not np.allclose(model.weights.numpy(), init_weights)


def test_common_args_device_getter_and_setter(monkeypatch):
    args = chemprop_molecule_utils.CommonArgs()

    args.device = "cpu"
    assert args.cuda is False
    assert args.gpu is None
    assert args.device == "cpu"

    args.device = paddle.CPUPlace()
    assert args.cuda is False
    assert args.gpu is None
    assert args.device == "cpu"

    if paddle.device.device_count() > 0:
        real_gpu_id = 1 if paddle.device.device_count() > 1 else 0
        args.device = paddle.CUDAPlace(real_gpu_id)
        assert args.cuda is True
        assert args.gpu == real_gpu_id
        assert args.device == f"gpu:{real_gpu_id}"

    monkeypatch.setattr(paddle.device, "device_count", lambda: 4)

    args.device = "gpu:2"
    assert args.cuda is True
    assert args.gpu == 2
    assert args.device == "gpu:2"

    args.device = "gpu"
    assert args.cuda is True
    assert args.gpu is None
    monkeypatch.setattr(paddle, "get_device", lambda: "gpu:3")
    assert args.device == "gpu:3"
    monkeypatch.setattr(paddle, "get_device", lambda: "cpu")
    assert args.device == "gpu:0"

    for invalid in ("xpu:0", "gpu_bad", "gpu:abc", 123):
        with pytest.raises(ValueError):
            args.device = invalid
    assert args.cuda is True
    assert args.gpu is None


def test_arch_and_chemprop_type_hints_resolve():
    base_hints = get_type_hints(Arch.concat_to_tensor)
    assert base_hints["return"] is paddle.Tensor

    mpn_enc_hints = get_type_hints(chemprop_molecule.MPNEncoder.forward)
    assert mpn_enc_hints["return"] is paddle.Tensor
    assert mpn_enc_hints["atom_descriptors_batch"] == Optional[List[np.ndarray]]

    chem_ns = (
        None
        if hasattr(chemprop_molecule, "Chem")
        else {"Chem": SimpleNamespace(Mol=Any)}
    )
    mpn_hints = get_type_hints(chemprop_molecule.MPN.forward, localns=chem_ns)
    assert mpn_hints["return"] is paddle.Tensor
    for key in (
        "features_batch",
        "atom_descriptors_batch",
        "atom_features_batch",
        "bond_features_batch",
    ):
        assert mpn_hints[key] == Optional[List[np.ndarray]]

    mol_model_hints = get_type_hints(chemprop_molecule.MoleculeModel.forward)
    assert mol_model_hints["batch"] == Dict[str, Any]
    assert mol_model_hints["return"] == Dict[str, paddle.Tensor]
    for key in (
        "features_batch",
        "atom_descriptors_batch",
        "atom_features_batch",
        "bond_features_batch",
    ):
        assert mol_model_hints[key] == Optional[List[np.ndarray]]

    assert (
        get_type_hints(chemprop_molecule_utils.BatchMolGraph.get_b2b)["return"]
        is paddle.Tensor
    )
    assert (
        get_type_hints(chemprop_molecule_utils.BatchMolGraph.get_a2a)["return"]
        is paddle.Tensor
    )

    utils_chem_ns = (
        None
        if hasattr(chemprop_molecule_utils, "Chem")
        else {"Chem": SimpleNamespace(Mol=Any)}
    )
    mol2graph_hints = get_type_hints(
        chemprop_molecule_utils.mol2graph, localns=utils_chem_ns
    )
    assert mol2graph_hints["atom_features_batch"] == Sequence[Optional[np.ndarray]]
    assert mol2graph_hints["bond_features_batch"] == Sequence[Optional[np.ndarray]]
    assert mol2graph_hints["return"] is chemprop_molecule_utils.BatchMolGraph


if __name__ == "__main__":
    pytest.main()
