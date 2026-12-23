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

"""Focused offline unit tests for dataset classes."""

import gc
import inspect
import json
import os
import pickle
import sys
import typing
import weakref
from typing import Any
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple
from typing import Union

import numpy as np
import paddle
import pandas as pd
import pytest
import scipy.io as sio

from ppsci import data as data_module
from ppsci.data.dataset import airfoil_dataset
from ppsci.data.dataset import atmospheric_dataset
from ppsci.data.dataset import cgcnn_dataset
from ppsci.data.dataset import csv_dataset
from ppsci.data.dataset import darcyflow_dataset
from ppsci.data.dataset import drivaernet_dataset
from ppsci.data.dataset import drivaernetplusplus_dataset
from ppsci.data.dataset import fwi_dataset
from ppsci.data.dataset import mat_dataset
from ppsci.data.dataset import moflow_dataset
from ppsci.data.dataset import npz_dataset
from ppsci.data.dataset import pems_dataset
from ppsci.data.dataset import sevir_dataset
from ppsci.data.dataset import spherical_swe_dataset
from ppsci.data.dataset import stafnet_dataset
from ppsci.data.dataset import tmtdataset
from ppsci.data.dataset import trphysx_dataset
from ppsci.data.dataset import vtu_dataset
from ppsci.data.process import batch_transform
from ppsci.data.process import transform
from ppsci.data.process.batch_transform import preprocess as batch_preprocess
from ppsci.data.process.transform import preprocess as transform_preprocess
from ppsci.loss import MSELoss


def test_pems_dataset_scalar_weight_and_batch_loss(tmp_path):
    np.save(
        tmp_path / "train.npy",
        np.arange(30 * 3 * 1, dtype=np.float32).reshape(30, 3, 1),
    )
    np.save(tmp_path / "mean.npy", np.zeros((1, 1, 1), dtype=np.float32))
    np.save(tmp_path / "std.npy", np.ones((1, 1, 1), dtype=np.float32))
    ds = pems_dataset.PEMSDataset(
        str(tmp_path),
        "train",
        input_keys=("x",),
        label_keys=("y",),
        weight_dict={"y": 2.5},
        norm_input=False,
        norm_label=False,
        input_len=4,
        label_len=4,
    )
    assert len(ds) == 23
    inp, lbl, w = ds[0]
    assert inp["x"].shape == (4, 3, 1)
    assert lbl["y"].shape == (4, 3, 1)
    assert w["y"].shape == (1, 1, 1)
    assert float(w["y"].item()) == pytest.approx(2.5)

    # Verify batched collation + MSELoss with both C=1 and C=3 (no silent broadcast inflation)
    for channels in (1, 3):
        sub_dir = tmp_path / f"c{channels}"
        sub_dir.mkdir()
        np.save(
            sub_dir / "train.npy",
            np.ones((20, 5, channels), dtype=np.float32),
        )
        np.save(sub_dir / "mean.npy", np.zeros((1, 1, channels), dtype=np.float32))
        np.save(sub_dir / "std.npy", np.ones((1, 1, channels), dtype=np.float32))
        ds_c = pems_dataset.PEMSDataset(
            str(sub_dir),
            "train",
            input_keys=("x",),
            label_keys=("y",),
            weight_dict={"y": 2.0},
            norm_input=False,
            norm_label=False,
            input_len=4,
            label_len=4,
        )
        loader = paddle.io.DataLoader(
            ds_c, batch_size=4, collate_fn=batch_transform.default_collate_fn
        )
        _, lbl_b, w_b = next(iter(loader))
        assert tuple(w_b["y"].shape) == (4, 1, 1, 1)
        out_b = {"y": paddle.zeros_like(lbl_b["y"])}
        loss = MSELoss("sum")(out_b, lbl_b, w_b)["y"]
        assert float(loss) == pytest.approx(2.0 * 4 * 4 * 5 * channels)


def test_moflow_transform_func_stacks_all_labels():
    ds = object.__new__(moflow_dataset.MOlFLOWDataset)
    ds.transform = lambda item: item
    data_dict = {
        "nodes": np.arange(6, dtype=np.float32).reshape(3, 2),
        "edges": np.arange(12, dtype=np.float32).reshape(3, 4),
    }
    label_dict = {
        "label": np.array([[10.0, 11.0], [20.0, 21.0], [30.0, 31.0]], dtype=np.float32)
    }
    out_data, out_label = ds.transform_func(data_dict, label_dict)
    np.testing.assert_array_equal(out_data["nodes"], data_dict["nodes"])
    np.testing.assert_array_equal(out_label["label"], label_dict["label"])


def test_sevir_change_layout_np_contiguous():
    arr = np.zeros((2, 4, 4, 3), dtype=np.float32)
    out = sevir_dataset.change_layout_np(
        arr, in_layout="NHWT", out_layout="NTHW", ret_contiguous=True
    )
    assert out.shape == (2, 3, 4, 4)
    assert out.flags["C_CONTIGUOUS"]


def test_darcyflow_single_resolution_and_invalid_split(tmp_path):
    np.save(
        tmp_path / "darcy_train_16.npy",
        {
            "x": np.zeros((4, 16, 16), dtype=np.float32),
            "y": np.ones((4, 16, 16), dtype=np.float32),
        },
    )
    np.save(
        tmp_path / "darcy_test_32.npy",
        {
            "x": np.zeros((2, 32, 32), dtype=np.float32),
            "y": np.ones((2, 32, 32), dtype=np.float32),
        },
    )
    with pytest.raises(ValueError, match="Only 16 and 32"):
        darcyflow_dataset.DarcyFlowDataset(
            ("x",), ("y",), str(tmp_path), test_resolutions=(64,), train_resolution=16
        )

    ds = darcyflow_dataset.DarcyFlowDataset(
        ("x",),
        ("y",),
        str(tmp_path),
        test_resolutions=(32,),
        train_resolution=16,
        positional_encoding=False,
        encode_output=False,
        data_split="test_32x32",
    )
    assert len(ds) == 2
    inp, lbl, _ = ds[0]
    assert inp["x"].shape == [1, 32, 32]
    assert lbl["y"].shape == [1, 32, 32]

    # Unrecognized splits raise ValueError instead of silently falling back
    for bad_split in ("test", "test_16x16"):
        ds_bad = darcyflow_dataset.DarcyFlowDataset(
            ("x",),
            ("y",),
            str(tmp_path),
            test_resolutions=(32,),
            train_resolution=16,
            positional_encoding=False,
            encode_output=False,
            data_split=bad_split,
        )
        with pytest.raises(ValueError, match="Unsupported data_split"):
            _ = len(ds_bad)

    # Empty test_resolutions with non-train split raises ValueError
    ds_empty = darcyflow_dataset.DarcyFlowDataset(
        ("x",),
        ("y",),
        str(tmp_path),
        test_resolutions=(),
        train_resolution=16,
        positional_encoding=False,
        encode_output=False,
        data_split="test",
    )
    with pytest.raises(ValueError, match="Unsupported data_split"):
        _ = len(ds_empty)


def test_vtu_dataset_none_labels_and_transforms(monkeypatch):
    monkeypatch.setattr(
        vtu_dataset.reader,
        "load_vtk_with_time_file",
        lambda path: {"x": np.array([[1.0], [2.0]], dtype=np.float32)},
    )
    ds = vtu_dataset.VtuDataset(file_path="dummy.vtu", labels=None, transforms=None)
    assert len(ds) == 2
    inp, lbl, w = ds[0]
    np.testing.assert_array_equal(inp["x"], np.array([1.0], dtype=np.float32))
    assert lbl == {}
    assert w == {}


def test_airfoil_get_mesh_graph_int64(tmp_path):
    su2 = tmp_path / "tiny.su2"
    su2.write_text(
        "NPOIN= 3\n0.0 0.0\n1.0 0.0\n0.0 1.0\n"
        "NELEM= 1\n5 0 1 2\n"
        "NMARK= 1\nMARKER_TAG= wall\nMARKER_ELEMS= 1\n3 0 1\n"
    )
    nodes, edges, elems, markers = airfoil_dataset._get_mesh_graph(str(su2))
    assert nodes.shape == (3, 2)
    assert edges.dtype == np.int64
    assert edges.shape == (2, 3)


def test_fwi_dataset_strips_without_trailing_newline(tmp_path):
    data_path = tmp_path / "d.npy"
    label_path = tmp_path / "l.npy"
    np.save(data_path, np.zeros((2, 1, 4, 2), dtype=np.float32))
    np.save(label_path, np.ones((2, 1, 2, 2), dtype=np.float32))
    anno = tmp_path / "anno.txt"
    anno.write_text(f"{data_path}\t{label_path}")

    ds = fwi_dataset.FWIDataset(("x",), ("y",), str(anno), preload=True, file_size=2)
    inp, lbl, _ = ds[0]
    assert inp["x"].shape == (1, 4, 2)
    assert lbl["y"].shape == (1, 2, 2)


def test_spherical_swe_dataset_default_resolutions():
    sig = inspect.signature(spherical_swe_dataset.SphericalSWEDataset.__init__)
    assert sig.parameters["train_resolution"].default == "32x64"
    assert tuple(sig.parameters["test_resolutions"].default) == ("32x64", "64x128")


def test_drivaernet_raises_when_pointcloud_missing():
    for cls in (
        drivaernet_dataset.DrivAerNetDataset,
        drivaernetplusplus_dataset.DrivAerNetPlusPlusDataset,
    ):
        ds = object.__new__(cls)
        ds.cache = {}
        ds.pointcloud_exist = False
        ds.data_frame = pd.DataFrame(
            {"Design": ["d1"], "Average Cd": [np.array(0.25, dtype=np.float32)]}
        )
        with pytest.raises(NotImplementedError):
            ds[0]


def test_stafnet_dataset_real_pkl(tmp_path):
    pkl_path = tmp_path / "stafnet.pkl"
    payload = {
        "AQdata": np.zeros((130, 2, 8), dtype=np.float32),
        "metadata": np.zeros((130, 2, 4), dtype=np.float32),
        "AQStation_information": pd.DataFrame(
            {"lon": [116.0, 116.1], "lat": [39.9, 40.0]}
        ),
        "meteStation_information": pd.DataFrame(
            {"经度": [116.0, 116.1], "纬度": [39.9, 40.0]}
        ),
    }
    with open(pkl_path, "wb") as f:
        pickle.dump(payload, f)

    ds = stafnet_dataset.STAFNetDataset(
        file_path=str(pkl_path), seq_len=2, pred_len=1, label_keys=None
    )
    assert len(ds) == 130 - 2 - 1
    inp, lbl, _ = ds[0]
    assert inp["aq_train_data"].shape == [3, 2, 8]
    assert inp["mete_train_data"].shape == [3, 2, 4]
    assert "label" in lbl
    assert lbl["label"].shape == [1, 2, 7]

    ds_default = stafnet_dataset.STAFNetDataset(file_path=str(pkl_path))
    assert len(ds_default) == 130 - 72 - 48


def test_tmt_batch_parser_random_downsample():
    batch = paddle.arange(2 * 8 * 8 * 4, dtype="float32").reshape([2, 8, 8, 4])

    # Single solution value sampled when downsample == 1
    parser_s2 = tmtdataset.BatchParser(("coords", "u"), ("out",), 4, 8, 8, [2])
    inp, lbl, w = parser_s2.random_downsample(batch)
    assert lbl == {"v_t_err": 0}
    assert w is None
    for idx, key in enumerate(("u", "v", "p", "sdf")):
        assert inp[key].shape == [2, 4, 4, 1]
        np.testing.assert_allclose(
            inp[key].numpy(), batch[:, ::2, ::2, idx : idx + 1].numpy()
        )

    # Multiple solutions sampled when downsample == 1
    parser_multi = tmtdataset.BatchParser(("coords", "u"), ("out",), 4, 8, 8, [2, 4])
    inp_m, _, _ = parser_multi.random_downsample(batch)
    assert inp_m["u"].shape in ([2, 4, 4, 1], [2, 2, 2, 1])

    # Explicit downsample != 1 overrides self.solution
    parser_s1 = tmtdataset.BatchParser(("coords", "u"), ("out",), 4, 8, 8, [1])
    inp_full, _, _ = parser_s1.random_downsample(batch)
    assert inp_full["u"].shape == [2, 8, 8, 1]

    inp_explicit, _, _ = parser_s1.random_downsample(batch, downsample=4)
    for idx, key in enumerate(("u", "v", "p", "sdf")):
        assert inp_explicit[key].shape == [2, 2, 2, 1]
        np.testing.assert_allclose(
            inp_explicit[key].numpy(), batch[:, ::4, ::4, idx : idx + 1].numpy()
        )


def test_cylinder_dataset_embedding_two_labels_and_batched_mse(tmp_path):
    h5py = pytest.importorskip("h5py")

    h5_path = tmp_path / "cylinder.hdf5"
    rng = np.random.default_rng(42)
    with h5py.File(h5_path, "w") as f:
        grp = f.create_group("100")
        grp.create_dataset("ux", data=rng.standard_normal((6, 4, 5)).astype(np.float32))
        grp.create_dataset("uy", data=rng.standard_normal((6, 4, 5)).astype(np.float32))
        grp.create_dataset("p", data=rng.standard_normal((6, 4, 5)).astype(np.float32))

    class _DummyEmbedding(paddle.nn.Layer):
        def encoder(self, data_tensor, visc_tensor):
            # Map (B, T, 3, H, W) -> (B, T, 8)
            b, t = data_tensor.shape[:2]
            return paddle.ones([b, t, 8], dtype=data_tensor.dtype) * 0.5

    ds = trphysx_dataset.CylinderDataset(
        file_path=str(h5_path),
        input_keys=("embeds",),
        label_keys=("pred_embeds", "pred_states"),
        block_size=4,
        stride=1,
        weight_dict={"pred_embeds": 2.0, "pred_states": 3.0},
        embedding_model=_DummyEmbedding(),
    )
    assert len(ds) == 3

    inp, lbl, w = ds[0]
    assert inp["embeds"].shape == (3, 8)
    assert lbl["pred_embeds"].shape == (3, 8)
    assert lbl["pred_states"].shape == (3, 3, 4, 5)
    np.testing.assert_allclose(lbl["pred_states"], ds.data[0][1:])
    assert w["pred_embeds"].shape == (1, 1)
    assert w["pred_states"].shape == (1, 1, 1, 1)

    loader = paddle.io.DataLoader(
        ds, batch_size=2, collate_fn=batch_transform.default_collate_fn
    )
    _, lbl_b, w_b = next(iter(loader))
    assert tuple(w_b["pred_embeds"].shape) == (2, 1, 1)
    assert tuple(w_b["pred_states"].shape) == (2, 1, 1, 1, 1)

    out_b = {k: paddle.zeros_like(v) for k, v in lbl_b.items()}
    losses = MSELoss("sum")(out_b, lbl_b, w_b)
    assert float(losses["pred_embeds"]) == pytest.approx(
        2.0 * float((lbl_b["pred_embeds"] ** 2).sum()), rel=1e-5
    )
    assert float(losses["pred_states"]) == pytest.approx(
        3.0 * float((lbl_b["pred_states"] ** 2).sum()), rel=1e-5
    )

    # Without embedding_model: both labels and weights remain 4D
    ds_raw = trphysx_dataset.CylinderDataset(
        file_path=str(h5_path),
        input_keys=("states", "visc"),
        label_keys=("pred_states", "recover_states"),
        block_size=4,
        stride=1,
        weight_dict={"pred_states": 1.5, "recover_states": 2.5},
        embedding_model=None,
    )
    _, lbl_raw, w_raw = ds_raw[0]
    assert lbl_raw["pred_states"].shape == (3, 3, 4, 5)
    assert lbl_raw["recover_states"].shape == (4, 3, 4, 5)
    assert w_raw["pred_states"].shape == (1, 1, 1, 1)
    assert w_raw["recover_states"].shape == (1, 1, 1, 1)


def test_pems_get_edge_index_row_normalization_and_isolated_node(tmp_path):
    # Non-symmetric star graph: center node 0 has degree 2, leaves 1 and 2 have degree 1
    star_dir = tmp_path / "star"
    star_dir.mkdir()
    (star_dir / "dist.csv").write_text("from,to,cost\n0,1,1.0\n0,2,2.0\n")

    _, _, adj_star = pems_dataset.get_edge_index(str(star_dir), bi=True, reduce="mean")
    expected_star = np.array(
        [
            [0.0, 0.5, 0.5],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    assert adj_star.dtype == np.float32
    np.testing.assert_allclose(adj_star, expected_star, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(
        adj_star.sum(axis=-1), np.ones(3, dtype=np.float32), rtol=0.0, atol=0.0
    )

    # Graph with isolated node 2 (degree 0 even with bi=True) and zero out-degree sinks (bi=False)
    iso_dir = tmp_path / "isolated"
    iso_dir.mkdir()
    (iso_dir / "dist.csv").write_text("from,to,cost\n0,1,1.0\n0,3,2.0\n")

    _, _, adj_bi = pems_dataset.get_edge_index(str(iso_dir), bi=True, reduce="mean")
    expected_bi = np.array(
        [
            [0.0, 0.5, 0.0, 0.5],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    assert adj_bi.dtype == np.float32
    assert not np.isnan(adj_bi).any()
    np.testing.assert_allclose(adj_bi, expected_bi, rtol=0.0, atol=0.0)

    _, _, adj_dir = pems_dataset.get_edge_index(str(iso_dir), bi=False, reduce="mean")
    expected_dir = np.array(
        [
            [0.0, 0.5, 0.0, 0.5],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    assert adj_dir.dtype == np.float32
    assert not np.isnan(adj_dir).any()
    np.testing.assert_allclose(adj_dir, expected_dir, rtol=0.0, atol=0.0)


def test_cgcnn_cif_data_no_shared_cache_and_gc(tmp_path, monkeypatch):
    (tmp_path / "id_prop.csv").write_text("c0,1.25\n")
    (tmp_path / "atom_init.json").write_text(json.dumps({"1": [1.0, 0.0]}))
    (tmp_path / "c0.cif").write_text("")

    class _FakeSpecie:
        def __init__(self, number: int):
            self.number = number

    class _FakeSite:
        def __init__(self, number: int):
            self.specie = _FakeSpecie(number)

    class _FakeStructure:
        def __init__(self):
            self._sites = [_FakeSite(1), _FakeSite(1)]

        @classmethod
        def from_file(cls, path: str):
            assert os.path.exists(path)
            return cls()

        def __len__(self):
            return len(self._sites)

        def __getitem__(self, idx: int):
            return self._sites[idx]

        def get_all_neighbors(self, radius: float, include_index: bool = True):
            return [[(None, 1.5, 1)], [(None, 1.5, 0)]]

    monkeypatch.setattr(cgcnn_dataset, "Structure", _FakeStructure, raising=False)

    ds = cgcnn_dataset.CIFData(
        root_dir=str(tmp_path),
        input_keys=("i",),
        label_keys=("l",),
        id_keys=("c",),
        max_num_nbr=1,
        radius=4,
        dmin=0,
        step=1.0,
    )
    ref = weakref.ref(ds)

    inp, lbl, cid = ds[0]
    inp["i"] = "mutated"
    inp["extra"] = 123
    lbl["l"] = "mutated"
    cid["c"] = "mutated"

    inp2, lbl2, cid2 = ds[0]
    assert inp2 is not inp
    assert "extra" not in inp2
    assert isinstance(inp2["i"], tuple)
    assert len(inp2["i"]) == 3
    np.testing.assert_allclose(
        lbl2["l"], np.array([1.25], dtype=np.float32), rtol=0.0, atol=0.0
    )
    assert cid2["c"] == "c0"

    del inp, lbl, cid, inp2, lbl2, cid2, ds
    gc.collect()
    assert ref() is None


def test_tmt_dataset_deterministic_disjoint_split_and_rng_isolation(tmp_path):
    num_samples = 8
    num_train = 5
    sample_ids = np.arange(num_samples, dtype=np.float32)[:, None, None]
    spatial = np.arange(4, dtype=np.float32).reshape(1, 2, 2) * 0.25
    raw_dict = {
        "x_velocity": sample_ids * 10.0 + spatial,
        "y_velocity": sample_ids * 10.0 + 100.0 + spatial,
        "pressure": sample_ids * 10.0 + 200.0 + spatial,
        "sdf": sample_ids * 10.0 + 300.0 + spatial,
    }
    npy_path = tmp_path / "tmt.npy"
    np.save(npy_path, raw_dict)
    raw_outputs = np.stack(
        [
            raw_dict["x_velocity"],
            raw_dict["y_velocity"],
            raw_dict["pressure"],
            raw_dict["sdf"],
        ],
        axis=-1,
    )

    saved_state = np.random.get_state()
    try:
        np.random.seed(12345)
        state_before_train = np.random.get_state()
        expected_draw_1 = np.random.random(5)

        np.random.set_state(state_before_train)
        train_ds = tmtdataset.TMTDataset(
            input_keys=("coords", "u"),
            label_keys=("out",),
            data_path=str(npy_path),
            num_train=num_train,
            mode="train",
            stage="dit",
        )
        draw_after_train = np.random.random(5)
        np.testing.assert_allclose(
            draw_after_train, expected_draw_1, rtol=0.0, atol=0.0
        )

        # Global RNG has now advanced; test_ds with default seed must still match train_ds
        state_before_test = np.random.get_state()
        expected_draw_2 = np.random.random(5)

        np.random.set_state(state_before_test)
        test_ds = tmtdataset.TMTDataset(
            input_keys=("coords", "u"),
            label_keys=("out",),
            data_path=str(npy_path),
            num_train=num_train,
            mode="test",
            stage="dit",
        )
        draw_after_test = np.random.random(5)
        np.testing.assert_allclose(draw_after_test, expected_draw_2, rtol=0.0, atol=0.0)
    finally:
        np.random.set_state(saved_state)

    np.testing.assert_allclose(train_ds.mean, test_ds.mean, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(train_ds.std, test_ds.std, rtol=0.0, atol=0.0)

    assert len(train_ds) == num_train
    assert len(test_ds) == num_samples - num_train
    train_rec = (
        np.stack([train_ds[i] for i in range(len(train_ds))], axis=0) * train_ds.std
        + train_ds.mean
    )
    test_rec = (
        np.stack([test_ds[i] for i in range(len(test_ds))], axis=0) * test_ds.std
        + test_ds.mean
    )

    train_ids = [int(round(float(x))) for x in train_rec[:, 0, 0, 0] / 10.0]
    test_ids = [int(round(float(x))) for x in test_rec[:, 0, 0, 0] / 10.0]
    assert len(set(train_ids)) == num_train
    assert len(set(test_ids)) == num_samples - num_train
    assert set(train_ids).isdisjoint(set(test_ids))
    assert set(train_ids) | set(test_ids) == set(range(num_samples))

    # Float32 z-score roundtrip (x - mean) / std * std + mean allows 1-2 ULPs rounding
    np.testing.assert_allclose(train_rec, raw_outputs[train_ids], rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(test_rec, raw_outputs[test_ids], rtol=1e-6, atol=1e-5)

    train_ds_other = tmtdataset.TMTDataset(
        input_keys=("coords", "u"),
        label_keys=("out",),
        data_path=str(npy_path),
        num_train=num_train,
        mode="train",
        stage="dit",
        seed=42,
    )
    other_rec = (
        np.stack([train_ds_other[i] for i in range(len(train_ds_other))], axis=0)
        * train_ds_other.std
        + train_ds_other.mean
    )
    other_ids = [int(round(float(x))) for x in other_rec[:, 0, 0, 0] / 10.0]
    assert other_ids != train_ids


def test_data_type_hints_resolve_accurately():
    for aug_cls in (
        drivaernet_dataset.DataAugmentation,
        drivaernetplusplus_dataset.DataAugmentation,
    ):
        translate_hints = typing.get_type_hints(aug_cls.translate_pointcloud)
        assert translate_hints["pointcloud"] is np.ndarray
        assert translate_hints["return"] is paddle.Tensor

        jitter_hints = typing.get_type_hints(aug_cls.jitter_pointcloud)
        assert jitter_hints["pointcloud"] == Union[paddle.Tensor, np.ndarray]
        assert jitter_hints["return"] is paddle.Tensor

    norm_hints = typing.get_type_hints(
        drivaernetplusplus_dataset.DrivAerNetPlusPlusDataset.min_max_normalize
    )
    assert norm_hints["data"] is paddle.Tensor
    assert norm_hints["return"] is paddle.Tensor

    expected_item_ret = Tuple[
        Dict[str, paddle.Tensor], Dict[str, np.ndarray], Dict[str, np.ndarray]
    ]
    for ds_cls in (
        drivaernet_dataset.DrivAerNetDataset,
        drivaernetplusplus_dataset.DrivAerNetPlusPlusDataset,
    ):
        assert typing.get_type_hints(ds_cls.__getitem__)["return"] == expected_item_ret

    tmt_hints = typing.get_type_hints(tmtdataset.BatchParser.random_downsample)
    assert tmt_hints["return"] == Tuple[Dict[str, paddle.Tensor], Dict[str, int], None]

    graph_hints = typing.get_type_hints(atmospheric_dataset.GraphGridMesh.__init__)
    assert graph_hints["grid2mesh_num_edges"] == Optional[int]
    assert graph_hints["mesh2grid_num_edges"] == Optional[int]

    compose_hints = typing.get_type_hints(transform.Compose.__call__)
    assert compose_hints["data"] is Any

    ft_hints = typing.get_type_hints(transform_preprocess.FunctionalTransform.__call__)
    assert ft_hints["data"] == Optional[Dict[str, np.ndarray]]

    fbt_hints = typing.get_type_hints(
        batch_preprocess.FunctionalBatchTransform.__call__
    )
    expected_batch_type = List[Tuple[Optional[Dict[str, np.ndarray]], ...]]
    assert fbt_hints["data_list"] == expected_batch_type
    assert fbt_hints["return"] == expected_batch_type


def test_data_exception_chaining_and_bare_reraise(tmp_path, monkeypatch):
    csv_path = tmp_path / "aero.csv"
    csv_path.write_text("Design,Average Cd\nd1,0.25\n")

    # Missing subset ids file preserves FileNotFoundError __cause__.
    for ds_cls in (
        drivaernet_dataset.DrivAerNetDataset,
        drivaernetplusplus_dataset.DrivAerNetPlusPlusDataset,
    ):
        with pytest.raises(FileNotFoundError, match="Error loading subset file") as exc:
            ds_cls(
                input_keys=("vertices",),
                label_keys=("cd_value",),
                weight_keys=("weight_keys",),
                subset_dir=str(tmp_path),
                ids_file="missing_ids.txt",
                root_dir=str(tmp_path),
                csv_file=str(csv_path),
                num_points=4,
            )
        assert isinstance(exc.value.__cause__, FileNotFoundError)

    # Missing point cloud preserves inner ValueError __cause__.
    ids_path = tmp_path / "ids.txt"
    ids_path.write_text("d1\n")
    for ds_cls in (
        drivaernet_dataset.DrivAerNetDataset,
        drivaernetplusplus_dataset.DrivAerNetPlusPlusDataset,
    ):
        ds = ds_cls(
            input_keys=("vertices",),
            label_keys=("cd_value",),
            weight_keys=("weight_keys",),
            subset_dir=str(tmp_path),
            ids_file="ids.txt",
            root_dir=str(tmp_path),
            csv_file=str(csv_path),
            num_points=4,
        )
        with pytest.raises(ValueError, match="Failed to load point cloud") as exc:
            ds[0]
        assert isinstance(exc.value.__cause__, ValueError)

    # build_dataloader bare re-raise preserves ModuleNotFoundError metadata (name).
    class _DummyPGLDataset(paddle.io.Dataset):
        use_pgl = True

        def __len__(self):
            return 2

        def __getitem__(self, idx):
            return {"x": np.array([float(idx)], dtype=np.float32)}, {}, {}

    monkeypatch.setitem(sys.modules, "pgl", None)
    monkeypatch.setitem(sys.modules, "pgl.utils", None)
    with pytest.raises(ModuleNotFoundError) as exc:
        data_module.build_dataloader(_DummyPGLDataset(), {"batch_size": 1})
    assert exc.value.name is not None and "pgl" in exc.value.name
    assert exc.value.__cause__ is None
    assert exc.value.__context__ is None

    # Compose bare re-raise preserves original exception and inner traceback frame.
    def _boom_transform(*args):
        raise RuntimeError("boom in transform")

    composed = transform.Compose([_boom_transform])
    with pytest.raises(RuntimeError, match="boom in transform") as exc:
        composed({"x": np.array([1.0], dtype=np.float32)})
    frame_names = [frame.name for frame in exc.traceback]
    assert "_boom_transform" in frame_names


def test_csv_dataset_basic_weights_and_transforms(tmp_path):
    csv_path = tmp_path / "sample.csv"
    csv_path.write_text("x,u_col,v\n0.5,1.25,-2.0\n1.5,2.5,-1.0\n2.5,3.75,0.5\n")
    dtype = paddle.get_default_dtype()

    ds_plain = csv_dataset.CSVDataset(
        str(csv_path),
        input_keys=("x",),
        label_keys=("u", "v"),
        alias_dict={"u": "u_col"},
    )
    assert len(ds_plain) == 3
    inp0, lbl0, w0 = ds_plain[0]
    assert set(inp0) == {"x"}
    assert set(lbl0) == {"u", "v"}
    assert w0 == {}
    assert inp0["x"].shape == (1,)
    np.testing.assert_allclose(
        inp0["x"], np.array([0.5], dtype=dtype), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        lbl0["u"], np.array([1.25], dtype=dtype), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        lbl0["v"], np.array([-2.0], dtype=dtype), rtol=0.0, atol=0.0
    )

    ds_weighted = csv_dataset.CSVDataset(
        str(csv_path),
        input_keys=("x",),
        label_keys=("u", "v"),
        alias_dict={"u": "u_col"},
        weight_dict={"u": 2.5, "v": lambda d: d["x"] + 1.0},
        transforms=transform.Compose([transform.Translate({"x": 10.0})]),
    )
    assert len(ds_weighted) == 3
    inp2, lbl2, w2 = ds_weighted[2]
    assert set(w2) == {"u", "v"}
    np.testing.assert_allclose(
        inp2["x"], np.array([12.5], dtype=dtype), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        lbl2["u"], np.array([3.75], dtype=dtype), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        w2["u"], np.array([2.5], dtype=dtype), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        w2["v"], np.array([3.5], dtype=dtype), rtol=0.0, atol=0.0
    )


def test_mat_dataset_basic_weights_and_transforms(tmp_path):
    mat_path = tmp_path / "sample.mat"
    dtype = paddle.get_default_dtype()
    sio.savemat(
        str(mat_path),
        {
            "x": np.array([[0.5], [1.5], [2.5]], dtype=dtype),
            "u_raw": np.array([[1.25], [2.5], [3.75]], dtype=dtype),
        },
    )

    ds = mat_dataset.MatDataset(
        str(mat_path),
        input_keys=("x",),
        label_keys=("u",),
        alias_dict={"u": "u_raw"},
        weight_dict={"u": 3.0},
        transforms=transform.Compose([transform.Scale({"x": 2.0})]),
    )
    assert len(ds) == 3
    inp, lbl, w = ds[2]
    assert set(inp) == {"x"}
    assert set(lbl) == {"u"}
    assert set(w) == {"u"}
    assert inp["x"].shape == (1,)
    assert lbl["u"].shape == (1,)
    assert w["u"].shape == (1,)
    np.testing.assert_allclose(
        inp["x"], np.array([5.0], dtype=dtype), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        lbl["u"], np.array([3.75], dtype=dtype), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(w["u"], np.array([3.0], dtype=dtype), rtol=0.0, atol=0.0)

    ds_no_label = mat_dataset.MatDataset(str(mat_path), input_keys=("x",))
    assert len(ds_no_label) == 3
    inp_only, lbl_empty, w_empty = ds_no_label[0]
    np.testing.assert_allclose(
        inp_only["x"], np.array([0.5], dtype=dtype), rtol=0.0, atol=0.0
    )
    assert lbl_empty == {}
    assert w_empty == {}


def test_npz_dataset_basic_weights_and_transforms(tmp_path):
    npz_path = tmp_path / "sample.npz"
    dtype = paddle.get_default_dtype()
    x_arr = np.array([[0.5, 1.0], [1.5, 2.0], [2.5, 3.0]], dtype=dtype)
    u_arr = np.array([[1.25], [2.5], [3.75]], dtype=dtype)
    np.savez(str(npz_path), x=x_arr, u_raw=u_arr)

    ds = npz_dataset.NPZDataset(
        str(npz_path),
        input_keys=("x",),
        label_keys=("u",),
        alias_dict={"u": "u_raw"},
        weight_dict={"u": lambda d: d["x"][:, :1] * 2.0},
        transforms=transform.Compose([transform.Translate({"x": 1.0})]),
    )
    assert len(ds) == 3
    inp, lbl, w = ds[1]
    assert set(inp) == {"x"}
    assert set(lbl) == {"u"}
    assert set(w) == {"u"}
    assert inp["x"].shape == (2,)
    assert lbl["u"].shape == (1,)
    assert w["u"].shape == (1,)
    np.testing.assert_allclose(
        inp["x"], np.array([2.5, 3.0], dtype=dtype), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        lbl["u"], np.array([2.5], dtype=dtype), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(w["u"], np.array([3.0], dtype=dtype), rtol=0.0, atol=0.0)

    ds_unweighted = npz_dataset.NPZDataset(
        str(npz_path),
        input_keys=("x",),
        label_keys=("u",),
        alias_dict={"u": "u_raw"},
    )
    _, _, w_empty = ds_unweighted[0]
    assert w_empty == {}


if __name__ == "__main__":
    pytest.main()
