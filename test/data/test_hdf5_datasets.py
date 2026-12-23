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

"""Focused HDF5 dataset tests for on-demand handle closing and multi-worker safety."""

import pickle
import types

import numpy as np
import paddle
import pandas as pd
import pytest

from ppsci.data.dataset import era5_dataset
from ppsci.data.dataset import sevir_dataset

h5py = pytest.importorskip("h5py")


def _open_h5_count() -> int:
    return int(
        h5py.h5f.get_obj_count(
            h5py.h5f.OBJ_ALL,
            h5py.h5f.OBJ_FILE | h5py.h5f.OBJ_DATASET | h5py.h5f.OBJ_GROUP,
        )
    )


def test_era5_dataset_on_demand_handles_and_workers(tmp_path):
    baseline = _open_h5_count()
    fields_dir = tmp_path / "fields"
    precip_dir = tmp_path / "precip"
    fields_dir.mkdir()
    precip_dir.mkdir()

    y0 = np.arange(5 * 4 * 2 * 3, dtype=np.float32).reshape(5, 4, 2, 3)
    y1 = (y0 + 1000.0).astype(np.float32)
    tp0 = np.arange(3 * 2 * 3, dtype=np.float32).reshape(3, 2, 3)
    tp1 = (np.arange(5 * 2 * 3, dtype=np.float32) + 500.0).reshape(5, 2, 3)

    for path, key, arr in (
        (fields_dir / "2010.h5", "fields", y0),
        (fields_dir / "2011.h5", "fields", y1),
        (precip_dir / "2010.h5", "tp", tp0),
        (precip_dir / "2011.h5", "tp", tp1),
    ):
        with h5py.File(path, "w") as f:
            f.create_dataset(key, data=arr)

    # Multi-year fields dataset: exact values, zero leaked handles, pickle & DataLoader(num_workers=2)
    ds = era5_dataset.ERA5Dataset(
        file_path=str(fields_dir),
        input_keys=("in",),
        label_keys=("out0",),
        vars_channel=(0, 2),
        num_label_timestamps=1,
        training=True,
    )
    assert len(ds) == 10
    assert _open_h5_count() == baseline

    inp, lbl, _ = ds[6]
    np.testing.assert_allclose(inp["in"], y1[1, [0, 2]], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(lbl["out0"], y1[2, [0, 2]], rtol=0.0, atol=0.0)
    assert _open_h5_count() == baseline

    ds_copy = pickle.loads(pickle.dumps(ds))
    loader = paddle.io.DataLoader(ds_copy, batch_size=2, shuffle=False, num_workers=2)
    batches = list(loader)
    assert len(batches) == 5
    np.testing.assert_allclose(
        batches[0][0]["in"].numpy(),
        np.stack([y0[0, [0, 2]], y0[1, [0, 2]]], axis=0),
        rtol=0.0,
        atol=0.0,
    )
    assert _open_h5_count() == baseline

    # Single-file multi-step + precip path check
    ds_multi = era5_dataset.ERA5Dataset(
        file_path=str(fields_dir / "2011.h5"),
        input_keys=("in",),
        label_keys=("out0", "out1"),
        vars_channel=(1, 3),
        num_label_timestamps=2,
        training=False,
    )
    inp_m, lbl_m, _ = ds_multi[1]
    np.testing.assert_allclose(inp_m["in"], y1[1, [1, 3]], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(lbl_m["out0"], y1[2, [1, 3]], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(lbl_m["out1"], y1[3, [1, 3]], rtol=0.0, atol=0.0)

    ds_precip = era5_dataset.ERA5Dataset(
        file_path=str(fields_dir),
        input_keys=("in",),
        label_keys=("tp0",),
        precip_file_path=str(precip_dir),
        vars_channel=(0, 1),
        num_label_timestamps=1,
        training=True,
    )
    inp_p0, lbl_p0, _ = ds_precip[0]
    np.testing.assert_allclose(inp_p0["in"], y0[2, [0, 1]], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(lbl_p0["tp0"], tp0[1:2], rtol=0.0, atol=0.0)
    inp_p1, lbl_p1, _ = ds_precip[6]
    np.testing.assert_allclose(inp_p1["in"], y1[1, [0, 1]], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(lbl_p1["tp0"], tp1[2:3], rtol=0.0, atol=0.0)
    assert _open_h5_count() == baseline


def test_era5_sampled_dataset_on_demand_handles_and_workers(tmp_path):
    baseline = _open_h5_count()
    expected = []
    for idx in range(2):
        inp_arr = np.full((2, 3), float(idx + 1), dtype=np.float32)
        lbl_arr = np.full((2, 3), float(idx + 10), dtype=np.float32)
        expected.append((inp_arr, lbl_arr))
        with h5py.File(tmp_path / f"sample_{idx:02d}.h5", "w") as f:
            g_in = f.create_group("input_dict")
            g_in.create_dataset("x", data=inp_arr)
            g_lbl = f.create_group("label_dict")
            g_lbl.create_dataset("y", data=lbl_arr)

    ds = era5_dataset.ERA5SampledDataset(
        file_path=str(tmp_path),
        input_keys=("x",),
        label_keys=("y",),
    )
    assert len(ds) == 2
    assert _open_h5_count() == baseline

    inp, lbl, _ = ds[1]
    np.testing.assert_allclose(inp["x"], expected[1][0], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(lbl["y"], expected[1][1], rtol=0.0, atol=0.0)
    assert _open_h5_count() == baseline

    ds_copy = pickle.loads(pickle.dumps(ds))
    batches = list(
        paddle.io.DataLoader(ds_copy, batch_size=2, shuffle=False, num_workers=2)
    )
    assert len(batches) == 1
    np.testing.assert_allclose(
        batches[0][0]["x"].numpy(),
        np.stack([expected[0][0], expected[1][0]], axis=0),
        rtol=0.0,
        atol=0.0,
    )
    assert _open_h5_count() == baseline


def test_sevir_dataset_on_demand_handles_and_workers(tmp_path):
    baseline = _open_h5_count()
    sevir_root = tmp_path / "sevir"
    data_dir = sevir_root / "data"
    data_dir.mkdir(parents=True)

    vil0 = np.full((1, 4, 4, 49), 51, dtype=np.uint8)
    vil1 = np.full((1, 4, 4, 49), 102, dtype=np.uint8)
    with h5py.File(data_dir / "vil_a.h5", "w") as f:
        f.create_dataset("vil", data=vil0)
    with h5py.File(data_dir / "vil_b.h5", "w") as f:
        f.create_dataset("vil", data=vil1)
    with h5py.File(data_dir / "lght_a.h5", "w") as f:
        f.create_dataset("ev0", data=np.array([[0.0, 0.0, 0.0, 1.0, 2.0]]))

    catalog = pd.DataFrame(
        {
            "id": ["ev0", "ev1", "ev_drop", "ev0"],
            "file_name": ["vil_a.h5", "vil_b.h5", "vil_a.h5", "lght_a.h5"],
            "file_index": [0, 0, 0, 0],
            "img_type": ["vil", "vil", "vil", "lght"],
            "time_utc": [
                "2018-01-01 00:00:00",
                "2018-01-02 00:00:00",
                "2018-01-03 00:00:00",
                "2018-01-01 00:00:00",
            ],
            "pct_missing": [0, 0, 10, 0],
        }
    )
    catalog.to_csv(sevir_root / "CATALOG.csv", index=False)

    ds = sevir_dataset.SEVIRDataset(
        input_keys=("vil",),
        label_keys=("vil",),
        data_dir=str(tmp_path),
        data_types=["vil"],
        seq_len=49,
        in_len=13,
        out_len=36,
        batch_size=1,
        stride=49,
        layout="NTHWC",
        rescale_method="01",
        catalog_filter="default",
    )
    assert len(ds) == 2
    assert _open_h5_count() == baseline

    inp, lbl, _ = ds[0]
    expected0 = np.transpose(vil0, (0, 3, 1, 2))[..., None].astype(
        np.float32
    ) * np.float32(sevir_dataset.PREPROCESS_SCALE_01["vil"])
    np.testing.assert_allclose(inp["vil"], expected0[:, :13], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(lbl["vil"], expected0[:, 13:], rtol=0.0, atol=0.0)
    assert _open_h5_count() == baseline

    ds_copy = pickle.loads(pickle.dumps(ds))
    batches = list(
        paddle.io.DataLoader(ds_copy, batch_size=2, shuffle=False, num_workers=2)
    )
    assert len(batches) == 1
    assert tuple(batches[0][0]["vil"].shape) == (2, 1, 13, 4, 4, 1)
    assert _open_h5_count() == baseline

    # Verify lght branch also closes HDF5 handle after _read_data
    read_out = ds._read_data(
        pd.Series({"lght_filename": "lght_a.h5", "lght_index": "ev0"}), {}
    )
    assert read_out["lght"].shape == (1, 48, 48, 49)
    assert _open_h5_count() == baseline


def test_era5sq_dataset_on_demand_handles_and_workers(tmp_path, monkeypatch):
    from ppsci.data.dataset import era5sq_dataset

    baseline = _open_h5_count()
    n_times, h, w = 8, 4, 4
    year_dir = tmp_path / "1900"
    year_dir.mkdir()

    rain = np.arange(n_times * h * w, dtype=np.float32).reshape(n_times, h, w)
    with h5py.File(tmp_path / "rain_2016_01.h5", "w") as f:
        f.create_dataset("time", data=np.arange(n_times, dtype=np.int64))
        f.create_dataset("tp", data=rain)

    for t in range(n_times):
        for prefix, val in (("r", 1.0), ("t", 2.0), ("u", 3.0), ("v", 4.0)):
            np.save(
                year_dir / f"{prefix}_19000101{t:02d}.npy",
                np.full((1, h, w), val + t, dtype=np.float32),
            )

    # Minimal xarray stub solely to bypass mean.nc/std.nc when xarray is absent.
    closed = []

    class _FakeDS:
        def __init__(self, key, val):
            self._key = key
            self._val = val

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            closed.append(self._key)

        def __getitem__(self, key):
            return types.SimpleNamespace(values=self._val)

    def _open_dataset(path):
        if str(path).endswith("mean.nc"):
            return _FakeDS("mean", np.zeros(4, dtype=np.float32))
        return _FakeDS("std", np.ones(4, dtype=np.float32))

    monkeypatch.setattr(
        era5sq_dataset,
        "xr",
        types.SimpleNamespace(open_dataset=_open_dataset),
        raising=False,
    )

    ds = era5sq_dataset.ERA5SQDataset(
        file_path=str(tmp_path),
        input_keys=("x",),
        label_keys=("y",),
        size=(h, w),
        sq_length=2,
        training=True,
    )
    assert closed == ["mean", "std"]
    assert len(ds) == 5
    assert _open_h5_count() == baseline

    inp, lbl, _ = ds[1]
    expected_y = np.expand_dims(rain[3:5], axis=1)
    np.testing.assert_allclose(lbl["y"], expected_y, rtol=0.0, atol=0.0)
    assert inp["x"].shape == (2, 4, h, w)
    assert _open_h5_count() == baseline

    # Verify training=False signature preserved
    ds_eval = era5sq_dataset.ERA5SQDataset(
        file_path=str(tmp_path),
        input_keys=("x",),
        label_keys=("y",),
        size=(h, w),
        sq_length=2,
        training=False,
    )
    assert ds_eval.training is False
    assert _open_h5_count() == baseline

    ds_copy = pickle.loads(pickle.dumps(ds))
    batches = list(
        paddle.io.DataLoader(ds_copy, batch_size=2, shuffle=False, num_workers=2)
    )
    assert len(batches) == 3
    np.testing.assert_allclose(
        batches[0][1]["y"].numpy(),
        np.stack(
            [np.expand_dims(rain[2:4], axis=1), np.expand_dims(rain[3:5], axis=1)],
            axis=0,
        ),
        rtol=0.0,
        atol=0.0,
    )
    assert _open_h5_count() == baseline
