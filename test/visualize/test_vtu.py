# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for the VTU/VTP writers (they write real files and read them back)."""

import os

import meshio
import numpy as np
import paddle
import pytest

from ppsci.visualize import vtu


def _grid_2d(n=16):
    rng = np.random.default_rng(0)
    return {
        "x": rng.random((n, 1)).astype("float32"),
        "y": rng.random((n, 1)).astype("float32"),
        "u": rng.random((n, 1)).astype("float32"),
        "v": rng.random((n, 1)).astype("float32"),
    }


def _grid_3d(n=12):
    rng = np.random.default_rng(0)
    return {
        "x": rng.random((n, 1)).astype("float32"),
        "y": rng.random((n, 1)).astype("float32"),
        "z": rng.random((n, 1)).astype("float32"),
        "u": rng.random((n, 1)).astype("float32"),
    }


@pytest.mark.parametrize("keys", [("x", "y"), ("x", "y", "z")])
def test_save_vtu_from_dict_writes_and_reads_back(tmp_path, keys):
    data = _grid_2d() if len(keys) == 2 else _grid_3d()
    path = str(tmp_path / "out" / "field.vtu")

    vtu.save_vtu_from_dict(path, data, keys, ("u",))

    assert os.path.exists(path)
    mesh = meshio.read(path)
    assert mesh.point_data["u"].size == len(data["u"])


def test_save_vtu_from_dict_accepts_vtu_extension_and_multi_timestamp(tmp_path):
    data = _grid_2d(n=8)
    # 2 timestamps -> two files with a _t-N suffix
    vtu.save_vtu_from_dict(
        str(tmp_path / "ts.vtu"), data, ("x", "y"), ("u", "v"), num_timestamps=2
    )
    produced = sorted(p.name for p in tmp_path.glob("ts_t-*.vtu"))
    assert produced == ["ts_t-0.vtu", "ts_t-1.vtu"]


def test_save_vtu_from_dict_without_values(tmp_path):
    data = {"x": np.zeros((4, 1), "float32"), "y": np.zeros((4, 1), "float32")}
    path = str(tmp_path / "novalue.vtu")
    vtu.save_vtu_from_dict(path, data, ("x", "y"), ())
    assert os.path.exists(path)
    assert meshio.read(path).point_data["dummy_key"].size == 4


def test_save_vtu_from_dict_rejects_bad_coord_ndim(tmp_path):
    data = _grid_2d()
    with pytest.raises(ValueError, match="ndim of spatial coord"):
        vtu.save_vtu_from_dict(
            str(tmp_path / "bad.vtu"), data, ("x", "y", "u", "v"), ("u",)
        )


@pytest.mark.parametrize(
    "coord,value,keys,message",
    [
        ([(0.0, 0.0)], None, ("u",), "should be ndarray"),
        (np.zeros((4, 2), "float32"), [[0.0]], ("u",), "should be ndarray"),
        (
            np.zeros((4, 2), "float32"),
            np.zeros((3, 1), "float32"),
            ("u",),
            "equal to value length",
        ),
        # length 5 with num_timestamps=2 is not divisible
        (
            np.zeros((5, 2), "float32"),
            np.zeros((5, 1), "float32"),
            ("u",),
            "integer multiple",
        ),
        (
            np.zeros((4, 4), "float32"),
            np.zeros((4, 1), "float32"),
            ("u",),
            "should be 1, 2, or 3",
        ),
    ],
)
def test_save_vtu_from_array_validations(tmp_path, coord, value, keys, message):
    num_ts = 2 if "integer multiple" in message else 1
    with pytest.raises(ValueError, match=message):
        vtu._save_vtu_from_array(
            str(tmp_path / "x"), coord, value, keys, num_timestamps=num_ts
        )


def test_save_vtp_from_dict_writes_file(tmp_path):
    pv = pytest.importorskip("pyvista")
    data = _grid_3d()
    path = str(tmp_path / "surface.vtp")
    vtu.save_vtp_from_dict(path, data, ("x", "y", "z"), ("u",))

    assert os.path.exists(path)
    # `.vtp` is PolyData, which meshio cannot read; use pyvista instead
    mesh = pv.read(path)
    np.testing.assert_allclose(
        np.asarray(mesh.point_data["u"]).ravel(), data["u"].ravel(), rtol=1e-5
    )


def test_save_vtu_to_mesh_roundtrip(tmp_path):
    data = _grid_3d()
    path = str(tmp_path / "mesh.vtu")
    vtu.save_vtu_to_mesh(path, data, ("x", "y", "z"), ("u",))

    mesh = meshio.read(path)
    assert mesh.points.shape == (len(data["x"]), 3)
    np.testing.assert_allclose(
        mesh.point_data["u"].ravel(), data["u"].ravel(), rtol=1e-5
    )


@pytest.mark.parametrize(
    "default_dtype,coord_dtype",
    [("float64", "float32"), ("float32", "float64")],
)
def test_save_vtu_2d_respects_coord_dtype_over_default_dtype(
    tmp_path, default_dtype, coord_dtype
):
    prev_dtype = paddle.get_default_dtype()
    try:
        paddle.set_default_dtype(default_dtype)
        rng = np.random.default_rng(0)
        data = {
            "x": rng.random((8, 1)).astype(coord_dtype),
            "y": rng.random((8, 1)).astype(coord_dtype),
            "u": rng.random((8, 1)).astype(coord_dtype),
        }
        path = str(tmp_path / f"field_{default_dtype}_{coord_dtype}.vtu")
        vtu.save_vtu_from_dict(path, data, ("x", "y"), ("u",))

        assert os.path.exists(path)
        mesh = meshio.read(path)
        assert mesh.points.shape == (8, 3)
        assert mesh.points.dtype == np.dtype(coord_dtype)
        np.testing.assert_allclose(
            mesh.points[:, 0], data["x"].ravel(), rtol=0.0, atol=0.0
        )
        np.testing.assert_allclose(
            mesh.points[:, 1], data["y"].ravel(), rtol=0.0, atol=0.0
        )
        np.testing.assert_allclose(
            mesh.points[:, 2], np.zeros(8, dtype=coord_dtype), rtol=0.0, atol=0.0
        )
        np.testing.assert_allclose(
            mesh.point_data["u"].ravel(), data["u"].ravel(), rtol=0.0, atol=0.0
        )
    finally:
        paddle.set_default_dtype(prev_dtype)


def test_save_vtu_from_dict_1d_writes_and_reads_back(tmp_path):
    rng = np.random.default_rng(0)
    data = {
        "x": rng.random((8, 1)).astype("float32"),
        "u": rng.random((8, 1)).astype("float32"),
    }
    path = str(tmp_path / "field_1d.vtu")

    vtu.save_vtu_from_dict(path, data, ("x",), ("u",))

    assert os.path.exists(path)
    mesh = meshio.read(path)
    assert mesh.points.shape == (8, 3)
    assert mesh.points.dtype == np.dtype("float32")
    np.testing.assert_allclose(mesh.points[:, 0], data["x"].ravel(), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(
        mesh.points[:, 1], np.zeros(8, dtype="float32"), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        mesh.points[:, 2], np.zeros(8, dtype="float32"), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        mesh.point_data["u"].ravel(), data["u"].ravel(), rtol=0.0, atol=0.0
    )


if __name__ == "__main__":
    pytest.main()
