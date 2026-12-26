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

"""Tests for the PointCloud geometry."""

import numpy as np
import pytest

from ppsci import geometry


def _cloud(with_boundary=True):
    interior = {
        "x": np.linspace(0.0, 2.0, 5, dtype="float32").reshape(-1, 1),
        "y": np.linspace(0.0, 2.0, 5, dtype="float32").reshape(-1, 1),
    }
    kwargs = {}
    if with_boundary:
        kwargs["boundary"] = {
            "x": np.array([[0.0], [0.0]], dtype="float32"),
            "y": np.array([[0.0], [2.0]], dtype="float32"),
        }
        kwargs["boundary_normal"] = {
            "x_normal": np.array([[-1.0], [-1.0]], dtype="float32"),
            "y_normal": np.array([[0.0], [0.0]], dtype="float32"),
        }
    return geometry.PointCloud(interior, ("x", "y"), **kwargs)


def test_pointcloud_basic_queries():
    _seed = 0
    np.random.seed(_seed)
    cloud = _cloud()

    assert cloud.ndim == 2
    assert cloud.dim_keys == ("x", "y")
    assert cloud.len == 5

    interior_sample = cloud.interior[[0, 2]]
    np.testing.assert_array_equal(cloud.is_inside(interior_sample), [True, True])
    np.testing.assert_array_equal(
        cloud.is_inside(np.array([[9.0, 9.0]], dtype="float32")), [False]
    )

    np.testing.assert_array_equal(
        cloud.on_boundary(cloud.boundary), [True, True]
    )


def test_pointcloud_sampling():
    np.random.seed(0)
    cloud = _cloud()

    pts = cloud.random_points(3)
    assert pts.shape == (3, 2)

    bpts = cloud.random_boundary_points(2)
    assert bpts.shape == (2, 2)

    assert cloud.uniform_points(3).shape == (3, 2)

    with pytest.raises(ValueError, match="can't be more than"):
        cloud.random_points(99)
    with pytest.raises(ValueError, match="can't be more than"):
        cloud.random_boundary_points(99)
    with pytest.raises(ValueError, match="can't be more than"):
        cloud.uniform_points(99)

    cloud_no_bnd = _cloud(with_boundary=False)
    with pytest.raises(ValueError, match="boundary points can't be empty"):
        cloud_no_bnd.random_boundary_points(1)


def test_pointcloud_on_boundary_requires_boundary():
    cloud = _cloud(with_boundary=False)
    with pytest.raises(ValueError, match="boundary must be initialized"):
        cloud.on_boundary(np.array([[0.0, 0.0]], dtype="float32"))


def test_pointcloud_translate_and_scale():
    cloud = _cloud(with_boundary=False)
    translated = cloud.translate(np.array([1.0, 3.0], dtype="float32"))
    np.testing.assert_allclose(translated.interior[0], [1.0, 3.0])

    scaled = _cloud(with_boundary=False).scale(np.array([2.0, 0.5], dtype="float32"))
    np.testing.assert_allclose(scaled.interior[-1], [4.0, 1.0])


def test_pointcloud_rejects_mismatched_normal_shape():
    interior = {"x": np.zeros((3, 1), "float32")}
    boundary = {"x": np.zeros((3, 1), "float32")}
    normal = {"x_normal": np.zeros((2, 1), "float32")}  # wrong length
    with pytest.raises(ValueError, match="must equal"):
        geometry.PointCloud(interior, ("x",), boundary, normal)


def test_pointcloud_unsupported_set_ops():
    a = _cloud(with_boundary=False)
    b = _cloud(with_boundary=False)
    for op in ("union", "difference", "intersection"):
        with pytest.raises(NotImplementedError):
            getattr(a, op)(b)


def test_pointcloud_str_and_uniform_boundary_points():
    cloud = _cloud()
    text = str(cloud)
    assert "PointCloud" in text
    assert "dim_keys" in text
    with pytest.raises(NotImplementedError):
        cloud.uniform_boundary_points(2)


def test_pointcloud_copy_safety_translate_scale_and_normals():
    interior = {
        "x": np.array([[0.0], [1.0], [2.0]], dtype="float32"),
        "y": np.array([[0.0], [0.5], [1.0]], dtype="float32"),
    }
    boundary = {
        "x": np.array([[0.0], [2.0]], dtype="float32"),
        "y": np.array([[0.0], [1.0]], dtype="float32"),
    }
    normal = {
        "x_normal": np.array([[0.6], [-0.6]], dtype="float32"),
        "y_normal": np.array([[0.8], [0.8]], dtype="float32"),
    }
    pc = geometry.PointCloud(interior, ("x", "y"), boundary, normal)

    # uniform_points returns a mutation-safe copy.
    u = pc.uniform_points(2)
    u[0, 0] = 999.0
    assert pc.interior[0, 0] == 0.0

    # sample_boundary exposes unit normals.
    b_out = pc.sample_boundary(2)
    assert set(b_out) == {"x", "y", "normal_x", "normal_y"}
    np.testing.assert_allclose(
        np.hypot(b_out["normal_x"], b_out["normal_y"]), 1.0, atol=1e-6
    )

    # translate shifts each boundary axis independently and refreshes bbox/KDTree.
    pc.translate(np.array([10.0, -5.0], dtype="float32"))
    np.testing.assert_allclose(pc.boundary, [[10.0, -5.0], [12.0, -4.0]], atol=1e-6)
    np.testing.assert_allclose(pc.bbox[0], [10.0, -5.0], atol=1e-6)
    assert pc.on_boundary(np.array([[10.0, -5.0]], dtype="float32"))[0]

    # scale transforms normals by inverse-transpose normalize(n / s).
    pc.scale(np.array([2.0, 0.5], dtype="float32"))
    expected_n0 = np.array([0.6 / 2.0, 0.8 / 0.5])
    expected_n0 /= np.linalg.norm(expected_n0)
    np.testing.assert_allclose(pc.normal[0], expected_n0, atol=1e-5)
    assert pc.is_inside(pc.boundary).all()


def test_pointcloud_edge_cases_empty_nan_negative_and_evenly_criteria():
    cloud = _cloud()

    # Empty array queries return empty outputs with matching shapes.
    assert cloud.is_inside([]).shape == (0,)
    assert cloud.on_boundary([]).shape == (0,)
    assert cloud.boundary_normal([]).shape == (0, 2)

    # Non-finite queries return False / zero normal without crashing.
    q_bad = np.array(
        [[np.nan, 0.0], [np.inf, 0.0], [0.0, 0.0]], dtype="float32"
    )
    np.testing.assert_array_equal(cloud.is_inside(q_bad), [False, False, True])
    np.testing.assert_array_equal(cloud.on_boundary(q_bad), [False, False, True])
    bn = cloud.boundary_normal(q_bad)
    np.testing.assert_allclose(bn[:2], 0.0)
    np.testing.assert_allclose(bn[2], [-1.0, 0.0])

    # Negative n raises ValueError instead of silently slicing.
    with pytest.raises(ValueError, match="non-negative"):
        cloud.uniform_points(-1)

    # evenly=True + criteria caps pool size to len(interior) instead of overshooting.
    pc_100 = geometry.PointCloud(
        {"x": np.linspace(0.0, 1.0, 100, dtype="float32").reshape(-1, 1)}, ("x",)
    )
    res = pc_100.sample_interior(26, evenly=True, criteria=lambda x: x > 0.72)
    assert res["x"].shape == (26, 1)
    assert np.all(res["x"] > 0.72)


if __name__ == "__main__":
    pytest.main()
