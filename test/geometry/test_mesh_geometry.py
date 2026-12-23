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

"""Tests for the mesh geometries, using a generated box mesh (no external STL)."""

import numpy as np
import pytest

pymesh = pytest.importorskip("pymesh")

from ppsci import geometry  # noqa: E402


def _box_mesh():
    return pymesh.generate_box_mesh([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])


@pytest.fixture(scope="module")
def box():
    return geometry.Mesh(_box_mesh())


def test_mesh_basic_attributes(box):
    assert box.ndim == 3
    assert box.num_vertices == 8
    assert box.num_faces == 12
    assert box.face_normal.shape == (12, 3)
    np.testing.assert_allclose(box.vertices.min(axis=0), [0.0, 0.0, 0.0])
    np.testing.assert_allclose(box.vertices.max(axis=0), [1.0, 1.0, 1.0])


def test_mesh_is_inside_and_on_boundary():
    # `pysdf` keeps process-global state that other sampling tests can perturb,
    # so only assert the stable interior/exterior verdicts here.
    box = geometry.Mesh(_box_mesh())
    pts = np.array(
        [[0.5, 0.5, 0.5], [2.0, 0.5, 0.5], [0.0, 0.5, 0.5]], dtype="float32"
    )
    inside = box.is_inside(pts)
    assert bool(inside[0]) is True  # deep interior
    assert bool(inside[1]) is False  # far outside
    # boundary detection is independent of `contains`
    assert bool(box.on_boundary(pts)[2]) is True


def test_mesh_sdf_sign(box):
    sdf = box.sdf_func(np.array([[0.5, 0.5, 0.5], [2.0, 0.5, 0.5]], dtype="float32"))
    assert sdf.shape == (2, 1)
    assert sdf[0, 0] < 0  # inside
    assert sdf[1, 0] > 0  # outside


def test_mesh_translate_relative_and_absolute(box):
    moved = box.translate(np.array([1.0, 2.0, 3.0], dtype="float32"), relative=True)
    np.testing.assert_allclose(moved.vertices.min(axis=0), [1.0, 2.0, 3.0])
    # original untouched
    np.testing.assert_allclose(box.vertices.min(axis=0), [0.0, 0.0, 0.0])

    centered = box.translate(
        np.array([0.5, 0.5, 0.5], dtype="float32"), relative=False
    )
    np.testing.assert_allclose(
        centered.vertices.mean(axis=0), [0.5, 0.5, 0.5], atol=1e-5
    )


def test_mesh_scale(box):
    # Mesh.scale takes (scale_factor, center) and always scales about `center`
    scaled = box.scale(2.0, center=(0.5, 0.5, 0.5))
    np.testing.assert_allclose(scaled.vertices.min(axis=0), [-0.5, -0.5, -0.5])
    np.testing.assert_allclose(scaled.vertices.max(axis=0), [1.5, 1.5, 1.5])


def test_mesh_random_and_uniform_points(box):
    np.random.seed(0)
    # `random_points` returns (points, per-point sampled areas)
    rpts, areas = box.random_points(16)
    assert rpts.shape == (16, 3)
    assert areas.shape == (16, 1)

    # `random_boundary_points` returns (points, normals, face_indices)
    bpts, bnormals, _ = box.random_boundary_points(24)
    assert bpts.shape == (24, 3)
    assert bnormals.shape == (24, 3)
    assert box.on_boundary(bpts).all()

    # `uniform_boundary_points` returns a single points array
    ubpts = box.uniform_boundary_points(24)
    assert np.asarray(ubpts).shape == (24, 3)


def test_mesh_from_stl_requires_file(tmp_path):
    """A non-existent STL path should raise, not silently succeed."""
    with pytest.raises(Exception):
        geometry.Mesh(str(tmp_path / "missing.stl"))


# --------------------------------------------------------------------------- #
# SDFMesh (constructed directly from triangles, no warp needed)
# --------------------------------------------------------------------------- #
def test_sdfmesh_validation_and_accessors():
    vectors = np.array(
        [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], dtype="float32"
    )
    normals = np.array([[0.0, 0.0, 1.0]], dtype="float32")

    def _sdf(points):
        return np.linalg.norm(points, axis=-1, keepdims=True)

    mesh = geometry.SDFMesh(vectors, normals, _sdf)
    assert mesh.ndim == 3
    assert mesh.face_normal.shape == (1, 3)
    np.testing.assert_allclose(mesh.v0, [[0.0, 0.0, 0.0]])
    np.testing.assert_allclose(mesh.v1, [[1.0, 0.0, 0.0]])
    np.testing.assert_allclose(mesh.v2, [[0.0, 1.0, 0.0]])

    sdf = mesh.sdf_func(np.array([[0.0, 0.0, 0.0]], dtype="float32"))
    np.testing.assert_allclose(sdf, [[0.0]], atol=1e-6)


def test_sdfmesh_rejects_bad_shapes():
    good_normals = np.array([[0.0, 0.0, 1.0]], dtype="float32")
    with pytest.raises(ValueError, match="The shape of `vectors`"):
        geometry.SDFMesh(np.zeros((1, 2, 3), "float32"), good_normals, None)

    good_vectors = np.zeros((1, 3, 3), "float32")
    with pytest.raises(ValueError, match="The shape of `normals`"):
        geometry.SDFMesh(good_vectors, np.zeros((1, 2), "float32"), None)

    with pytest.raises(ValueError, match="The shape of `normals`"):
        geometry.SDFMesh(good_vectors, np.zeros((1, 3, 2), "float32"), None)

    with pytest.raises(ValueError, match="Number of `normals`"):
        geometry.SDFMesh(np.zeros((2, 3, 3), "float32"), good_normals, None)

    with pytest.raises(ValueError, match="at least one triangle"):
        geometry.SDFMesh(
            np.zeros((0, 3, 3), "float32"), np.zeros((0, 3), "float32"), None
        )


if __name__ == "__main__":
    pytest.main()


# --------------------------------------------------------------------------- #
# Sampling, CSG and misc Mesh API
# --------------------------------------------------------------------------- #
def test_mesh_str(box):
    text = str(box)
    assert "Mesh" in text
    assert "num_vertices" in text
    assert "dim_keys" in text


def test_mesh_sample_interior(box):
    _seed = 0
    np.random.seed(_seed)
    sampled = box.sample_interior(8)
    assert set(sampled) >= {"x", "y", "z", "area", "sdf"}
    assert sampled["area"].shape == (8, 1)
    # NOTE: `sample_interior` negates the (already positive-inside) pysdf value,
    # so the returned sdf is positive for interior points.
    assert np.all(sampled["sdf"] >= 0)

    with pytest.raises(NotImplementedError, match="uniformly sample"):
        box.sample_interior(8, evenly=True)


def test_mesh_sample_boundary(box):
    np.random.seed(0)
    sampled = box.sample_boundary(8)
    assert set(sampled) >= {"x", "y", "z", "area", "normal_x", "normal_y", "normal_z"}


def test_mesh_csg_operations(box):
    other = geometry.Mesh(
        pymesh.generate_box_mesh([0.5, 0.5, 0.5], [1.5, 1.5, 1.5])
    )
    union = box.union(other)
    assert union.num_vertices > 0
    assert (box | other).num_faces > 0
    assert (box + other).num_faces > 0

    diff = box.difference(other)
    assert diff.num_vertices > 0
    assert (box - other).num_vertices > 0

    inter = box.intersection(other)
    assert inter.num_vertices > 0
    assert (box & other).num_vertices > 0


def test_mesh_approximate_area(box):
    np.random.seed(0)
    # box surface area is 6 for a unit cube
    approx = box._approximate_area()
    assert approx == pytest.approx(6.0, rel=0.1)


def test_mesh_shifted_consistency_empty_queries_and_hammersley():
    m_shifted = geometry.Mesh(
        pymesh.generate_box_mesh(
            np.array([1e6, 1e6, 1e6], dtype=np.float64),
            np.array([1e6 + 1.0, 1e6 + 1.0, 1e6 + 1.0], dtype=np.float64),
        )
    )
    assert m_shifted.is_inside(np.array([[1e6 + 0.01, 1e6 + 0.5, 1e6 + 0.5]]))[0]
    assert not m_shifted.is_inside(
        np.array([[1e6 + 2.0, 1e6 + 0.5, 1e6 + 0.5]], dtype=np.float32)
    )[0]
    assert m_shifted.on_boundary([]).shape == (0,)
    assert m_shifted.random_points(0)[0].shape == (0, 3)

    # Hammersley interior sampling succeeds on shifted mesh and stays inside.
    pts_h, _ = m_shifted.random_points(16, random="Hammersley")
    assert pts_h.shape == (16, 3)
    assert np.all(m_shifted.sdf_func(pts_h) <= 1e-4)

    # sample_interior SDF and derivative values match direct sdf_func / sdf_derivatives.
    unit = geometry.Mesh(_box_mesh())
    np.random.seed(0)
    out = unit.sample_interior(32, compute_sdf_derivatives=True)
    pts = np.hstack([out["x"], out["y"], out["z"]])
    np.testing.assert_array_equal(out["sdf"], -unit.sdf_func(pts))
    np.testing.assert_array_equal(
        np.hstack([out["sdf__x"], out["sdf__y"], out["sdf__z"]]),
        -unit.sdf_derivatives(pts),
    )


def test_mesh_large_batch_interior_sampling_bit_exactness_and_shapes():
    # Non-convex L-shape (volume = 0.4375): warm up past large-batch threshold, then verify
    # bit-exact parity against a fresh identical mesh across pseudo/QMC/criteria/derivatives.
    arm_x = geometry.Mesh(
        pymesh.generate_box_mesh(
            np.array([0.0, 0.0, 0.0]), np.array([1.0, 0.25, 1.0])
        )
    )
    arm_y = geometry.Mesh(
        pymesh.generate_box_mesh(
            np.array([0.0, 0.0, 0.0]), np.array([0.25, 1.0, 1.0])
        )
    )
    l_warm = arm_x + arm_y
    l_fresh = geometry.Mesh(pymesh.form_mesh(l_warm.vertices, l_warm.faces))

    np.random.seed(0)
    out_big = l_warm.sample_interior(250_000)
    assert float(out_big["area"].sum()) == pytest.approx(0.4375, rel=0.02)
    assert np.all(out_big["sdf"] >= 0.0)
    tail_pts = np.hstack(
        [out_big["x"][-5000:], out_big["y"][-5000:], out_big["z"][-5000:]]
    )
    np.testing.assert_array_equal(out_big["sdf"][-5000:], -l_warm.sdf_func(tail_pts))

    # Compare follow-up calls on warmed mesh vs fresh mesh (bit-exact across samplers & criteria).
    crit = lambda x, y, z: z > 0.3
    for kwargs in (
        {"random": "pseudo", "compute_sdf_derivatives": True},
        {"random": "pseudo", "criteria": crit, "compute_sdf_derivatives": True},
        {"random": "Halton", "compute_sdf_derivatives": False},
        {"random": "Hammersley", "compute_sdf_derivatives": False},
    ):
        np.random.seed(42)
        out_w = l_warm.sample_interior(500, **kwargs)
        np.random.seed(42)
        out_f = l_fresh.sample_interior(500, **kwargs)
        for key in out_w:
            np.testing.assert_array_equal(out_w[key], out_f[key])

    # Hollow cavity (outer [0,1]^3 minus inner [0.15,0.85]^3, volume = 0.657).
    outer_c = pymesh.generate_box_mesh(np.array([0.0, 0.0, 0.0]), np.array([1.0, 1.0, 1.0]))
    inner_c = pymesh.generate_box_mesh(
        np.array([0.15, 0.15, 0.15]), np.array([0.85, 0.85, 0.85])
    )
    hollow_pm = pymesh.form_mesh(
        np.vstack([outer_c.vertices, inner_c.vertices]),
        np.vstack([outer_c.faces, inner_c.faces[:, [0, 2, 1]] + len(outer_c.vertices)]),
    )
    hollow_warm = geometry.Mesh(hollow_pm)
    hollow_fresh = geometry.Mesh(hollow_pm)
    np.random.seed(1)
    out_hbig = hollow_warm.sample_interior(250_000)
    assert float(out_hbig["area"].sum()) == pytest.approx(1.0 - 0.7**3, rel=0.02)
    np.random.seed(7)
    out_hw = hollow_warm.sample_interior(500, compute_sdf_derivatives=True)
    np.random.seed(7)
    out_hf = hollow_fresh.sample_interior(500, compute_sdf_derivatives=True)
    for key in out_hw:
        np.testing.assert_array_equal(out_hw[key], out_hf[key])

    # High-aspect-ratio thin frame (100 x 100 x 0.01 minus 80 x 80 cutout, volume = 36.0).
    outer = geometry.Mesh(
        pymesh.generate_box_mesh(
            np.array([0.0, 0.0, 0.0]), np.array([100.0, 100.0, 0.01])
        )
    )
    cutout = geometry.Mesh(
        pymesh.generate_box_mesh(
            np.array([10.0, 10.0, -1.0]), np.array([90.0, 90.0, 1.0])
        )
    )
    thin_frame = outer - cutout
    np.random.seed(2)
    out_thin = thin_frame.sample_interior(250_000)
    assert float(out_thin["area"].sum()) == pytest.approx(36.0, rel=0.02)
    assert np.all(out_thin["sdf"] >= 0.0)

    # Shifted non-convex mesh at 1e6 stays accurate without accepting exterior points.
    shifted_l = l_warm.translate(np.array([1e6, 1e6, 1e6], dtype=np.float64))
    np.random.seed(3)
    out_s = shifted_l.sample_interior(250_000)
    pts_s_tail = np.hstack(
        [out_s["x"][-5000:], out_s["y"][-5000:], out_s["z"][-5000:]]
    )
    assert np.all(shifted_l.sdf_func(pts_s_tail) <= 1e-4)
    assert float(out_s["area"].sum()) == pytest.approx(0.4375, abs=0.05)


def test_mesh_nonclosed_and_pathological_topologies_fallback_safely():
    # Open box missing one face crosses large-batch threshold and falls back safely.
    closed_box = _box_mesh()
    open_mesh = geometry.Mesh(pymesh.form_mesh(closed_box.vertices, closed_box.faces[:-2]))
    np.random.seed(0)
    out_open = open_mesh.sample_interior(250_000)
    assert out_open["x"].shape == (250_000, 1)

    # Self-intersecting twisted box, overlapping unmerged boxes, inverted box, and
    # degenerate zero-area triangle must produce bit-exact results after large-batch warm-up.
    v_tw = closed_box.vertices.copy()
    top = v_tw[:, 2] > 0.5
    v_tw[top, 0] = 1.0 - v_tw[top, 0]
    v_tw[top, 1] = 1.0 - v_tw[top, 1]
    b1 = pymesh.generate_box_mesh(np.array([0.0, 0.0, 0.0]), np.array([0.7, 0.7, 0.7]))
    b2 = pymesh.generate_box_mesh(np.array([0.3, 0.3, 0.3]), np.array([1.0, 1.0, 1.0]))
    v_deg = closed_box.vertices.copy()
    v_deg[closed_box.faces[0, 1]] = v_deg[closed_box.faces[0, 0]]
    inv_box = pymesh.generate_box_mesh(
        np.array([1e6 + 0.03] * 3), np.array([1e6 + 1.03] * 3)
    )

    pathological_cases = [
        (pymesh.form_mesh(v_tw, closed_box.faces), 250_000, 500),
        (
            pymesh.form_mesh(
                np.vstack([b1.vertices, b2.vertices]),
                np.vstack([b1.faces, b2.faces + len(b1.vertices)]),
            ),
            250_000,
            500,
        ),
        (pymesh.form_mesh(v_deg, closed_box.faces), 250_000, 500),
        (pymesh.form_mesh(inv_box.vertices, inv_box.faces[:, [0, 2, 1]]), 2_000, 100),
    ]
    for pm, n_warm, n_cmp in pathological_cases:
        m_warm = geometry.Mesh(pm)
        m_fresh = geometry.Mesh(pm)
        np.random.seed(10)
        m_warm.sample_interior(n_warm)
        np.random.seed(20)
        out_w = m_warm.sample_interior(n_cmp)
        np.random.seed(20)
        out_f = m_fresh.sample_interior(n_cmp)
        for key in out_w:
            np.testing.assert_array_equal(out_w[key], out_f[key])
