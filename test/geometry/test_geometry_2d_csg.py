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

"""Tests for 2-D primitives (Disk / Triangle / Polygon) and CSG combinations."""

import gc
import pickle
import tracemalloc
import weakref

import numpy as np
import paddle
import pytest

from ppsci import geometry
from ppsci.geometry import csg as csg_module
from ppsci.geometry import geometry_2d


def _seed(seed=0):
    np.random.seed(seed)


# --------------------------------------------------------------------------- #
# Disk
# --------------------------------------------------------------------------- #
def test_disk_basic_queries():
    _seed()
    disk = geometry.Disk((0.0, 0.0), 1.0)

    assert disk.ndim == 2
    # Disk exposes its bounding box (a square of side 2r) rather than an area
    np.testing.assert_allclose(disk.bbox[0], [-1.0, -1.0])
    np.testing.assert_allclose(disk.bbox[1], [1.0, 1.0])

    pts = np.array([[0.0, 0.0], [0.9, 0.0], [2.0, 0.0]], dtype="float32")
    np.testing.assert_array_equal(disk.is_inside(pts), [True, True, False])
    np.testing.assert_array_equal(disk.on_boundary(pts), [False, False, False])

    boundary = np.array([[1.0, 0.0], [0.0, -1.0]], dtype="float32")
    np.testing.assert_array_equal(disk.on_boundary(boundary), [True, True])


def test_disk_boundary_normal_points_outward():
    disk = geometry.Disk((0.0, 0.0), 2.0)
    normals = disk.boundary_normal(np.array([[2.0, 0.0], [0.0, -2.0]]))
    np.testing.assert_allclose(normals, [[1.0, 0.0], [0.0, -1.0]], atol=1e-6)

    # interior points are scaled by the `isclose(radius)` mask -> zero (NaN-safe)
    interior_normal = disk.boundary_normal(np.array([[0.5, 0.0]]))
    assert not np.isclose(interior_normal, [[1.0, 0.0]]).all()


@pytest.mark.parametrize("random", ["pseudo", "Halton", "LHS"])
def test_disk_sampling_stays_inside(random):
    _seed()
    disk = geometry.Disk((1.0, -1.0), 0.5)

    pts = disk.random_points(64, random=random)
    assert pts.shape == (64, 2)
    assert disk.is_inside(pts).all()

    bpts = disk.random_boundary_points(32, random=random)
    assert bpts.shape == (32, 2)
    assert disk.on_boundary(bpts).all()

    ubpts = disk.uniform_boundary_points(32)
    assert ubpts.shape == (32, 2)
    assert disk.on_boundary(ubpts).all()


def test_disk_sdf_sign_convention():
    disk = geometry.Disk((0.0, 0.0), 1.0)
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]], dtype="float32")
    sdf = disk.sdf_func(pts)
    assert sdf.shape == (3, 1)
    # inside -> negative, boundary -> 0, outside -> positive
    assert sdf[0, 0] < 0
    assert sdf[1, 0] == pytest.approx(0.0, abs=1e-6)
    assert sdf[2, 0] > 0


def test_disk_sdf_rejects_wrong_dimension():
    disk = geometry.Disk((0.0, 0.0), 1.0)
    with pytest.raises(ValueError, match="Shape of given points should be"):
        disk.sdf_func(np.zeros((4, 3), dtype="float32"))


# --------------------------------------------------------------------------- #
# Triangle
# --------------------------------------------------------------------------- #
def test_triangle_queries():
    tri = geometry.Triangle((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))

    inside = np.array([[0.2, 0.2], [0.9, 0.9]], dtype="float32")
    np.testing.assert_array_equal(tri.is_inside(inside), [True, False])

    edge = np.array([[0.5, 0.0], [0.0, 0.5]], dtype="float32")
    np.testing.assert_array_equal(tri.on_boundary(edge), [True, True])

    normals = tri.boundary_normal(edge)
    assert normals.shape == (2, 2)
    # boundary normals are unit length
    np.testing.assert_allclose(np.linalg.norm(normals, axis=1), [1.0, 1.0], atol=1e-5)


def test_triangle_clockwise_input_is_reoriented():
    cw = geometry.Triangle((0.0, 0.0), (0.0, 1.0), (1.0, 0.0))
    ccw = geometry.Triangle((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))
    assert cw.area == pytest.approx(ccw.area)


@pytest.mark.parametrize("random", ["pseudo", "Halton", "LHS"])
def test_triangle_sampling(random):
    _seed()
    tri = geometry.Triangle((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))
    pts = tri.random_points(48, random=random)
    assert pts.shape == (48, 2)
    assert tri.is_inside(pts).all()

    bpts = tri.random_boundary_points(24, random=random)
    assert bpts.shape == (24, 2)
    assert tri.on_boundary(bpts).all()

    assert tri.uniform_boundary_points(24).shape == (24, 2)


def test_triangle_sdf():
    tri = geometry.Triangle((0.0, 0.0), (2.0, 0.0), (0.0, 2.0))
    pts = np.array([[0.1, 0.1], [5.0, 5.0]], dtype="float32")
    sdf = tri.sdf_func(pts)
    # Standard convention: negative inside, positive outside.
    assert sdf[0, 0] == pytest.approx(-0.1, abs=1e-4)
    assert sdf[1, 0] > 0

    with pytest.raises(ValueError, match="Shape of given points"):
        tri.sdf_func(np.zeros((2, 3), dtype="float32"))


# --------------------------------------------------------------------------- #
# Polygon
# --------------------------------------------------------------------------- #
def _polygon():
    # L-shape: 6 vertices, neither triangle nor rectangle
    return geometry.Polygon(((0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)))


def test_polygon_rejects_triangle_and_rectangle():
    with pytest.raises(ValueError, match="The polygon is a triangle"):
        geometry.Polygon(((0, 0), (1, 0), (0, 1)))
    with pytest.raises(ValueError, match="The polygon is a rectangle"):
        geometry.Polygon(((0, 0), (1, 0), (1, 1), (0, 1)))


def test_polygon_queries_and_sampling():
    _seed()
    poly = _polygon()
    assert poly.nvertices == 6

    inside = np.array([[0.5, 0.5], [1.5, 1.5]], dtype="float32")
    np.testing.assert_array_equal(poly.is_inside(inside), [True, False])

    on_edge = np.array([[1.0, 0.0], [0.0, 1.0]], dtype="float32")
    np.testing.assert_array_equal(poly.on_boundary(on_edge), [True, True])

    pts = poly.random_points(40)
    assert pts.shape == (40, 2)
    assert poly.is_inside(pts).all()

    assert poly.random_boundary_points(20).shape == (20, 2)
    assert poly.uniform_boundary_points(20).shape == (20, 2)


def test_polygon_sdf():
    poly = _polygon()
    sdf = poly.sdf_func(
        np.array([[0.5, 0.5], [5.0, 5.0]], dtype="float32")
    )
    # Standard convention: negative inside, positive outside.
    assert sdf[0, 0] < 0
    assert sdf[1, 0] > 0
    with pytest.raises(ValueError, match="Shape of given points"):
        poly.sdf_func(np.zeros((2, 3), dtype="float32"))


# --------------------------------------------------------------------------- #
# CSG combinators
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "cls,inside_point,outside_point",
    [
        (csg_module.CSGUnion, (1.5, 1.5), (5.0, 5.0)),
        (csg_module.CSGDifference, (0.2, 0.2), (1.5, 0.5)),
        (csg_module.CSGIntersection, (0.5, 0.5), (2.5, 0.5)),
    ],
)
def test_csg_membership(cls, inside_point, outside_point):
    _seed()
    a = geometry.Rectangle((0.0, 0.0), (1.0, 1.0))
    b = geometry.Rectangle((0.5, 0.0), (2.0, 2.0))
    csg = cls(a, b)

    pts = np.array([inside_point, outside_point], dtype="float32")
    np.testing.assert_array_equal(csg.is_inside(pts), [True, False])


@pytest.mark.parametrize(
    "cls", [csg_module.CSGUnion, csg_module.CSGDifference, csg_module.CSGIntersection]
)
def test_csg_sampling_and_boundary(cls):
    _seed()
    a = geometry.Rectangle((0.0, 0.0), (1.0, 1.0))
    b = geometry.Rectangle((0.5, 0.0), (2.0, 2.0))
    csg = cls(a, b)

    pts = csg.random_points(32)
    assert pts.shape == (32, 2)
    assert csg.is_inside(pts).all()

    bpts = csg.random_boundary_points(16)
    assert bpts.shape == (16, 2)
    assert csg.on_boundary(bpts).all()

    normals = csg.boundary_normal(bpts)
    assert normals.shape == (16, 2)

    sdf = csg.sdf_func(np.array([[0.25, 0.25]], dtype="float32"))
    assert sdf.shape == (1, 1)


def test_triangle_shifted_shoelace_diameter_exterior_sdf_and_1d_queries():
    tri_shifted = geometry.Triangle((1e5, 1e5), (1e5 + 1.0, 1e5), (1e5, 1e5 + 1.0))
    assert tri_shifted.area == pytest.approx(0.5, rel=1e-6)
    np.testing.assert_allclose(tri_shifted.n12_normal, [0.0, -1.0], atol=1e-5)

    eq = geometry.Triangle((0.0, 0.0), (1.0, 0.0), (0.5, np.sqrt(3) / 2))
    assert eq.diam == pytest.approx(1.0, rel=1e-6)
    out_even = eq.sample_boundary(12, evenly=True)
    assert out_even["x"].shape == (12, 1)
    assert np.all(eq.sample_interior(20)["sdf"] >= 0.0)

    tri = geometry.Triangle((0.0, 0.0), (1.0, 0.0), (0.0, 1.0))
    assert float(tri.sdf_func(np.array([[0.5, -1e-6]], dtype="float32"))[0, 0]) > 0.0
    assert tri.boundary_normal(np.array([0.0, 0.5])).shape == (1, 2)
    assert tri.is_inside([]).shape == (0,)
    assert np.isnan(tri.sdf_derivatives(np.array([[np.nan, 0.5]]))).all()


def test_polygon_boundary_normals_sampling_and_edge_cases():
    poly = _polygon()
    _seed(1)
    b3 = poly.random_boundary_points(3)
    assert poly.on_boundary(b3).all()
    assert poly.is_inside(b3).all()
    b_out = poly.sample_boundary(24)
    assert b_out["normal_x"].shape == (24, 1)
    np.testing.assert_allclose(
        np.hypot(b_out["normal_x"], b_out["normal_y"]), 1.0, atol=1e-5
    )
    assert np.all(poly.sample_interior(20)["sdf"] >= 0.0)
    assert poly.boundary_normal(np.array([0.0, 0.5])).shape == (1, 2)
    assert np.isnan(poly.sdf_derivatives(np.array([[np.nan, 0.5]]))).all()

    # Hammersley interior sampling succeeds across non-convex polygons.
    hpts = poly.random_points(20, random="Hammersley")
    assert hpts.shape == (20, 2)
    assert poly.is_inside(hpts).all()

    # Small rotated diamond is not falsely classified as an axis-aligned rectangle.
    diamond = geometry.Polygon(((0, 0), (1e-4, 1e-4), (0, 2e-4), (-1e-4, 1e-4)))
    assert diamond.nvertices == 4
    assert not geometry.Rectangle.is_valid([(0, 0), (1, 0), (2, 0), (3, 0)])

    # High-vertex polygon small-batch boundary sampling stays fast and valid.
    theta = np.linspace(0.0, 2.0 * np.pi, 1000, endpoint=False)
    many_v = geometry.Polygon(np.column_stack([np.cos(theta), np.sin(theta)]))
    assert many_v.random_boundary_points(10).shape == (10, 2)


def test_disk_center_normal_and_boundary_membership():
    disk = geometry.Disk((10.0, 10.0), 1.0)
    np.testing.assert_allclose(
        disk.boundary_normal(np.array([[10.0, 10.0]])), [[0.0, 0.0]]
    )
    assert disk.is_inside(disk.uniform_boundary_points(200)).all()


def test_csg_coplanar_transversal_and_closed_set_consistency():
    a = geometry.Rectangle((0.0, 0.0), (1.0, 1.0))
    b = geometry.Rectangle((0.5, 0.0), (2.0, 2.0))
    shared = np.array([[0.75, 0.0]], dtype="float32")

    u = a | b
    assert u.on_boundary(shared)[0]
    np.testing.assert_allclose(u.boundary_normal(shared), [[0.0, -1.0]], atol=1e-6)

    d = a - b
    assert not d.on_boundary(shared)[0]
    assert not d.is_inside(shared)[0]
    cut_pt = np.array([[0.5, 0.5]], dtype="float32")
    assert d.on_boundary(cut_pt)[0]
    assert d.is_inside(cut_pt)[0]
    np.testing.assert_allclose(d.boundary_normal(cut_pt), [[1.0, 0.0]], atol=1e-6)

    inter = a & b
    assert inter.on_boundary(shared)[0]
    np.testing.assert_allclose(inter.boundary_normal(shared), [[0.0, -1.0]], atol=1e-6)

    # Transversal 90-degree corners remain on the boundary for intersection and difference.
    r_a = geometry.Rectangle((0.0, 0.0), (2.0, 2.0))
    r_b = geometry.Rectangle((1.0, 1.0), (3.0, 3.0))
    corner = np.array([[1.0, 2.0]], dtype="float32")
    assert (r_a & r_b).on_boundary(corner)[0]
    assert np.linalg.norm((r_a & r_b).boundary_normal(corner)[0]) > 0.5
    assert (r_a - r_b).on_boundary(corner)[0]
    assert (r_a - r_b).is_inside(corner)[0]

    # Transversal shallow disk lens intersection stays on boundary.
    d1 = geometry.Disk((0.0, 0.0), 1.0)
    d2 = geometry.Disk((1.5, 0.0), 1.0)
    lens_corner = np.array([[0.75, np.sqrt(7.0) / 4.0]], dtype="float32")
    assert (d1 | d2).on_boundary(lens_corner)[0]
    assert (d1 & d2).on_boundary(lens_corner)[0]

    # Opposing touching faces in difference keep closed-set contract on_boundary => is_inside.
    t1 = geometry.Rectangle((0.0, 0.0), (1.0, 1.0))
    t2 = geometry.Rectangle((1.0, 0.0), (2.0, 1.0))
    touch = np.array([[1.0, 0.5]], dtype="float32")
    assert (t1 - t2).on_boundary(touch)[0]
    assert (t1 - t2).is_inside(touch)[0]

    # No NaN contamination when another operand's boundary crosses Disk center.
    disk_union = geometry.Disk((0.0, 0.0), 1.0) | geometry.Rectangle(
        (0.0, -2.0), (2.0, 2.0)
    )
    n_center = disk_union.boundary_normal(
        np.array([[0.0, 0.0], [2.0, 0.0]], dtype="float32")
    )
    assert np.isfinite(n_center).all()


def test_csg_area_weighted_boundary_hammersley_and_large_scale_derivatives():
    # Area-weighted boundary sampling: channel (P=28) - small cylinder (P=0.6283).
    channel = geometry.Rectangle((0.0, 0.0), (10.0, 4.0)) - geometry.Disk(
        (2.0, 2.0), 0.1
    )
    _seed(0)
    cb = channel.random_boundary_points(10000)
    on_cyl = np.hypot(cb[:, 0] - 2.0, cb[:, 1] - 2.0) < 0.2
    expected_frac = (2.0 * np.pi * 0.1) / (28.0 + 2.0 * np.pi * 0.1)
    assert float(np.mean(on_cyl)) == pytest.approx(expected_frac, abs=0.01)

    # Hammersley interior and boundary sampling on lower-half CSG domains remain unbiased.
    h_diff = (
        geometry.Rectangle((0.0, 0.0), (1.0, 1.0))
        - geometry.Rectangle((0.0, 0.5), (1.0, 1.0))
    ).random_points(10, random="Hammersley")
    assert h_diff.shape == (10, 2)
    assert np.all(h_diff[:, 1] <= 0.5 + 1e-5)

    h_inter = (
        geometry.Disk((0.0, 0.0), 1.0)
        & (
            geometry.Rectangle((-1.0, -1.0), (1.0, 1.0))
            - geometry.Rectangle((-1.0, -1.0), (1.0, 0.0))
        )
    ).random_points(10, random="Hammersley")
    assert h_inter.shape == (10, 2)

    _seed(0)
    hemi = (
        geometry.Sphere((0.0, 0.0, 0.0), 1.0)
        - geometry.Cuboid((-2.0, -2.0, 0.0), (2.0, 2.0, 2.0))
    ).random_boundary_points(2000, random="Hammersley")
    assert float(np.mean(hemi[:, 2] < -1e-4)) == pytest.approx(2.0 / 3.0, abs=0.05)

    # Disjoint intersection raises cleanly instead of hanging.
    disjoint = geometry.Rectangle((0, 0), (1, 1)) & geometry.Rectangle((5, 5), (6, 6))
    with pytest.raises(ValueError):
        disjoint.random_points(8)

    # periodic_point works on dict input.
    u = geometry.Rectangle((0.0, 0.0), (1.0, 1.0)) | geometry.Rectangle(
        (0.5, 0.0), (2.0, 2.0)
    )
    per = u.periodic_point(
        {
            "x": np.array([[0.0]], dtype="float32"),
            "y": np.array([[0.5]], dtype="float32"),
        },
        component=0,
    )
    assert set(per) == {"x", "y", "normal_x", "normal_y"}

    # Analytical CSG sdf_derivatives avoid float32 FD cancellation at large scale and propagate NaN.
    csg_big = geometry.Disk((0.0, 0.0), 1e4) | geometry.Rectangle(
        (0.0, -1e4), (2e4, 1e4)
    )
    np.testing.assert_allclose(
        csg_big.sdf_derivatives(np.array([[-5e3, 0.0]], dtype="float32")),
        [[-1.0, 0.0]],
        atol=1e-5,
    )
    assert np.isnan(csg_big.sdf_derivatives(np.array([[np.nan, 0.0]]))).all()


def test_csg_sdf_pickle_no_cycle_and_pointcloud_hasattr():
    a = geometry.Rectangle((0.0, 0.0), (1.0, 1.0))
    b = geometry.Disk((0.5, 0.5), 0.5)
    pts = np.array([[0.25, 0.25], [0.9, 0.9], [2.0, 2.0]], dtype="float32")
    pc = geometry.PointCloud(
        {
            "x": np.array([[0.0], [1.0]], dtype="float32"),
            "y": np.array([[0.0], [1.0]], dtype="float32"),
        },
        ("x", "y"),
    )

    for cls in (
        csg_module.CSGUnion,
        csg_module.CSGDifference,
        csg_module.CSGIntersection,
    ):
        csg = cls(a, b)
        expected = csg.sdf_func(pts)
        loaded = pickle.loads(pickle.dumps(csg))
        np.testing.assert_allclose(loaded.sdf_func(pts), expected, rtol=0.0, atol=0.0)

        assert hasattr(cls(a, pc), "sdf_func") is False
        assert hasattr(cls(pc, a), "sdf_func") is False

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        for cls in (
            csg_module.CSGUnion,
            csg_module.CSGDifference,
            csg_module.CSGIntersection,
        ):
            csg = cls(a, b)
            _ = csg.sdf_func(pts)
            ref = weakref.ref(csg)
            del csg
            assert ref() is None
    finally:
        if was_enabled:
            gc.enable()


def test_polygon_and_triangle_streaming_normals_and_sdf_derivatives_exact_and_bounded_memory():
    def _ref_point_to_segments(points64, starts64, unit_dirs64, lengths64):
        n_pts = points64.shape[0]
        n_edges = starts64.shape[0]
        dists = np.empty((n_pts, n_edges), dtype=np.float64)
        deltas = np.empty((n_pts, n_edges, 2), dtype=np.float64)
        for i in range(n_edges):
            vp = points64 - starts64[i]
            proj = np.clip(
                vp[:, 0] * unit_dirs64[i, 0] + vp[:, 1] * unit_dirs64[i, 1],
                0.0,
                lengths64[i],
            )
            dx = vp[:, 0] - proj * unit_dirs64[i, 0]
            dy = vp[:, 1] - proj * unit_dirs64[i, 1]
            deltas[:, i, 0] = dx
            deltas[:, i, 1] = dy
            dists[:, i] = np.hypot(dx, dy)
        return dists, deltas

    def _ref_normals(dists, tol, normals64):
        on_edge = dists <= tol[:, None]
        normals = on_edge.astype(np.float64) @ normals64
        norms = np.hypot(normals[:, 0], normals[:, 1])[:, None]
        return np.divide(normals, norms, out=np.zeros_like(normals), where=norms > 0.0)

    def _ref_sdf_derivatives(
        pts64,
        strictly_inside,
        starts64,
        unit_dirs64,
        lengths64,
        normals64,
        verts64,
        diam,
        out_dtype,
    ):
        dists, deltas = _ref_point_to_segments(pts64, starts64, unit_dirs64, lengths64)
        idx = np.argmin(dists, axis=1)
        rows = np.arange(len(pts64))
        min_d = dists[rows, idx]
        delta = deltas[rows, idx]
        sign = np.where(strictly_inside, -1.0, 1.0)
        tol = geometry_2d._edge_tol_2d(pts64, verts64, lengths64, diam)
        near = min_d <= tol
        safe_d = np.where(near, 1.0, min_d)
        grad = (sign[:, None] * delta) / safe_d[:, None]
        if np.any(near):
            grad[near] = _ref_normals(dists[near], tol[near], normals64)
        nan_rows = np.any(np.isnan(pts64), axis=1)
        if np.any(nan_rows):
            grad[nan_rows] = np.nan
        return grad.astype(out_dtype)

    rng = np.random.default_rng(7)
    l_poly = _polygon()
    tri = geometry.Triangle((0.0, 0.0), (2.0, 0.0), (0.5, 1.5))
    theta = np.linspace(0.0, 2.0 * np.pi, 200, endpoint=False)
    poly200 = geometry.Polygon(np.column_stack([np.cos(theta), np.sin(theta)]))

    prev_dtype = paddle.get_default_dtype()
    try:
        for dt in ("float32", "float64"):
            paddle.set_default_dtype(dt)
            for geom in (l_poly, tri, poly200):
                starts = (
                    geom._verts64
                    if isinstance(geom, geometry.Triangle)
                    else geom._starts64
                )
                mids = starts + 0.5 * geom._lengths64[:, None] * geom._unit_dirs64
                probes = np.vstack(
                    [
                        geom._verts64,
                        mids,
                        rng.uniform(-1.5, 2.5, size=(100, 2)),
                        np.array([[0.5, 0.5], [1.0, 1.0], [np.nan, 0.0]]),
                    ]
                ).astype(dt)
                pts64 = np.atleast_2d(probes.astype(np.float64))
                tol = geometry_2d._edge_tol_2d(
                    probes, geom._verts64, geom._lengths64, geom.diam
                )
                dists, _ = _ref_point_to_segments(
                    pts64, starts, geom._unit_dirs64, geom._lengths64
                )
                ref_n = _ref_normals(dists, tol, geom._normals64).astype(dt)
                np.testing.assert_allclose(
                    geom.boundary_normal(probes), ref_n, rtol=0.0, atol=0.0
                )

                inside = (
                    geom._strictly_inside(pts64)
                    if isinstance(geom, geometry.Triangle)
                    else geom._winding_nonzero(pts64)
                )
                ref_g = _ref_sdf_derivatives(
                    pts64,
                    inside,
                    starts,
                    geom._unit_dirs64,
                    geom._lengths64,
                    geom._normals64,
                    geom._verts64,
                    geom.diam,
                    np.dtype(dt),
                )
                np.testing.assert_allclose(
                    geom.sdf_derivatives(probes),
                    ref_g,
                    rtol=0.0,
                    atol=0.0,
                    equal_nan=True,
                )

        # Peak memory on 1000-edge polygon with N=2000 stays O(N) (< 5 MB vs >= 48 MB for O(N*E)).
        paddle.set_default_dtype("float64")
        theta1000 = np.linspace(0.0, 2.0 * np.pi, 1000, endpoint=False)
        poly1000 = geometry.Polygon(
            np.column_stack([np.cos(theta1000), np.sin(theta1000)])
        )
        pts2000 = rng.uniform(-1.5, 1.5, size=(2000, 2))
        for fn in (poly1000.boundary_normal, poly1000.sdf_derivatives):
            tracemalloc.start()
            try:
                out = fn(pts2000)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            assert out.shape == (2000, 2)
            assert peak < 5 * 1024 * 1024
    finally:
        paddle.set_default_dtype(prev_dtype)


@pytest.mark.parametrize("random", ["Halton", "Sobol"])
def test_polygon_random_points_qmc_respects_max_qmc_cap(monkeypatch, random):
    thin_poly = geometry.Polygon(
        (
            (0.0, 0.0),
            (1.0, 0.0),
            (1.0, 1e-7),
            (1e-7, 1e-7),
            (1e-7, 1.0),
            (0.0, 1.0),
        )
    )
    n = 256
    max_qmc = max(n * 1024, 200_000)
    calls = []
    orig_sample = geometry_2d.sampler.sample

    def _spy_sample(n_samples, ndim, method="pseudo", *, skip=0):
        calls.append((n_samples, skip))
        return orig_sample(n_samples, ndim, method, skip=skip)

    monkeypatch.setattr(geometry_2d.sampler, "sample", _spy_sample)

    with pytest.raises(ValueError, match="Sample interior points failed for Polygon"):
        thin_poly.random_points(n, random=random)

    assert len(calls) == max_qmc // n
    assert len(calls) < 10_000
    assert sum(batch for batch, _ in calls) == max_qmc
    assert all(skip < max_qmc for _, skip in calls)


if __name__ == "__main__":
    pytest.main()
