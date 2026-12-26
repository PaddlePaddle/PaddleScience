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

"""Tests for 1-D/3-D/N-D primitives, samplers and the time domain."""

import gc
import math
import pickle
import tracemalloc
import warnings
import weakref

import numpy as np
import paddle
import pytest
from scipy.stats import qmc

from ppsci import geometry
from ppsci.geometry import sampler


def _seed(seed=0):
    np.random.seed(seed)


# --------------------------------------------------------------------------- #
# Interval (1-D)
# --------------------------------------------------------------------------- #
def test_interval_full_api():
    _seed()
    interval = geometry.Interval(-1.0, 1.0)

    pts = np.array([[-1.0], [0.0], [1.0], [2.0]], dtype="float32")
    np.testing.assert_array_equal(interval.is_inside(pts), [True, True, True, False])
    np.testing.assert_array_equal(interval.on_boundary(pts), [True, False, True, False])

    normals = interval.boundary_normal(np.array([[-1.0], [1.0]], dtype="float32"))
    np.testing.assert_array_equal(normals, [[-1.0], [1.0]])

    assert interval.uniform_points(5).shape == (5, 1)
    assert interval.uniform_points(4, boundary=False).shape == (4, 1)
    assert interval.random_points(8).shape == (8, 1)
    assert interval.uniform_boundary_points(2).shape == (2, 1)
    np.testing.assert_allclose(
        np.sort(interval.uniform_boundary_points(2).ravel()), [-1.0, 1.0]
    )
    assert interval.random_boundary_points(8).shape == (8, 1)


def test_interval_periodic_point_and_sdf():
    interval = geometry.Interval(0.0, 1.0)
    # `periodic_point` returns the point plus a `normal_<key>` companion axis;
    # it does not numerically wrap the coordinate itself.
    periodic = interval.periodic_point(
        {"x": np.array([[1.5], [-0.25]], dtype="float32")}
    )
    assert set(periodic) == {"x", "normal_x"}
    assert periodic["x"].shape == (2, 1)
    assert periodic["normal_x"].shape == (2, 1)

    sdf = interval.sdf_func(np.array([[0.0], [0.5], [1.0], [2.0]], dtype="float32"))
    assert sdf.shape == (4, 1)
    assert sdf[1, 0] < 0  # interior -> negative
    assert sdf[3, 0] > 0  # outside  -> positive


# --------------------------------------------------------------------------- #
# Hypercube / Cuboid
# --------------------------------------------------------------------------- #
def test_hypercube_nd_api():
    _seed()
    cube = geometry.Hypercube((0.0, 0.0, 0.0), (1.0, 2.0, 3.0))

    inside = np.array([[0.5, 1.0, 1.0], [2.0, 1.0, 1.0]], dtype="float32")
    np.testing.assert_array_equal(cube.is_inside(inside), [True, False])

    assert cube.uniform_points(16).shape == (16, 3)
    assert cube.random_points(16).shape == (16, 3)
    assert cube.random_boundary_points(16).shape == (16, 3)

    normals = cube.boundary_normal(np.array([[0.0, 1.0, 1.0]], dtype="float32"))
    np.testing.assert_array_equal(normals, [[-1.0, 0.0, 0.0]])


def test_hypercube_periodic_point():
    cube = geometry.Hypercube((0.0, 0.0), (1.0, 1.0))
    periodic = cube.periodic_point(
        {
            "x": np.array([[1.5]], dtype="float32"),
            "y": np.array([[0.5]], dtype="float32"),
        },
        0,
    )
    assert set(periodic) == {"x", "y", "normal_x", "normal_y"}
    assert periodic["x"].shape == (1, 1)


def test_cuboid_boundary_points_and_sdf():
    _seed()
    cuboid = geometry.Cuboid((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))

    bpts = cuboid.random_boundary_points(24)
    assert bpts.shape == (24, 3)
    assert cuboid.on_boundary(bpts).all()

    ubpts = cuboid.uniform_boundary_points(24)
    assert ubpts.shape == (24, 3)
    assert cuboid.on_boundary(ubpts).all()

    sdf = cuboid.sdf_func(
        np.array([[0.5, 0.5, 0.5], [2.0, 0.5, 0.5]], dtype="float32")
    )
    assert sdf.shape == (2, 1)

    with pytest.raises(ValueError, match="Shape of given points"):
        cuboid.sdf_func(np.zeros((2, 2), dtype="float32"))


# --------------------------------------------------------------------------- #
# Hypersphere / Sphere
# --------------------------------------------------------------------------- #
def test_hypersphere_api():
    _seed()
    sphere = geometry.Hypersphere((0.0, 0.0, 0.0), 1.0)

    inside = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype="float32")
    np.testing.assert_array_equal(sphere.is_inside(inside), [True, False])

    boundary = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype="float32")
    np.testing.assert_array_equal(sphere.on_boundary(boundary), [True, True])

    assert sphere.random_points(16).shape == (16, 3)
    assert sphere.random_boundary_points(16).shape == (16, 3)

    normals = sphere.boundary_normal(boundary)
    np.testing.assert_allclose(normals, [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], atol=1e-6)


def test_sphere_uniform_boundary_points_and_sdf():
    sphere = geometry.Sphere((0.0, 0.0, 0.0), 2.0)

    bpts = sphere.uniform_boundary_points(16)
    assert bpts.shape == (16, 3)
    np.testing.assert_allclose(np.linalg.norm(bpts, axis=1), 2.0, atol=1e-5)

    sdf = sphere.sdf_func(
        np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], dtype="float32")
    )
    assert sdf.shape == (2, 1)
    # NOTE: Sphere.sdf_func returns radius - distance, i.e. inverted sign
    # relative to the "inside is negative" convention.
    assert sdf[0, 0] == pytest.approx(-2.0, abs=1e-6)
    assert sdf[1, 0] == pytest.approx(1.0, abs=1e-6)

    with pytest.raises(ValueError, match="Shape of given points"):
        sphere.sdf_func(np.zeros((2, 2), dtype="float32"))


# --------------------------------------------------------------------------- #
# sampler
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("method", ["pseudo", "LHS", "Halton", "Hammersley", "Sobol"])
def test_sampler_methods(method):
    _seed()
    samples = sampler.sample(32, 3, method)
    assert samples.shape == (32, 3)
    if method != "pseudo":
        assert np.all(samples >= 0.0) and np.all(samples <= 1.0)


def test_sampler_rejects_unknown_method():
    with pytest.raises(ValueError, match="Sampling method"):
        sampler.sample(8, 2, "nonexistent")


def test_sampler_hammersley_1d_and_sobol_lowdim():
    # exercises the Hammersly(ndim==1) and Sobol(ndim<3) branches
    assert sampler.sample(8, 1, "Hammersley").shape == (8, 1)
    assert sampler.sample(8, 2, "Sobol").shape == (8, 2)
    assert sampler.sample(8, 4, "Sobol").shape == (8, 4)


# --------------------------------------------------------------------------- #
# TimeDomain / TimeXGeometry
# --------------------------------------------------------------------------- #
def test_timedomain_construction_variants():
    td_step = geometry.TimeDomain(0.0, 1.0, time_step=0.25)
    assert td_step.num_timestamps == 4
    np.testing.assert_allclose(td_step.timestamps, [0.0, 0.25, 0.5, 0.75])

    td_stamps = geometry.TimeDomain(0.0, 1.0, timestamps=(0.0, 0.3, 0.7))
    assert td_stamps.num_timestamps == 3
    np.testing.assert_allclose(td_stamps.timestamps, [0.0, 0.3, 0.7])

    td_plain = geometry.TimeDomain(0.0, 1.0)
    assert td_plain.timestamps is None

    with pytest.raises(ValueError, match="cannot be both set"):
        geometry.TimeDomain(0.0, 1.0, time_step=0.1, timestamps=(0.0, 0.5))


def test_timedomain_on_initial():
    td = geometry.TimeDomain(0.0, 1.0)
    np.testing.assert_array_equal(
        td.on_initial(np.array([0.0, 0.01, 0.5])), [True, False, False]
    )


def test_timexgeometry_basic_queries():
    _seed()
    td = geometry.TimeDomain(0.0, 1.0, time_step=0.25)
    geom = geometry.Rectangle((0.0, 0.0), (1.0, 1.0))
    tx = geometry.TimeXGeometry(td, geom)

    assert tx.dim_keys == ("t", "x", "y")

    pts = np.array(
        [[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.5]], dtype="float32"
    )
    np.testing.assert_array_equal(tx.on_initial(pts), [True, False, False])
    np.testing.assert_array_equal(tx.on_boundary(pts), [False, True, False])

    normals = tx.boundary_normal(np.array([[0.0, 0.0, 0.5]], dtype="float32"))
    assert normals.shape == (1, 3)


def test_timexgeometry_uniform_points_with_time_step():
    td = geometry.TimeDomain(0.0, 1.0, time_step=0.25)
    geom = geometry.Rectangle((0.0, 0.0), (1.0, 1.0))
    tx = geometry.TimeXGeometry(td, geom)

    pts = tx.uniform_points(20)
    assert pts.shape == (20, 3)


def test_timexgeometry_uniform_points_without_time_step():
    td = geometry.TimeDomain(0.0, 1.0)
    geom = geometry.Rectangle((0.0, 0.0), (1.0, 1.0))
    tx = geometry.TimeXGeometry(td, geom)

    pts = tx.uniform_points(50)
    assert pts.shape[1] == 3
    assert len(pts) <= 50


def test_timexgeometry_uniform_points_with_timestamps():
    td = geometry.TimeDomain(0.0, 1.0, timestamps=(0.0, 0.25, 0.5, 1.0))
    geom = geometry.Rectangle((0.0, 0.0), (1.0, 1.0))
    tx = geometry.TimeXGeometry(td, geom)

    pts = tx.uniform_points(12)
    assert pts.shape == (12, 3)


def test_timedomain_sdf_module_requires_warp():
    """`sdf.signed_distance_field` must fail clearly when warp is absent."""
    import importlib.util

    from ppsci.geometry import sdf as sdf_module

    if importlib.util.find_spec("warp") is not None:
        pytest.skip("warp is installed; the guard branch is unreachable")
    with pytest.raises(ModuleNotFoundError, match="warp"):
        sdf_module.signed_distance_field(
            [(0.0, 0.0, 0.0)], np.array([0]), [(0.0, 0.0, 0.0)]
        )


# --------------------------------------------------------------------------- #
# TimeXGeometry: sampling variants
# --------------------------------------------------------------------------- #
def _time_geoms():
    td = geometry.TimeDomain(0.0, 1.0)
    td_step = geometry.TimeDomain(0.0, 1.0, time_step=0.25)
    td_stamps = geometry.TimeDomain(0.0, 1.0, timestamps=(0.0, 0.5, 1.0))
    rect = geometry.Rectangle((0.0, 0.0), (1.0, 1.0))
    return {
        "plain": geometry.TimeXGeometry(td, rect),
        "step": geometry.TimeXGeometry(td_step, rect),
        "stamps": geometry.TimeXGeometry(td_stamps, rect),
    }


def test_timex_random_points_requires_time_step_or_timestamps():
    td = geometry.TimeDomain(0.0, 1.0)
    tx = geometry.TimeXGeometry(td, geometry.Rectangle((0.0, 0.0), (1.0, 1.0)))
    with pytest.raises(ValueError, match="Either time_step or timestamps"):
        tx.random_points(16)


def test_timex_random_points_with_time_step():
    _seed()
    tx = _time_geoms()["step"]
    pts = tx.random_points(24)
    assert pts.shape[1] == 3


def test_timex_random_points_interval_and_cuboid_geoms():
    _seed()
    td = geometry.TimeDomain(0.0, 1.0, time_step=0.2)
    for geom in (
        geometry.Interval(0.0, 1.0),
        geometry.Cuboid((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
    ):
        tx = geometry.TimeXGeometry(td, geom)
        pts = tx.random_points(12)
        assert pts.shape[1] == 1 + geom.ndim


def test_timex_uniform_boundary_points():
    _seed()
    tx = _time_geoms()["step"]
    pts = tx.uniform_boundary_points(20)
    assert pts.shape[1] == 3


def test_timex_random_boundary_points_with_timestamps():
    _seed()
    tx = _time_geoms()["stamps"]
    pts = tx.random_boundary_points(20)
    assert pts.shape[1] == 3


def test_timex_random_boundary_points_with_time_step():
    _seed()
    tx = _time_geoms()["step"]
    pts = tx.random_boundary_points(20)
    assert pts.shape[1] == 3


def test_timex_initial_points():
    _seed()
    tx = _time_geoms()["plain"]
    uniform = tx.uniform_initial_points(12)
    assert uniform.shape == (12, 3)
    np.testing.assert_allclose(uniform[:, 0], 0.0)

    random_pts = tx.random_initial_points(12)
    assert random_pts.shape == (12, 3)
    np.testing.assert_allclose(random_pts[:, 0], 0.0)


def test_timex_periodic_point():
    tx = _time_geoms()["plain"]
    periodic = tx.periodic_point(
        {
            "t": np.array([[0.5]], dtype="float32"),
            "x": np.array([[0.0]], dtype="float32"),
            "y": np.array([[0.5]], dtype="float32"),
        },
        1,
    )
    assert "t" in periodic
    assert periodic["t"].shape == (1, 1)


def test_timex_sample_initial_interior_with_criteria_and_sdf():
    _seed()
    tx = _time_geoms()["plain"]
    # `criteria` keeps x >= 0.5; the rectangle exposes an sdf_func
    sampled = tx.sample_initial_interior(
        12, criteria=lambda t, x, y: (x >= 0.5).ravel()
    )
    assert set(sampled) >= {"t", "x", "y", "sdf"}
    assert sampled["sdf"].shape == (12, 1)
    assert np.all(sampled["x"] >= 0.5)

    # evenly=True takes the uniform-initial-points branch
    even = tx.sample_initial_interior(8, evenly=True)
    assert even["t"].shape == (8, 1)


def test_timex_sample_initial_interior_unsatisfiable_raises():
    tx = _time_geoms()["plain"]
    # NOTE: criteria must return a boolean mask; a float mask would be used as
    # an index and raise IndexError before the retry limit is reached.
    with pytest.raises(ValueError, match="Sample initial interior points failed"):
        tx.sample_initial_interior(
            4, criteria=lambda t, x, y: np.zeros(x.shape, dtype=bool).ravel()
        )


def test_timex_str():
    tx = _time_geoms()["plain"]
    text = str(tx)
    assert "TimeXGeometry" in text
    assert "dim_keys" in text


def test_sampler_validation_qmc_skip_and_lhs_maximin():
    for method in ("pseudo", "LHS", "Halton", "Hammersley", "Sobol"):
        assert sampler.sample(0, 3, method).shape == (0, 3)

    with pytest.raises(ValueError):
        sampler.sample(-1, 2, "pseudo")
    with pytest.raises(ValueError):
        sampler.quasirandom(4, 2, "pseudo")
    with pytest.raises(ValueError, match="at most 40"):
        sampler.sample(4, 41, "Sobol")

    # Sobol skips [0.5, ...] in 1D..3D (prevents Hypersphere origin collapse).
    for d in (1, 2, 3):
        s = sampler.sample(8, d, "Sobol")
        assert not np.any(np.all(np.isclose(s, 0.5), axis=1))

    # Halton skip produces exact non-repeating continuation of full sequence.
    full = sampler.sample(20, 3, "Halton")
    np.testing.assert_array_equal(full[:10], sampler.sample(10, 3, "Halton", skip=0))
    np.testing.assert_array_equal(full[10:], sampler.sample(10, 3, "Halton", skip=10))

    # LHS maximin works at n=1 and above the chunked/cKDTree thresholds in low & high dim.
    _seed(0)
    assert sampler.sample(1, 3, "LHS").shape == (1, 3)
    s300 = sampler.sample(300, 3, "LHS")
    assert s300.shape == (300, 3) and np.all((s300 >= 0.0) & (s300 <= 1.0))
    s260_hd = sampler.sample(260, 12, "LHS")
    assert s260_hd.shape == (260, 12) and np.all((s260_hd >= 0.0) & (s260_hd <= 1.0))


def test_cuboid_sphere_hypercube_and_hypersphere_precision():
    cube = geometry.Cuboid((0, 0, 0), (1, 1, 1))
    sdf = cube.sdf_func(np.array([[2.0, 2.0, 0.5], [2.0, 2.0, 2.0]], dtype="float32"))
    np.testing.assert_allclose(sdf.ravel(), [np.sqrt(2.0), np.sqrt(3.0)], atol=1e-5)

    # Cuboid uniform_boundary_points is deterministic.
    _seed(0)
    g1 = cube.uniform_boundary_points(50)
    _seed(999)
    g2 = cube.uniform_boundary_points(50)
    np.testing.assert_array_equal(g1, g2)

    # Cuboid thin-face boundary sampling is area-proportional.
    thin = geometry.Cuboid((0, 0, 0), (10, 10, 0.01))
    _seed(0)
    pts = thin.random_boundary_points(10000)
    thin_frac = float(np.mean((pts[:, 2] > 0.0) & (pts[:, 2] < 0.01)))
    assert thin_frac == pytest.approx(0.002, abs=0.003)

    # Sphere uniform_boundary_points preserves float32 dtype at n >= 65536.
    sp = geometry.Sphere((0, 0, 0), 1.0)
    sp_pts = sp.uniform_boundary_points(65536)
    assert sp_pts.dtype == np.float32
    assert np.isfinite(sp_pts).all()

    # Hypercube empty-bounds validation, 4D face-area weighting, 25D O(n*D) uniform_points, NaN deriv.
    with pytest.raises(ValueError, match="must not be empty"):
        geometry.Hypercube((), ())

    hc = geometry.Hypercube((0, 0, 0, 0), (100, 1, 1, 1))
    _seed(0)
    hpts = hc.random_boundary_points(20000)
    x0_face_frac = float(np.mean((hpts[:, 0] == 0.0) | (hpts[:, 0] == 100.0)))
    assert x0_face_frac == pytest.approx(1.0 / 301.0, abs=0.004)
    assert np.isnan(hc.sdf_derivatives(np.array([[np.nan, 0.5, 0.5, 0.5]]))).all()

    hc25 = geometry.Hypercube((0.0,) * 25, (0.01,) * 25)
    assert hc25.uniform_points(10).shape == (10, 25)

    # Hypersphere: QMC boundary stays on unit sphere, center normal is zero, n=0 works.
    for d in (1, 2, 3):
        hs = geometry.Hypersphere((0.0,) * d, 1.0)
        for m in ("Sobol", "Halton", "Hammersley"):
            bp = hs.random_boundary_points(16, m)
            np.testing.assert_allclose(np.linalg.norm(bp, axis=1), 1.0, atol=1e-5)
        np.testing.assert_allclose(
            hs.boundary_normal(np.zeros((1, d))), np.zeros((1, d))
        )
        assert hs.random_points(0).shape == (0, d)


def test_timedomain_tiny_step_and_timex_timestamp_consistency():
    # Capped tol_end preserves all steps when dt is tiny relative to t0/t1.
    td_tiny = geometry.TimeDomain(1e6, 1e6 + 1e-4, time_step=1e-5)
    assert td_tiny.num_timestamps == 10

    # No late-timestamp truncation and balanced spatial cycling when nt > n / 2.
    td = geometry.TimeDomain(0.0, 1.0, time_step=0.001)
    rect = geometry.Rectangle((0.0, 0.0), (1.0, 1.0))
    tx = geometry.TimeXGeometry(td, rect)
    assert tx.bbox is not None and tx.diam > 0.0
    assert tx.is_inside(np.array([[0.5, 0.5, 0.5]], dtype="float32"))[0]
    assert not tx.on_boundary(np.array([[999.0, 0.0, 0.5]], dtype="float32"))[0]
    assert not tx.on_initial(np.array([[0.0, 999.0, 0.5]], dtype="float32"))[0]

    _seed(0)
    pts = tx.random_points(1000)
    assert float(pts[:, 0].max()) > 0.99
    assert len(np.unique(pts[:, 0])) == 999
    _, spatial_counts = np.unique(pts[:, 1:], axis=0, return_counts=True)
    assert int(spatial_counts.max()) <= 501 and int(spatial_counts.min()) >= 499

    # Balanced boundary endpoints across time on 1D Interval.
    tx_iv = geometry.TimeXGeometry(
        geometry.TimeDomain(0.0, 1.0, time_step=0.1), geometry.Interval(0.0, 1.0)
    )
    ub_iv = tx_iv.uniform_boundary_points(10)
    assert 4 <= int(np.sum(ub_iv[:, 1] == 0.0)) <= 6

    # Unified timestamps across sampling methods.
    td_step = geometry.TimeDomain(0.0, 1.0, time_step=0.3)
    tx_step = geometry.TimeXGeometry(td_step, rect)
    expected_t = td_step.timestamps[1:]
    np.testing.assert_allclose(np.unique(tx_step.random_points(30)[:, 0]), expected_t)
    np.testing.assert_allclose(
        np.unique(tx_step.random_boundary_points(30)[:, 0]), expected_t
    )
    np.testing.assert_allclose(
        np.unique(tx_step.uniform_boundary_points(30)[:, 0]), expected_t
    )

    # uniform_points(boundary=False) on plain TimeDomain(0, 1) succeeds.
    tx_plain = geometry.TimeXGeometry(geometry.TimeDomain(0.0, 1.0), rect)
    assert tx_plain.uniform_points(20, boundary=False).shape == (20, 3)


def test_timex_qmc_criteria_extreme_aspect_and_sdfmesh():
    rect = geometry.Rectangle((0.0, 0.0), (1.0, 1.0))
    tx = geometry.TimeXGeometry(geometry.TimeDomain(0.0, 1.0, time_step=0.25), rect)

    # Time-dependent criteria and QMC advancement without duplicate tiling.
    out_t = tx.sample_interior(12, criteria=lambda t, x, y: t > 0.5)
    assert np.all(out_t["t"] > 0.5)

    out_qmc = tx.sample_interior(20, random="Halton", criteria=lambda t, x, y: x > 0.5)
    assert len(np.unique(np.hstack([out_qmc["t"], out_qmc["x"], out_qmc["y"]]), axis=0)) == 20

    out_init = tx.sample_initial_interior(
        20, random="Halton", criteria=lambda t, x, y: x > 0.5
    )
    assert len(np.unique(np.hstack([out_init["t"], out_init["x"], out_init["y"]]), axis=0)) == 20

    out_rare = tx.sample_interior(10, random="Halton", criteria=lambda t, x, y: x > 0.8)
    assert out_rare["x"].shape == (10, 1) and np.all(out_rare["x"] > 0.8)

    # Extreme aspect ratio and high-dimensional large scale clamp nx without OOM or overflow.
    tx_ext = geometry.TimeXGeometry(
        geometry.TimeDomain(0.0, 1e-8), geometry.Rectangle((0.0, 0.0), (1e6, 1e6))
    )
    assert tx_ext.uniform_points(10).shape == (10, 3)
    assert tx_ext.uniform_boundary_points(10).shape == (10, 3)

    tx_hd = geometry.TimeXGeometry(
        geometry.TimeDomain(0.0, 1.0), geometry.Hypercube((0.0,) * 20, (1e20,) * 20)
    )
    assert tx_hd.uniform_points(10).shape == (10, 21)

    # TimeXGeometry wrapping SDFMesh handles large-scale sdf_derivatives & criteria boundary.
    pytest.importorskip("warp")
    from ppsci.geometry import mesh as mesh_module

    def _box_vecs(lo, hi):
        x0, y0, z0 = lo
        x1, y1, z1 = hi
        verts = np.array(
            [
                [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
            ],
            dtype=np.float64,
        )
        faces = np.array(
            [
                [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
                [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
                [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
            ],
            dtype=np.int32,
        )
        return verts[faces]

    big_cube = mesh_module.SDFMesh(_box_vecs((0, 0, 0), (4000, 4000, 4000)))
    tx_big = geometry.TimeXGeometry(
        geometry.TimeDomain(0.0, 1.0, time_step=0.5), big_cube
    )
    grad = tx_big.sdf_derivatives(
        np.array([[0.5, 1500.0, 2000.0, 2000.0]], dtype="float32")
    )
    np.testing.assert_allclose(grad, [[0.0, -1.0, 0.0, 0.0]], atol=1e-4)

    unit_cube = mesh_module.SDFMesh(_box_vecs((0, 0, 0), (1, 1, 1)))
    tx_unit = geometry.TimeXGeometry(
        geometry.TimeDomain(0.0, 1.0, time_step=0.5), unit_cube
    )
    assert tx_unit.sample_interior(16)["sdf"].shape == (16, 1)
    assert tx_unit.sample_initial_interior(16)["sdf"].shape == (16, 1)
    b_top = tx_unit.sample_boundary(400, criteria=lambda t, x, y, z: np.isclose(z, 1.0))
    assert float(b_top["area"].sum()) == pytest.approx(1.0, rel=0.15)


def test_timex_uniform_points_and_evenly_interior_with_mesh():
    pymesh = pytest.importorskip("pymesh")
    _seed(0)
    box_mesh = geometry.Mesh(pymesh.generate_box_mesh([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]))

    for td in (
        geometry.TimeDomain(0.0, 1.0),
        geometry.TimeDomain(0.0, 1.0, time_step=0.25),
    ):
        tx = geometry.TimeXGeometry(td, box_mesh)
        pts = tx.uniform_points(16)
        assert pts.shape == (16, 4)
        assert tx.is_inside(pts).all()

        pts_nobnd = tx.uniform_points(16, boundary=False)
        assert pts_nobnd.shape == (16, 4)
        assert tx.is_inside(pts_nobnd).all()

        sampled = tx.sample_interior(16, evenly=True)
        assert set(sampled) >= {"t", "x", "y", "z", "sdf"}
        for key in ("t", "x", "y", "z", "sdf"):
            assert sampled[key].shape == (16, 1)


def test_timex_boundary_normal_and_csg_union_seam():
    td = geometry.TimeDomain(0.0, 1.0, time_step=0.25)
    rect1 = geometry.Rectangle((0.0, 0.0), (1.0, 1.0))
    rect2 = geometry.Rectangle((1.0, 0.0), (2.0, 1.0))
    tx1 = geometry.TimeXGeometry(td, rect1)
    tx2 = geometry.TimeXGeometry(td, rect2)

    # Non-zero t inside [t0, t1] returns 0.0 in column 0 and unit spatial normal,
    # preserving spatial normal.dtype even when query coordinates have a different dtype.
    pts_in = np.array(
        [[0.5, 0.0, 0.5], [0.5, 1.0, 0.5], [1.0, 0.5, 0.0]], dtype="float64"
    )
    expected_in = np.array(
        [[0.0, -1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]], dtype="float32"
    )
    prev_dtype = paddle.get_default_dtype()
    try:
        paddle.set_default_dtype("float32")
        normals32 = tx1.boundary_normal(pts_in)
        assert normals32.dtype == rect1.boundary_normal(pts_in[:, 1:]).dtype
        assert normals32.dtype == np.float32
        np.testing.assert_allclose(normals32, expected_in, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(
            np.linalg.norm(normals32, axis=1),
            np.ones(3, dtype="float32"),
            rtol=0.0,
            atol=0.0,
        )

        paddle.set_default_dtype("float64")
        pts_in32 = pts_in.astype("float32")
        normals64 = tx1.boundary_normal(pts_in32)
        assert normals64.dtype == rect1.boundary_normal(pts_in32[:, 1:]).dtype
        assert normals64.dtype == np.float64
        np.testing.assert_allclose(
            normals64, expected_in.astype("float64"), rtol=0.0, atol=0.0
        )
    finally:
        paddle.set_default_dtype(prev_dtype)

    # Points with t outside [t0, t1] return all zeros.
    pts_out = np.array([[-0.25, 0.0, 0.5], [1.5, 1.0, 0.5]], dtype="float32")
    normals_out = tx1.boundary_normal(pts_out)
    np.testing.assert_allclose(
        normals_out, np.zeros((2, 3), dtype="float32"), rtol=0.0, atol=0.0
    )

    # Empty input returns shape (0, self.ndim).
    empty_normals = tx1.boundary_normal(np.empty((0, 3), dtype="float32"))
    assert empty_normals.shape == (0, tx1.ndim)
    assert empty_normals.dtype == np.dtype(paddle.get_default_dtype())

    # CSG union of adjacent TimeXGeometry instances excludes shared internal seam at t != 0.
    union = tx1 | tx2
    seam_pts = np.array([[0.25, 1.0, 0.5], [0.75, 1.0, 0.25]], dtype="float32")
    np.testing.assert_array_equal(union.on_boundary(seam_pts), [False, False])
    np.testing.assert_array_equal(union.is_inside(seam_pts), [True, True])

    outer_pts = np.array([[0.5, 0.0, 0.5], [0.5, 2.0, 0.5]], dtype="float32")
    np.testing.assert_array_equal(union.on_boundary(outer_pts), [True, True])
    np.testing.assert_allclose(
        union.boundary_normal(outer_pts),
        np.array([[0.0, -1.0, 0.0], [0.0, 1.0, 0.0]], dtype="float32"),
        rtol=0.0,
        atol=0.0,
    )


def test_timex_sdf_pickle_no_cycle_and_pointcloud_hasattr():
    td = geometry.TimeDomain(0.0, 1.0, time_step=0.25)
    rect = geometry.Rectangle((0.0, 0.0), (1.0, 1.0))
    pts = np.array([[0.25, 0.5, 0.5], [0.5, 2.0, 0.5]], dtype="float32")

    tx = geometry.TimeXGeometry(td, rect)
    expected = tx.sdf_func(pts)
    loaded = pickle.loads(pickle.dumps(tx))
    np.testing.assert_allclose(loaded.sdf_func(pts), expected, rtol=0.0, atol=0.0)

    pc = geometry.PointCloud(
        {"x": np.array([[0.0], [1.0]], dtype="float32")},
        ("x",),
    )
    assert hasattr(geometry.TimeXGeometry(td, pc), "sdf_func") is False

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        tx_cycle = geometry.TimeXGeometry(td, rect)
        _ = tx_cycle.sdf_func(pts)
        ref = weakref.ref(tx_cycle)
        del tx_cycle
        assert ref() is None
    finally:
        if was_enabled:
            gc.enable()


def test_sampler_sobol_exact_skip_discrepancy_and_no_warnings():
    # Standard unscrambled Sobol points (skipping [0, ...] and [0.5, ...]) for d=1 and d=2.
    expected_d1 = np.array([[0.75], [0.25], [0.375], [0.875]], dtype="float32")
    expected_d2 = np.array(
        [[0.75, 0.25], [0.25, 0.75], [0.375, 0.375], [0.875, 0.875]], dtype="float32"
    )
    np.testing.assert_allclose(
        sampler.sample(4, 1, "Sobol"), expected_d1, rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        sampler.sample(4, 2, "Sobol"), expected_d2, rtol=0.0, atol=0.0
    )

    # skip > 0 (including NumPy integer skip) matches generating (n + skip) and slicing [skip:] bit-exact.
    for d in (1, 2, 3, 5):
        full = sampler.sample(17, d, "Sobol")
        for skip_val in (7, np.int64(7)):
            skipped = sampler.sample(10, d, "Sobol", skip=skip_val)
            np.testing.assert_allclose(skipped, full[7:], rtol=0.0, atol=0.0)

    # Low discrepancy, strictly in (0, 1), never [0.5, ...], and zero UserWarnings.
    # Centered L2 discrepancy for 256 unscrambled Sobol points is ~5.5e-5 (d=3) and
    # ~2.9e-4 (d=5), compared to >4e-3 for pseudorandom draws.
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        for d, max_disc in ((3, 1e-4), (5, 5e-4)):
            # Also exercise a non-power-of-2 sample count to ensure no balance warning.
            _ = sampler.sample(10, d, "Sobol")
            pts = sampler.sample(256, d, "Sobol")
            assert np.all((pts > 0.0) & (pts < 1.0))
            assert not np.any(np.all(pts == 0.5, axis=1))
            assert qmc.discrepancy(pts) < max_disc


def test_hypercube_uniform_points_and_high_aspect_ratio_no_oom():
    def _ref_uniform_points(hc, n, boundary):
        out_dtype = paddle.get_default_dtype()
        dx = float(np.exp(np.mean(np.log(hc._side64)) - np.log(float(n)) / hc.ndim))
        xi = [
            (
                np.linspace(hc._xmin64[i], hc._xmax64[i], num=ni, dtype=out_dtype)
                if boundary
                else np.linspace(
                    hc._xmin64[i],
                    hc._xmax64[i],
                    num=ni + 1,
                    endpoint=False,
                    dtype=out_dtype,
                )[1:]
            )
            for i in range(hc.ndim)
            for ni in (max(1, int(np.ceil(hc._side64[i] / dx))),)
        ]
        shape = tuple(len(ax) for ax in xi)
        total = math.prod(shape)
        if total <= n:
            return (
                np.stack(np.meshgrid(*xi, indexing="ij"), axis=-1)
                .reshape(-1, hc.ndim)
                .astype(out_dtype, copy=False)
            )
        out = np.empty((n, hc.ndim), dtype=out_dtype)
        if total < (1 << 53):
            flat_idx = np.linspace(0, total - 1, n, dtype=np.int64)
            coords = np.unravel_index(flat_idx, shape)
            for axis_i, (ax, c_idx) in enumerate(zip(xi, coords)):
                out[:, axis_i] = ax[c_idx]
        else:
            denom = max(n - 1, 1)
            for row_i in range(n):
                rem = (row_i * (total - 1)) // denom
                for axis_i in range(hc.ndim - 1, -1, -1):
                    rem, c_i = divmod(rem, shape[axis_i])
                    out[row_i, axis_i] = xi[axis_i][c_i]
        return out

    cases = [
        ((-0.3, -1.7), (2.7, 0.4), 1),
        ((-0.3, -1.7), (2.7, 0.4), 17),
        ((0.0, 0.0), (100.0, 0.01), 15),
        ((-3.1, 0.2, 5.5), (4.9, 1.3, 19.7), 50),
        ((0.0,) * 60, (1.0,) * 60, 12),
        ((-0.7,) * 60, (1.3,) * 60, 12),
    ]
    prev_dtype = paddle.get_default_dtype()
    try:
        for dt in ("float32", "float64"):
            paddle.set_default_dtype(dt)
            for lo, hi, n in cases:
                hc = geometry.Hypercube(lo, hi)
                for bnd in (True, False):
                    ref = _ref_uniform_points(hc, n, bnd)
                    got = hc.uniform_points(n, boundary=bnd)
                    assert got.dtype == ref.dtype
                    if dt == "float32":
                        np.testing.assert_allclose(got, ref, rtol=0.0, atol=0.0)
                    else:
                        # (y / div) * delta + start vs np.linspace's y * (delta / div) + start
                        # can differ by a few ULPs in float64 due to operation order.
                        np.testing.assert_allclose(got, ref, rtol=1e-15, atol=1e-15)

        # Extreme aspect ratios (1e10:1e-6 and 1e20:1e-20) stay O(n * D) memory with no OOM.
        paddle.set_default_dtype("float64")
        rect_huge = geometry.Rectangle((0.0, 0.0), (1e10, 1e-6))
        for bnd in (True, False):
            tracemalloc.start()
            try:
                pts = rect_huge.uniform_points(100, boundary=bnd)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            assert pts.shape == (100, 2)
            assert np.all(np.isfinite(pts))
            assert peak < 5 * 1024 * 1024
            if bnd:
                np.testing.assert_allclose(pts[0], [0.0, 0.0], rtol=0.0, atol=0.0)
                np.testing.assert_allclose(pts[-1], [1e10, 0.0], rtol=0.0, atol=0.0)
            else:
                np.testing.assert_allclose(pts[:, 1], 5e-7, rtol=0.0, atol=0.0)

        rect_ultra = geometry.Rectangle((0.0, 0.0), (1e20, 1e-20))
        pts_u = rect_ultra.uniform_points(100, boundary=True)
        assert pts_u.shape == (100, 2)
        assert np.all(np.isfinite(pts_u))
        assert np.all(np.diff(pts_u[:, 0]) > 0.0)
        np.testing.assert_allclose(pts_u[0], [0.0, 0.0], rtol=0.0, atol=0.0)
        np.testing.assert_allclose(pts_u[-1], [1e20, 0.0], rtol=0.0, atol=0.0)
    finally:
        paddle.set_default_dtype(prev_dtype)
