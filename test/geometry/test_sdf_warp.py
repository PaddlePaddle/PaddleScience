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

"""Tests for `ppsci.geometry.sdf` and `SDFMesh` (requires warp)."""

import typing

import numpy as np
import pytest
from typing_extensions import Literal
from typing_extensions import get_overloads

wp = pytest.importorskip("warp")
wp.init()

from ppsci.geometry import sdf as sdf_module  # noqa: E402

# unit cube: 8 vertices, 12 triangles
_CUBE_VERTICES = [
    (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 0.0),
    (0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (0.0, 1.0, 1.0), (1.0, 1.0, 1.0),
]
# NOTE: winding must be consistent and outward-facing, otherwise warp's
# `sign_normal` query flips the sign of exterior points.
_CUBE_INDICES = np.array(
    [0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 4, 1, 5, 4,
     2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5],
    dtype="int32",
)


def test_signed_distance_field_sign_and_magnitude():
    sdf = sdf_module.signed_distance_field(
        _CUBE_VERTICES,
        _CUBE_INDICES,
        [(0.5, 0.5, 0.5), (2.0, 0.5, 0.5)],
    ).numpy().ravel()
    # interior point is at signed distance -0.5, exterior +1.0
    assert sdf[0] == pytest.approx(-0.5, abs=1e-4)
    assert sdf[1] == pytest.approx(1.0, abs=1e-4)


def test_signed_distance_field_optional_outputs():
    sdf, hit_points = sdf_module.signed_distance_field(
        _CUBE_VERTICES,
        _CUBE_INDICES,
        [(0.5, 0.5, 0.5)],
        include_hit_points=True,
    )
    assert sdf.numpy().shape == (1,)
    assert hit_points.numpy().shape == (1, 3)

    sdf, hit_ids = sdf_module.signed_distance_field(
        _CUBE_VERTICES,
        _CUBE_INDICES,
        [(0.5, 0.5, 0.5)],
        include_hit_points_id=True,
    )
    assert hit_ids.numpy().shape == (1,)

    triple = sdf_module.signed_distance_field(
        _CUBE_VERTICES,
        _CUBE_INDICES,
        [(0.5, 0.5, 0.5)],
        include_hit_points=True,
        include_hit_points_id=True,
    )
    assert len(triple) == 3


def test_sdf_requires_warp(monkeypatch):
    """When warp is unavailable the function must raise a clear error."""
    import importlib.util as iu

    real_find_spec = iu.find_spec
    monkeypatch.setattr(
        iu, "find_spec", lambda name, *a, **k: None if name == "warp" else real_find_spec(name, *a, **k)
    )
    # re-check against the module's own lookup
    monkeypatch.setattr(sdf_module.importlib.util, "find_spec", iu.find_spec)
    with pytest.raises(ModuleNotFoundError, match="warp"):
        sdf_module.signed_distance_field(_CUBE_VERTICES, _CUBE_INDICES, [(0.5, 0.5, 0.5)])


def test_sdfmesh_from_warp_sdf():
    """SDFMesh pairs triangle geometry with the warp SDF evaluator."""
    from ppsci.geometry import mesh

    vertices = np.asarray(_CUBE_VERTICES, dtype="float32")
    indices = _CUBE_INDICES.reshape(-1, 3)
    vectors = vertices[indices]

    def _sdf(points, compute_sdf_derivatives=False):
        out = sdf_module.signed_distance_field(
            _CUBE_VERTICES, _CUBE_INDICES, [tuple(p) for p in np.asarray(points)]
        )
        return out.numpy().reshape(-1, 1)

    sdf_mesh = mesh.SDFMesh(vectors, np.zeros((len(indices), 3), "float32"), _sdf)
    assert sdf_mesh.ndim == 3

    pts = np.array([[0.5, 0.5, 0.5], [2.0, 0.5, 0.5]], dtype="float32")
    values = sdf_mesh.sdf_func(pts)
    assert values.shape == (2, 1)
    assert values[0, 0] < 0 < values[1, 0]

    inside = sdf_mesh.is_inside(pts)
    np.testing.assert_array_equal(np.asarray(inside).ravel(), [True, False])


def test_signed_distance_field_validation_and_miss_returns_nan():
    """Empty/invalid meshes must raise ValueError; max_dist misses return NaN and -1."""
    with pytest.raises(ValueError, match="mesh_vertices"):
        sdf_module.signed_distance_field([], np.array([], dtype="int32"), [(0.5, 0.5, 0.5)])

    with pytest.raises(ValueError, match="mesh_indices"):
        sdf_module.signed_distance_field(
            _CUBE_VERTICES, np.array([0, 1], dtype="int32"), [(0.5, 0.5, 0.5)]
        )

    with pytest.raises(ValueError, match="out-of-range"):
        sdf_module.signed_distance_field(
            _CUBE_VERTICES, np.array([0, 1, 99], dtype="int32"), [(0.5, 0.5, 0.5)]
        )

    # Empty query batch returns empty arrays cleanly.
    empty_sdf, empty_hits, empty_ids = sdf_module.signed_distance_field(
        _CUBE_VERTICES,
        _CUBE_INDICES,
        np.empty((0, 3), dtype="float32"),
        include_hit_points=True,
        include_hit_points_id=True,
    )
    assert empty_sdf.numpy().shape == (0,)
    assert empty_hits.numpy().shape == (0, 3)
    assert empty_ids.numpy().shape == (0,)

    # Invalid empty shape (0, 2) must be rejected.
    with pytest.raises(ValueError, match="input_points"):
        sdf_module.signed_distance_field(
            _CUBE_VERTICES, _CUBE_INDICES, np.empty((0, 2), dtype="float32")
        )

    # Miss beyond max_dist must return NaN and face id -1, never silent 0.0.
    for use_wn in (False, True):
        sdf, hits, hit_ids = sdf_module.signed_distance_field(
            _CUBE_VERTICES,
            _CUBE_INDICES,
            [(5.0, 5.0, 5.0)],
            max_dist=0.1,
            include_hit_points=True,
            include_hit_points_id=True,
            use_sign_winding_number=use_wn,
        )
        assert np.isnan(sdf.numpy()[0])
        assert np.all(np.isnan(hits.numpy()[0]))
        assert int(hit_ids.numpy()[0]) == -1


def _analytic_unit_cube_sdf(pts: np.ndarray) -> np.ndarray:
    q = np.abs(pts - 0.5) - 0.5
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
    inside = np.minimum(np.max(q, axis=-1), 0.0)
    return outside + inside


def test_warp_mesh_sdf_winding_and_parallel_cpu():
    """Cached WarpMeshSDF matches analytical unit-cube SDF across parallel CPU chunks."""
    rng = np.random.default_rng(0)
    pts = rng.uniform(-0.5, 1.5, size=(6000, 3)).astype("float32")

    verts_mut = np.asarray(_CUBE_VERTICES, dtype="float32").copy()
    idx_mut = _CUBE_INDICES.copy()
    cached = sdf_module.WarpMeshSDF(verts_mut, idx_mut, use_sign_winding_number=True)
    # Mutating caller arrays must not corrupt cached BVH geometry.
    verts_mut[:] = 999.0
    idx_mut[:] = 0

    sdf_cached, _, _ = cached.query(pts)
    sdf_exact = _analytic_unit_cube_sdf(pts.astype("float64"))
    np.testing.assert_allclose(sdf_cached, sdf_exact, atol=1e-5)

    # 10000:1 thin watertight plate: winding number stays exact where sign_normal flips.
    thin_verts = np.asarray(_CUBE_VERTICES, dtype="float32").copy()
    thin_verts[:, 2] *= 1e-4
    thin_sdf = sdf_module.WarpMeshSDF(
        thin_verts, _CUBE_INDICES, use_sign_winding_number=True
    )
    probe = np.array(
        [[0.5, 0.5, 5e-5], [0.5, 0.5, -0.01], [0.5, 0.5, 1.0], [0.5, 0.5, 10.0]],
        dtype="float32",
    )
    vals, _, _ = thin_sdf.query(probe)
    assert vals[0] < 0.0
    assert np.all(vals[1:] > 0.0)


def test_signed_distance_field_overloads_distinguish_literal_flags():
    overloads = get_overloads(sdf_module.signed_distance_field)
    assert len(overloads) == 5

    ns = vars(sdf_module)
    expected_specs = [
        (Literal[False], Literal[False], wp.array),
        (Literal[True], Literal[False], typing.Tuple[wp.array, wp.array]),
        (Literal[False], Literal[True], typing.Tuple[wp.array, wp.array]),
        (Literal[True], Literal[True], typing.Tuple[wp.array, wp.array, wp.array]),
        (
            bool,
            bool,
            typing.Union[
                wp.array,
                typing.Tuple[wp.array, wp.array],
                typing.Tuple[wp.array, wp.array, wp.array],
            ],
        ),
    ]
    actual_specs = [
        (
            hints["include_hit_points"],
            hints["include_hit_points_id"],
            hints["return"],
        )
        for fn in overloads
        for hints in (typing.get_type_hints(fn, globalns=ns),)
    ]
    assert set(actual_specs) == set(expected_specs)

    sdf_only = sdf_module.signed_distance_field(
        _CUBE_VERTICES,
        _CUBE_INDICES,
        [(0.5, 0.5, 0.5)],
        include_hit_points=False,
        include_hit_points_id=False,
    )
    assert isinstance(sdf_only, wp.array)
    assert sdf_only.numpy().shape == (1,)


if __name__ == "__main__":
    pytest.main()
