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

"""Regression tests for `make_sdf` (PR #1263).

`make_sdf` used to derive its normalisation from the *query* points' bounding
box. Two consequences are covered here:

1. A degenerate query box (one point, or a cluster of identical points) gives
   `max_dis == 0`, so the mesh and the query are divided by zero and every SDF
   value comes back NaN.
2. The same query point yields slightly different values depending on what
   else is in the batch, because the scaling factor changes with the batch's
   extent. Near a surface this can flip the sign of the reported distance.
"""

import numpy as np
import pytest

wp = pytest.importorskip("warp")
wp.init()

from ppsci.geometry import mesh as mesh_module  # noqa: E402

# unit cube with outward-facing winding
_VERTS = np.array(
    [
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0],
        [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0],
    ],
    dtype="float64",
)
_FACES = np.array(
    [0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 4, 1, 5, 4,
     2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5],
    dtype="int32",
).reshape(-1, 3)


@pytest.fixture(scope="module")
def sdf_func():
    return mesh_module.make_sdf(_VERTS[_FACES])


def test_single_point_query_is_finite(sdf_func):
    """A one-point query must not divide by zero.

    Before the fix the query box had zero extent, `max_dis` became 0 and the
    result was NaN for the interior point `(0.5, 0.5, 0.5)`.
    """
    value = np.asarray(sdf_func(np.array([[0.5, 0.5, 0.5]]))).ravel()
    assert value.shape == (1,)
    assert np.isfinite(value[0]), f"single-point SDF must be finite, got {value[0]}"
    assert value[0] == pytest.approx(-0.5, abs=1e-3)


def test_degenerate_query_cluster_is_finite(sdf_func):
    """Two identical points are equally degenerate and must stay finite."""
    pts = np.array([[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]])
    value = np.asarray(sdf_func(pts)).ravel()
    assert np.all(np.isfinite(value)), f"degenerate cluster gave {value}"
    np.testing.assert_allclose(value, [-0.5, -0.5], atol=1e-3)


def test_sdf_is_independent_of_batch_composition(sdf_func):
    """Packing the same points with far-away queries must not change results.

    Before the fix the batch extent set `max_dis`, so padding a batch changed
    every other point's value by a small amount (~1e-7 for this cube).
    """
    rng = np.random.default_rng(0)
    pts = rng.random((16, 3))

    reference = np.asarray(sdf_func(pts)).ravel()
    for pad in (0.5, 10.0, 1000.0):
        padded = np.vstack([pts, [[pad, pad, pad]]])
        got = np.asarray(sdf_func(padded)).ravel()[: len(pts)]
        np.testing.assert_allclose(
            got,
            reference,
            rtol=0.0,
            atol=1e-9,
            err_msg=f"batch padding {pad} changed the SDF of unrelated points",
        )


def test_sdf_sign_near_boundary_is_stable(sdf_func):
    """A point just inside the surface keeps its sign across batch layouts."""
    inside_near_face = np.array([[0.5, 0.5, 0.001]])
    alone = np.asarray(sdf_func(inside_near_face)).ravel()[0]

    rng = np.random.default_rng(1)
    wide = np.asarray(
        sdf_func(np.vstack([inside_near_face, rng.random((32, 3)) * 5 - 2]))
    ).ravel()[0]

    assert np.isfinite(alone) and np.isfinite(wide)
    # both evaluations refer to the same point, so their signs must agree
    assert np.sign(alone) == np.sign(wide)


def test_sdf_derivatives_return_unit_vectors(sdf_func):
    """Derivative output is the unit vector towards the nearest surface."""
    pts = np.array([[0.9, 0.5, 0.5], [0.5, 0.9, 0.5], [0.5, 0.5, 0.9]])
    values, grads = sdf_func(pts, compute_sdf_derivatives=True)

    values = np.asarray(values).reshape(-1)
    grads = np.asarray(grads)
    assert values.shape == (3,)
    assert grads.shape == (3, 3)
    np.testing.assert_allclose(np.linalg.norm(grads, axis=1), 1.0, atol=1e-5)
    # each point is closest to the +x/+y/+z face, so outward grad(sdf) points
    # along that positive axis towards the nearest face
    np.testing.assert_allclose(
        grads,
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        atol=1e-4,
    )


def test_sdf_derivatives_finite_for_single_point(sdf_func):
    """Derivatives must also survive a degenerate one-point query."""
    values, grads = sdf_func(
        np.array([[0.5, 0.5, 0.5]]), compute_sdf_derivatives=True
    )
    values = np.asarray(values).reshape(-1)
    grads = np.asarray(grads)
    assert np.isfinite(values).all()
    assert np.isfinite(grads).all()
    assert grads.shape == (1, 3)


if __name__ == "__main__":
    pytest.main()
