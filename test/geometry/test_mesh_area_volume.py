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

"""Accuracy tests for mesh triangle areas, boundary areas and interior volumes.

These lock in the behavior of `area_of_triangles`, `Mesh._approximate_area`,
`Mesh.sample_boundary` and `Mesh.sample_interior`:

* triangle areas are exact to float64 rounding, including thin/sliver triangles
  (no Heron epsilon inflation, no catastrophic cancellation);
* boundary area estimates are exact when every triangle is fully inside the
  `criteria` region (stratified per-triangle sampling, at least one sample per
  triangle), so tiny triangles are never silently dropped;
* `sample_boundary` with a `criteria` filter keeps the area-proportional
  composition of the kept surface (guards the truncation/shuffle fix);
* interior volume estimates converge to the true volume.

No external STL data is needed: meshes are generated in memory with `pymesh`.
"""

import numpy as np
import pytest

pymesh = pytest.importorskip("pymesh")

import paddle  # noqa: E402

from ppsci import geometry  # noqa: E402
from ppsci.geometry.mesh import area_of_triangles  # noqa: E402


def _unit_cube():
    return pymesh.generate_box_mesh([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])


# ---------------------------------------------------------------------------
# area_of_triangles
# ---------------------------------------------------------------------------
def test_triangle_area_exact_axis_aligned():
    v0 = np.array([[0.0, 0.0, 0.0]])
    v1 = np.array([[1.0, 0.0, 0.0]])
    v2 = np.array([[0.0, 1.0, 0.0]])
    np.testing.assert_allclose(area_of_triangles(v0, v1, v2), [0.5], rtol=0, atol=1e-15)


def test_triangle_area_sliver_robustness():
    # v0=(0,0,0), v1=(1,0,0), v2=(0.5, delta, 0): exact area is delta/2.
    # Any side-length-based formula (Heron/Qin/Kahan) loses all precision via
    # cancellation here; the cross product must stay accurate.
    for delta in (1e-2, 1e-4, 1e-6, 1e-8):
        v0 = np.array([[0.0, 0.0, 0.0]])
        v1 = np.array([[1.0, 0.0, 0.0]])
        v2 = np.array([[0.5, delta, 0.0]])
        area = area_of_triangles(v0, v1, v2)
        np.testing.assert_allclose(area, [0.5 * delta], rtol=1e-12, atol=0)


def test_triangle_area_translated_far_from_origin():
    # Large coordinate offset should not hurt the cross-product evaluation.
    offset = np.array([1e6, -1e6, 1e6])
    v0 = offset[None, :]
    v1 = offset + np.array([1e-3, 0.0, 0.0])
    v2 = offset + np.array([0.5e-3, 1e-3, 0.0])
    area = area_of_triangles(v0, v1, v2)
    np.testing.assert_allclose(area, [0.5e-6], rtol=1e-6, atol=0)


def test_triangle_area_matches_exact_sum_on_cube():
    cube = geometry.Mesh(_unit_cube())
    area = area_of_triangles(cube.v0, cube.v1, cube.v2)
    # 12 triangles, each 0.5
    assert area.sum() == pytest.approx(6.0, rel=1e-12)


def test_triangle_area_float32_input_is_supported():
    cube = geometry.Mesh(_unit_cube())
    v0 = cube.v0.astype("float32")
    v1 = cube.v1.astype("float32")
    v2 = cube.v2.astype("float32")
    area = area_of_triangles(v0, v1, v2)
    assert area.sum() == pytest.approx(6.0, rel=1e-5)


# ---------------------------------------------------------------------------
# Mesh._approximate_area
# ---------------------------------------------------------------------------
def test_boundary_area_unit_cube_exact():
    np.random.seed(0)
    cube = geometry.Mesh(_unit_cube())
    # every triangle is fully inside, so the stratified estimate is exact
    assert cube._approximate_area() == pytest.approx(6.0, rel=1e-9)


def test_boundary_area_with_criteria_half_cut():
    np.random.seed(0)
    cube = geometry.Mesh(_unit_cube())
    # x=0 face (area 1) plus half of each of the four x-normal side faces
    # x-normal faces have vertices at x in {0,1}, so each triangle's pass
    # fraction is 0.5 and the estimate is Monte Carlo in that fraction only.
    criteria = lambda x, y, z: x < 0.5  # noqa: E731
    est = cube._approximate_area(criteria=criteria)
    assert est == pytest.approx(3.0, rel=2e-2)

    np.random.seed(0)
    est_fine = cube._approximate_area(criteria=criteria, n_appr=100_000)
    assert est_fine == pytest.approx(3.0, rel=5e-3)


def test_boundary_area_tiny_triangles_not_dropped():
    # One large triangle (area 0.5) plus many tiny triangles (area 1e-6 each).
    # A purely area-proportional sample allocation would give the tiny
    # triangles zero points and silently drop their whole area.
    rng = np.random.default_rng(0)
    n_tiny = 10_000
    verts = [np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])]
    faces = [np.array([[0, 1, 2]])]
    for i in range(n_tiny):
        cx = 2.0 + rng.uniform(0.0, 1.0)
        cy = rng.uniform(0.0, 1.0)
        verts.append(
            np.array(
                [
                    [cx, cy, 0.0],
                    [cx + 2e-3, cy, 0.0],
                    [cx, cy + 1e-3, 0.0],
                ]
            )
        )
        base = 3 * (i + 1)
        faces.append(np.array([[base, base + 1, base + 2]]))
    mesh = pymesh.form_mesh(np.vstack(verts), np.vstack(faces))
    geo = geometry.Mesh(mesh)

    exact = area_of_triangles(geo.v0, geo.v1, geo.v2).sum()
    assert exact == pytest.approx(0.5 + n_tiny * 1e-6, rel=1e-9)

    np.random.seed(0)
    est = geo._approximate_area()
    assert est == pytest.approx(exact, rel=1e-6)


def test_boundary_area_icosphere_converges_to_sphere_area():
    # The estimate must equal the polyhedron's triangle-area sum exactly, and
    # the polyhedron itself approaches 4*pi as the tessellation is refined.
    sphere = pymesh.generate_icosphere(1.0, np.zeros(3), 4)
    geo = geometry.Mesh(sphere)
    exact = area_of_triangles(geo.v0, geo.v1, geo.v2).sum()

    np.random.seed(0)
    est = geo._approximate_area()
    assert est == pytest.approx(exact, rel=1e-9)
    # icosphere level 4 discretizes the unit sphere within ~0.2%
    assert exact == pytest.approx(4.0 * np.pi, rel=5e-3)


# ---------------------------------------------------------------------------
# Mesh.sample_boundary: area-proportional composition under a criteria filter
# ---------------------------------------------------------------------------
def test_sample_boundary_keeps_area_proportion_under_criteria():
    # Keep only the four faces with y in {0,1} or z in {0,1} (area 4/6 of the
    # cube). All kept faces have equal area, so the kept dataset must be split
    # ~25% per face. Regression: the last partial batch is truncated from the
    # sampler output, which used to be ordered by triangle index, biasing the
    # composition (two faces over-represented, two under-represented).
    cube = geometry.Mesh(_unit_cube())
    criteria = lambda x, y, z: (y <= 0.0) | (y >= 1.0) | (z <= 0.0) | (z >= 1.0)  # noqa: E731

    np.random.seed(42)
    n = 200_000
    data = cube.sample_boundary(n, criteria=criteria)
    normals = np.hstack([data["normal_x"], data["normal_y"], data["normal_z"]])
    assert normals.shape[0] == n

    # classify by the (axis-aligned) outward face normal
    face_id = np.argmax(np.abs(normals), axis=1) * 2 + (normals.sum(1) > 0)
    # only y-normal and z-normal faces survive the criteria
    kept = np.abs(normals[:, 0]) < 1e-6
    assert kept.mean() > 0.999
    fracs = np.bincount(face_id[kept], minlength=6) / kept.sum()
    for face in (2, 3, 4, 5):  # y-, y+, z-, z+
        assert fracs[face] == pytest.approx(0.25, abs=0.01)


def test_sample_boundary_matches_full_area_without_criteria():
    cube = geometry.Mesh(_unit_cube())
    np.random.seed(0)
    data = cube.sample_boundary(100_000)
    assert float(data["area"].sum()) == pytest.approx(6.0, rel=1e-6)
    # the sampler returns single-precision data (training inputs rely on it)
    assert data["x"].dtype == paddle.get_default_dtype()
    assert data["area"].dtype == paddle.get_default_dtype()
    # Output order must be shuffled across faces, not grouped by triangle index.
    prefix_normals = np.hstack(
        [data["normal_x"][:600], data["normal_y"][:600], data["normal_z"][:600]]
    )
    prefix_faces = np.argmax(np.abs(prefix_normals), axis=1) * 2 + (
        prefix_normals.sum(1) > 0
    )
    assert len(np.unique(prefix_faces)) == 6


def test_sample_boundary_interior_disk_criteria_and_unsatisfiable():
    # A small disk on the z=1 face excludes all vertices and centroids of both
    # top triangles, ensuring sample_boundary never drops valid triangles.
    cube = geometry.Mesh(_unit_cube())
    criteria = (
        lambda x, y, z: (z == 1.0) & (((x - 0.5) ** 2 + (y - 0.5) ** 2) < 0.04)  # noqa: E731
    )
    np.random.seed(0)
    data = cube.sample_boundary(4_000, criteria=criteria)
    pts = np.hstack([data["x"], data["y"], data["z"]])
    normals = np.hstack([data["normal_x"], data["normal_y"], data["normal_z"]])
    assert pts.shape == (4_000, 3)
    assert np.all(pts[:, 2] == 1.0)
    assert np.all((pts[:, 0] - 0.5) ** 2 + (pts[:, 1] - 0.5) ** 2 < 0.04)
    np.testing.assert_allclose(
        normals, np.broadcast_to([0.0, 0.0, 1.0], normals.shape), atol=1e-6
    )

    with pytest.raises(ValueError, match="Sample boundary points failed"):
        cube.sample_boundary(4, criteria=lambda x, y, z: x > 10.0)


def test_sample_boundary_curved_criteria_preserves_smooth_normals():
    # Keep ~25% of a unit icosphere (x > 0.5) so sample_boundary runs multiple
    # filtered batches plus final truncation, verifying deferred barycentric
    # normal interpolation stays aligned with sampled points.
    sphere = geometry.Mesh(pymesh.generate_icosphere(1.0, np.zeros(3), 3))
    np.random.seed(0)
    data = sphere.sample_boundary(10_000, criteria=lambda x, y, z: x > 0.5)
    pts = np.hstack([data["x"], data["y"], data["z"]]).astype(np.float64)
    normals = np.hstack([data["normal_x"], data["normal_y"], data["normal_z"]]).astype(
        np.float64
    )
    assert pts.shape == (10_000, 3)
    assert np.all(pts[:, 0] > 0.5)
    radial = pts / np.linalg.norm(pts, axis=-1, keepdims=True)
    cos = np.clip(np.sum(normals * radial, axis=-1), -1.0, 1.0)
    angle_deg = np.degrees(np.arccos(cos))
    assert angle_deg.mean() < 0.25
    assert angle_deg.max() < 0.5


# ---------------------------------------------------------------------------
# Mesh.sample_interior: volume
# ---------------------------------------------------------------------------
def test_interior_volume_unit_cube():
    cube = geometry.Mesh(_unit_cube())
    np.random.seed(0)
    data = cube.sample_interior(100_000)
    assert float(data["area"].sum()) == pytest.approx(1.0, rel=1e-5)


def test_interior_volume_sphere():
    # Bounding-box Monte Carlo: p = V_sphere / V_box, so with N samples the
    # relative standard error is sqrt((1-p)/(p*N)) ~ 0.3% at N=200k.
    sphere = pymesh.generate_icosphere(1.0, np.zeros(3), 4)
    geo = geometry.Mesh(sphere)
    poly_vol = (
        np.einsum(
            "ij,ij->i",
            sphere.vertices[sphere.faces][:, 0],
            np.cross(
                sphere.vertices[sphere.faces][:, 1],
                sphere.vertices[sphere.faces][:, 2],
            ),
        ).sum()
        / 6.0
    )
    np.random.seed(0)
    data = geo.sample_interior(200_000)
    assert float(data["area"].sum()) == pytest.approx(poly_vol, rel=1e-2)


# ---------------------------------------------------------------------------
# SDFMesh._approximate_area shares the stratified estimator
# ---------------------------------------------------------------------------
def test_sdfmesh_boundary_area_exact():
    pytest.importorskip("warp")
    from ppsci.geometry import mesh as mesh_module

    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
        ],
        dtype="float32",
    )
    faces = np.array(
        [
            0,
            2,
            1,
            1,
            2,
            3,
            4,
            5,
            6,
            5,
            7,
            6,
            0,
            1,
            4,
            1,
            5,
            4,
            2,
            6,
            3,
            3,
            6,
            7,
            0,
            4,
            2,
            2,
            4,
            6,
            1,
            3,
            5,
            3,
            7,
            5,
        ],
        dtype="int32",
    ).reshape(-1, 3)
    vectors = verts[faces]
    normals = np.cross(vectors[:, 1] - vectors[:, 0], vectors[:, 2] - vectors[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    cube = mesh_module.SDFMesh(vectors, normals, mesh_module.make_sdf(vectors))

    np.random.seed(0)
    assert cube._approximate_area() == pytest.approx(6.0, rel=1e-3)
