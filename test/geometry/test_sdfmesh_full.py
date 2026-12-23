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

"""Full-surface tests for `SDFMesh` built from an in-memory cube."""

import sys

import numpy as np
import pytest

pytest.importorskip("warp")
pytest.importorskip("pymesh")

from ppsci.geometry import mesh as mesh_module  # noqa: E402

# unit cube with outward-facing winding (see test_sdf_warp.py)
_VERTS = np.array(
    [
        [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0],
        [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 1.0, 1.0],
    ],
    dtype="float32",
)
_FACES = np.array(
    [0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 4, 1, 5, 4,
     2, 6, 3, 3, 6, 7, 0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5],
    dtype="int32",
).reshape(-1, 3)


@pytest.fixture(scope="module")
def cube():
    vectors = _VERTS[_FACES]
    face_normals = np.cross(
        vectors[:, 1] - vectors[:, 0], vectors[:, 2] - vectors[:, 0]
    )
    face_normals /= np.linalg.norm(face_normals, axis=1, keepdims=True)
    return mesh_module.SDFMesh(vectors, face_normals, mesh_module.make_sdf(vectors))


def test_sdfmesh_sdf_and_inside(cube):
    pts = np.array([[0.5, 0.5, 0.5], [2.0, 0.5, 0.5]], dtype="float32")
    values = cube.sdf_func(pts)
    assert values.shape == (2, 1)
    np.testing.assert_array_equal(
        np.asarray(cube.is_inside(pts)).ravel(), [True, False]
    )


def test_sdfmesh_sdf_derivatives(cube):
    pts = np.array([[0.5, 0.5, 0.5]], dtype="float32")
    values, grads = cube.sdf_func(pts, compute_sdf_derivatives=True)
    assert values.shape == (1, 1)
    assert grads.shape[1] == 3


def test_sdfmesh_translate_and_scale(cube):
    moved = cube.translate(np.array([1.0, 2.0, 3.0], dtype="float32"))
    moved_min = moved.vectors.reshape(-1, 3).min(axis=0)
    np.testing.assert_allclose(moved_min, [1.0, 2.0, 3.0], atol=1e-5)

    scaled = cube.scale(2.0)
    scaled_max = scaled.vectors.reshape(-1, 3).max(axis=0)
    np.testing.assert_allclose(scaled_max, [2.0, 2.0, 2.0], atol=1e-5)


def test_sdfmesh_unsupported_methods(cube):
    with pytest.raises(NotImplementedError, match="uniform_boundary_points"):
        cube.uniform_boundary_points(4)


def test_sdfmesh_random_boundary_points(cube):
    np.random.seed(0)
    # returns (points, normals, per-point areas)
    pts, normals, areas = cube.random_boundary_points(24)
    assert pts.shape == (24, 3)
    assert normals.shape == (24, 3)
    assert areas.shape == (24, 1)
    # sampled points lie on the surface (SDF ~ 0)
    np.testing.assert_allclose(np.asarray(cube.sdf_func(pts)).ravel(), 0.0, atol=1e-2)


def test_sdfmesh_random_points(cube):
    np.random.seed(0)
    # returns (points, areas) just like Mesh.random_points
    points, areas = cube.random_points(8)
    assert points.shape == (8, 3)
    assert areas.shape == (8, 1)


def test_sdfmesh_sample_boundary_and_interior(cube):
    np.random.seed(0)
    boundary = cube.sample_boundary(8)
    assert set(boundary) >= {"x", "y", "z", "area", "normal_x", "normal_y", "normal_z"}

    interior = cube.sample_interior(8)
    assert set(interior) >= {"x", "y", "z", "area", "sdf"}


def test_sdfmesh_approximate_area(cube):
    np.random.seed(0)
    area = cube._approximate_area(n_appr=2000)
    assert area == pytest.approx(6.0, rel=0.15)


def test_sdfmesh_approximate_area_with_criteria(cube):
    np.random.seed(0)

    def criteria(x, y, z):
        return np.ones((x.shape[0], 1), dtype=bool)

    area = cube._approximate_area(criteria=criteria, n_appr=2000)
    assert area == pytest.approx(6.0, rel=0.15)


def test_sdfmesh_union_and_difference(cube):
    shifted = cube.translate(np.array([0.5, 0.0, 0.0], dtype="float32"))

    union = cube.union(shifted)
    # union concatenates both triangle sets and builds a combined sdf
    assert union.vectors.shape[0] == cube.vectors.shape[0] + shifted.vectors.shape[0]
    assert callable(union.sdf_func)
    assert union.face_normal.shape == union.vectors.shape[:2]

    diff = cube.difference(shifted)
    # difference likewise concatenates the two triangle sets
    assert diff.vectors.shape[0] == cube.vectors.shape[0] + shifted.vectors.shape[0]
    assert callable(diff.sdf_func)

    inter = cube.intersection(shifted)
    assert inter.vectors.shape[0] == cube.vectors.shape[0] + shifted.vectors.shape[0]
    assert callable(inter.sdf_func)


def test_sdfmesh_from_stl_roundtrip(cube, tmp_path):
    pymesh = pytest.importorskip("pymesh")
    stl_file = str(tmp_path / "cube.stl")
    raw = pymesh.form_mesh(_VERTS.astype("float64"), _FACES.astype("int32"))
    pymesh.save_mesh(stl_file, raw)
    loaded = mesh_module.SDFMesh.from_stl(stl_file)
    assert loaded.vectors.shape[1:] == (3, 3)
    assert loaded.num_vertices == 8
    assert loaded.num_faces == 12
    values = loaded.sdf_func(np.array([[0.5, 0.5, 0.5]], dtype="float32"))
    assert values.shape == (1, 1)


def _finite_diff_grad(geom, pts: np.ndarray, h: float = 1e-5) -> np.ndarray:
    import paddle

    prev_dtype = paddle.get_default_dtype()
    paddle.set_default_dtype("float64")
    try:
        pts_f64 = np.asarray(pts, dtype="float64")
        grad = np.zeros_like(pts_f64)
        for axis in range(3):
            step = np.zeros_like(pts_f64)
            step[:, axis] = h
            grad[:, axis] = (
                geom.sdf_func(pts_f64 + step).ravel()
                - geom.sdf_func(pts_f64 - step).ravel()
            ) / (2.0 * h)
        return grad
    finally:
        paddle.set_default_dtype(prev_dtype)


def _rotation_matrix(rx: float = 0.37, ry: float = 0.61, rz: float = 0.89) -> np.ndarray:
    mx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
    my = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
    mz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
    return mz @ my @ mx


def _make_cylinder_vectors(radius: float = 1.0, height: float = 2.0, n_seg: int = 32):
    angles = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
    x = radius * np.cos(angles)
    y = radius * np.sin(angles)
    z0 = np.zeros_like(x)
    z1 = np.full_like(x, height)
    bottom = np.column_stack([x, y, z0])
    top = np.column_stack([x, y, z1])
    c_bot = np.array([[0.0, 0.0, 0.0]])
    c_top = np.array([[0.0, 0.0, height]])
    verts = np.vstack([bottom, top, c_bot, c_top])
    idx_c_bot = 2 * n_seg
    idx_c_top = 2 * n_seg + 1
    faces = []
    for i in range(n_seg):
        j = (i + 1) % n_seg
        faces.append([i, j, n_seg + j])
        faces.append([i, n_seg + j, n_seg + i])
        faces.append([idx_c_bot, j, i])
        faces.append([idx_c_top, n_seg + i, n_seg + j])
    return verts[np.asarray(faces, dtype="int64")]


def test_sdfmesh_gradients_single_near_surface_and_rotated(cube):
    """Outward grad(sdf) stays exact inside/outside, near surface, and on rotated faces."""
    import paddle

    pts = np.array(
        [[0.9, 0.5, 0.5], [1.1, 0.5, 0.5], [1.0, 0.5, 0.5], [0.1, 0.5, 0.5]],
        dtype="float32",
    )
    _, grads = cube.sdf_func(pts, compute_sdf_derivatives=True)
    expected = np.array(
        [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]],
        dtype="float32",
    )
    np.testing.assert_allclose(grads, expected, atol=1e-5)
    np.testing.assert_allclose(cube.sdf_derivatives(pts), expected, atol=1e-5)

    # Interior float64 points within Warp's float32 quantization band keep negative sign
    # and exact outward gradient.
    near_in = np.array(
        [[1.0 - 1e-8, 0.5, 0.5], [1.0 - 1e-12, 0.5, 0.5]], dtype="float64"
    )
    near_s, near_g = cube.sdf_func(near_in, compute_sdf_derivatives=True)
    assert np.all(near_s < 0.0)
    assert cube.is_inside(near_in).all()
    np.testing.assert_allclose(near_g, [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], atol=1e-5)

    # Sharp convex edge Voronoi points keep positive sign and exact radial gradient.
    ce_pt = np.array([[1.0 + 1e-8, 1.0 + 1e-6, 0.5]], dtype="float64")
    ce_s, ce_g = cube.sdf_func(ce_pt, compute_sdf_derivatives=True)
    ce_ref = np.array([[1e-8, 1e-6, 0.0]])
    ce_ref /= np.linalg.norm(ce_ref)
    assert float(ce_s[0, 0]) > 0.0
    np.testing.assert_allclose(ce_g, ce_ref, atol=1e-5)

    # Rotated cube float32 boundary samples must never flip 180 degrees.
    rot = _rotation_matrix()
    rcube = mesh_module.SDFMesh((_VERTS.astype("float64") @ rot.T)[_FACES])
    np.random.seed(0)
    rb = rcube.sample_boundary(400)
    rb_pts = np.hstack([rb["x"], rb["y"], rb["z"]])
    rb_nrm = np.hstack([rb["normal_x"], rb["normal_y"], rb["normal_z"]])
    _, rb_grad = rcube.sdf_func(rb_pts, compute_sdf_derivatives=True)
    assert np.all(np.sum(rb_nrm * rb_grad, axis=-1) > 0.99)

    # sample_interior returns positive distance (-sdf) and inward grad(-sdf)
    # with consistent default dtype.
    np.random.seed(0)
    interior = cube.sample_interior(32, compute_sdf_derivatives=True)
    default_dtype = np.dtype(paddle.get_default_dtype())
    assert interior["sdf"].dtype == default_dtype
    assert interior["sdf__x"].dtype == default_dtype
    int_pts = np.hstack([interior["x"], interior["y"], interior["z"]])
    int_grads = np.hstack([interior["sdf__x"], interior["sdf__y"], interior["sdf__z"]])
    fd_neg = -_finite_diff_grad(cube, int_pts)
    smooth = np.linalg.norm(fd_neg, axis=-1) > 0.99
    assert np.all(np.sum(int_grads[smooth] * fd_neg[smooth], axis=-1) > 0.999)


def test_sdfmesh_csg_gradients_and_coplanar_areas(cube):
    """Nested CSG preserves exact gradients, deduplicates coplanar faces, and avoids ghost zeros."""
    b2 = cube.translate((0.5, 0.0, 0.0))
    b3 = cube.translate((1.0, 0.0, 0.0))
    union3 = (cube | b2) | b3
    diff = cube - b2
    inter = cube & b2

    for geom, test_pts in [
        (union3, np.array([[0.1, 0.5, 0.5], [1.9, 0.5, 0.5], [2.2, 0.5, 0.5]])),
        (diff, np.array([[0.1, 0.5, 0.5], [0.45, 0.5, 0.5], [0.75, 0.5, 0.5]])),
        (inter, np.array([[0.55, 0.5, 0.5], [0.95, 0.5, 0.5], [0.2, 0.5, 0.5]])),
    ]:
        _, g_ana = geom.sdf_func(test_pts, compute_sdf_derivatives=True)
        g_fd = _finite_diff_grad(geom, test_pts)
        np.testing.assert_allclose(g_ana, g_fd, atol=1e-4)

    # Overlapping and touching coplanar CSG areas via public sample_boundary.
    np.random.seed(0)
    assert float((cube | b2).sample_boundary(200)["area"].sum()) == pytest.approx(
        8.0, rel=0.05
    )
    assert float((cube - b2).sample_boundary(200)["area"].sum()) == pytest.approx(
        4.0, rel=0.05
    )
    assert float((cube & b2).sample_boundary(200)["area"].sum()) == pytest.approx(
        4.0, rel=0.05
    )
    assert float((cube - b3).sample_boundary(200)["area"].sum()) == pytest.approx(
        6.0, rel=0.05
    )

    # random_boundary_points on CSG must lie on the boolean boundary with unbiased area sum.
    rb_pts, _, rb_areas = diff.random_boundary_points(1000)
    assert diff.on_boundary(rb_pts).all()
    assert float(rb_areas.sum()) == pytest.approx(4.0, rel=0.1)

    # Rotated coplanar CSG must also keep accurate areas.
    rot = _rotation_matrix()
    rcube = mesh_module.SDFMesh((_VERTS.astype("float64") @ rot.T)[_FACES])
    rc2 = rcube.translate(np.array([0.5, 0.0, 0.0]) @ rot.T)
    assert float((rcube | rc2).sample_boundary(200)["area"].sum()) == pytest.approx(
        8.0, rel=0.05
    )
    assert float((rcube - rc2).sample_boundary(200)["area"].sum()) == pytest.approx(
        4.0, rel=0.05
    )

    # Nested CSG with coplanar cavity mouth must not drop the pocket floor (exact area 38).
    outer = cube.scale(2.0)
    cavity = cube.translate((0.5, 0.5, 0.0))
    slab = cube.scale((2.0, 2.0, 1.0)).translate((0.0, 0.0, -1.0))
    assert float((slab | (outer - cavity)).sample_boundary(200)["area"].sum()) == pytest.approx(
        38.0, rel=0.05
    )
    assert float(((outer - cavity) | slab).sample_boundary(200)["area"].sum()) == pytest.approx(
        38.0, rel=0.05
    )

    # Tight bounds on intersection and difference.
    huge = cube.scale(200.0).translate((-100.0, -100.0, -100.0))
    assert (cube & huge).bounds == ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0))
    assert (cube - huge).bounds == cube.bounds


def test_sdfmesh_translate_preserves_csg_and_centroid(cube):
    """translate supports tuples, relative=False, and preserves CSG booleans."""
    diff = cube - cube.translate((0.5, 0.0, 0.0))
    moved = diff.translate((10.0, 0.0, 0.0))
    assert float(moved.sdf_func(np.array([[10.25, 0.5, 0.5]]))[0, 0]) == pytest.approx(
        -0.25, abs=1e-4
    )
    assert float(moved.sdf_func(np.array([[10.75, 0.5, 0.5]]))[0, 0]) == pytest.approx(
        0.25, abs=1e-4
    )

    centered = cube.translate((2.0, 3.0, 4.0), relative=False)
    np.testing.assert_allclose(
        centered.vertices.mean(axis=0), [2.0, 3.0, 4.0], atol=1e-6
    )


def test_sdfmesh_scale_csg_normals_reflections_and_validation(cube):
    """scale handles CSG, reflections, anisotropic normals, and rejects invalid inputs."""
    diff = cube - cube.translate((0.5, 0.0, 0.0))
    scaled_csg = diff.scale(2.0)
    assert float(scaled_csg.sdf_func(np.array([[0.5, 1.0, 1.0]]))[0, 0]) == pytest.approx(
        -0.5, abs=1e-4
    )
    assert float(scaled_csg.sdf_func(np.array([[1.5, 1.0, 1.0]]))[0, 0]) == pytest.approx(
        0.5, abs=1e-4
    )

    aniso_csg = diff.scale((2.0, 1.0, 1.0))
    assert float(aniso_csg.sdf_func(np.array([[0.5, 0.5, 0.5]]))[0, 0]) < 0.0
    assert float(aniso_csg.sdf_func(np.array([[1.5, 0.5, 0.5]]))[0, 0]) > 0.0

    # Negative scale preserves outward SDF sign and normals.
    reflected = cube.scale(-1.0)
    assert float(reflected.sdf_func(np.array([[-0.2, -0.5, -0.5]]))[0, 0]) == pytest.approx(
        -0.2, abs=1e-4
    )
    assert float(reflected.sdf_func(np.array([[2.0, 0.5, 0.5]]))[0, 0]) > 0.0

    # Anisotropic scale updates curved cylinder normals accurately.
    cyl = mesh_module.SDFMesh(_make_cylinder_vectors(1.0, 2.0, 32), crease_angle=30.0)
    cyl_aniso = cyl.scale((1.0, 3.0, 1.0))
    np.random.seed(0)
    b = cyl_aniso.sample_boundary(
        500, criteria=lambda x, y, z: (z > 0.2) & (z < 1.8)
    )
    pts = np.hstack([b["x"], b["y"], b["z"]])
    nrm = np.hstack([b["normal_x"], b["normal_y"], b["normal_z"]])
    exact = np.column_stack([pts[:, 0], pts[:, 1] / 9.0, np.zeros(len(pts))])
    exact /= np.linalg.norm(exact, axis=-1, keepdims=True)
    assert np.min(np.sum(nrm * exact, axis=-1)) > 0.999

    for bad in (0.0, np.nan, np.inf, (1.0, 0.0, 1.0)):
        with pytest.raises(ValueError, match="scale"):
            cube.scale(bad)


def test_sdfmesh_scale_invariance_and_dirty_meshes(cube):
    """on_boundary/is_inside work at extreme scales and winding handles dirty soups."""
    for s in (1e-7, 1e4):
        scaled = cube.scale(s)
        np.random.seed(0)
        b = scaled.sample_boundary(200)
        pts = np.hstack([b["x"], b["y"], b["z"]])
        assert scaled.on_boundary(pts).all()
        assert scaled.is_inside(pts).all()
        assert float(b["area"].sum()) == pytest.approx(6.0 * s * s, rel=1e-3)

    # Self-intersecting raw triangle soup of two overlapping cubes (including points
    # close to internal overlap walls).
    soup_vecs = np.concatenate(
        [cube.vectors, cube.vectors + np.array([[[0.5, 0.0, 0.0]]])], axis=0
    )
    soup = mesh_module.SDFMesh(soup_vecs, sign_mode="winding")
    probe = np.array(
        [
            [0.25, 0.5, 0.5],
            [0.75, 0.5, 0.5],
            [1.0 + 1e-7, 0.5, 0.5],
            [0.5 - 1e-7, 0.5, 0.5],
            [1.25, 0.5, 0.5],
            [2.0, 0.5, 0.5],
        ],
        dtype="float64",
    )
    np.testing.assert_array_equal(
        soup.is_inside(probe), [True, True, True, True, True, False]
    )


def test_sdfmesh_smooth_cylinder_normals():
    """Smooth corner normals match analytical cylinder radial direction."""
    cyl = mesh_module.SDFMesh(_make_cylinder_vectors(1.0, 2.0, 32), crease_angle=30.0)
    np.random.seed(0)
    b = cyl.sample_boundary(400, criteria=lambda x, y, z: (z > 0.2) & (z < 1.8))
    pts = np.hstack([b["x"], b["y"], b["z"]])
    nrm = np.hstack([b["normal_x"], b["normal_y"], b["normal_z"]])
    radial = np.column_stack([pts[:, 0], pts[:, 1], np.zeros(len(pts))])
    radial /= np.linalg.norm(radial, axis=-1, keepdims=True)
    angles_deg = np.degrees(np.arccos(np.clip(np.sum(nrm * radial, axis=-1), -1.0, 1.0)))
    assert float(np.max(angles_deg)) < 0.2


def test_sdfmesh_loaders_multi_solid_stl_and_obj(tmp_path):
    """from_stl keeps all solids in multi-solid ASCII STL; from_file loads OBJ and Path."""
    multi_stl = tmp_path / "multi.stl"
    multi_stl.write_text(
        "solid s1\n"
        "  facet normal 0 0 1\n"
        "    outer loop\n"
        "      vertex 0 0 0\n"
        "      vertex 1 0 0\n"
        "      vertex 0 1 0\n"
        "    endloop\n"
        "  endfacet\n"
        "endsolid s1\n"
        "solid s2\n"
        "  facet normal 0 0 1\n"
        "    outer loop\n"
        "      vertex 0 0 1\n"
        "      vertex 1 0 1\n"
        "      vertex 0 1 1\n"
        "    endloop\n"
        "  endfacet\n"
        "endsolid s2\n"
    )
    loaded_multi = mesh_module.SDFMesh.from_stl(str(multi_stl))
    assert loaded_multi.num_faces == 2

    obj_path = tmp_path / "cube.obj"
    lines = [f"v {v[0]} {v[1]} {v[2]}" for v in _VERTS] + [
        f"f {f[0]+1} {f[1]+1} {f[2]+1}" for f in _FACES
    ]
    obj_path.write_text("\n".join(lines) + "\n")
    loaded_obj = mesh_module.SDFMesh.from_file(obj_path)
    assert loaded_obj.num_faces == 12
    assert float(loaded_obj.sdf_func(np.array([[0.5, 0.5, 0.5]]))[0, 0]) == pytest.approx(
        -0.5, abs=1e-4
    )


def test_sdfmesh_sampling_guards_and_empty_queries(cube):
    """Disjoint CSG / impossible criteria raise ValueError; empty arrays return empty."""
    disjoint = cube & cube.translate((5.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="Sample interior points failed"):
        disjoint.random_points(4)
    with pytest.raises(ValueError, match="Sample interior points failed"):
        cube.random_points(4, criteria=lambda x, y, z: x > 10.0)

    assert cube.is_inside([]).shape == (0,)
    assert cube.on_boundary([]).shape == (0,)


def test_sdfmesh_timex_cuboid_and_custom_sdf_interop(cube):
    """TimeXGeometry (with criteria and CSG), Cuboid CSG, and 1-arg custom sdf_func work."""
    from ppsci import geometry

    mixed = cube | geometry.Cuboid((0.5, 0.0, 0.0), (1.5, 1.0, 1.0))
    assert mixed.on_boundary(np.array([[0.0, 0.5, 0.5]], dtype="float32"))[0]

    td = geometry.TimeDomain(0.0, 1.0, time_step=0.5)
    tx = geometry.TimeXGeometry(td, cube)
    np.random.seed(0)
    tx_bdy = tx.sample_boundary(12, criteria=lambda t, x, y, z: np.isclose(x, 1.0))
    assert set(tx_bdy) >= {"t", "x", "y", "z", "normal_x", "normal_y", "normal_z", "area"}
    np.testing.assert_allclose(tx_bdy["normal_x"], 1.0, atol=1e-5)
    assert tx.on_boundary(np.array([[0.5, 0.0, 0.5, 0.5]], dtype="float32"))[0]

    # TimeXGeometry wrapping a CSG SDFMesh keeps all sampled points on the CSG boundary
    # with unbiased per-step area (both single active step and multi-step timestamps).
    diff = cube - cube.translate((0.5, 0.0, 0.0))
    tx_csg = geometry.TimeXGeometry(td, diff)
    tx_csg_bdy = tx_csg.sample_boundary(400)
    tx_pts = np.hstack([tx_csg_bdy["x"], tx_csg_bdy["y"], tx_csg_bdy["z"]])
    assert diff.on_boundary(tx_pts).all()
    assert float(tx_csg_bdy["area"].sum()) == pytest.approx(4.0, rel=0.15)

    td_multi = geometry.TimeDomain(0.0, 1.0, timestamps=(0.0, 0.5, 1.0))
    tx_csg_multi = geometry.TimeXGeometry(td_multi, diff)
    tx_csg_multi_bdy = tx_csg_multi.sample_boundary(400)
    assert float(tx_csg_multi_bdy["area"][:200].sum()) == pytest.approx(4.0, rel=0.15)

    # Custom 1-arg sdf_func works at extreme scales (1e-5 and 1e4) via float64 FD.
    for s in (1e-5, 1e4):
        scaled = cube.scale(s)

        def _sphere_sdf(pts, scale=s):
            return (
                np.linalg.norm(pts - np.array([0.5 * scale] * 3), axis=-1, keepdims=True)
                - 0.5 * scale
            )

        custom = mesh_module.SDFMesh(scaled.vectors, scaled.face_normal, _sphere_sdf)
        np.random.seed(0)
        custom_int = custom.sample_interior(8, compute_sdf_derivatives=False)
        assert custom_int["sdf"].shape == (8, 1)
        g = custom.sdf_derivatives(np.array([[0.8 * s, 0.5 * s, 0.5 * s]]))
        np.testing.assert_allclose(g, [[1.0, 0.0, 0.0]], atol=1e-4)

    custom_unit = mesh_module.SDFMesh(
        cube.vectors,
        cube.face_normal,
        lambda pts: np.linalg.norm(pts - 0.5, axis=-1, keepdims=True) - 0.5,
    )
    moved = custom_unit.translate((1.0, 0.0, 0.0))
    assert float(moved.sdf_func(np.array([[1.5, 0.5, 0.5]]))[0, 0]) == pytest.approx(
        -0.5, abs=1e-4
    )
    with pytest.raises(NotImplementedError, match="Anisotropic scaling"):
        custom_unit.scale((1.0, 2.0, 1.0))


def _box_vectors_f64(lo=(0.0, 0.0, 0.0), hi=(1.0, 1.0, 1.0)):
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


def test_sdfmesh_sliver_and_tilted_origin_precision():
    # Sliver triangle closest-point projection remains accurate through public make_sdf API.
    for h in (1e-4, 1e-5):
        sliver = np.array(
            [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, h, 0.0]]], dtype=np.float64
        )
        sdf_fn = mesh_module.make_sdf(sliver, sign_mode="normal")
        p = np.array([[0.5, 0.2 * h, 1e-3]], dtype=np.float64)
        dist, grad = sdf_fn(p, compute_sdf_derivatives=True)
        assert float(dist[0, 0]) == pytest.approx(1e-3, abs=1e-7)
        np.testing.assert_allclose(grad[0], [0.0, 0.0, 1.0], atol=1e-6)

    # Tilted face passing through (0, 0, 0) returns exact outward normal at origin and 1e-16.
    base_v = _box_vectors_f64((-0.5, -0.5, -1.0), (0.5, 0.5, 0.0))
    n_target = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
    axis = np.cross([0.0, 0.0, 1.0], n_target)
    axis /= np.linalg.norm(axis)
    angle = np.arccos(n_target[2])
    skew = np.array(
        [[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]]
    )
    rot = np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * (skew @ skew)
    sdfm_rot = mesh_module.SDFMesh(base_v @ rot.T)
    grads = sdfm_rot.sdf_derivatives(np.array([[0.0, 0.0, 0.0], [1e-16, 0.0, 0.0]]))
    np.testing.assert_allclose(grads, [n_target, n_target], atol=1e-5)


def test_sdfmesh_quantization_band_signs_non_dyadic_and_rotated():
    # Axis-aligned non-dyadic box [0.1, 0.8]^3 has exact signs at +-1e-8.
    nd_mesh = mesh_module.SDFMesh(_box_vectors_f64((0.1, 0.1, 0.1), (0.8, 0.8, 0.8)))
    rng = np.random.default_rng(0)
    xy = rng.uniform(0.2, 0.7, size=(100, 2))
    assert np.all(nd_mesh.sdf_func(np.column_stack([xy, np.full(100, 0.8 + 1e-8)])) > 0.0)
    assert np.all(nd_mesh.sdf_func(np.column_stack([xy, np.full(100, 0.8 - 1e-8)])) < 0.0)

    # Rotated non-dyadic watertight box has exact signs at +-1e-8 and +-1e-9.
    q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q_mat) < 0:
        q_mat[:, 0] *= -1.0
    rvecs = _box_vectors_f64((0.1, 0.1, 0.1), (0.8, 0.5, 0.4)) @ q_mat.T
    rot_mesh = mesh_module.SDFMesh(rvecs)
    fids = rng.integers(0, len(rvecs), size=200)
    b1 = rng.uniform(0.15, 0.7, size=200)
    b2 = rng.uniform(0.15, 0.85 - b1, size=200)
    base = (
        (1.0 - b1 - b2)[:, None] * rvecs[fids, 0]
        + b1[:, None] * rvecs[fids, 1]
        + b2[:, None] * rvecs[fids, 2]
    )
    fn = rot_mesh.face_normal[fids]
    for d_off in (-1e-8, 1e-8, -1e-9, 1e-9):
        vals = rot_mesh.sdf_func(base + d_off * fn).ravel()
        assert np.all(vals < 0.0) if d_off < 0 else np.all(vals > 0.0)


def test_sdfmesh_shifted_octahedron_tolerance_and_qmc(cube):
    # Shifted octahedron at (1e6, 1e6, 1e6) rejects exterior points and keeps all interior samples inside.
    center = np.array([1e6, 1e6, 1e6], dtype=np.float64)
    v_oct = center + 0.5 * np.array(
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
        dtype=np.float64,
    )
    f_oct = np.array(
        [
            [0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4],
            [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5],
        ],
        dtype=np.int32,
    )
    octa = mesh_module.SDFMesh(v_oct[f_oct])
    p_ext = np.array([[1e6 + 1.5, 1e6, 1e6]], dtype=np.float32)
    assert not octa.is_inside(p_ext)[0]
    assert not octa.on_boundary(p_ext)[0]

    np.random.seed(0)
    pts_oct, area_oct = octa.random_points(500)
    assert np.all(octa.sdf_func(pts_oct) <= 1e-4)
    assert float(area_oct.sum()) == pytest.approx(1.0 / 6.0, abs=0.05)

    # Shifted box at 1e7, plus Halton and Hammersley QMC interior sampling.
    shifted_box = mesh_module.SDFMesh(
        _box_vectors_f64((1e7, 1e7, 1e7), (1e7 + 0.5, 1e7 + 0.5, 1e7 + 0.5))
    )
    assert shifted_box.random_points(8)[0].shape == (8, 3)

    pts_halton, _ = cube.random_points(50, random="Halton")
    assert len(np.unique(pts_halton, axis=0)) == 50
    pts_hamm, _ = cube.random_points(30, random="Hammersley")
    assert pts_hamm.shape == (30, 3)


def test_sdfmesh_multiscale_csg_cavity_and_mixed_cuboid_sampling(cube):
    from ppsci import geometry

    # Multi-scale CSG BigBox(200^3) - SmallCube(5e-4) preserves cavity faces and outward normals.
    big = mesh_module.SDFMesh(_box_vectors_f64((-100, -100, 0), (100, 100, 200)))
    small = mesh_module.SDFMesh(_box_vectors_f64((0, 0, 0), (5e-4, 5e-4, 5e-4)))
    diff = big - small
    cavity_top = np.array([[2.5e-4, 2.5e-4, 5e-4]], dtype=np.float64)
    assert diff.on_boundary(cavity_top)[0]
    np.testing.assert_allclose(
        diff.boundary_normal(cavity_top), [[0.0, 0.0, -1.0]], atol=1e-5
    )

    # Public sample_boundary area estimation preserves small cavity faces under large area ratios.
    big_20 = mesh_module.SDFMesh(_box_vectors_f64((-10, -10, 0), (10, 10, 20)))
    small_1 = mesh_module.SDFMesh(_box_vectors_f64((0, 0, 0), (1, 1, 1)))
    diff_20 = big_20 - small_1
    np.random.seed(0)
    cav_bdy = diff_20.sample_boundary(
        16,
        criteria=lambda x, y, z: (x >= -0.1) & (x <= 1.1) & (y >= -0.1) & (y <= 1.1) & (z > 1e-4) & (z <= 1.1),
    )
    assert float(cav_bdy["area"].sum()) == pytest.approx(5.0, rel=0.15)

    # Mixed SDFMesh | Cuboid supports full boundary and interior sampling.
    mixed = cube | geometry.Cuboid((0.5, 0.0, 0.0), (1.5, 1.0, 1.0))
    np.random.seed(0)
    mb = mixed.sample_boundary(32)
    assert mb["x"].shape == (32, 1)
    assert np.isfinite(mb["normal_x"]).all()
    mi = mixed.sample_interior(32)
    assert mi["sdf"].shape == (32, 1)


def test_sdfmesh_csg_area_deterministic_and_preserves_global_rng():
    cube = mesh_module.SDFMesh(_box_vectors_f64((0, 0, 0), (1, 1, 1)))
    diff = cube - cube.translate((0.5, 0.0, 0.0))

    np.random.seed(123)
    expected_rand = np.random.random()

    np.random.seed(123)
    area_1 = diff.area
    area_2 = diff.area
    got_rand = np.random.random()

    # Exact area of [0, 0.5] x [0, 1] x [0, 1] is 4.0; rel=0.02 covers n_appr=10000
    # stratified Monte Carlo sampling error (~0.39% for seed 0, ~0.6% std across seeds).
    assert area_1 == pytest.approx(4.0, rel=0.02)
    np.testing.assert_allclose(area_1, area_2, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(got_rand, expected_rand, rtol=0.0, atol=0.0)


def test_sdfmesh_from_stl_local_import_and_missing_dependency(monkeypatch):
    assert not hasattr(mesh_module, "np_mesh_module")

    monkeypatch.setitem(sys.modules, "stl", None)
    monkeypatch.setitem(sys.modules, "stl.mesh", None)
    with pytest.raises(ImportError, match="numpy-stl") as exc_info:
        mesh_module.SDFMesh.from_stl("nonexistent.stl")
    assert isinstance(exc_info.value.__cause__, ImportError)


if __name__ == "__main__":
    pytest.main()
