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

"""Tests for smooth normals, CSG normal transfer, precision, SDF derivatives,
and sampling edge cases in `ppsci.geometry.Mesh`."""

from pathlib import Path

import numpy as np
import paddle
import pytest

pymesh = pytest.importorskip("pymesh")

from ppsci import geometry  # noqa: E402
from ppsci.geometry import mesh as mesh_module  # noqa: E402


_BRACKET_STL_DIR = (
    Path(__file__).resolve().parents[2] / "examples" / "bracket" / "stl"
)


def _unpack_boundary(data):
    pts = np.hstack([data["x"], data["y"], data["z"]])
    normals = np.hstack([data["normal_x"], data["normal_y"], data["normal_z"]])
    return pts, normals


def _normal_angle_deg(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    a = np.asarray(pred, dtype=np.float64)
    b = np.asarray(target, dtype=np.float64)
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    cross_norm = np.linalg.norm(np.cross(a, b), axis=-1)
    dot = np.sum(a * b, axis=-1)
    return np.degrees(np.arctan2(cross_norm, dot))


def _make_cylinder_mesh(
    p0,
    p1,
    radius: float,
    num_segments: int = 100,
    angles_rad: np.ndarray = None,
):
    """Build a closed, outward-oriented cylinder mesh in float64.

    For z-aligned cylinders, `angles_rad=0` lies along `+x` and `pi/2` along `+y`.
    """
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    axis = p1 - p0
    axis = axis / np.linalg.norm(axis)
    ref = (
        np.array([0.0, 1.0, 0.0], dtype=np.float64)
        if abs(axis[1]) < 0.9
        else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    )
    u = np.cross(ref, axis)
    u = u / np.linalg.norm(u)
    v = np.cross(axis, u)

    if angles_rad is None:
        angles = np.linspace(0.0, 2.0 * np.pi, num_segments, endpoint=False)
    else:
        angles = np.asarray(angles_rad, dtype=np.float64)
    n_seg = len(angles)

    ring = radius * (np.cos(angles)[:, None] * u + np.sin(angles)[:, None] * v)
    verts = np.vstack([p0[None, :], p1[None, :], p0 + ring, p1 + ring])
    faces = []
    for k in range(n_seg):
        kn = (k + 1) % n_seg
        b0, b1 = 2 + k, 2 + kn
        t0, t1 = 2 + n_seg + k, 2 + n_seg + kn
        faces.append([0, b1, b0])  # bottom cap (-axis)
        faces.append([1, t0, t1])  # top cap (+axis)
        faces.append([b0, b1, t1])  # barrel tri 1
        faces.append([b0, t1, t0])  # barrel tri 2
    return pymesh.form_mesh(verts, np.asarray(faces, dtype=np.int32))


def _make_prebaked_rounded_block(
    arc_segments: int = 25,
    y_strips: int = 4,
):
    """Build a single closed mesh with flat planes tangent to a quarter-circle fillet.

    Profile in (x, z) extruded along y in [0, 2]:
    - Bottom flat: (0.5, 0.0) -> (2.0, 0.0), normal (0, 0, -1)
    - Right flat:  (2.0, 0.0) -> (2.0, 1.0), normal (1, 0, 0)
    - Top flat:    (2.0, 1.0) -> (1.0, 1.0), normal (0, 0, 1)
    - Fillet arc:  center (1.0, 0.5), radius 0.5, angle pi/2 -> pi
    - Left flat:   (0.5, 0.5) -> (0.5, 0.0), normal (-1, 0, 0)
    """
    arc_angles = np.linspace(0.5 * np.pi, np.pi, arc_segments + 1)
    arc_pts = np.column_stack(
        [1.0 + 0.5 * np.cos(arc_angles), 0.5 + 0.5 * np.sin(arc_angles)]
    )
    profile = np.vstack(
        [
            [[0.5, 0.0], [2.0, 0.0], [2.0, 1.0]],
            arc_pts,
        ]
    )
    n_prof = len(profile)
    ys = np.linspace(0.0, 2.0, y_strips + 1)

    verts = []
    for y_val in ys:
        layer = np.column_stack(
            [profile[:, 0], np.full(n_prof, y_val, dtype=np.float64), profile[:, 1]]
        )
        verts.append(layer)
    c0_idx = (y_strips + 1) * n_prof
    c1_idx = c0_idx + 1
    verts.append(np.array([[1.0, 0.0, 0.5], [1.0, 2.0, 0.5]], dtype=np.float64))
    all_verts = np.vstack(verts)

    faces = []
    for j in range(y_strips):
        base0 = j * n_prof
        base1 = (j + 1) * n_prof
        for i in range(n_prof):
            inext = (i + 1) % n_prof
            q0 = base0 + i
            q1 = base0 + inext
            q2 = base1 + inext
            q3 = base1 + i
            faces.append([q0, q2, q1])
            faces.append([q0, q3, q2])

    top_base = y_strips * n_prof
    for i in range(n_prof):
        inext = (i + 1) % n_prof
        faces.append([c0_idx, i, inext])
        faces.append([c1_idx, top_base + inext, top_base + i])

    return pymesh.form_mesh(all_verts, np.asarray(faces, dtype=np.int32))


def test_curved_cylinder_smooth_normals_and_crisp_caps():
    for num_segments in (100, 39):
        np.random.seed(0)
        cyl_mesh = _make_cylinder_mesh(
            [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], radius=0.5, num_segments=num_segments
        )
        geo = geometry.Mesh(cyl_mesh)
        pts, normals = _unpack_boundary(geo.sample_boundary(20_000))

        r_xy = np.hypot(pts[:, 0], pts[:, 1])
        barrel = (pts[:, 2] > 0.05) & (pts[:, 2] < 0.95)
        top_cap = (pts[:, 2] > 1.0 - 1e-5) & (r_xy < 0.49)
        bot_cap = (pts[:, 2] < 1e-5) & (r_xy < 0.49)
        assert barrel.sum() > 1000
        assert top_cap.sum() > 500
        assert bot_cap.sum() > 500

        radial_true = np.column_stack(
            [pts[barrel, 0], pts[barrel, 1], np.zeros(barrel.sum())]
        )
        barrel_err = _normal_angle_deg(normals[barrel], radial_true)
        assert barrel_err.max() < 0.05, (
            f"segments={num_segments}: barrel max angle {barrel_err.max():.4f} deg"
        )

        top_err = _normal_angle_deg(
            normals[top_cap], np.broadcast_to([0.0, 0.0, 1.0], (top_cap.sum(), 3))
        )
        bot_err = _normal_angle_deg(
            normals[bot_cap], np.broadcast_to([0.0, 0.0, -1.0], (bot_cap.sum(), 3))
        )
        assert top_err.max() < 1e-4
        assert bot_err.max() < 1e-4


def test_icosphere_smooth_normals():
    np.random.seed(0)
    geo = geometry.Mesh(pymesh.generate_icosphere(1.0, [0.0, 0.0, 0.0], 3))
    pts, normals = _unpack_boundary(geo.sample_boundary(20_000))

    err = _normal_angle_deg(normals, pts)
    assert err.mean() < 0.25, f"icosphere mean angle {err.mean():.4f} deg"
    assert err.max() < 0.5, f"icosphere max angle {err.max():.4f} deg"


def test_csg_hole_and_fillet_preserve_smooth_normals():
    np.random.seed(0)
    box = geometry.Mesh(pymesh.generate_box_mesh([-0.75, -1.0, -0.1], [1.0, 1.0, 0.1]))
    aux = geometry.Mesh(pymesh.generate_box_mesh([-0.75, -1.0, 0.1], [-0.55, 1.0, 0.3]))
    fillet_cyl = geometry.Mesh(
        _make_cylinder_mesh(
            [-0.55, -1.2, 0.3], [-0.55, 1.2, 0.3], radius=0.2, num_segments=100
        )
    )
    hole_cyl = geometry.Mesh(
        _make_cylinder_mesh(
            [0.25, 0.0, -0.5], [0.25, 0.0, 0.5], radius=0.4, num_segments=100
        )
    )

    part = (box + (aux - fillet_cyl)) - hole_cyl
    pts, normals = _unpack_boundary(part.sample_boundary(40_000))

    fillet_mask = (
        (pts[:, 0] > -0.75 + 1e-3)
        & (pts[:, 0] < -0.55 - 1e-3)
        & (pts[:, 2] > 0.1 + 1e-3)
        & (pts[:, 2] < 0.3 - 1e-3)
        & (np.abs(pts[:, 1]) < 0.99)
    )
    assert fillet_mask.sum() > 200
    fillet_true = np.column_stack(
        [
            -0.55 - pts[fillet_mask, 0],
            np.zeros(fillet_mask.sum()),
            0.3 - pts[fillet_mask, 2],
        ]
    )
    fillet_err = _normal_angle_deg(normals[fillet_mask], fillet_true)
    assert fillet_err.max() < 0.05, f"fillet max angle {fillet_err.max():.4f} deg"

    r_hole = np.hypot(pts[:, 0] - 0.25, pts[:, 1])
    hole_mask = (np.abs(pts[:, 2]) < 0.095) & (np.abs(r_hole - 0.4) < 1e-3)
    assert hole_mask.sum() > 200
    hole_true = np.column_stack(
        [0.25 - pts[hole_mask, 0], -pts[hole_mask, 1], np.zeros(hole_mask.sum())]
    )
    hole_err = _normal_angle_deg(normals[hole_mask], hole_true)
    assert hole_err.max() < 0.05, f"hole max angle {hole_err.max():.4f} deg"

    bot_mask = (
        (pts[:, 2] < -0.1 + 1e-5)
        & (pts[:, 0] > -0.74)
        & (pts[:, 0] < 0.99)
        & (np.abs(pts[:, 1]) < 0.99)
        & (r_hole > 0.41)
    )
    top_flat_mask = (
        (np.abs(pts[:, 2] - 0.1) < 1e-5)
        & (pts[:, 0] > -0.54)
        & (pts[:, 0] < 0.99)
        & (np.abs(pts[:, 1]) < 0.99)
        & (r_hole > 0.41)
    )
    right_mask = (
        (pts[:, 0] > 1.0 - 1e-5)
        & (np.abs(pts[:, 1]) < 0.99)
        & (np.abs(pts[:, 2]) < 0.095)
    )
    assert bot_mask.sum() > 200 and top_flat_mask.sum() > 200 and right_mask.sum() > 100

    for mask, vec in (
        (bot_mask, [0.0, 0.0, -1.0]),
        (top_flat_mask, [0.0, 0.0, 1.0]),
        (right_mask, [1.0, 0.0, 0.0]),
    ):
        flat_err = _normal_angle_deg(
            normals[mask], np.broadcast_to(vec, (mask.sum(), 3))
        )
        assert flat_err.max() < 1e-4


def test_prebaked_tangent_flat_preserved():
    np.random.seed(0)
    prebaked = geometry.Mesh(_make_prebaked_rounded_block(arc_segments=25, y_strips=4))
    pts, normals = _unpack_boundary(prebaked.sample_boundary(30_000))

    top_flat = (pts[:, 2] > 1.0 - 1e-5) & (pts[:, 0] > 1.01) & (pts[:, 0] < 1.99)
    fillet = (
        (pts[:, 0] < 1.0 - 1e-3)
        & (pts[:, 2] > 0.5 + 1e-3)
        & (pts[:, 1] > 0.05)
        & (pts[:, 1] < 1.95)
    )
    assert top_flat.sum() > 500
    assert fillet.sum() > 500

    top_err = _normal_angle_deg(
        normals[top_flat], np.broadcast_to([0.0, 0.0, 1.0], (top_flat.sum(), 3))
    )
    assert top_err.max() < 0.01, f"prebaked flat max angle {top_err.max():.4f} deg"

    fillet_true = np.column_stack(
        [pts[fillet, 0] - 1.0, np.zeros(fillet.sum()), pts[fillet, 2] - 0.5]
    )
    fillet_err = _normal_angle_deg(normals[fillet], fillet_true)
    assert fillet_err.max() < 0.05, f"prebaked fillet max angle {fillet_err.max():.4f} deg"


def test_adaptive_cylinder_not_flattened():
    # One coarse 18-deg 2-tri quad [0 deg, 18 deg] flanked by fine 3-deg quads
    angles_deg = np.concatenate([[0.0], np.arange(18.0, 360.0, 3.0)])
    graded = geometry.Mesh(
        _make_cylinder_mesh(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            radius=1.0,
            angles_rad=np.radians(angles_deg),
        )
    )
    np.random.seed(0)
    pts, normals = _unpack_boundary(graded.sample_boundary(30_000))

    barrel = (pts[:, 2] > 0.05) & (pts[:, 2] < 0.95)
    assert barrel.sum() > 2000
    radial_true = np.column_stack(
        [pts[barrel, 0], pts[barrel, 1], np.zeros(barrel.sum())]
    )
    barrel_err = _normal_angle_deg(normals[barrel], radial_true)
    assert barrel_err.mean() < 0.5, f"graded cylinder mean angle {barrel_err.mean():.4f} deg"

    # Coarse 18-deg sector sits at [0 deg, 18 deg] in the xy-plane; flattening gives ~8.5 deg max
    pt_angles = np.degrees(np.arctan2(pts[:, 1], pts[:, 0])) % 360.0
    coarse = barrel & (pt_angles > 0.5) & (pt_angles < 17.5)
    assert coarse.sum() > 100
    coarse_true = np.column_stack(
        [pts[coarse, 0], pts[coarse, 1], np.zeros(coarse.sum())]
    )
    coarse_err = _normal_angle_deg(normals[coarse], coarse_true)
    assert coarse_err.max() < 4.0, (
        f"coarse quad falsely flattened: max {coarse_err.max():.4f} deg"
    )


def test_micro_scale_csg_normal_transfer():
    np.random.seed(0)
    scale = 1e-8
    cyl = geometry.Mesh(
        _make_cylinder_mesh(
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0 * scale],
            radius=0.5 * scale,
            num_segments=100,
        )
    )
    box = geometry.Mesh(
        pymesh.generate_box_mesh(
            [0.2 * scale, -0.6 * scale, 0.2 * scale],
            [0.8 * scale, 0.6 * scale, 0.8 * scale],
        )
    )
    part = cyl + box
    pts, normals, _ = part.random_boundary_points(20_000)

    barrel = (
        (pts[:, 0] < 0.0)
        & (pts[:, 2] > 0.05 * scale)
        & (pts[:, 2] < 0.95 * scale)
    )
    assert barrel.sum() > 500
    radial_true = np.column_stack(
        [pts[barrel, 0], pts[barrel, 1], np.zeros(barrel.sum())]
    )
    err = _normal_angle_deg(normals[barrel], radial_true)
    assert err.max() < 0.05, f"micro-scale barrel max angle {err.max():.4f} deg"

    # Tilted 3D needle triangle barycentric stability (no cancellation blow-up)
    v0 = np.array([[10.0, 20.0, 30.0]])
    v1 = np.array([[10.0 + 1e-9, 20.0, 30.0 + 1e-9]])
    v2 = np.array([[11.0, 21.0, 31.0]])
    centroid = (v0 + v1 + v2) / 3.0
    query = np.vstack([v0, v1, v2, centroid])
    bary, valid = mesh_module._barycentric_coords(query, v0, v1, v2)
    assert bool(valid[0]) is True
    expected_bary = np.array(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1 / 3, 1 / 3, 1 / 3]]
    )
    np.testing.assert_allclose(bary, expected_bary, atol=1e-4)


def test_crease_angle_zero_and_validation():
    cyl_mesh = _make_cylinder_mesh(
        [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], radius=0.5, num_segments=39
    )
    with pytest.raises(ValueError, match="crease_angle"):
        geometry.Mesh(cyl_mesh, crease_angle=-1.0)
    with pytest.raises(ValueError, match="crease_angle"):
        geometry.Mesh(cyl_mesh, crease_angle=np.nan)

    flat = geometry.Mesh(cyl_mesh, crease_angle=0.0)
    np.random.seed(0)
    pts, normals, _ = flat.random_boundary_points(2000)
    dots = np.abs(normals.astype(np.float64) @ flat.face_normal.T)
    np.testing.assert_allclose(dots.max(axis=1), 1.0, atol=1e-5)

    barrel = (pts[:, 2] > 0.05) & (pts[:, 2] < 0.95)
    radial_true = np.column_stack(
        [pts[barrel, 0], pts[barrel, 1], np.zeros(barrel.sum())]
    )
    assert _normal_angle_deg(normals[barrel], radial_true).max() > 4.0

    # Mixed crease_angle CSG retains the positive crease angle
    flat_box = geometry.Mesh(
        pymesh.generate_box_mesh([-0.5, -0.5, 0.2], [0.5, 0.5, 0.8]),
        crease_angle=0.0,
    )
    smooth_cyl = geometry.Mesh(cyl_mesh, crease_angle=30.0)
    mixed = flat_box - smooth_cyl
    assert mixed.crease_angle == 30.0


def test_translate_far_offset_precision():
    far_box = geometry.Mesh(
        pymesh.generate_box_mesh([1e6, 1e6, 1e6], [1e6 + 0.01, 1e6 + 0.01, 1e6 + 0.01])
    )
    shifted = far_box.translate([-1e6, -1e6, -1e6], relative=True)
    extent = shifted.vertices.max(axis=0) - shifted.vertices.min(axis=0)
    np.testing.assert_allclose(extent, [0.01, 0.01, 0.01], rtol=1e-5)


def test_scale_negative_reflection_preserves_outward_normals_and_sdf():
    unit_cube = geometry.Mesh(pymesh.generate_box_mesh([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]))
    for scale_arg, expected_center in (
        (-1.0, np.array([-0.5, -0.5, -0.5], dtype=np.float64)),
        ((-1.0, 1.0, 1.0), np.array([-0.5, 0.5, 0.5], dtype=np.float64)),
    ):
        reflected = unit_cube.scale(scale_arg)
        np.random.seed(0)
        bpts, bnormals, _ = reflected.random_boundary_points(500)
        axis_idx = np.argmax(np.abs(bpts - expected_center), axis=1)
        expected_n = np.zeros_like(bpts, dtype=np.float64)
        expected_n[np.arange(len(bpts)), axis_idx] = np.sign(
            bpts[np.arange(len(bpts)), axis_idx] - expected_center[axis_idx]
        )
        assert np.all(np.sum(bnormals.astype(np.float64) * expected_n, axis=1) > 0.99)

        sdf_center = reflected.sdf_func(expected_center[None, :].astype("float32"))
        assert float(sdf_center[0, 0]) < -0.49
        interior = reflected.sample_interior(16)
        assert np.all(interior["sdf"] > 0.0)


def test_scale_nonuniform_transforms_normals():
    sphere = geometry.Mesh(pymesh.generate_icosphere(1.0, [0.0, 0.0, 0.0], 3))
    ellipsoid = sphere.scale((2.0, 1.0, 0.5))
    np.random.seed(0)
    epts, enormals = _unpack_boundary(ellipsoid.sample_boundary(10_000))
    epts_f64 = epts.astype(np.float64)
    ellipsoid_true = np.column_stack(
        [epts_f64[:, 0] / 4.0, epts_f64[:, 1], 4.0 * epts_f64[:, 2]]
    )
    err = _normal_angle_deg(enormals, ellipsoid_true)
    assert err.mean() < 0.5, f"ellipsoid mean angle {err.mean():.4f} deg"


def test_scale_invalid_values_raise():
    unit_cube = geometry.Mesh(pymesh.generate_box_mesh([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]))
    for bad_scale in (0.0, (1.0, 0.0, 1.0), np.nan, np.inf):
        with pytest.raises(ValueError, match="finite and non-zero"):
            unit_cube.scale(bad_scale)
    for bad_shape in (np.ones((2, 2)), np.ones((1, 3))):
        with pytest.raises(ValueError, match="scalar or shape"):
            unit_cube.scale(bad_shape)


def test_exact_sdf_derivatives_large_scale_and_nonconvex():
    box = (
        geometry.Mesh(pymesh.generate_box_mesh([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]))
        .scale(100.0)
        .translate([500.0, 500.0, 500.0], relative=True)
    )
    pts = np.array(
        [
            [510.0, 550.0, 550.0],
            [590.0, 550.0, 550.0],
            [550.0, 510.0, 550.0],
            [550.0, 590.0, 550.0],
            [550.0, 550.0, 510.0],
            [550.0, 550.0, 590.0],
        ],
        dtype="float32",
    )
    expected = np.array(
        [
            [-1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    grads = box.sdf_derivatives(pts)
    np.testing.assert_allclose(grads, expected, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(grads, axis=-1), 1.0, atol=1e-5)

    # Near-surface points (1e-15 offset) exercise the pseudonormal fallback
    unit_box = geometry.Mesh(pymesh.generate_box_mesh([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]))
    near_pts = np.array(
        [
            [1e-15, 0.5, 0.5],
            [-1e-15, -1e-15, 0.5],
            [-1e-15, -1e-15, -1e-15],
        ],
        dtype=np.float64,
    )
    near_expected = np.array(
        [
            [-1.0, 0.0, 0.0],
            [-1.0 / np.sqrt(2.0), -1.0 / np.sqrt(2.0), 0.0],
            [-1.0 / np.sqrt(3.0), -1.0 / np.sqrt(3.0), -1.0 / np.sqrt(3.0)],
        ],
        dtype=np.float64,
    )
    near_grads = unit_box.sdf_derivatives(near_pts)
    np.testing.assert_allclose(near_grads, near_expected, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(near_grads, axis=-1), 1.0, atol=1e-5)

    # Non-convex L-bracket CSG: face-closest and concave re-entrant edge-closest
    arm_x = geometry.Mesh(pymesh.generate_box_mesh([0.0, 0.0, 0.0], [2.0, 1.0, 1.0]))
    arm_y = geometry.Mesh(pymesh.generate_box_mesh([0.0, 0.0, 0.0], [1.0, 2.0, 1.0]))
    l_bracket = arm_x + arm_y

    l_pts = np.array(
        [
            [0.8, 0.8, 0.5],
            [1.5, 0.2, 0.5],
            [0.2, 1.5, 0.5],
            [1.5, 0.5, 0.9],
        ],
        dtype="float32",
    )
    l_grads = l_bracket.sdf_derivatives(l_pts)

    h = 1e-7
    ref_grads = np.zeros((len(l_pts), 3), dtype=np.float64)
    l_pts_f64 = l_pts.astype(np.float64)
    for dim in range(3):
        step = np.zeros_like(l_pts_f64)
        step[:, dim] = h
        sd_plus, _, _, _ = pymesh.signed_distance_to_mesh(
            l_bracket.py_mesh, l_pts_f64 + step
        )
        sd_minus, _, _, _ = pymesh.signed_distance_to_mesh(
            l_bracket.py_mesh, l_pts_f64 - step
        )
        ref_grads[:, dim] = (sd_plus - sd_minus) / (2.0 * h)
    np.testing.assert_allclose(l_grads, ref_grads, atol=1e-5)

    np.random.seed(0)
    interior = l_bracket.sample_interior(64, compute_sdf_derivatives=True)
    i_pts = np.hstack([interior["x"], interior["y"], interior["z"]])
    i_grads = np.hstack([interior["sdf__x"], interior["sdf__y"], interior["sdf__z"]])
    np.testing.assert_allclose(i_grads, -l_bracket.sdf_derivatives(i_pts), atol=1e-6)


def test_on_boundary_scale_relative():
    np.random.seed(0)
    center = np.array([15.0, -20.0, 30.0])
    sphere = geometry.Mesh(pymesh.generate_icosphere(10.0, center, 3))
    bpts, _, _ = sphere.random_boundary_points(500)
    assert sphere.on_boundary(bpts).all()

    non_boundary = np.array(
        [[15.0, -20.0, 30.0], [100.0, 100.0, 100.0]], dtype="float32"
    )
    assert not sphere.on_boundary(non_boundary).any()

    # Micro-scale (1e-12) box must not falsely treat interior/exterior as on_boundary
    s = 1e-12
    micro_box = geometry.Mesh(pymesh.generate_box_mesh([0.0, 0.0, 0.0], [s, s, s]))
    micro_pts = np.array(
        [[0.0, 0.5 * s, 0.5 * s], [0.5 * s, 0.5 * s, 0.5 * s], [2.0 * s, 0.5 * s, 0.5 * s]],
        dtype=np.float64,
    )
    np.testing.assert_array_equal(micro_box.on_boundary(micro_pts), [True, False, False])


def test_qmc_halton_triangle_2d_coverage():
    verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    tri_mesh = geometry.Mesh(
        pymesh.form_mesh(verts, np.array([[0, 1, 2]], dtype=np.int32))
    )

    pts, _, _ = tri_mesh.random_boundary_points(500, random="Halton")
    centroid = pts.mean(axis=0)
    np.testing.assert_allclose(centroid[:2], [1.0 / 3.0, 1.0 / 3.0], atol=0.02)
    # When r1 == r2, x = (1 - r) * sqrt(r) <= 0.385, so x > 0.5 has zero points
    assert (pts[:, 0] > 0.5).sum() > 50

    pts_single = mesh_module.sample_in_triangle(
        verts[0], verts[1], verts[2], 500, random="Halton"
    )
    np.testing.assert_allclose(
        pts_single.mean(axis=0)[:2], [1.0 / 3.0, 1.0 / 3.0], atol=0.02
    )
    assert (pts_single[:, 0] > 0.5).sum() > 50


def test_random_points_unsatisfiable_criteria_raises():
    box = geometry.Mesh(pymesh.generate_box_mesh([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]))
    with pytest.raises(ValueError, match="Sample interior points failed"):
        box.random_points(8, criteria=lambda x, y, z: x > 10.0)


@pytest.mark.skipif(
    not (_BRACKET_STL_DIR / "support.stl").exists(),
    reason="examples/bracket/stl assets not available",
)
def test_bracket_stl_csg_normals():
    np.random.seed(0)
    support = geometry.Mesh(str(_BRACKET_STL_DIR / "support.stl"))
    bracket = geometry.Mesh(str(_BRACKET_STL_DIR / "bracket.stl"))
    aux_lower = geometry.Mesh(str(_BRACKET_STL_DIR / "aux_lower.stl"))
    aux_upper = geometry.Mesh(str(_BRACKET_STL_DIR / "aux_upper.stl"))
    cylinder_hole = geometry.Mesh(str(_BRACKET_STL_DIR / "cylinder_hole.stl"))
    cylinder_lower = geometry.Mesh(str(_BRACKET_STL_DIR / "cylinder_lower.stl"))
    cylinder_upper = geometry.Mesh(str(_BRACKET_STL_DIR / "cylinder_upper.stl"))

    curve_lower = aux_lower - cylinder_lower
    curve_upper = aux_upper - cylinder_upper
    geo = support + bracket + curve_lower + curve_upper - cylinder_hole

    pts, normals = _unpack_boundary(
        geo.sample_boundary(
            50_000,
            criteria=lambda x, y, z: (x > -1.0 + 1e-7) & (x < 1.0 - 1e-7),
        )
    )

    lower_fillet = (
        (pts[:, 0] > -0.75 + 1e-3)
        & (pts[:, 0] < -0.65 - 1e-3)
        & (pts[:, 2] > -0.2 + 1e-3)
        & (pts[:, 2] < -0.1 - 1e-3)
        & (np.abs(pts[:, 1]) < 0.99)
    )
    upper_fillet = (
        (pts[:, 0] > -0.75 + 1e-3)
        & (pts[:, 0] < -0.65 - 1e-3)
        & (pts[:, 2] > 0.1 + 1e-3)
        & (pts[:, 2] < 0.2 - 1e-3)
        & (np.abs(pts[:, 1]) < 0.99)
    )
    r_hole = np.hypot(pts[:, 0] - 0.125, pts[:, 1])
    hole_wall = (np.abs(pts[:, 2]) < 0.095) & (np.abs(r_hole - 0.7) < 1e-3)

    assert lower_fillet.sum() > 200
    assert upper_fillet.sum() > 200
    assert hole_wall.sum() > 200

    lower_true = np.column_stack(
        [
            -0.65 - pts[lower_fillet, 0],
            np.zeros(lower_fillet.sum()),
            -0.2 - pts[lower_fillet, 2],
        ]
    )
    upper_true = np.column_stack(
        [
            -0.65 - pts[upper_fillet, 0],
            np.zeros(upper_fillet.sum()),
            0.2 - pts[upper_fillet, 2],
        ]
    )
    hole_true = np.column_stack(
        [
            0.125 - pts[hole_wall, 0],
            -pts[hole_wall, 1],
            np.zeros(hole_wall.sum()),
        ]
    )

    assert _normal_angle_deg(normals[lower_fillet], lower_true).max() < 0.01
    assert _normal_angle_deg(normals[upper_fillet], upper_true).max() < 0.01
    assert _normal_angle_deg(normals[hole_wall], hole_true).max() < 0.01

    top_flat = (
        (np.abs(pts[:, 2] - 0.1) < 1e-5)
        & (pts[:, 0] > -0.64)
        & (pts[:, 0] < 0.99)
        & (np.abs(pts[:, 1]) < 0.99)
        & (r_hole > 0.71)
    )
    bot_flat = (
        (np.abs(pts[:, 2] + 0.1) < 1e-5)
        & (pts[:, 0] > -0.64)
        & (pts[:, 0] < 0.99)
        & (np.abs(pts[:, 1]) < 0.99)
        & (r_hole > 0.71)
    )
    pos_y = (
        (pts[:, 1] > 1.0 - 1e-5)
        & (pts[:, 0] > -0.99)
        & (pts[:, 0] < 0.99)
        & (np.abs(pts[:, 2]) < 0.99)
        & (np.abs(np.abs(pts[:, 2]) - 0.1) > 1e-3)
    )
    neg_y = (
        (pts[:, 1] < -1.0 + 1e-5)
        & (pts[:, 0] > -0.99)
        & (pts[:, 0] < 0.99)
        & (np.abs(pts[:, 2]) < 0.99)
        & (np.abs(np.abs(pts[:, 2]) - 0.1) > 1e-3)
    )
    for mask, vec in (
        (top_flat, [0.0, 0.0, 1.0]),
        (bot_flat, [0.0, 0.0, -1.0]),
        (pos_y, [0.0, 1.0, 0.0]),
        (neg_y, [0.0, -1.0, 0.0]),
    ):
        assert mask.sum() > 200
        err = _normal_angle_deg(normals[mask], np.broadcast_to(vec, (mask.sum(), 3)))
        assert err.max() < 1e-4


def _make_rotated_sliver_prism(sliver_width: float, offset: float = 0.0):
    """Build a closed 60-deg prism with sliver strips on both sides of its sharp edge."""
    h = np.sqrt(3.0) / 2.0
    v_bot = np.array(
        [
            [0.0, 0.0, 0.0],
            [sliver_width, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, h, 0.0],
            [0.5 * sliver_width, h * sliver_width, 0.0],
        ],
        dtype=np.float64,
    )
    verts = np.vstack([v_bot, v_bot + np.array([0.0, 0.0, 1.0])])
    faces = np.array(
        [
            [0, 4, 1],
            [1, 4, 3],
            [1, 3, 2],
            [5, 6, 9],
            [6, 8, 9],
            [6, 7, 8],
            [0, 1, 6],
            [0, 6, 5],
            [1, 2, 7],
            [1, 7, 6],
            [2, 3, 8],
            [2, 8, 7],
            [3, 4, 9],
            [3, 9, 8],
            [4, 0, 5],
            [4, 5, 9],
        ],
        dtype=np.int32,
    )
    rot, _ = np.linalg.qr(
        np.array([[1.0, 2.0, -1.0], [0.5, -1.0, 2.0], [-2.0, 1.0, 1.5]])
    )
    if np.linalg.det(rot) < 0.0:
        rot[:, 0] *= -1.0
    verts = verts @ rot.T + offset
    # Both points lie in the exterior Voronoi wedge of the 60-deg edge at distance 0.1,
    # on opposite sides so whichever incident sliver face is returned has negative dot
    # with one point (guaranteeing a sign flip if edge classification fails).
    a1, a2 = np.radians(155.0), np.radians(265.0)
    ext_pts = (
        np.array(
            [
                [0.1 * np.cos(a1), 0.1 * np.sin(a1), 0.37],
                [0.1 * np.cos(a2), 0.1 * np.sin(a2), 0.37],
            ],
            dtype=np.float64,
        )
        @ rot.T
        + offset
    )
    return pymesh.form_mesh(verts, faces), ext_pts


def test_fast_parallel_sdf_matches_reference_across_edge_cases(monkeypatch):
    rng = np.random.default_rng(7)
    warnings = []
    lookup_calls = 0
    orig_lookup = pymesh.BVH.lookup

    def _spy_lookup(self, pts):
        nonlocal lookup_calls
        lookup_calls += 1
        return orig_lookup(self, pts)

    monkeypatch.setattr(mesh_module.logger, "warning", lambda msg: warnings.append(msg))
    monkeypatch.setattr(pymesh.BVH, "lookup", _spy_lookup)

    sphere = geometry.Mesh(pymesh.generate_icosphere(1.0, [0.0, 0.0, 0.0], 3))
    thin_plate = geometry.Mesh(
        pymesh.generate_box_mesh([0.0, 0.0, 0.0], [1.0, 1.0, 1e-3])
    )
    far_box = geometry.Mesh(
        pymesh.generate_box_mesh([1e6, 1e6, 1e6], [1e6 + 0.01, 1e6 + 0.01, 1e6 + 0.01])
    )

    prev_dtype = paddle.get_default_dtype()
    paddle.set_default_dtype("float64")
    try:
        thin_bdy = np.array(
            [
                [0.5, 0.5, 0.0],
                [0.5, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        )
        thin_bdy_expected_grad = np.array(
            [
                [0.0, 0.0, -1.0],
                [0.0, -1.0 / np.sqrt(2.0), -1.0 / np.sqrt(2.0)],
                [-1.0 / np.sqrt(3.0), -1.0 / np.sqrt(3.0), -1.0 / np.sqrt(3.0)],
            ],
            dtype=np.float64,
        )
        cases = [
            (sphere, rng.uniform(-1.5, 1.5, size=(500, 3))),
            (
                thin_plate,
                np.vstack(
                    [
                        rng.uniform(
                            [-0.1, -0.1, -0.002], [1.1, 1.1, 0.003], size=(400, 3)
                        ),
                        thin_bdy,
                    ]
                ),
            ),
            (
                far_box,
                np.array([1e6, 1e6, 1e6]) - 0.002 + rng.random((300, 3)) * 0.014,
            ),
        ]
        for geo, pts in cases:
            sdf_fast = geo.sdf_func(pts).ravel()
            sdf_ref, _, _, _ = pymesh.signed_distance_to_mesh(geo.py_mesh, pts)
            np.testing.assert_allclose(sdf_fast, sdf_ref, atol=1e-14, rtol=0.0)

        # Verify vertex/edge/face pseudonormal gradients on exact boundary hits.
        np.testing.assert_allclose(
            thin_plate.sdf_derivatives(thin_bdy), thin_bdy_expected_grad, atol=1e-12
        )

        # Sharp 60-deg rotated prism with sliver triangles (origin & shifted offset).
        for offset in (0.0, 100.0):
            for width in (1e-3, 1e-8, 1e-13):
                prism_raw, ext_pts = _make_rotated_sliver_prism(width, offset=offset)
                prism = geometry.Mesh(prism_raw)
                np.testing.assert_allclose(
                    prism.sdf_func(ext_pts).ravel(), [0.1, 0.1], atol=1e-14, rtol=0.0
                )

        # Multi-chunk execution (> 250k points) on a unit cube against exact analytical SDF.
        unit_box = geometry.Mesh(
            pymesh.generate_box_mesh([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
        )
        chunk_pts = rng.uniform(-0.5, 1.5, size=(260_000, 3))
        q_rel = np.abs(chunk_pts - 0.5) - 0.5
        exact_box_sdf = np.linalg.norm(
            np.maximum(q_rel, 0.0), axis=-1
        ) + np.minimum(np.max(q_rel, axis=-1), 0.0)
        np.testing.assert_allclose(
            unit_box.sdf_func(chunk_pts).ravel(), exact_box_sdf, atol=1e-14, rtol=0.0
        )

        # Single-point (1D and 2D), empty, strided, float32, and int32 inputs.
        pt_1d = np.array([0.2, 0.3, 0.4], dtype=np.float64)
        pt_2d = pt_1d[None, :]
        s_ref_1, _, cp_ref_1, _ = pymesh.signed_distance_to_mesh(sphere.py_mesh, pt_2d)
        expected_grad_1 = -(pt_1d - cp_ref_1[0]) / np.linalg.norm(pt_1d - cp_ref_1[0])
        for query in (pt_1d, pt_2d):
            sdf_1 = sphere.sdf_func(query)
            assert sdf_1.shape == (1, 1)
            np.testing.assert_allclose(sdf_1.ravel(), s_ref_1, atol=1e-14)
            grad_1 = sphere.sdf_derivatives(query)
            assert grad_1.shape == (1, 3)
            np.testing.assert_allclose(grad_1[0], expected_grad_1, atol=1e-12)

        assert sphere.sdf_func(np.empty((0, 3), dtype=np.float64)).shape == (0, 1)

        strided = rng.uniform(-1.5, 1.5, size=(40, 3))[::2]
        s_ref_strided, _, _, _ = pymesh.signed_distance_to_mesh(sphere.py_mesh, strided)
        np.testing.assert_allclose(
            sphere.sdf_func(strided).ravel(), s_ref_strided, atol=1e-14
        )
        np.testing.assert_allclose(
            sphere.sdf_func(strided.astype(np.float32)).ravel(),
            pymesh.signed_distance_to_mesh(
                sphere.py_mesh, strided.astype(np.float32).astype(np.float64)
            )[0],
            atol=1e-14,
        )
        int_pts = np.array([[0, 0, 0], [2, 0, 0]], dtype=np.int32)
        np.testing.assert_allclose(
            sphere.sdf_func(int_pts).ravel(),
            pymesh.signed_distance_to_mesh(sphere.py_mesh, int_pts.astype(np.float64))[
                0
            ],
            atol=1e-14,
        )

        # Malformed point shapes must raise ValueError instead of crashing C++ BVH.
        with pytest.raises(ValueError, match="arg `points` must have shape"):
            sphere.sdf_func(np.empty((0,), dtype=np.float64))
        with pytest.raises(ValueError, match="arg `points` must have shape"):
            sphere.sdf_func(np.zeros((2, 2), dtype=np.float64))
    finally:
        paddle.set_default_dtype(prev_dtype)

    assert lookup_calls > 0
    assert warnings == []


def test_sdf_fallback_warns_once_and_latches_on_fast_path_error(monkeypatch):
    box = geometry.Mesh(pymesh.generate_box_mesh([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]))
    pts = np.array(
        [[0.5, 0.5, 0.5], [2.0, 0.5, 0.5], [0.0, 0.5, 0.5]], dtype=np.float64
    )
    sdf_ref, _, _, _ = pymesh.signed_distance_to_mesh(box.py_mesh, pts)

    warnings = []
    lookup_attempts = 0
    monkeypatch.setattr(mesh_module.logger, "warning", lambda msg: warnings.append(msg))

    def _boom_lookup(self, _):
        nonlocal lookup_attempts
        lookup_attempts += 1
        raise RuntimeError("simulated lookup failure")

    monkeypatch.setattr(pymesh.BVH, "lookup", _boom_lookup)

    sdf1 = box.sdf_func(pts).ravel()
    sdf2 = box.sdf_func(pts).ravel()
    np.testing.assert_allclose(sdf1, sdf_ref, atol=1e-6)
    np.testing.assert_allclose(sdf2, sdf_ref, atol=1e-6)
    assert len(warnings) == 1
    assert lookup_attempts == 1

    # Failure while precomputing pseudonormals must also fall back and latch.
    box2 = geometry.Mesh(pymesh.generate_box_mesh([0.0, 0.0, 0.0], [1.0, 1.0, 1.0]))
    warnings.clear()
    normal_attempts = 0

    def _boom_normals(*args, **kwargs):
        nonlocal normal_attempts
        normal_attempts += 1
        raise RuntimeError("simulated edge_normals failure")

    monkeypatch.setattr(pymesh, "edge_normals", _boom_normals)
    sdf3 = box2.sdf_func(pts).ravel()
    sdf4 = box2.sdf_func(pts).ravel()
    np.testing.assert_allclose(sdf3, sdf_ref, atol=1e-6)
    np.testing.assert_allclose(sdf4, sdf_ref, atol=1e-6)
    assert len(warnings) == 1
    assert normal_attempts == 1


def test_sample_in_triangle_criteria_receives_column_vectors():
    v0 = np.array([0.0, 0.0, 0.0])
    v1 = np.array([1.0, 0.0, 0.0])
    v2 = np.array([0.0, 1.0, 0.0])
    observed_shapes = []

    def _criteria(x, y, z):
        observed_shapes.append((x.shape, y.shape, z.shape))
        pts_3d = np.hstack([x, y, z])
        assert pts_3d.shape == (len(x), 3)
        return (x > 0.5) & (y < 0.25)

    pts = mesh_module.sample_in_triangle(
        v0, v1, v2, 64, random="Halton", criteria=_criteria
    )
    assert observed_shapes
    for sx, sy, sz in observed_shapes:
        assert sx == sy == sz
        assert len(sx) == 2 and sx[1] == 1
    assert pts.shape == (64, 3)
    assert (pts[:, 0] > 0.5).all()
    assert (pts[:, 1] < 0.25).all()
    np.testing.assert_allclose(pts[:, 2], 0.0, rtol=0.0, atol=0.0)

    # Sequence return from criteria is also coerced cleanly via np.asarray.
    pts_list = mesh_module.sample_in_triangle(
        v0,
        v1,
        v2,
        16,
        random="Halton",
        criteria=lambda x, y, z: [bool(v) for v in (x[:, 0] > 0.5)],
    )
    assert pts_list.shape == (16, 3)
    assert (pts_list[:, 0] > 0.5).all()


if __name__ == "__main__":
    pytest.main()
