# Copyright (c) 2023 PaddlePaddle Authors. All Rights Reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Code below is heavily based on [https://github.com/lululxvi/deepxde](https://github.com/lululxvi/deepxde)
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import paddle
from scipy import spatial

from ppsci.geometry import geometry
from ppsci.geometry import geometry_nd
from ppsci.geometry import sampler


def _allocate_edge_counts(lengths: np.ndarray, n: int) -> np.ndarray:
    """Largest-remainder integer allocation summing exactly to n."""
    if n == 0:
        return np.zeros(len(lengths), dtype=np.int64)
    raw = (lengths / float(np.sum(lengths))) * float(n)
    counts = np.floor(raw).astype(np.int64)
    rem = int(n - np.sum(counts))
    if rem > 0:
        order = np.argsort(-(raw - counts), kind="mergesort")
        counts[order[:rem]] += 1
    return counts


def _sample_unit_avoiding_corners(
    n: int, random: str, corners: np.ndarray, tol: float
) -> np.ndarray:
    """Sample n values in (0, 1) strictly avoiding sorted corner positions in O(n log V)."""
    if n == 0:
        sampler.sample(0, 1, random)
        return np.empty((0,), dtype=np.float64)
    sorted_corners = np.sort(np.asarray(corners, dtype=np.float64))
    collected = []
    size = 0
    skip = 0
    tries = 0
    while size < n:
        batch = max(n - size + 8, 16)
        u = np.ravel(sampler.sample(batch, 1, random, skip=skip)).astype(np.float64)
        skip += batch
        idx = np.searchsorted(sorted_corners, u)
        right = np.minimum(idx, len(sorted_corners) - 1)
        left = np.maximum(idx - 1, 0)
        dist = np.minimum(
            np.abs(u - sorted_corners[left]), np.abs(u - sorted_corners[right])
        )
        u = u[dist > tol]
        if len(u) > 0:
            collected.append(u[: n - size])
            size += min(len(u), n - size)
        tries += 1
        if tries >= 1000:
            raise ValueError("Failed to sample boundary points away from corners.")
    return np.concatenate(collected, axis=0)


def _edge_tol_2d(
    x_arr: np.ndarray, verts64: np.ndarray, lengths64: np.ndarray, diam: float
) -> np.ndarray:
    """Scale- and coordinate-precision-aware boundary tolerance for 2D polygonal edges."""
    eps = (
        float(np.finfo(x_arr.dtype).eps)
        if np.issubdtype(x_arr.dtype, np.floating)
        else float(np.finfo(np.float64).eps)
    )
    pts64 = np.atleast_2d(x_arr.astype(np.float64))
    vert_scale = float(np.max(np.abs(verts64)))
    scale = np.maximum(
        np.max(np.abs(pts64), axis=-1), max(vert_scale, float(diam))
    )
    return np.minimum(0.25 * float(np.min(lengths64)), 16.0 * eps * scale)


def _min_dist_to_segments_2d_f64(
    points64: np.ndarray,
    starts64: np.ndarray,
    unit_dirs64: np.ndarray,
    lengths64: np.ndarray,
) -> np.ndarray:
    """Return shortest Euclidean distance from each point to a 2D polyline in O(N) memory."""
    min_d = np.full(points64.shape[0], np.inf, dtype=np.float64)
    for i in range(starts64.shape[0]):
        vp = points64 - starts64[i]
        proj = np.clip(
            vp[:, 0] * unit_dirs64[i, 0] + vp[:, 1] * unit_dirs64[i, 1],
            0.0,
            lengths64[i],
        )
        dx = vp[:, 0] - proj * unit_dirs64[i, 0]
        dy = vp[:, 1] - proj * unit_dirs64[i, 1]
        np.minimum(min_d, np.hypot(dx, dy), out=min_d)
    return min_d


def _boundary_normals_2d_f64(
    points64: np.ndarray,
    starts64: np.ndarray,
    unit_dirs64: np.ndarray,
    lengths64: np.ndarray,
    tol: np.ndarray,
    normals64: np.ndarray,
) -> np.ndarray:
    """Compute averaged outward unit edge normals in a single O(N)-memory pass."""
    normal_sum = np.zeros((points64.shape[0], 2), dtype=np.float64)
    for i in range(starts64.shape[0]):
        vp = points64 - starts64[i]
        proj = np.clip(
            vp[:, 0] * unit_dirs64[i, 0] + vp[:, 1] * unit_dirs64[i, 1],
            0.0,
            lengths64[i],
        )
        dx = vp[:, 0] - proj * unit_dirs64[i, 0]
        dy = vp[:, 1] - proj * unit_dirs64[i, 1]
        on_edge = np.hypot(dx, dy) <= tol
        if np.any(on_edge):
            normal_sum[on_edge] += normals64[i]
    norms = np.hypot(normal_sum[:, 0], normal_sum[:, 1])[:, None]
    return np.divide(
        normal_sum, norms, out=np.zeros_like(normal_sum), where=norms > 0.0
    )


def _edge_sdf_derivatives_2d(
    pts64: np.ndarray,
    strictly_inside: np.ndarray,
    starts64: np.ndarray,
    unit_dirs64: np.ndarray,
    lengths64: np.ndarray,
    normals64: np.ndarray,
    verts64: np.ndarray,
    diam: float,
    out_dtype: np.dtype,
) -> np.ndarray:
    """Compute exact analytical 2D polygonal SDF gradients in a single O(N)-memory pass."""
    n_pts = pts64.shape[0]
    tol = _edge_tol_2d(pts64, verts64, lengths64, diam)
    min_d = np.full(n_pts, np.inf, dtype=np.float64)
    min_dx = np.zeros(n_pts, dtype=np.float64)
    min_dy = np.zeros(n_pts, dtype=np.float64)
    normal_sum = np.zeros((n_pts, 2), dtype=np.float64)

    for i in range(starts64.shape[0]):
        vp = pts64 - starts64[i]
        proj = np.clip(
            vp[:, 0] * unit_dirs64[i, 0] + vp[:, 1] * unit_dirs64[i, 1],
            0.0,
            lengths64[i],
        )
        dx = vp[:, 0] - proj * unit_dirs64[i, 0]
        dy = vp[:, 1] - proj * unit_dirs64[i, 1]
        d = np.hypot(dx, dy)
        better = d < min_d
        if np.any(better):
            min_d[better] = d[better]
            min_dx[better] = dx[better]
            min_dy[better] = dy[better]
        on_edge = d <= tol
        if np.any(on_edge):
            normal_sum[on_edge] += normals64[i]

    sign = np.where(strictly_inside, -1.0, 1.0)
    near = min_d <= tol
    safe_d = np.where(near, 1.0, min_d)
    grad = np.empty((n_pts, 2), dtype=np.float64)
    grad[:, 0] = (sign * min_dx) / safe_d
    grad[:, 1] = (sign * min_dy) / safe_d
    if np.any(near):
        near_normals = normal_sum[near]
        norms = np.hypot(near_normals[:, 0], near_normals[:, 1])[:, None]
        grad[near] = np.divide(
            near_normals, norms, out=np.zeros_like(near_normals), where=norms > 0.0
        )
    nan_rows = np.any(np.isnan(pts64), axis=1)
    if np.any(nan_rows):
        grad[nan_rows] = np.nan
    return grad.astype(out_dtype)


class Disk(geometry.Geometry):
    """Class for disk geometry

    Args:
        center (Tuple[float, float]): Center point of disk [x0, y0].
        radius (float): Radius of disk.

    Examples:
        >>> import ppsci
        >>> geom = ppsci.geometry.Disk((0.0, 0.0), 1.0)
    """

    def __init__(self, center: Tuple[float, float], radius: float):
        center64 = np.asarray(center, dtype=np.float64).ravel()
        if center64.size != 2 or not np.all(np.isfinite(center64)):
            raise ValueError(f"Disk requires a finite 2D center, got {center!r}.")
        radius64 = float(radius)
        if not np.isfinite(radius64) or radius64 <= 0.0:
            raise ValueError(f"Disk radius must be finite and positive, got {radius}.")

        out_dtype = paddle.get_default_dtype()
        self._center64 = center64
        self._radius64 = radius64
        self.center = center64.astype(out_dtype)
        self.radius = radius
        super().__init__(
            2,
            ((center64 - radius64).astype(out_dtype), (center64 + radius64).astype(out_dtype)),
            2.0 * radius64,
        )

    @property
    def boundary_measure(self) -> float:
        return float(2.0 * np.pi * self._radius64)

    def _dist_and_tol(self, x):
        x_arr = np.asarray(x)
        diff = x_arr.astype(np.float64) - self._center64
        dist = np.hypot(diff[..., 0], diff[..., 1])
        eps = (
            float(np.finfo(x_arr.dtype).eps)
            if np.issubdtype(x_arr.dtype, np.floating)
            else float(np.finfo(np.float64).eps)
        )
        center_scale = float(np.max(np.abs(self._center64)))
        scale = np.maximum(np.maximum(dist, self._radius64), center_scale)
        tol = np.minimum(0.25 * self._radius64, 16.0 * eps * scale)
        return diff, dist, tol

    def is_inside(self, x):
        _, dist, tol = self._dist_and_tol(x)
        return dist <= self._radius64 + tol

    def on_boundary(self, x):
        _, dist, tol = self._dist_and_tol(x)
        return np.abs(dist - self._radius64) <= tol

    def boundary_normal(self, x):
        out_dtype = paddle.get_default_dtype()
        diff, dist, tol = self._dist_and_tol(x)
        on_bnd = np.abs(dist - self._radius64) <= tol
        safe_dist = np.where(dist > 0.0, dist, 1.0)
        ox = np.where(on_bnd[..., None], diff / safe_dist[..., None], 0.0)
        return ox.astype(out_dtype)

    def random_points(self, n, random="pseudo"):
        # http://mathworld.wolfram.com/DiskPointPicking.html
        out_dtype = paddle.get_default_dtype()
        if n == 0:
            sampler.sample(0, 2, random)
            return np.empty((0, 2), dtype=out_dtype)
        rng = sampler.sample(n, 2, random).astype(np.float64)
        sqrt_r = np.sqrt(rng[:, 0])
        theta = 2.0 * np.pi * rng[:, 1]
        x = sqrt_r * np.cos(theta)
        y = sqrt_r * np.sin(theta)
        return (self._radius64 * np.stack((x, y), axis=1) + self._center64).astype(
            out_dtype
        )

    def uniform_boundary_points(self, n):
        out_dtype = paddle.get_default_dtype()
        if n == 0:
            return np.empty((0, 2), dtype=out_dtype)
        theta = np.linspace(0.0, 2.0 * np.pi, num=n, endpoint=False, dtype=np.float64)
        X = np.stack((np.cos(theta), np.sin(theta)), axis=1)
        return (self._radius64 * X + self._center64).astype(out_dtype)

    def random_boundary_points(self, n, random="pseudo"):
        out_dtype = paddle.get_default_dtype()
        if n == 0:
            sampler.sample(0, 1, random)
            return np.empty((0, 2), dtype=out_dtype)
        theta = 2.0 * np.pi * sampler.sample(n, 1, random).astype(np.float64)
        X = np.concatenate((np.cos(theta), np.sin(theta)), axis=1)
        return (self._radius64 * X + self._center64).astype(out_dtype)

    def sdf_func(self, points: np.ndarray) -> np.ndarray:
        """Compute signed distance field.

        Args:
            points (np.ndarray): The coordinate points used to calculate the SDF value,
                the shape is [N, 2]

        Returns:
            np.ndarray: SDF values of input points without squared, the shape is [N, 1].
        """
        pts_arr = np.asarray(points)
        if pts_arr.ndim != 2 or pts_arr.shape[1] != self.ndim:
            raise ValueError(
                f"Shape of given points should be [*, {self.ndim}], but got {pts_arr.shape}"
            )
        out_dtype = paddle.get_default_dtype()
        if pts_arr.shape[0] == 0:
            return np.empty((0, 1), dtype=out_dtype)
        diff = pts_arr.astype(np.float64) - self._center64
        dist = np.hypot(diff[:, 0], diff[:, 1])
        return (dist - self._radius64).reshape(-1, 1).astype(out_dtype)

    def sdf_derivatives(self, x: np.ndarray, epsilon: float = 1e-4) -> np.ndarray:
        """Compute exact analytical SDF derivatives for Disk."""
        pts64, out_dtype = self._prepare_sdf_deriv_inputs(x, epsilon)
        if pts64.shape[0] == 0:
            return np.empty((0, 2), dtype=out_dtype)
        diff = pts64 - self._center64
        dist = np.hypot(diff[:, 0], diff[:, 1])[:, None]
        grad = np.divide(diff, dist, out=np.zeros_like(diff), where=dist > 0.0)
        nan_rows = np.any(np.isnan(pts64), axis=1)
        if np.any(nan_rows):
            grad[nan_rows] = np.nan
        return grad.astype(out_dtype)


class Rectangle(geometry_nd.Hypercube):
    """Class for rectangle geometry

    Args:
        xmin (Tuple[float, float]): Bottom left corner point, [x0, y0].
        xmax (Tuple[float, float]): Top right corner point, [x1, y1].

    Examples:
        >>> import ppsci
        >>> geom = ppsci.geometry.Rectangle((0.0, 0.0), (1.0, 1.0))
    """

    def __init__(self, xmin, xmax):
        if len(xmin) != 2 or len(xmax) != 2:
            raise ValueError(
                f"Rectangle requires 2D bounds, but got len(xmin)={len(xmin)}, len(xmax)={len(xmax)}."
            )
        super().__init__(xmin, xmax)
        self.perimeter = float(2.0 * np.sum(self._side64))
        self.area = float(np.prod(self._side64))

    @property
    def boundary_measure(self) -> float:
        return float(self.perimeter)

    def uniform_boundary_points(self, n):
        out_dtype = paddle.get_default_dtype()
        if n == 0:
            return np.empty((0, 2), dtype=out_dtype)
        lx, ly = self._side64
        edge_counts = _allocate_edge_counts(np.array([lx, ly, lx, ly]), n)
        x0, y0 = self._xmin64
        x1, y1 = self._xmax64
        parts = []
        if edge_counts[0] > 0:
            t = np.linspace(x0, x1, int(edge_counts[0]), endpoint=False, dtype=np.float64)
            parts.append(np.column_stack((t, np.full(len(t), y0))))
        if edge_counts[1] > 0:
            t = np.linspace(y0, y1, int(edge_counts[1]), endpoint=False, dtype=np.float64)
            parts.append(np.column_stack((np.full(len(t), x1), t)))
        if edge_counts[2] > 0:
            t = np.linspace(x1, x0, int(edge_counts[2]), endpoint=False, dtype=np.float64)
            parts.append(np.column_stack((t, np.full(len(t), y1))))
        if edge_counts[3] > 0:
            t = np.linspace(y1, y0, int(edge_counts[3]), endpoint=False, dtype=np.float64)
            parts.append(np.column_stack((np.full(len(t), x0), t)))
        return np.vstack(parts).astype(out_dtype)

    def random_boundary_points(self, n, random="pseudo"):
        out_dtype = paddle.get_default_dtype()
        if n == 0:
            sampler.sample(0, 1, random)
            return np.empty((0, 2), dtype=out_dtype)
        lx, ly = self._side64
        l1 = lx
        l2 = lx + ly
        l3 = 2.0 * lx + ly
        corners = np.array([0.0, l1 / self.perimeter, l2 / self.perimeter, l3 / self.perimeter, 1.0])
        corner_tol = min(1e-7, 0.25 * float(min(lx, ly)) / self.perimeter)
        u = _sample_unit_avoiding_corners(n, random, corners, corner_tol) * self.perimeter

        x0, y0 = self._xmin64
        x1, y1 = self._xmax64
        px = np.where(
            u < l1,
            x0 + u,
            np.where(u < l2, x1, np.where(u < l3, x1 - (u - l2), x0)),
        )
        py = np.where(
            u < l1,
            y0,
            np.where(u < l2, y0 + (u - l1), np.where(u < l3, y1, y1 - (u - l3))),
        )
        return np.column_stack((px, py)).astype(out_dtype)

    @staticmethod
    def is_valid(vertices):
        """Check if the geometry is an axis-aligned non-degenerate Rectangle."""
        v = np.asarray(vertices, dtype=np.float64)
        if v.ndim != 2 or v.shape != (4, 2) or not np.all(np.isfinite(v)):
            return False
        if abs(polygon_signed_area(v)) <= 0.0:
            return False
        edges = np.roll(v, -1, axis=0) - v
        lengths = np.hypot(edges[:, 0], edges[:, 1])
        if np.any(lengths <= 0.0):
            return False
        rtol = 1e-5
        horiz = np.abs(edges[:, 1]) <= rtol * lengths
        vert = np.abs(edges[:, 0]) <= rtol * lengths
        # Must strictly alternate horizontal and vertical edges.
        return bool(
            (horiz[0] and vert[1] and horiz[2] and vert[3])
            or (vert[0] and horiz[1] and vert[2] and horiz[3])
        )


class Triangle(geometry.Geometry):
    """Class for Triangle

    The order of vertices can be in a clockwise or counterclockwise direction. The
    vertices will be re-ordered in counterclockwise (right hand rule).

    Args:
        x1 (Tuple[float, float]): First point of Triangle [x0, y0].
        x2 (Tuple[float, float]): Second point of Triangle [x1, y1].
        x3 (Tuple[float, float]): Third point of Triangle [x2, y2].

    Examples:
        >>> import ppsci
        >>> geom = ppsci.geometry.Triangle((0, 0), (1, 0), (0, 1))
    """

    def __init__(self, x1, x2, x3):
        verts64 = np.asarray([x1, x2, x3], dtype=np.float64)
        if verts64.shape != (3, 2) or not np.all(np.isfinite(verts64)):
            raise ValueError("Triangle requires three finite 2D vertices.")
        self.area = polygon_signed_area(verts64)
        if self.area == 0.0:
            raise ValueError("Triangle vertices are collinear (zero area).")
        # Clockwise -> re-order counterclockwise
        if self.area < 0.0:
            self.area = -self.area
            verts64[[1, 2]] = verts64[[2, 1]]

        out_dtype = paddle.get_default_dtype()
        self._verts64 = verts64
        self.x1 = verts64[0].astype(out_dtype)
        self.x2 = verts64[1].astype(out_dtype)
        self.x3 = verts64[2].astype(out_dtype)

        e12 = verts64[1] - verts64[0]
        e23 = verts64[2] - verts64[1]
        e31 = verts64[0] - verts64[2]
        self._edges64 = np.stack((e12, e23, e31), axis=0)
        self._lengths64 = np.hypot(self._edges64[:, 0], self._edges64[:, 1])
        self._unit_dirs64 = self._edges64 / self._lengths64[:, None]
        self._normals64 = np.column_stack(
            (self._unit_dirs64[:, 1], -self._unit_dirs64[:, 0])
        )

        self.v12 = e12.astype(out_dtype)
        self.v23 = e23.astype(out_dtype)
        self.v31 = e31.astype(out_dtype)
        self.l12 = float(self._lengths64[0])
        self.l23 = float(self._lengths64[1])
        self.l31 = float(self._lengths64[2])
        self.n12 = self._unit_dirs64[0].astype(out_dtype)
        self.n23 = self._unit_dirs64[1].astype(out_dtype)
        self.n31 = self._unit_dirs64[2].astype(out_dtype)
        self.n12_normal = self._normals64[0].astype(out_dtype)
        self.n23_normal = self._normals64[1].astype(out_dtype)
        self.n31_normal = self._normals64[2].astype(out_dtype)
        self.perimeter = float(np.sum(self._lengths64))

        bmin = np.min(verts64, axis=0).astype(out_dtype)
        bmax = np.max(verts64, axis=0).astype(out_dtype)
        super().__init__(2, (bmin, bmax), float(np.max(self._lengths64)))

    @property
    def boundary_measure(self) -> float:
        return float(self.perimeter)

    def _strictly_inside(self, pts64: np.ndarray) -> np.ndarray:
        # Counterclockwise orientation: interior points have all 2D cross products >= 0.
        v1 = pts64 - self._verts64[0]
        v2 = pts64 - self._verts64[1]
        v3 = pts64 - self._verts64[2]
        c1 = self._edges64[0, 0] * v1[:, 1] - self._edges64[0, 1] * v1[:, 0]
        c2 = self._edges64[1, 0] * v2[:, 1] - self._edges64[1, 1] * v2[:, 0]
        c3 = self._edges64[2, 0] * v3[:, 1] - self._edges64[2, 1] * v3[:, 0]
        return (c1 >= 0.0) & (c2 >= 0.0) & (c3 >= 0.0)

    def is_inside(self, x):
        x_arr = np.asarray(x)
        if x_arr.size == 0:
            return np.zeros(0, dtype=bool)
        pts64 = np.atleast_2d(x_arr.astype(np.float64))
        inside = self._strictly_inside(pts64)
        rem = ~inside
        if np.any(rem):
            tol = _edge_tol_2d(x_arr, self._verts64, self._lengths64, self.diam)
            min_d = _min_dist_to_segments_2d_f64(
                pts64[rem], self._verts64, self._unit_dirs64, self._lengths64
            )
            inside = inside.copy()
            inside[rem] = min_d <= tol[rem]
        return inside

    def on_boundary(self, x):
        x_arr = np.asarray(x)
        if x_arr.size == 0:
            return np.zeros(0, dtype=bool)
        pts64 = np.atleast_2d(x_arr.astype(np.float64))
        min_d = _min_dist_to_segments_2d_f64(
            pts64, self._verts64, self._unit_dirs64, self._lengths64
        )
        tol = _edge_tol_2d(x_arr, self._verts64, self._lengths64, self.diam)
        return min_d <= tol

    def boundary_normal(self, x):
        out_dtype = paddle.get_default_dtype()
        x_arr = np.asarray(x)
        if x_arr.size == 0:
            return np.empty((0, 2), dtype=out_dtype)
        pts64 = np.atleast_2d(x_arr.astype(np.float64))
        tol = _edge_tol_2d(x_arr, self._verts64, self._lengths64, self.diam)
        return _boundary_normals_2d_f64(
            pts64,
            self._verts64,
            self._unit_dirs64,
            self._lengths64,
            tol,
            self._normals64,
        ).astype(out_dtype)

    def random_points(self, n, random="pseudo"):
        out_dtype = paddle.get_default_dtype()
        if n == 0:
            sampler.sample(0, 2, random)
            return np.empty((0, 2), dtype=out_dtype)
        u = sampler.sample(n, 2, random).astype(np.float64)
        sqrt_r1 = np.sqrt(u[:, 0:1])
        r2 = u[:, 1:2]
        pts = (
            (1.0 - sqrt_r1) * self._verts64[0]
            + sqrt_r1 * (1.0 - r2) * self._verts64[1]
            + sqrt_r1 * r2 * self._verts64[2]
        )
        return pts.astype(out_dtype)

    def uniform_boundary_points(self, n):
        out_dtype = paddle.get_default_dtype()
        if n == 0:
            return np.empty((0, 2), dtype=out_dtype)
        counts = _allocate_edge_counts(self._lengths64, n)
        parts = []
        for i in range(3):
            c = int(counts[i])
            if c == 0:
                continue
            # Midpoint spacing avoids placing samples directly on vertices.
            t = (np.arange(c, dtype=np.float64) + 0.5) / float(c)
            parts.append(self._verts64[i] + t[:, None] * self._edges64[i])
        return np.vstack(parts).astype(out_dtype)

    def random_boundary_points(self, n, random="pseudo"):
        out_dtype = paddle.get_default_dtype()
        if n == 0:
            sampler.sample(0, 1, random)
            return np.empty((0, 2), dtype=out_dtype)
        l1 = self._lengths64[0]
        l2 = l1 + self._lengths64[1]
        corners = np.array([0.0, l1 / self.perimeter, l2 / self.perimeter, 1.0])
        corner_tol = min(1e-7, 0.25 * float(np.min(self._lengths64)) / self.perimeter)
        u = _sample_unit_avoiding_corners(n, random, corners, corner_tol) * self.perimeter

        m1 = u < l1
        m2 = (~m1) & (u < l2)
        p1 = self._verts64[0] + u[:, None] * self._unit_dirs64[0]
        p2 = self._verts64[1] + (u - l1)[:, None] * self._unit_dirs64[1]
        p3 = self._verts64[2] + (u - l2)[:, None] * self._unit_dirs64[2]
        pts = np.where(m1[:, None], p1, np.where(m2[:, None], p2, p3))
        return pts.astype(out_dtype)

    def sdf_func(self, points: np.ndarray) -> np.ndarray:
        """Compute signed distance field.

        Args:
            points (np.ndarray): The coordinate points used to calculate the SDF value,
                the shape of the array is [N, 2].

        Returns:
            np.ndarray: SDF values of input points without squared, the shape is [N, 1].

        NOTE: Interior points have negative SDF values, exterior points have positive
        values, and boundary points have value 0.
        """
        pts_arr = np.asarray(points)
        if pts_arr.ndim != 2 or pts_arr.shape[1] != self.ndim:
            raise ValueError(
                f"Shape of given points should be [*, {self.ndim}], but got {pts_arr.shape}"
            )
        out_dtype = paddle.get_default_dtype()
        if pts_arr.shape[0] == 0:
            return np.empty((0, 1), dtype=out_dtype)
        pts64 = pts_arr.astype(np.float64)
        min_dist = _min_dist_to_segments_2d_f64(
            pts64, self._verts64, self._unit_dirs64, self._lengths64
        )[:, None]
        sign = np.where(self._strictly_inside(pts64), -1.0, 1.0)[:, None]
        return (sign * min_dist).astype(out_dtype)

    def sdf_derivatives(self, x: np.ndarray, epsilon: float = 1e-4) -> np.ndarray:
        """Compute exact analytical SDF derivatives for Triangle."""
        pts64, out_dtype = self._prepare_sdf_deriv_inputs(x, epsilon)
        if pts64.shape[0] == 0:
            return np.empty((0, 2), dtype=out_dtype)
        return _edge_sdf_derivatives_2d(
            pts64,
            self._strictly_inside(pts64),
            self._verts64,
            self._unit_dirs64,
            self._lengths64,
            self._normals64,
            self._verts64,
            self.diam,
            out_dtype,
        )


class Polygon(geometry.Geometry):
    """Class for simple polygon.

    Args:
        vertices (Tuple[Tuple[float, float], ...]): The order of vertices can be in a
            clockwise or counter-clockwise direction. The vertices will be re-ordered in
            counterclockwise (right hand rule).

    Examples:
        >>> import ppsci
        >>> geom = ppsci.geometry.Polygon(((0, 0), (1, 0), (2, 1), (2, 2), (0, 2)))
    """

    def __init__(self, vertices):
        verts64 = np.asarray(vertices, dtype=np.float64)
        if verts64.ndim != 2 or verts64.shape[1] != 2 or len(verts64) < 3:
            raise ValueError(
                f"Polygon requires at least 3 2D vertices, got shape {verts64.shape}."
            )
        if not np.all(np.isfinite(verts64)):
            raise ValueError("Polygon vertices must be finite.")
        if len(verts64) == 3:
            raise ValueError("The polygon is a triangle. Use Triangle instead.")
        if Rectangle.is_valid(verts64):
            raise ValueError("The polygon is a rectangle. Use Rectangle instead.")

        self.area = polygon_signed_area(verts64)
        if self.area == 0.0:
            raise ValueError("Polygon has zero area.")
        # Clockwise -> re-order counterclockwise
        if self.area < 0.0:
            self.area = -self.area
            verts64 = np.flipud(verts64).copy()

        out_dtype = paddle.get_default_dtype()
        self._verts64 = verts64
        self.vertices = verts64.astype(out_dtype)
        self.nvertices = len(verts64)

        # Edge i connects vertex[i - 1] -> vertex[i] for i = 0 .. V-1 (matching legacy order).
        starts64 = np.roll(verts64, 1, axis=0)
        segs64 = verts64 - starts64
        lengths64 = np.hypot(segs64[:, 0], segs64[:, 1])
        if np.any(lengths64 <= 0.0):
            raise ValueError("Polygon contains duplicate consecutive vertices.")

        self._starts64 = starts64
        self._segments64 = segs64
        self._lengths64 = lengths64
        self._cum_lengths64 = np.cumsum(lengths64)
        self._unit_dirs64 = segs64 / lengths64[:, None]
        self._normals64 = np.column_stack(
            (self._unit_dirs64[:, 1], -self._unit_dirs64[:, 0])
        )

        # Compute exact polygon diameter on convex hull vertices (O(V log V) memory).
        try:
            hull_verts = verts64[spatial.ConvexHull(verts64).vertices]
        except spatial.QhullError:
            hull_verts = verts64
        diam = float(np.max(spatial.distance.pdist(hull_verts)))

        bmin = np.min(verts64, axis=0).astype(out_dtype)
        bmax = np.max(verts64, axis=0).astype(out_dtype)
        super().__init__(2, (bmin, bmax), diam)
        self.perimeter = float(self._cum_lengths64[-1])
        self.bbox = np.array([bmin, bmax], dtype=out_dtype)
        self.segments = segs64.astype(out_dtype)
        self.normal = self._normals64.astype(out_dtype)

    @property
    def boundary_measure(self) -> float:
        return float(self.perimeter)

    def _winding_nonzero(self, pts64: np.ndarray) -> np.ndarray:
        """Return boolean mask of points with non-zero polygon winding number."""
        px = pts64[:, 0]
        py = pts64[:, 1]
        wn = np.zeros(len(pts64), dtype=np.int64)
        for i in range(self.nvertices):
            x0, y0 = self._starts64[i]
            x1, y1 = self._verts64[i]
            ex = x1 - x0
            ey = y1 - y0
            cross = ex * (py - y0) - ey * (px - x0)
            up = (y0 <= py) & (y1 > py) & (cross > 0.0)
            down = (y0 > py) & (y1 <= py) & (cross < 0.0)
            wn += up.astype(np.int64) - down.astype(np.int64)
        return wn != 0

    def is_inside(self, x):
        x_arr = np.asarray(x)
        if x_arr.size == 0:
            return np.zeros(0, dtype=bool)
        pts64 = np.atleast_2d(x_arr.astype(np.float64))
        inside = self._winding_nonzero(pts64)
        rem = ~inside
        if np.any(rem):
            tol = _edge_tol_2d(x_arr, self._verts64, self._lengths64, self.diam)
            min_d = _min_dist_to_segments_2d_f64(
                pts64[rem], self._starts64, self._unit_dirs64, self._lengths64
            )
            inside = inside.copy()
            inside[rem] = min_d <= tol[rem]
        return inside

    def on_boundary(self, x):
        x_arr = np.asarray(x)
        if x_arr.size == 0:
            return np.zeros(0, dtype=bool)
        pts64 = np.atleast_2d(x_arr.astype(np.float64))
        min_d = _min_dist_to_segments_2d_f64(
            pts64, self._starts64, self._unit_dirs64, self._lengths64
        )
        tol = _edge_tol_2d(x_arr, self._verts64, self._lengths64, self.diam)
        return min_d <= tol

    def boundary_normal(self, x):
        out_dtype = paddle.get_default_dtype()
        x_arr = np.asarray(x)
        if x_arr.size == 0:
            return np.empty((0, 2), dtype=out_dtype)
        pts64 = np.atleast_2d(x_arr.astype(np.float64))
        tol = _edge_tol_2d(x_arr, self._verts64, self._lengths64, self.diam)
        return _boundary_normals_2d_f64(
            pts64,
            self._starts64,
            self._unit_dirs64,
            self._lengths64,
            tol,
            self._normals64,
        ).astype(out_dtype)

    def random_points(self, n, random="pseudo"):
        out_dtype = paddle.get_default_dtype()
        if n == 0:
            sampler.sample(0, 2, random)
            return np.empty((0, 2), dtype=out_dtype)
        bmin = np.min(self._verts64, axis=0)
        bsize = np.max(self._verts64, axis=0) - bmin
        collected = []
        size = 0
        skip = 0
        tries = 0
        max_qmc = max(n * 1024, 200_000)
        while size < n:
            if random == "Hammersley":
                batch = n if tries == 0 else min(skip * 2, max_qmc)
                if tries > 0 and batch <= skip:
                    break
                u = sampler.sample(batch, 2, random).astype(np.float64)
                skip = batch
                collected = []
                size = 0
            else:
                if random in ("Halton", "Sobol") and skip >= max_qmc:
                    break
                batch = n
                u = sampler.sample(batch, 2, random, skip=skip).astype(np.float64)
                skip += batch
            x_new = (u * bsize + bmin).astype(out_dtype)
            valid = x_new[self.is_inside(x_new)]
            if len(valid) > 0:
                collected.append(valid[: n - size])
                size += min(len(valid), n - size)
            tries += 1
            if tries >= 10000:
                break
        if size < n:
            raise ValueError(
                "Sample interior points failed for Polygon; check polygon geometry."
            )
        return np.concatenate(collected, axis=0)

    def uniform_boundary_points(self, n):
        out_dtype = paddle.get_default_dtype()
        if n == 0:
            return np.empty((0, 2), dtype=out_dtype)
        counts = _allocate_edge_counts(self._lengths64, n)
        parts = []
        for i in range(self.nvertices):
            c = int(counts[i])
            if c == 0:
                continue
            t = (np.arange(c, dtype=np.float64) + 0.5) / float(c)
            parts.append(self._starts64[i] + t[:, None] * self._segments64[i])
        return np.vstack(parts).astype(out_dtype)

    def random_boundary_points(self, n, random="pseudo"):
        out_dtype = paddle.get_default_dtype()
        if n == 0:
            sampler.sample(0, 1, random)
            return np.empty((0, 2), dtype=out_dtype)
        corners = np.concatenate(
            ([0.0], self._cum_lengths64 / self.perimeter)
        )
        corner_tol = min(1e-7, 0.25 * float(np.min(self._lengths64)) / self.perimeter)
        u = _sample_unit_avoiding_corners(n, random, corners, corner_tol) * self.perimeter

        edge_idx = np.clip(
            np.searchsorted(self._cum_lengths64, u, side="right"),
            0,
            self.nvertices - 1,
        )
        prev_cum = np.where(
            edge_idx > 0, self._cum_lengths64[np.maximum(edge_idx - 1, 0)], 0.0
        )
        local_l = u - prev_cum
        pts = self._starts64[edge_idx] + local_l[:, None] * self._unit_dirs64[edge_idx]
        return pts.astype(out_dtype)

    def sdf_func(self, points: np.ndarray) -> np.ndarray:
        """Compute signed distance field.

        Args:
            points (np.ndarray): The coordinate points used to calculate the SDF value,
                the shape is [N, 2].

        Returns:
            np.ndarray: SDF values of input points without squared, the shape is [N, 1].

        NOTE: Interior points have negative SDF values, exterior points have positive
        values, and boundary points have value 0.
        """
        pts_arr = np.asarray(points)
        if pts_arr.ndim != 2 or pts_arr.shape[1] != self.ndim:
            raise ValueError(
                f"Shape of given points should be [*, {self.ndim}], but got {pts_arr.shape}"
            )
        out_dtype = paddle.get_default_dtype()
        if pts_arr.shape[0] == 0:
            return np.empty((0, 1), dtype=out_dtype)
        pts64 = pts_arr.astype(np.float64)
        min_dist = _min_dist_to_segments_2d_f64(
            pts64, self._starts64, self._unit_dirs64, self._lengths64
        )[:, None]
        sign = np.where(self._winding_nonzero(pts64), -1.0, 1.0)[:, None]
        return (sign * min_dist).astype(out_dtype)

    def sdf_derivatives(self, x: np.ndarray, epsilon: float = 1e-4) -> np.ndarray:
        """Compute exact analytical SDF derivatives for Polygon."""
        pts64, out_dtype = self._prepare_sdf_deriv_inputs(x, epsilon)
        if pts64.shape[0] == 0:
            return np.empty((0, 2), dtype=out_dtype)
        return _edge_sdf_derivatives_2d(
            pts64,
            self._winding_nonzero(pts64),
            self._starts64,
            self._unit_dirs64,
            self._lengths64,
            self._normals64,
            self._verts64,
            self.diam,
            out_dtype,
        )


def polygon_signed_area(vertices):
    """The (signed) area of a simple polygon.

    If the vertices are in the counterclockwise direction, then the area is positive; if
    they are in the clockwise direction, the area is negative.

    Shoelace formula shifted to the first vertex in float64 to avoid cancellation.

    Args:
        vertices (np.ndarray): Polygon vertices with shape of [N, 2].

    Returns:
        float: The (signed) area of a simple polygon.
    """
    v = np.asarray(vertices, dtype=np.float64)
    dx = v[:, 0] - v[0, 0]
    dy = v[:, 1] - v[0, 1]
    return 0.5 * float(np.sum(dx * np.roll(dy, -1) - np.roll(dx, -1) * dy))


def clockwise_rotation_90(v):
    """Rotate a vector of 90 degrees clockwise about the origin.

    Args:
        v (np.ndarray): Vector with shape of [2, N].

    Returns:
        np.ndarray: Rotated vector with shape of [2, N].
    """
    return np.array([v[1], -v[0]], dtype=paddle.get_default_dtype())


def is_left(P0, P1, P2):
    """Test if a point is Left|On|Right of an infinite line.

    Args:
        P0 (np.ndarray): One point in the line.
        P1 (np.ndarray): One point in the line.
        P2 (np.ndarray): A array of point to be tested with shape of [N, 2].

    Returns:
        np.ndarray: >0 if P2 left of the line through P0 and P1, =0 if P2 on the line, <0 if P2
        right of the line.
    """
    e = np.asarray(P1, dtype=np.float64) - np.asarray(P0, dtype=np.float64)
    d = np.asarray(P2, dtype=np.float64) - np.asarray(P0, dtype=np.float64)
    return (e[0] * d[..., 1] - e[1] * d[..., 0]).reshape((-1, 1))
