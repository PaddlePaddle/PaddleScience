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

import math
from typing import Dict
from typing import Optional
from typing import Tuple

import numpy as np
import paddle
from scipy import special
from scipy import stats

from ppsci.geometry import geometry
from ppsci.geometry import sampler
from ppsci.utils import misc


def _safe_l2_norm(diff: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    """Overflow/underflow-safe Euclidean norm in float64."""
    scale = np.max(np.abs(diff), axis=axis, keepdims=True)
    safe_scale = np.where(scale > 0.0, scale, 1.0)
    scaled = diff / safe_scale
    norm = scale * np.sqrt(np.sum(scaled * scaled, axis=axis, keepdims=True))
    if not keepdims:
        norm = np.squeeze(norm, axis=axis)
    return norm


class Hypercube(geometry.Geometry):
    """Multi-dimensional hyper cube.

    Args:
        xmin (Tuple[float, ...]): Lower corner point.
        xmax (Tuple[float, ...]): Upper corner point.

    Examples:
        >>> import ppsci
        >>> geom = ppsci.geometry.Hypercube((0, 0, 0, 0), (1, 1, 1, 1))
    """

    def __init__(self, xmin: Tuple[float, ...], xmax: Tuple[float, ...]):
        if len(xmin) == 0 or len(xmax) == 0:
            raise ValueError("xmin and xmax must not be empty.")
        if len(xmin) != len(xmax):
            raise ValueError("Dimensions of xmin and xmax do not match.")

        xmin64 = np.asarray(xmin, dtype=np.float64)
        xmax64 = np.asarray(xmax, dtype=np.float64)
        if not (np.all(np.isfinite(xmin64)) and np.all(np.isfinite(xmax64))):
            raise ValueError("xmin and xmax must be finite.")
        if np.any(xmin64 >= xmax64):
            raise ValueError("xmin >= xmax")

        out_dtype = paddle.get_default_dtype()
        self._xmin64 = xmin64
        self._xmax64 = xmax64
        self._side64 = xmax64 - xmin64
        self.xmin = xmin64.astype(out_dtype)
        self.xmax = xmax64.astype(out_dtype)
        self.side_length = self._side64.astype(out_dtype)
        super().__init__(
            len(xmin),
            (self.xmin, self.xmax),
            float(_safe_l2_norm(self._side64, axis=0)),
        )
        self.volume = float(np.prod(self._side64))

    @property
    def boundary_measure(self) -> float:
        log_sides = np.log(self._side64)
        log_vol = float(np.sum(log_sides))
        return float(2.0 * np.sum(np.exp(log_vol - log_sides)))

    def _axis_tol(self, x_arr: np.ndarray) -> np.ndarray:
        eps = (
            float(np.finfo(x_arr.dtype).eps)
            if np.issubdtype(x_arr.dtype, np.floating)
            else float(np.finfo(np.float64).eps)
        )
        bound_scale = np.maximum(
            np.maximum(np.abs(self._xmin64), np.abs(self._xmax64)), self._side64
        )
        scale = np.maximum(np.abs(x_arr.astype(np.float64)), bound_scale)
        return np.minimum(0.25 * self._side64, 16.0 * eps * scale)

    def is_inside(self, x):
        x_arr = np.asarray(x)
        x64 = x_arr.astype(np.float64)
        tol = self._axis_tol(x_arr)
        return np.all(
            (x64 >= self._xmin64 - tol) & (x64 <= self._xmax64 + tol), axis=-1
        )

    def on_boundary(self, x):
        x_arr = np.asarray(x)
        x64 = x_arr.astype(np.float64)
        tol = self._axis_tol(x_arr)
        inside = np.all(
            (x64 >= self._xmin64 - tol) & (x64 <= self._xmax64 + tol), axis=-1
        )
        _on_boundary = np.any(
            (np.abs(x64 - self._xmin64) <= tol) | (np.abs(x64 - self._xmax64) <= tol),
            axis=-1,
        )
        return inside & _on_boundary

    def boundary_normal(self, x):
        out_dtype = paddle.get_default_dtype()
        x_arr = np.asarray(x)
        x64 = x_arr.astype(np.float64)
        tol = self._axis_tol(x_arr)
        inside = np.all(
            (x64 >= self._xmin64 - tol) & (x64 <= self._xmax64 + tol), axis=-1
        )
        _n = -(np.abs(x64 - self._xmin64) <= tol).astype(np.float64) + (
            np.abs(x64 - self._xmax64) <= tol
        ).astype(np.float64)
        _n = np.where(inside[..., None], _n, 0.0)
        # For vertices/edges, the normal is averaged for all active face directions.
        idx = np.count_nonzero(_n, axis=-1) > 1
        if np.any(idx):
            l = np.linalg.norm(_n[idx], axis=-1, keepdims=True)
            _n[idx] /= l
        return _n.astype(out_dtype)

    def uniform_points(self, n, boundary=True):
        out_dtype = paddle.get_default_dtype()
        if n == 0:
            return np.empty((0, self.ndim), dtype=out_dtype)
        # Log-space spacing prevents volume underflow/overflow in high dimensions.
        dx = float(np.exp(np.mean(np.log(self._side64)) - np.log(float(n)) / self.ndim))
        shape = tuple(
            max(1, int(np.ceil(self._side64[i] / dx))) for i in range(self.ndim)
        )
        total = math.prod(shape)
        if total <= n:
            xi = [
                (
                    np.linspace(
                        self._xmin64[i], self._xmax64[i], num=ni, dtype=out_dtype
                    )
                    if boundary
                    else np.linspace(
                        self._xmin64[i],
                        self._xmax64[i],
                        num=ni + 1,
                        endpoint=False,
                        dtype=out_dtype,
                    )[1:]
                )
                for i, ni in enumerate(shape)
            ]
            return (
                np.stack(np.meshgrid(*xi, indexing="ij"), axis=-1)
                .reshape(-1, self.ndim)
                .astype(out_dtype, copy=False)
            )
        # Decode strided multi-indices and evaluate coordinates directly in O(n * D)
        # without materializing per-axis linspace arrays (prevents OOM on high aspect ratios).
        out = np.empty((n, self.ndim), dtype=out_dtype)
        if total < (1 << 53):
            flat_idx = np.linspace(0, total - 1, n, dtype=np.int64)
            coords = np.unravel_index(flat_idx, shape)
            for axis_i, c_idx in enumerate(coords):
                ni = shape[axis_i]
                start = self._xmin64[axis_i]
                stop = self._xmax64[axis_i]
                delta = self._side64[axis_i]
                if boundary and ni == 1:
                    vals = np.full(n, start, dtype=np.float64)
                else:
                    div = ni - 1 if boundary else ni + 1
                    y = (c_idx if boundary else c_idx + 1).astype(np.float64)
                    vals = (y / div) * delta + start
                    if boundary:
                        vals[c_idx == ni - 1] = stop
                out[:, axis_i] = vals.astype(out_dtype, copy=False)
        else:
            denom = max(n - 1, 1)
            for row_i in range(n):
                rem = (row_i * (total - 1)) // denom
                for axis_i in range(self.ndim - 1, -1, -1):
                    rem, c_i = divmod(rem, shape[axis_i])
                    ni = shape[axis_i]
                    start = float(self._xmin64[axis_i])
                    stop = float(self._xmax64[axis_i])
                    delta = float(self._side64[axis_i])
                    if boundary and ni == 1:
                        val = start
                    elif boundary and c_i == ni - 1:
                        val = stop
                    else:
                        div = ni - 1 if boundary else ni + 1
                        k = c_i if boundary else c_i + 1
                        val = (k / div) * delta + start
                    out[row_i, axis_i] = val
        return out

    def random_points(self, n, random="pseudo"):
        x = sampler.sample(n, self.ndim, random).astype(np.float64)
        return (self._side64 * x + self._xmin64).astype(paddle.get_default_dtype())

    def random_boundary_points(self, n, random="pseudo"):
        out_dtype = paddle.get_default_dtype()
        if n == 0:
            sampler.sample(0, self.ndim, random)
            return np.empty((0, self.ndim), dtype=out_dtype)
        x = sampler.sample(n, self.ndim, random).astype(np.float64)
        # Weight axis selection by (D-1)-face hyper-area: V / side_i proportional to 1 / side_i.
        inv_l = np.min(self._side64) / self._side64
        probs = inv_l / np.sum(inv_l)
        rand_dim = np.random.choice(self.ndim, size=n, p=probs)
        rows = np.arange(n)
        x[rows, rand_dim] = (x[rows, rand_dim] >= 0.5).astype(np.float64)
        return (self._side64 * x + self._xmin64).astype(out_dtype)

    def periodic_point(
        self, x: Dict[str, np.ndarray], component: int
    ) -> Dict[str, np.ndarray]:
        if component < 0 or component >= self.ndim:
            raise ValueError(
                f"component must be in [0, {self.ndim}), but got {component}."
            )
        y = misc.convert_to_array(x, self.dim_keys)
        y64 = y.astype(np.float64)
        tol_c = self._axis_tol(y)[:, component]
        _on_xmin = np.abs(y64[:, component] - self._xmin64[component]) <= tol_c
        _on_xmax = np.abs(y64[:, component] - self._xmax64[component]) <= tol_c
        y = (
            y.copy()
            if np.issubdtype(y.dtype, np.floating)
            else y.astype(paddle.get_default_dtype())
        )
        y[_on_xmin, component] = self.xmax[component]
        y[_on_xmax, component] = self.xmin[component]
        y_normal = self.boundary_normal(y)

        y = misc.convert_to_dict(y, self.dim_keys)
        y_normal = misc.convert_to_dict(
            y_normal, [f"normal_{k}" for k in self.dim_keys]
        )
        return {**y, **y_normal}

    def sdf_func(self, points: np.ndarray) -> np.ndarray:
        """Compute exact Euclidean signed distance field for an axis-aligned box.

        Args:
            points (np.ndarray): Coordinate points with shape [N, D].

        Returns:
            np.ndarray: Signed distances with shape [N, 1] (negative inside, positive outside).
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
        d = np.maximum(self._xmin64 - pts64, pts64 - self._xmax64)
        outside_dist = _safe_l2_norm(np.maximum(d, 0.0), axis=1)
        inside_dist = np.minimum(np.max(d, axis=1), 0.0)
        return (outside_dist + inside_dist).reshape(-1, 1).astype(out_dtype)

    def sdf_derivatives(self, x: np.ndarray, epsilon: float = 1e-4) -> np.ndarray:
        """Compute exact analytical SDF derivatives for an axis-aligned box."""
        pts64, out_dtype = self._prepare_sdf_deriv_inputs(x, epsilon)
        if pts64.shape[0] == 0:
            return np.empty((0, self.ndim), dtype=out_dtype)

        d_low = self._xmin64 - pts64
        d_high = pts64 - self._xmax64
        d = np.maximum(d_low, d_high)
        max_d = np.max(d, axis=1)
        nan_rows = np.any(np.isnan(pts64), axis=1)

        eps64 = float(np.finfo(np.float64).eps)
        scale = np.maximum(
            np.max(np.abs(pts64), axis=1),
            max(
                float(np.max(np.abs(self._xmin64))),
                float(np.max(np.abs(self._xmax64))),
                float(self.diam),
            ),
        )
        tol_d = 16.0 * eps64 * scale

        axis_tie = np.abs(d_high - d_low) <= tol_d[:, None]
        sign_axis = np.where(axis_tie, 0.0, np.where(d_high > d_low, 1.0, -1.0))
        grad = np.zeros_like(pts64)

        # Strictly outside: unit vector along positive excess q = max(d, 0).
        is_out = (~nan_rows) & (max_d > tol_d)
        if np.any(is_out):
            q = np.maximum(d[is_out], 0.0)
            q_norm = _safe_l2_norm(q, axis=1, keepdims=True)
            grad[is_out] = sign_axis[is_out] * np.divide(
                q, q_norm, out=np.zeros_like(q), where=q_norm > 0.0
            )

        # Strictly inside: nearest face normal (0 on medial-axis ties).
        is_in = (~nan_rows) & (max_d < -tol_d)
        if np.any(is_in):
            d_in = d[is_in]
            is_max = np.abs(d_in - max_d[is_in, None]) <= tol_d[is_in, None]
            unique = np.count_nonzero(is_max, axis=1) == 1
            grad_in = np.zeros_like(d_in)
            if np.any(unique):
                grad_in[unique] = is_max[unique] * sign_axis[is_in][unique]
            grad[is_in] = grad_in

        # On boundary: exact outward normal on face interior; symmetric 0.5 per active
        # axis on corners/edges (matches central-difference subgradient limit).
        is_bnd = (~nan_rows) & (~is_out) & (~is_in)
        if np.any(is_bnd):
            on_f = np.abs(d[is_bnd]) <= tol_d[is_bnd, None]
            cnt = np.count_nonzero(on_f, axis=1)
            weight = np.where(cnt == 1, 1.0, 0.5)[:, None]
            grad[is_bnd] = weight * on_f * sign_axis[is_bnd]

        if np.any(nan_rows):
            grad[nan_rows] = np.nan
        return grad.astype(out_dtype)


class Hypersphere(geometry.Geometry):
    """Multi-dimensional hyper sphere.

    Args:
        center (Tuple[float, ...]): Center point coordinate.
        radius (float): Radius of the hypersphere.

    Examples:
        >>> import ppsci
        >>> geom = ppsci.geometry.Hypersphere((0, 0, 0, 0), 1.0)
    """

    def __init__(self, center, radius):
        center64 = np.asarray(center, dtype=np.float64).ravel()
        if center64.size == 0 or not np.all(np.isfinite(center64)):
            raise ValueError("center must be a non-empty finite coordinate sequence.")
        radius64 = float(radius)
        if not np.isfinite(radius64) or radius64 <= 0.0:
            raise ValueError(f"radius must be finite and positive, got {radius}.")

        out_dtype = paddle.get_default_dtype()
        self._center64 = center64
        self._radius64 = radius64
        self.center = center64.astype(out_dtype)
        self.radius = radius
        super().__init__(
            len(center64),
            ((center64 - radius64).astype(out_dtype), (center64 + radius64).astype(out_dtype)),
            2.0 * radius64,
        )

    @property
    def boundary_measure(self) -> float:
        d = self.ndim
        log_area = (
            np.log(2.0)
            + 0.5 * d * np.log(np.pi)
            - float(special.gammaln(0.5 * d))
            + (d - 1) * np.log(self._radius64)
        )
        return float(np.exp(log_area))

    def _dist_and_tol(self, x) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x_arr = np.asarray(x)
        diff = x_arr.astype(np.float64) - self._center64
        dist = _safe_l2_norm(diff, axis=-1)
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
        normal = np.where(
            on_bnd[..., None], diff / safe_dist[..., None], 0.0
        )
        return normal.astype(out_dtype)

    def _unit_directions_f64(
        self, n: int, random: str, u_raw: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Draw n unit direction vectors on S^(d-1) without zero-norm or inf failures."""
        eps64 = float(np.finfo(np.float64).eps)

        def _draw_gaussian(
            m: int, skip: int, u_override: Optional[np.ndarray] = None
        ) -> np.ndarray:
            if random == "pseudo":
                return np.random.normal(size=(m, self.ndim))
            u = (
                u_override
                if u_override is not None
                else sampler.sample(m, self.ndim, random, skip=skip)
            )
            return stats.norm.ppf(
                np.clip(np.asarray(u, dtype=np.float64), eps64, 1.0 - eps64)
            )

        X = _draw_gaussian(n, skip=0, u_override=u_raw)
        norms_sq = np.einsum("ij,ij->i", X, X)
        zero = norms_sq <= 0.0
        # Guard against rare exact zero vectors (e.g., 1D Halton/Hammersley emitting 0.5).
        redraw_offset = n
        tries = 0
        while np.any(zero) and tries < 32:
            m = int(np.count_nonzero(zero))
            X[zero] = _draw_gaussian(m, skip=redraw_offset)
            redraw_offset += m
            norms_sq = np.einsum("ij,ij->i", X, X)
            zero = norms_sq <= 0.0
            tries += 1
        if np.any(zero):
            X[zero] = 0.0
            X[zero, 0] = 1.0
            norms_sq[zero] = 1.0
        return X / np.sqrt(norms_sq)[:, None]

    def random_points(self, n, random="pseudo"):
        # https://math.stackexchange.com/questions/87230/picking-random-points-in-the-volume-of-sphere-with-uniform-probability
        out_dtype = paddle.get_default_dtype()
        if n == 0:
            sampler.sample(0, self.ndim, random)
            return np.empty((0, self.ndim), dtype=out_dtype)
        if random == "pseudo":
            U = np.random.rand(n, 1)
            dirs = self._unit_directions_f64(n, "pseudo")
        else:
            rng = sampler.sample(n, self.ndim + 1, random).astype(np.float64)
            U, u_dir = rng[:, 0:1], rng[:, 1:]
            dirs = self._unit_directions_f64(n, random, u_raw=u_dir)
        pts = (U ** (1.0 / self.ndim)) * dirs
        return (self._radius64 * pts + self._center64).astype(out_dtype)

    def random_boundary_points(self, n, random="pseudo"):
        # http://mathworld.wolfram.com/HyperspherePointPicking.html
        out_dtype = paddle.get_default_dtype()
        if n == 0:
            sampler.sample(0, self.ndim, random)
            return np.empty((0, self.ndim), dtype=out_dtype)
        dirs = self._unit_directions_f64(n, random)
        return (self._radius64 * dirs + self._center64).astype(out_dtype)

    def sdf_func(self, points: np.ndarray) -> np.ndarray:
        """Compute exact signed distance field for Hypersphere."""
        pts_arr = np.asarray(points)
        if pts_arr.ndim != 2 or pts_arr.shape[1] != self.ndim:
            raise ValueError(
                f"Shape of given points should be [*, {self.ndim}], but got {pts_arr.shape}"
            )
        out_dtype = paddle.get_default_dtype()
        if pts_arr.shape[0] == 0:
            return np.empty((0, 1), dtype=out_dtype)
        diff = pts_arr.astype(np.float64) - self._center64
        dist = _safe_l2_norm(diff, axis=1)
        return (dist - self._radius64).reshape(-1, 1).astype(out_dtype)

    def sdf_derivatives(self, x: np.ndarray, epsilon: float = 1e-4) -> np.ndarray:
        """Compute exact analytical SDF derivatives for Hypersphere."""
        pts64, out_dtype = self._prepare_sdf_deriv_inputs(x, epsilon)
        if pts64.shape[0] == 0:
            return np.empty((0, self.ndim), dtype=out_dtype)
        diff = pts64 - self._center64
        dist = _safe_l2_norm(diff, axis=1, keepdims=True)
        grad = np.divide(diff, dist, out=np.zeros_like(diff), where=dist > 0.0)
        nan_rows = np.any(np.isnan(pts64), axis=1)
        if np.any(nan_rows):
            grad[nan_rows] = np.nan
        return grad.astype(out_dtype)
