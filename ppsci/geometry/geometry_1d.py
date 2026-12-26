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

from typing import Dict

import numpy as np
import paddle

from ppsci.geometry import geometry
from ppsci.geometry.sampler import sample
from ppsci.utils import misc


class Interval(geometry.Geometry):
    """Class for interval.

    Args:
        l (float): Left position of interval.
        r (float): Right position of interval.

    Examples:
        >>> import ppsci
        >>> geom = ppsci.geometry.Interval(-1, 1)
    """

    def __init__(self, l: float, r: float):
        if not (np.isfinite(l) and np.isfinite(r)):
            raise ValueError(f"Interval endpoints must be finite, got l={l}, r={r}.")
        if l >= r:
            raise ValueError(f"Interval requires l < r, got l={l}, r={r}.")
        self.l = float(l)
        self.r = float(r)
        super().__init__(1, (np.array([[l]]), np.array([[r]])), self.r - self.l)

    @property
    def boundary_measure(self) -> float:
        return 2.0

    def _tol(self, x_arr: np.ndarray) -> np.ndarray:
        eps = (
            float(np.finfo(x_arr.dtype).eps)
            if np.issubdtype(x_arr.dtype, np.floating)
            else float(np.finfo(np.float64).eps)
        )
        scale = np.maximum(
            np.abs(x_arr.astype(np.float64)),
            max(abs(self.l), abs(self.r), float(self.diam)),
        )
        return np.minimum(0.25 * float(self.diam), 16.0 * eps * scale)

    def is_inside(self, x: np.ndarray):
        x_arr = np.asarray(x)
        x64 = x_arr.astype(np.float64)
        tol = self._tol(x_arr)
        return ((self.l - tol <= x64) & (x64 <= self.r + tol)).flatten()

    def on_boundary(self, x: np.ndarray):
        x_arr = np.asarray(x)
        x64 = x_arr.astype(np.float64)
        tol = self._tol(x_arr)
        return (
            (np.abs(x64 - self.l) <= tol) | (np.abs(x64 - self.r) <= tol)
        ).flatten()

    def boundary_normal(self, x: np.ndarray):
        x_arr = np.asarray(x)
        x64 = x_arr.astype(np.float64)
        tol = self._tol(x_arr)
        out_dtype = paddle.get_default_dtype()
        on_l = np.abs(x64 - self.l) <= tol
        on_r = np.abs(x64 - self.r) <= tol
        return -on_l.astype(out_dtype) + on_r.astype(out_dtype)

    def uniform_points(self, n: int, boundary: bool = True):
        out_dtype = paddle.get_default_dtype()
        if n == 0:
            return np.empty((0, 1), dtype=out_dtype)
        if boundary:
            return np.linspace(self.l, self.r, n, dtype=out_dtype).reshape([-1, 1])
        return np.linspace(
            self.l, self.r, n + 1, endpoint=False, dtype=out_dtype
        )[1:].reshape([-1, 1])

    def random_points(self, n: int, random: str = "pseudo"):
        x = sample(n, 1, random).astype(np.float64)
        return (self.l + x * (self.r - self.l)).astype(paddle.get_default_dtype())

    def uniform_boundary_points(self, n: int):
        out_dtype = paddle.get_default_dtype()
        if n == 0:
            return np.empty((0, 1), dtype=out_dtype)
        if n == 1:
            return np.array([[self.l]], dtype=out_dtype)
        xl = np.full([n // 2, 1], self.l, dtype=out_dtype)
        xr = np.full([n - n // 2, 1], self.r, dtype=out_dtype)
        return np.concatenate((xl, xr), axis=0)

    def random_boundary_points(self, n: int, random: str = "pseudo"):
        out_dtype = paddle.get_default_dtype()
        if n == 0:
            sample(0, 1, random)
            return np.empty((0, 1), dtype=out_dtype)
        if n == 2 and random == "pseudo":
            return np.array([[self.l], [self.r]], dtype=out_dtype)
        if random == "pseudo":
            return (
                np.random.choice([self.l, self.r], n)
                .reshape([-1, 1])
                .astype(out_dtype)
            )
        u = sample(n, 1, random)
        return np.where(u >= 0.5, self.r, self.l).astype(out_dtype)

    def periodic_point(
        self, x: Dict[str, np.ndarray], component: int = 0
    ) -> Dict[str, np.ndarray]:
        if component != 0:
            raise ValueError(
                f"component must be 0 for 1D Interval, but got {component}."
            )
        x_array = misc.convert_to_array(x, self.dim_keys)
        x64 = x_array.astype(np.float64)
        tol = self._tol(x_array)
        on_l = np.abs(x64 - self.l) <= tol
        on_r = np.abs(x64 - self.r) <= tol
        periodic_x = (
            x_array.copy()
            if np.issubdtype(x_array.dtype, np.floating)
            else x_array.astype(paddle.get_default_dtype())
        )
        periodic_x[on_l] = self.r
        periodic_x[on_r] = self.l
        periodic_x_normal = self.boundary_normal(periodic_x)

        periodic_x = misc.convert_to_dict(periodic_x, self.dim_keys)
        periodic_x_normal = misc.convert_to_dict(
            periodic_x_normal, [f"normal_{k}" for k in self.dim_keys]
        )
        return {**periodic_x, **periodic_x_normal}

    def sdf_func(self, points: np.ndarray) -> np.ndarray:
        """Compute signed distance field

        Args:
            points (np.ndarray): The coordinate points used to calculate the SDF value,
                the shape is [N, 1]

        Returns:
            np.ndarray: SDF values of input points without squared, the shape is [N, 1].

        NOTE: This function usually returns ndarray with negative values, because
        according to the definition of SDF, the SDF value of the coordinate point inside
        the object(interior points) is negative, the outside is positive, and the edge
        is 0. Therefore, when used for weighting, a negative sign is often added before
        the result of this function.
        """
        pts_arr = np.asarray(points)
        if pts_arr.ndim != 2 or pts_arr.shape[1] != self.ndim:
            raise ValueError(
                f"Shape of given points should be [*, {self.ndim}], but got {pts_arr.shape}"
            )
        pts64 = pts_arr.astype(np.float64)
        sdf = np.maximum(self.l - pts64, pts64 - self.r)
        return sdf.astype(paddle.get_default_dtype())

    def sdf_derivatives(self, x: np.ndarray, epsilon: float = 1e-4) -> np.ndarray:
        """Compute exact analytical SDF derivatives for Interval."""
        pts64, out_dtype = self._prepare_sdf_deriv_inputs(x, epsilon)
        if pts64.shape[0] == 0:
            return np.empty((0, 1), dtype=out_dtype)
        dl = self.l - pts64
        dr = pts64 - self.r
        scale = np.maximum(
            np.abs(pts64), max(abs(self.l), abs(self.r), float(self.diam))
        )
        tie = np.abs(dr - dl) <= 16.0 * float(np.finfo(np.float64).eps) * scale
        grad = np.where(tie, 0.0, np.where(dr > dl, 1.0, -1.0))
        grad = np.where(np.isnan(pts64), np.nan, grad)
        return grad.astype(out_dtype)
