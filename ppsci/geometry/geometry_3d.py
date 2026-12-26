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

from ppsci.geometry import geometry_nd
from ppsci.geometry import sampler


def _grid_2d(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return Cartesian product columns of 1D arrays a and b."""
    return np.repeat(a, len(b)), np.tile(b, len(a))


class Cuboid(geometry_nd.Hypercube):
    """Class for Cuboid

    Args:
        xmin (Tuple[float, float, float]): Bottom left corner point [x0, y0, z0].
        xmax (Tuple[float, float, float]): Top right corner point [x1, y1, z1].

    Examples:
        >>> import ppsci
        >>> geom = ppsci.geometry.Cuboid((0, 0, 0), (1, 1, 1))
    """

    def __init__(
        self, xmin: Tuple[float, float, float], xmax: Tuple[float, float, float]
    ):
        if len(xmin) != 3 or len(xmax) != 3:
            raise ValueError(
                f"Cuboid requires 3D bounds, but got len(xmin)={len(xmin)}, len(xmax)={len(xmax)}."
            )
        super().__init__(xmin, xmax)
        dx = self._side64
        self.area = float(2.0 * np.sum(dx * np.roll(dx, 2)))

    @property
    def boundary_measure(self) -> float:
        return float(self.area)

    def random_boundary_points(self, n, random="pseudo"):
        out_dtype = paddle.get_default_dtype()
        if n == 0:
            sampler.sample(0, 2, random)
            return np.empty((0, 3), dtype=out_dtype)

        lx, ly, lz = self._side64
        face_areas = np.array(
            [lx * ly, lx * ly, lx * lz, lx * lz, ly * lz, ly * lz], dtype=np.float64
        )
        probs = face_areas / np.sum(face_areas)
        counts = np.random.multinomial(n, probs)

        # Pair each face with its (u_axis, v_axis, fixed_axis, fixed_value).
        faces = (
            (0, 1, 2, self._xmin64[2]),
            (0, 1, 2, self._xmax64[2]),
            (0, 2, 1, self._xmin64[1]),
            (0, 2, 1, self._xmax64[1]),
            (1, 2, 0, self._xmin64[0]),
            (1, 2, 0, self._xmax64[0]),
        )
        pts = np.empty((n, 3), dtype=out_dtype)
        offset = 0
        qmc_skip = 0
        for count, (ax0, ax1, ax_fix, fix_val) in zip(counts, faces):
            c = int(count)
            if c == 0:
                continue
            uv = sampler.sample(c, 2, random, skip=qmc_skip).astype(np.float64)
            qmc_skip += c
            block = np.empty((c, 3), dtype=np.float64)
            block[:, ax0] = self._xmin64[ax0] + uv[:, 0] * self._side64[ax0]
            block[:, ax1] = self._xmin64[ax1] + uv[:, 1] * self._side64[ax1]
            block[:, ax_fix] = fix_val
            pts[offset : offset + c] = block.astype(out_dtype)
            offset += c

        return pts[np.random.permutation(n)]

    def uniform_boundary_points(self, n):
        out_dtype = paddle.get_default_dtype()
        if n == 0:
            return np.empty((0, 3), dtype=out_dtype)
        h = (self.area / float(n)) ** 0.5
        nx, ny, nz = np.ceil(self._side64 / h).astype(int) + 1
        x = np.linspace(self._xmin64[0], self._xmax64[0], num=nx, dtype=out_dtype)
        y = np.linspace(self._xmin64[1], self._xmax64[1], num=ny, dtype=out_dtype)
        z = np.linspace(self._xmin64[2], self._xmax64[2], num=nz, dtype=out_dtype)

        pts = []
        gx, gy = _grid_2d(x, y)
        for v in (self._xmin64[2], self._xmax64[2]):
            pts.append(
                np.column_stack((gx, gy, np.full(len(gx), v, dtype=out_dtype)))
            )
        if nz > 2:
            gx_z, gz_i = _grid_2d(x, z[1:-1])
            for v in (self._xmin64[1], self._xmax64[1]):
                pts.append(
                    np.column_stack(
                        (gx_z, np.full(len(gx_z), v, dtype=out_dtype), gz_i)
                    )
                )
        if ny > 2 and nz > 2:
            gy_i, gz_i = _grid_2d(y[1:-1], z[1:-1])
            for v in (self._xmin64[0], self._xmax64[0]):
                pts.append(
                    np.column_stack(
                        (np.full(len(gy_i), v, dtype=out_dtype), gy_i, gz_i)
                    )
                )
        all_pts = np.vstack(pts)
        if len(all_pts) > n:
            idx = np.linspace(0, len(all_pts) - 1, n, dtype=np.int64)
            return all_pts[idx]
        return all_pts


class Sphere(geometry_nd.Hypersphere):
    """Class for Sphere

    Args:
        center (Tuple[float, float, float]): Center of the sphere [x0, y0, z0].
        radius (float): Radius of the sphere.
    """

    def __init__(self, center, radius):
        if len(center) != 3:
            raise ValueError(f"Sphere requires a 3D center, but got len={len(center)}.")
        super().__init__(center, radius)

    def uniform_boundary_points(self, n: int):
        out_dtype = paddle.get_default_dtype()
        if n == 0:
            return np.empty((0, 3), dtype=out_dtype)
        nl = np.arange(1, n + 1, dtype=np.float64)
        g = (np.sqrt(5.0) - 1.0) / 2.0
        z = (2.0 * nl - 1.0) / float(n) - 1.0
        r = np.sqrt(np.maximum(0.0, (1.0 - z) * (1.0 + z)))
        theta = 2.0 * np.pi * ((nl * g) % 1.0)
        x = r * np.cos(theta)
        y = r * np.sin(theta)
        X = np.stack((x, y, z), axis=-1)
        return (self._radius64 * X + self._center64).astype(out_dtype)
