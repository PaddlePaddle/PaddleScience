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

import itertools
from typing import Callable
from typing import Dict
from typing import Optional
from typing import Tuple

import numpy as np
import paddle

from ppsci.geometry import geometry
from ppsci.geometry import geometry_1d
from ppsci.utils import misc


def _tile_time_space(t_1d: np.ndarray, spatial: np.ndarray, out_dtype) -> np.ndarray:
    """Broadcast each timestamp in t_1d across all spatial rows."""
    nt = len(t_1d)
    nx, d = spatial.shape
    out = np.empty((nt * nx, 1 + d), dtype=out_dtype)
    view = out.reshape(nt, nx, 1 + d)
    view[:, :, 0] = t_1d[:, None]
    view[:, :, 1:] = spatial[None, :, :]
    return out


def _select_evenly_across_time(
    t_1d: np.ndarray, spatial_arrays: Tuple[np.ndarray, ...], n: int, out_dtype
) -> Tuple[np.ndarray, ...]:
    """Combine timestamps and spatial rows to produce exactly n balanced points.

    Spans the entire timestamp sequence and cycles evenly across all spatial rows
    so neither late timestamps nor high-index spatial points are starved.
    """
    nt = len(t_1d)
    nx = len(spatial_arrays[0])
    if n == 0 or nt == 0 or nx == 0:
        return tuple(
            np.empty((0, 1 + arr.shape[1]), dtype=out_dtype) for arr in spatial_arrays
        )

    total = nt * nx
    if total == n:
        return tuple(_tile_time_space(t_1d, arr, out_dtype) for arr in spatial_arrays)

    if n < nt:
        t_indices = np.linspace(0, nt - 1, n, dtype=np.int64)
        counts = np.zeros(nt, dtype=np.int64)
        counts[t_indices] = 1
    else:
        base, rem = divmod(n, nt)
        counts = np.full(nt, base, dtype=np.int64)
        if rem > 0:
            extra_idx = np.linspace(0, nt - 1, rem, dtype=np.int64)
            counts[extra_idx] += 1

    t_col = np.repeat(t_1d, counts)
    # Cycle uniformly across all nx spatial rows so every spatial sample is used equally.
    row_idx = np.arange(n, dtype=np.int64) % nx

    results = []
    for arr in spatial_arrays:
        buf = np.empty((n, 1 + arr.shape[1]), dtype=out_dtype)
        buf[:, 0] = t_col
        buf[:, 1:] = arr[row_idx]
        results.append(buf)
    return tuple(results)


class TimeDomain(geometry_1d.Interval):
    """Class for timedomain, an special interval geometry.

    Args:
        t0 (float): Start of time.
        t1 (float): End of time.
        time_step (Optional[float]): Step interval of time. Defaults to None.
        timestamps (Optional[Tuple[float, ...]]): List of timestamps.
            Defaults to None.

    Examples:
        >>> import ppsci
        >>> geom = ppsci.geometry.TimeDomain(0, 1)
    """

    def __init__(
        self,
        t0: float,
        t1: float,
        time_step: Optional[float] = None,
        timestamps: Optional[Tuple[float, ...]] = None,
    ):
        super().__init__(t0, t1)
        self.t0 = float(t0)
        self.t1 = float(t1)
        if time_step is not None and timestamps is not None:
            raise ValueError("time_step and timestamps cannot be both set.")
        self.time_step = time_step
        out_dtype = paddle.get_default_dtype()
        if timestamps is not None:
            ts64 = np.asarray(timestamps, dtype=np.float64).reshape([-1])
            if ts64.size == 0 or not np.all(np.isfinite(ts64)):
                raise ValueError("timestamps must be a non-empty finite sequence.")
            self._timestamps64 = ts64
            self.timestamps = ts64.astype(out_dtype)
            self.num_timestamps = len(self.timestamps)
        elif time_step is not None:
            dt = float(time_step)
            if not np.isfinite(dt) or dt <= 0.0:
                raise ValueError(
                    f"time_step must be finite and positive, but got {time_step}."
                )
            # Compute half-open [t0, t1) grid in float64 using integer steps to prevent
            # float32 cumulative drift and inconsistent endpoint inclusion.
            span = self.r - self.l
            n_steps = max(1, int(np.ceil(span / dt)))
            ts64 = self.l + np.arange(n_steps, dtype=np.float64) * dt
            eps64 = float(np.finfo(np.float64).eps)
            tol_end = min(0.5 * dt, 16.0 * eps64 * max(abs(self.l), abs(self.r), span))
            ts64 = ts64[ts64 < self.r - tol_end]
            self._timestamps64 = ts64
            self.timestamps = ts64.astype(out_dtype)
            self.num_timestamps = len(self.timestamps)
        else:
            self._timestamps64 = None
            self.timestamps = None

    @property
    def dim_keys(self):
        return ("t",)

    def on_initial(self, t: np.ndarray) -> np.ndarray:
        """Check if a specific time is on the initial time point.

        Args:
            t (np.ndarray): The time to be checked.

        Returns:
            np.ndarray: Bool numpy array of whether the specific time is on the initial time point.

        Examples:
            >>> import ppsci
            >>> geom = ppsci.geometry.TimeDomain(0, 1)
            >>> T = [0, 0.01, 0.126, 0.2, 0.3]
            >>> check = geom.on_initial(T)
            >>> print(check)
            [ True False False False False]
        """
        t_arr = np.asarray(t)
        t64 = t_arr.astype(np.float64)
        tol = self._tol(t_arr)
        return (np.abs(t64 - self.l) <= tol).flatten()


class TimeXGeometry(geometry.Geometry):
    """Class for combination of time and geometry.

    Args:
        timedomain (TimeDomain): TimeDomain object.
        geometry (geometry.Geometry): Geometry object.

    Examples:
        >>> import ppsci
        >>> timedomain = ppsci.geometry.TimeDomain(0, 1)
        >>> geom = ppsci.geometry.Rectangle((0, 0), (1, 1))
        >>> time_geom = ppsci.geometry.TimeXGeometry(timedomain, geom)
    """

    _is_timex = True

    def __init__(self, timedomain: TimeDomain, geometry: geometry.Geometry):
        self.timedomain = timedomain
        self.geometry = geometry
        out_dtype = paddle.get_default_dtype()
        t_bmin = np.asarray(timedomain.bbox[0], dtype=out_dtype).ravel()
        t_bmax = np.asarray(timedomain.bbox[1], dtype=out_dtype).ravel()
        g_bmin = np.asarray(geometry.bbox[0], dtype=out_dtype).ravel()
        g_bmax = np.asarray(geometry.bbox[1], dtype=out_dtype).ravel()
        combined_bbox = (
            np.concatenate((t_bmin, g_bmin)),
            np.concatenate((t_bmax, g_bmax)),
        )
        super().__init__(
            geometry.ndim + timedomain.ndim,
            combined_bbox,
            float(np.hypot(float(timedomain.diam), float(geometry.diam))),
        )

    def _sdf_func(self, points: np.ndarray) -> np.ndarray:
        """Compute signed distance field ignoring the temporal coordinate.

        Args:
            points (np.ndarray): Temporal-spatial coordinate points with shape [N, 1+D].

        Returns:
            np.ndarray: SDF values with shape [N, 1].
        """
        pts_arr = np.asarray(points)
        if pts_arr.ndim != 2 or pts_arr.shape[1] != self.ndim:
            raise ValueError(
                f"Shape of given points should be [*, {self.ndim}], but got {pts_arr.shape}"
            )
        return self.geometry.sdf_func(pts_arr[:, 1:])

    @property
    def sdf_func(self):
        if not hasattr(self.geometry, "sdf_func"):
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute 'sdf_func'"
            )
        return self._sdf_func

    @property
    def dim_keys(self):
        return ("t",) + self.geometry.dim_keys

    def _active_timestamps(self, exclude_initial: bool = True) -> np.ndarray:
        """Canonical active timestamp array shared across all TimeXGeometry samplers."""
        ts = self.timedomain.timestamps
        if ts is None or len(ts) == 0:
            raise ValueError("TimeDomain has no timestamps configured.")
        if exclude_initial and bool(
            self.timedomain.on_initial(self.timedomain._timestamps64[:1])[0]
        ):
            ts = ts[1:]
        if len(ts) == 0:
            raise ValueError(
                "TimeDomain must contain at least one timestamp after initial time t0."
            )
        return ts

    def is_inside(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.atleast_2d(np.asarray(x))
        if x_arr.shape[0] == 0:
            return np.zeros(0, dtype=bool)
        return self.timedomain.is_inside(x_arr[:, :1]) & self.geometry.is_inside(
            x_arr[:, 1:]
        )

    def on_boundary(self, x):
        # [N, ndim(txyz)]
        x_arr = np.atleast_2d(np.asarray(x))
        if x_arr.shape[0] == 0:
            return np.zeros(0, dtype=bool)
        return self.timedomain.is_inside(x_arr[:, :1]) & self.geometry.on_boundary(
            x_arr[:, 1:]
        )

    def on_initial(self, x):
        # [N, ndim(txyz)]
        x_arr = np.atleast_2d(np.asarray(x))
        if x_arr.shape[0] == 0:
            return np.zeros(0, dtype=bool)
        return self.timedomain.on_initial(x_arr[:, :1]) & self.geometry.is_inside(
            x_arr[:, 1:]
        )

    def boundary_normal(self, x):
        # x: [N, ndim(txyz)]
        x_arr = np.atleast_2d(np.asarray(x))
        if x_arr.shape[0] == 0:
            return np.empty((0, self.ndim), dtype=paddle.get_default_dtype())
        normal = self.geometry.boundary_normal(x_arr[:, 1:])
        out = np.zeros((x_arr.shape[0], self.ndim), dtype=normal.dtype)
        in_time = self.timedomain.is_inside(x_arr[:, :1])
        out[in_time, 1:] = normal[in_time]
        return out

    def sdf_derivatives(self, x: np.ndarray, epsilon: float = 1e-4) -> np.ndarray:
        """Compute SDF derivatives directly delegating spatial axes and zeroing d(sdf)/dt.

        Args:
            x (np.ndarray): Temporal-spatial query points with shape [N, 1+D].
            epsilon (float, optional): Step size passed to spatial `sdf_derivatives`.
                Defaults to 1e-4.

        Returns:
            np.ndarray: SDF derivatives with shape [N, 1+D], where column 0 is 0.
        """
        if not hasattr(self.geometry, "sdf_func"):
            raise NotImplementedError(
                f"{misc.typename(self.geometry)}.sdf_func should be implemented "
                "when using 'sdf_derivatives'."
            )
        pts64, out_dtype = self._prepare_sdf_deriv_inputs(x, epsilon)
        if pts64.shape[0] == 0:
            return np.empty((0, self.ndim), dtype=out_dtype)
        spatial_grad = self.geometry.sdf_derivatives(
            np.atleast_2d(np.asarray(x))[:, 1:], epsilon=epsilon
        )
        out = np.empty((pts64.shape[0], self.ndim), dtype=spatial_grad.dtype)
        out[:, 0] = 0.0
        out[:, 1:] = spatial_grad
        return out

    def _sample_spatial_random_points(self, n: int, random: str) -> np.ndarray:
        res = self.geometry.random_points(n, random=random)
        return res[0] if isinstance(res, tuple) else res

    def _draw_spatial_batch(
        self,
        draw_fn: Callable[[int, str], np.ndarray],
        drawn: int,
        batch: int,
        random: str,
    ) -> Tuple[np.ndarray, int, bool]:
        """Advance spatial QMC draws cleanly across rejection iterations."""
        if random == "Hammersley":
            total = batch if drawn == 0 else drawn * 2
            return draw_fn(total, random), total, True
        if random in ("Halton", "Sobol") and drawn > 0:
            return draw_fn(drawn + batch, random)[drawn:], drawn + batch, False
        return draw_fn(batch, random), drawn + batch, False

    def uniform_points(self, n: int, boundary: bool = True) -> np.ndarray:
        """Uniform points on the spatial-temporal domain.

        Args:
            n (int): The total number of sample points to be generated.
            boundary (bool, optional): Whether boundary points are included. Defaults to True.

        Returns:
            np.ndarray: Spatial-temporal coordinate points with shape [N, 1+D].

        Examples:
            >>> import ppsci
            >>> timedomain = ppsci.geometry.TimeDomain(0, 1, 0.001)
            >>> geom = ppsci.geometry.Rectangle((0, 0), (1, 1))
            >>> time_geom = ppsci.geometry.TimeXGeometry(timedomain, geom)
            >>> ts = time_geom.uniform_points(1000)
            >>> print(ts.shape)
            (1000, 3)
        """
        out_dtype = paddle.get_default_dtype()
        if n < 0:
            raise ValueError(f"n must be non-negative, but got {n}.")
        if n == 0:
            return np.empty((0, self.ndim), dtype=out_dtype)

        if self.timedomain.timestamps is not None:
            t = self._active_timestamps(exclude_initial=True)
            nt = len(t)
            nx = max(1, int(np.ceil(n / nt)))
            x = self.geometry.uniform_points(nx, boundary=boundary)
            if isinstance(x, tuple):
                x = x[0]
            return _select_evenly_across_time(t, (x,), n, out_dtype)[0]

        # Free TimeDomain(t0, t1): match spatial vs temporal resolution in d+1 dimensions.
        d = self.geometry.ndim
        sides = (
            np.asarray(self.geometry.bbox[1], dtype=np.float64).ravel()
            - np.asarray(self.geometry.bbox[0], dtype=np.float64).ravel()
        )
        log_vx = float(np.sum(np.log(np.maximum(sides, 1e-30))))
        log_lt = float(np.log(max(float(self.timedomain.diam), 1e-30)))
        log_nx = (d * np.log(float(n)) + log_vx - d * log_lt) / float(d + 1)
        nx = n if log_nx >= np.log(float(n)) else max(1, int(np.ceil(np.exp(log_nx))))
        nt = max(1, int(np.ceil(n / nx)))
        x = self.geometry.uniform_points(nx, boundary=boundary)
        if isinstance(x, tuple):
            x = x[0]
        t = self.timedomain.uniform_points(nt, boundary=boundary).ravel()
        return _select_evenly_across_time(t, (x,), n, out_dtype)[0]

    def random_points(
        self, n: int, random: str = "pseudo", criteria: Optional[Callable] = None
    ) -> np.ndarray:
        """Generate random points on the spatial-temporal domain.

        Args:
            n (int): The total number of random points to generate.
            random (str, optional): Sampling method. Defaults to "pseudo".
            criteria (Optional[Callable], optional): Filter predicate on `(t, x, ...)`.
                Defaults to None.

        Returns:
            np.ndarray: Spatial-temporal points with shape [N, 1+D].

        Examples:
            >>> import ppsci
            >>> timedomain = ppsci.geometry.TimeDomain(0, 1, 0.001)
            >>> geom = ppsci.geometry.Rectangle((0, 0), (1, 1))
            >>> time_geom = ppsci.geometry.TimeXGeometry(timedomain, geom)
            >>> ts = time_geom.random_points(1000)
            >>> print(ts.shape)
            (1000, 3)
        """
        if self.timedomain.time_step is None and self.timedomain.timestamps is None:
            raise ValueError("Either time_step or timestamps must be provided.")
        out_dtype = paddle.get_default_dtype()
        if n < 0:
            raise ValueError(f"n must be non-negative, but got {n}.")
        if n == 0:
            return np.empty((0, self.ndim), dtype=out_dtype)

        t = self._active_timestamps(exclude_initial=True)
        nt = len(t)
        nx = max(1, int(np.ceil(n / nt)))

        if criteria is None:
            x = self._sample_spatial_random_points(nx, random)
            return _select_evenly_across_time(t, (x,), n, out_dtype)[0]

        max_qmc_drawn = max(nx * 1024, 200_000)
        out = np.empty((n, self.ndim), dtype=out_dtype)
        _size, _ntry, _nsuc, drawn = 0, 0, 0, 0
        while _size < n:
            if random == "Hammersley" and _ntry > 0 and drawn >= max_qmc_drawn:
                break
            if random in ("Halton", "Sobol") and drawn >= max_qmc_drawn:
                break
            _x, drawn, reset = self._draw_spatial_batch(
                self._sample_spatial_random_points, drawn, nx, random
            )
            if reset:
                _size = 0
            cand = _tile_time_space(t, _x, out_dtype)
            criteria_mask = (
                np.asarray(criteria(*np.split(cand, self.ndim, axis=1)))
                .ravel()
                .astype(bool)
            )
            valid = cand[criteria_mask]
            if len(valid) > n - _size:
                idx = np.linspace(0, len(valid) - 1, n - _size, dtype=np.int64)
                valid = valid[idx]
            if len(valid) > 0:
                out[_size : _size + len(valid)] = valid
                _size += len(valid)
                _nsuc += 1
            _ntry += 1
            if (_ntry >= 1000 and _nsuc == 0) or _ntry >= 10000:
                break
        if _size < n:
            raise ValueError(
                "Sample interior points failed, "
                "please check correctness of geometry and given criteria."
            )
        return out

    def uniform_boundary_points(
        self, n: int, criteria: Optional[Callable] = None
    ) -> np.ndarray:
        """Uniform boundary points on the spatial-temporal domain.

        Args:
            n (int): Total number of boundary points to generate.
            criteria (Optional[Callable], optional): Filter predicate on `(t, x, ...)`.
                Defaults to None.

        Returns:
            np.ndarray: Boundary coordinates `[N, 1+D]` (or `(tx, tn, ta)` tuple for Mesh).

        Examples:
            >>> import ppsci
            >>> timedomain = ppsci.geometry.TimeDomain(0, 1)
            >>> geom = ppsci.geometry.Rectangle((0, 0), (1, 1))
            >>> time_geom = ppsci.geometry.TimeXGeometry(timedomain, geom)
            >>> ts = time_geom.uniform_boundary_points(1000)
            >>> print(ts.shape)
            (1000, 3)
        """
        out_dtype = paddle.get_default_dtype()
        is_mesh = getattr(self.geometry, "_is_mesh", False)
        if n < 0:
            raise ValueError(f"n must be non-negative, but got {n}.")
        if n == 0:
            empty_x = np.empty((0, self.ndim), dtype=out_dtype)
            if is_mesh:
                return (
                    empty_x,
                    np.empty((0, self.ndim), dtype=out_dtype),
                    np.empty((0, 2), dtype=out_dtype),
                )
            return empty_x

        if self.timedomain.timestamps is not None:
            t = self._active_timestamps(exclude_initial=True)
            nt = len(t)
            nx = max(1, int(np.ceil(n / nt)))
        else:
            if self.geometry.ndim == 1:
                nx = min(n, 2)
            else:
                sides = (
                    np.asarray(self.geometry.bbox[1], dtype=np.float64).ravel()
                    - np.asarray(self.geometry.bbox[0], dtype=np.float64).ravel()
                )
                if self.geometry.ndim == 2:
                    s = 2.0 * float(np.sum(sides))
                else:
                    s = 2.0 * float(
                        sum(a * b for a, b in itertools.combinations(sides, 2))
                    )
                ratio = (
                    float(n) * max(s, 1e-30) / max(float(self.timedomain.diam), 1e-30)
                )
                nx = min(n, max(1, int(np.sqrt(ratio))))
            nt = max(1, int(np.ceil(n / nx)))
            t = np.linspace(
                self.timedomain.t1,
                self.timedomain.t0,
                num=nt,
                endpoint=False,
                dtype=np.float64,
            )[::-1].astype(out_dtype)

        if is_mesh:
            # Mesh.uniform_boundary_points returns surface points; derive analytical normals
            # and renormalize per-point area consistently across criteria filtering.
            batch_nx = nx
            for _ in range(20):
                x_m = self.geometry.uniform_boundary_points(batch_nx)
                n_m = self.geometry.sdf_derivatives(x_m).astype(out_dtype)
                a_m = np.full(
                    (len(x_m), 1),
                    float(self.geometry.area) / max(len(x_m), 1),
                    dtype=out_dtype,
                )
                if criteria is None:
                    tx, tn, ta = _select_evenly_across_time(
                        t, (x_m, n_m, a_m), n, out_dtype
                    )
                    ta[:, 1:] = np.full(
                        (n, 1),
                        float(self.geometry.area) * float(nt) / float(n),
                        dtype=out_dtype,
                    )
                    return tx, tn, ta
                cand_x = _tile_time_space(t, x_m, out_dtype)
                cand_n = _tile_time_space(t, n_m, out_dtype)
                mask = (
                    np.asarray(criteria(*np.split(cand_x, self.ndim, axis=1)))
                    .ravel()
                    .astype(bool)
                )
                valid_x = cand_x[mask]
                if len(valid_x) >= n:
                    valid_n = cand_n[mask]
                    idx = np.linspace(0, len(valid_x) - 1, n, dtype=np.int64)
                    if len(cand_x) < 2000:
                        est_nx = max(1, int(np.ceil(2000 / nt)))
                        est_x = _tile_time_space(
                            t, self.geometry.uniform_boundary_points(est_nx), out_dtype
                        )
                        est_mask = (
                            np.asarray(criteria(*np.split(est_x, self.ndim, axis=1)))
                            .ravel()
                            .astype(bool)
                        )
                        accept_frac = float(np.mean(est_mask))
                    else:
                        accept_frac = float(len(valid_x)) / float(len(cand_x))
                    ta = np.empty((n, 2), dtype=out_dtype)
                    ta[:, 0] = valid_x[idx, 0]
                    ta[:, 1:] = (
                        float(self.geometry.area) * accept_frac * float(nt) / float(n)
                    )
                    return valid_x[idx], valid_n[idx], ta
                scale_up = (
                    max(2, int(np.ceil(n / len(valid_x) * 1.25)))
                    if len(valid_x) > 0
                    else 2
                )
                batch_nx = max(batch_nx + 1, batch_nx * scale_up)
            raise ValueError(
                "Sample boundary points failed, "
                "please check correctness of geometry and given criteria."
            )

        if criteria is None:
            x = self.geometry.uniform_boundary_points(nx)
            return _select_evenly_across_time(t, (x,), n, out_dtype)[0]

        batch_nx = nx
        for _ in range(20):
            _x = self.geometry.uniform_boundary_points(batch_nx)
            cand = _tile_time_space(t, _x, out_dtype)
            mask = (
                np.asarray(criteria(*np.split(cand, self.ndim, axis=1)))
                .ravel()
                .astype(bool)
            )
            valid = cand[mask]
            if len(valid) >= n:
                idx = np.linspace(0, len(valid) - 1, n, dtype=np.int64)
                return valid[idx]
            scale_up = (
                max(2, int(np.ceil(n / len(valid) * 1.25))) if len(valid) > 0 else 2
            )
            batch_nx = max(batch_nx + 1, batch_nx * scale_up)
        raise ValueError(
            "Sample boundary points failed, "
            "please check correctness of geometry and given criteria."
        )

    def random_boundary_points(
        self, n: int, random: str = "pseudo", criteria: Optional[Callable] = None
    ) -> np.ndarray:
        """Random boundary points on the spatial-temporal domain.

        Args:
            n (int): Total number of spatial-temporal boundary points to generate.
            random (str, optional): Sampling method. Defaults to "pseudo".
            criteria (Optional[Callable], optional): Filter predicate on `(t, x, ...)`.
                Defaults to None.

        Returns:
            np.ndarray: Boundary coordinates `[N, 1+D]` (or `(tx, tn, ta)` tuple for Mesh/SDFMesh).

        Examples:
            >>> import ppsci
            >>> timedomain = ppsci.geometry.TimeDomain(0, 1, 0.001)
            >>> geom = ppsci.geometry.Rectangle((0, 0), (1, 1))
            >>> time_geom = ppsci.geometry.TimeXGeometry(timedomain, geom)
            >>> ts = time_geom.random_boundary_points(1000)
            >>> print(ts.shape)
            (1000, 3)
        """
        if self.timedomain.time_step is None and self.timedomain.timestamps is None:
            raise ValueError("Either time_step or timestamps must be provided.")
        out_dtype = paddle.get_default_dtype()
        is_mesh = getattr(self.geometry, "_is_mesh", False)
        if n < 0:
            raise ValueError(f"n must be non-negative, but got {n}.")
        if n == 0:
            empty_x = np.empty((0, self.ndim), dtype=out_dtype)
            if is_mesh:
                return (
                    empty_x,
                    np.empty((0, self.ndim), dtype=out_dtype),
                    np.empty((0, 2), dtype=out_dtype),
                )
            return empty_x

        t = self._active_timestamps(exclude_initial=True)
        nt = len(t)
        nx = max(1, int(np.ceil(n / nt)))

        if criteria is None:
            if is_mesh:
                x, _n, a = self.geometry.random_boundary_points(nx, random=random)
                tx, tn, ta = _select_evenly_across_time(t, (x, _n, a), n, out_dtype)
                ta[:, 1:] = np.full(
                    (n, 1),
                    float(self.geometry.area) / float(n) * float(nt),
                    dtype=out_dtype,
                )
                return tx, tn, ta
            x = self.geometry.random_boundary_points(nx, random=random)
            return _select_evenly_across_time(t, (x,), n, out_dtype)[0]

        max_qmc_drawn = max(nx * 1024, 200_000)
        out_x = np.empty((n, self.ndim), dtype=out_dtype)
        if is_mesh:
            out_n = np.empty((n, self.ndim), dtype=out_dtype)
            out_a = np.empty((n, 2), dtype=out_dtype)
        _size, _ntry, _nsuc, drawn = 0, 0, 0, 0
        _nsample, _nvalid = 0, 0
        while _size < n:
            if random == "Hammersley" and _ntry > 0 and drawn >= max_qmc_drawn:
                break
            if random in ("Halton", "Sobol") and drawn >= max_qmc_drawn:
                break
            if is_mesh:
                _x, _nm, _ar = self.geometry.random_boundary_points(nx, random=random)
                cand_x = _tile_time_space(t, _x, out_dtype)
                cand_n = _tile_time_space(t, _nm, out_dtype)
                cand_a = _tile_time_space(t, _ar, out_dtype)
                drawn += nx
            else:
                _x, drawn, reset = self._draw_spatial_batch(
                    self.geometry.random_boundary_points, drawn, nx, random
                )
                if reset:
                    _size = 0
                cand_x = _tile_time_space(t, _x, out_dtype)

            _nsample += len(cand_x)
            mask = (
                np.asarray(criteria(*np.split(cand_x, self.ndim, axis=1)))
                .ravel()
                .astype(bool)
            )
            valid_x = cand_x[mask]
            _nvalid += len(valid_x)
            if is_mesh:
                valid_n = cand_n[mask]
                valid_a = cand_a[mask]

            if len(valid_x) > n - _size:
                idx = np.linspace(0, len(valid_x) - 1, n - _size, dtype=np.int64)
                valid_x = valid_x[idx]
                if is_mesh:
                    valid_n = valid_n[idx]
                    valid_a = valid_a[idx]

            if len(valid_x) > 0:
                end = _size + len(valid_x)
                out_x[_size:end] = valid_x
                if is_mesh:
                    out_n[_size:end] = valid_n
                    out_a[_size:end] = valid_a
                _size = end
                _nsuc += 1

            _ntry += 1
            if (_ntry >= 1000 and _nsuc == 0) or _ntry >= 10000:
                break

        if _size < n:
            raise ValueError(
                "Sample boundary points failed, "
                "please check correctness of geometry and given criteria."
            )
        if is_mesh:
            accept_frac = float(_nvalid) / float(max(_nsample, 1))
            out_a[:, 1:] = np.full(
                (n, 1),
                float(self.geometry.area) * accept_frac * float(nt) / float(n),
                dtype=out_dtype,
            )
            return out_x, out_n, out_a
        return out_x

    def uniform_initial_points(self, n: int) -> np.ndarray:
        """Generate evenly distributed point coordinates on the spatial-temporal domain at t0.

        Args:
            n (int): Total number of generated points.

        Returns:
            np.ndarray: Spatial-temporal coordinates at t0 with shape [N, 1+D].

        Examples:
            >>> import ppsci
            >>> timedomain = ppsci.geometry.TimeDomain(0, 1)
            >>> geom = ppsci.geometry.Rectangle((0, 0), (1, 1))
            >>> time_geom = ppsci.geometry.TimeXGeometry(timedomain, geom)
            >>> ts = time_geom.uniform_initial_points(1000)
            >>> print(ts.shape)
            (1000, 3)
        """
        out_dtype = paddle.get_default_dtype()
        if n == 0:
            return np.empty((0, self.ndim), dtype=out_dtype)
        x = self.geometry.uniform_points(n, True)
        if isinstance(x, tuple):
            x = x[0]
        if len(x) > n:
            x = x[:n]
        t_col = np.full([len(x), 1], self.timedomain.t0, dtype=out_dtype)
        return np.hstack((t_col, x))

    def random_initial_points(self, n: int, random: str = "pseudo") -> np.ndarray:
        """Generate randomly distributed point coordinates on the spatial-temporal domain at t0.

        Args:
            n (int): Total number of generated points.
            random (str, optional): Sampling method. Defaults to "pseudo".

        Returns:
            np.ndarray: Spatial-temporal coordinates at t0 with shape [N, 1+D].

        Examples:
            >>> import ppsci
            >>> timedomain = ppsci.geometry.TimeDomain(0, 1)
            >>> geom = ppsci.geometry.Rectangle((0, 0), (1, 1))
            >>> time_geom = ppsci.geometry.TimeXGeometry(timedomain, geom)
            >>> ts = time_geom.random_initial_points(1000)
            >>> print(ts.shape)
            (1000, 3)
        """
        out_dtype = paddle.get_default_dtype()
        if n == 0:
            return np.empty((0, self.ndim), dtype=out_dtype)
        x = self._sample_spatial_random_points(n, random)
        t_col = np.full([len(x), 1], self.timedomain.t0, dtype=out_dtype)
        return np.hstack((t_col, x))

    def periodic_point(
        self, x: Dict[str, np.ndarray], component: int
    ) -> Dict[str, np.ndarray]:
        """Process given point coordinates to satisfy the periodic boundary conditions.

        Args:
            x (Dict[str, np.ndarray]): Dict containing temporal and spatial coordinates.
            component (int): Spatial axis index along which periodicity is applied.

        Returns:
            Dict[str, np.ndarray]: Dict with copied `"t"` and periodic spatial coordinates/normals.
        """
        xp = self.geometry.periodic_point(x, component)
        txp = {"t": np.array(x["t"], copy=True), **xp}
        return txp

    def sample_initial_interior(
        self,
        n: int,
        random: str = "pseudo",
        criteria: Optional[Callable] = None,
        evenly: bool = False,
        compute_sdf_derivatives: bool = False,
    ) -> Dict[str, np.ndarray]:
        """Sample points in the spatial-temporal geometry at initial time t0.

        Args:
            n (int): Total number of initial interior points to generate.
            random (str, optional): Sampling method. Defaults to "pseudo".
            criteria (Optional[Callable], optional): Filter predicate on `(t, x, ...)`.
                Defaults to None.
            evenly (bool, optional): Whether to sample evenly. Defaults to False.
            compute_sdf_derivatives (bool, optional): Whether to compute SDF derivatives.
                Defaults to False.

        Returns:
            Dict[str, np.ndarray]: Dict of coordinates (and optional SDF / SDF derivatives).
        """
        if n < 0:
            raise ValueError(f"n must be non-negative, but got {n}.")
        if evenly:
            x = self._sample_evenly_with_criteria(
                self.uniform_initial_points, n, criteria, "initial interior"
            )
        else:
            x = self._sample_random_with_criteria(
                self.random_initial_points, n, random, criteria, "initial interior"
            )

        # if sdf_func added, return x_dict and sdf_dict, else, only return the x_dict
        if hasattr(self.geometry, "sdf_func"):
            # compute sdf excluding time t
            sdf = -self.geometry.sdf_func(x[..., 1:])
            sdf_dict = misc.convert_to_dict(sdf, ("sdf",))
            sdf_derives_dict = {}
            if compute_sdf_derivatives:
                # compute sdf derivatives excluding time t
                sdf_derives = -self.geometry.sdf_derivatives(x[..., 1:])
                sdf_derives_dict = misc.convert_to_dict(
                    sdf_derives, tuple(f"sdf__{key}" for key in self.geometry.dim_keys)
                )
        else:
            sdf_dict = {}
            sdf_derives_dict = {}
        x_dict = misc.convert_to_dict(x, self.dim_keys)

        return {**x_dict, **sdf_dict, **sdf_derives_dict}

    def __str__(self) -> str:
        """Return the name of class"""
        return ", ".join(
            [
                self.__class__.__name__,
                f"ndim = {self.ndim}",
                f"bbox = (time){self.timedomain.bbox} x (space){self.geometry.bbox}",
                f"diam = (time){self.timedomain.diam} x (space){self.geometry.diam}",
                f"dim_keys = {self.dim_keys}",
            ]
        )
