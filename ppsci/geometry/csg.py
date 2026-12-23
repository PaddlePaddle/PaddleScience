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
from typing import List
from typing import Tuple
from typing import Union

import numpy as np
import paddle

from ppsci.geometry import geometry
from ppsci.geometry import sampler
from ppsci.utils import misc

_COLLINEAR_COS_TOL = 1.0 - 1e-6


def _validate_csg_operands(geom1: geometry.Geometry, geom2: geometry.Geometry) -> None:
    if geom1.ndim != geom2.ndim:
        raise ValueError(
            f"{geom1}.ndim({geom1.ndim}) should be equal to "
            f"{geom2}.ndim({geom2.ndim})."
        )


def _unwrap_points(res) -> np.ndarray:
    """Extract coordinate array whether operand returns ndarray or (points, ...) tuple."""
    return res[0] if isinstance(res, tuple) else res


def _collect_csg_leaves(geom: geometry.Geometry) -> List[geometry.Geometry]:
    """Flatten nested CSG tree into leaf primitives in left-to-right order."""
    if isinstance(geom, _CSGBase):
        return _collect_csg_leaves(geom.geom1) + _collect_csg_leaves(geom.geom2)
    return [geom]


def _bbox_volume_f64(bbox: Tuple[np.ndarray, np.ndarray]) -> float:
    sides = np.asarray(bbox[1], dtype=np.float64).ravel() - np.asarray(
        bbox[0], dtype=np.float64
    ).ravel()
    if np.any(sides <= 0.0):
        return 0.0
    return float(np.prod(sides))


class _CSGBase(geometry.Geometry):
    """Shared base class for analytic CSG combinators."""

    _geom2_normal_sign: float = 1.0
    _periodic_uses_geom2: bool = True

    def __init__(
        self,
        geom1: geometry.Geometry,
        geom2: geometry.Geometry,
        bbox: Tuple[np.ndarray, np.ndarray],
        diam: float,
    ):
        self.geom1 = geom1
        self.geom2 = geom2
        super().__init__(geom1.ndim, bbox, diam)

    def _sdf_func(self, points: np.ndarray) -> np.ndarray:
        """Compute signed distance field of the CSG combination.

        Args:
            points (np.ndarray): Coordinate points with shape [N, D].

        Returns:
            np.ndarray: SDF values with shape [N, 1] (negative inside, positive outside).
        """
        sdf1 = self.geom1.sdf_func(points)
        sdf2 = self.geom2.sdf_func(points)
        return self._combine_sdf(sdf1, sdf2)

    @property
    def sdf_func(self):
        if not (hasattr(self.geom1, "sdf_func") and hasattr(self.geom2, "sdf_func")):
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute 'sdf_func'"
            )
        return self._sdf_func

    def _combine_sdf(self, sdf1: np.ndarray, sdf2: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _combine_sdf_grads(
        self,
        sdf1: np.ndarray,
        sdf2: np.ndarray,
        g1: np.ndarray,
        g2: np.ndarray,
        tol: np.ndarray,
    ) -> np.ndarray:
        raise NotImplementedError

    def _boundary_masks(
        self, x_arr: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError

    def _shared_normal_dot(self, x_shared: np.ndarray) -> np.ndarray:
        n1 = np.asarray(self.geom1.boundary_normal(x_shared), dtype=np.float64)
        n2 = np.asarray(self.geom2.boundary_normal(x_shared), dtype=np.float64)
        return np.sum(n1 * n2, axis=-1)

    def on_boundary(self, x):
        x_arr = np.atleast_2d(np.asarray(x))
        if x_arr.shape[0] == 0:
            return np.zeros(0, dtype=bool)
        m1, m2 = self._boundary_masks(x_arr)
        return m1 | m2

    def boundary_normal(self, x):
        out_dtype = paddle.get_default_dtype()
        x_arr = np.atleast_2d(np.asarray(x))
        out = np.zeros((x_arr.shape[0], self.ndim), dtype=out_dtype)
        if x_arr.shape[0] == 0:
            return out
        m1, m2 = self._boundary_masks(x_arr)
        if np.any(m1):
            out[m1] = self.geom1.boundary_normal(x_arr[m1])
        if np.any(m2):
            out[m2] = self._geom2_normal_sign * self.geom2.boundary_normal(x_arr[m2])
        return out

    def sdf_derivatives(self, x: np.ndarray, epsilon: float = 1e-4) -> np.ndarray:
        """Compute analytical subgradient of the CSG SDF from operand gradients."""
        if not hasattr(self, "sdf_func"):
            raise NotImplementedError(
                f"{misc.typename(self)}.sdf_func should be implemented "
                "when using 'sdf_derivatives'."
            )
        pts64, out_dtype = self._prepare_sdf_deriv_inputs(x, epsilon)
        if pts64.shape[0] == 0:
            return np.empty((0, self.ndim), dtype=out_dtype)
        s1 = np.asarray(self.geom1.sdf_func(pts64), dtype=np.float64).ravel()
        s2 = np.asarray(self.geom2.sdf_func(pts64), dtype=np.float64).ravel()
        g1 = np.asarray(
            self.geom1.sdf_derivatives(pts64, epsilon=epsilon), dtype=np.float64
        )
        g2 = np.asarray(
            self.geom2.sdf_derivatives(pts64, epsilon=epsilon), dtype=np.float64
        )
        eps64 = float(np.finfo(np.float64).eps)
        scale = np.maximum(np.maximum(np.abs(s1), np.abs(s2)), float(self.diam))
        tol = 16.0 * eps64 * scale
        grads = self._combine_sdf_grads(s1, s2, g1, g2, tol)
        invalid = ~np.isfinite(s1) | ~np.isfinite(s2)
        if np.any(invalid):
            grads = np.array(grads, copy=True)
            grads[invalid] = np.nan
        return grads.astype(out_dtype)

    def _draw_from_operand(
        self,
        draw_fn,
        drawn: int,
        batch: int,
        random: str,
    ) -> Tuple[np.ndarray, int, bool]:
        """Draw next batch from a child geometry handling Halton/Sobol vs Hammersley."""
        if random == "Hammersley":
            total = batch if drawn == 0 else drawn * 2
            pts = _unwrap_points(draw_fn(total, random=random))
            return pts, total, True
        if random in ("Halton", "Sobol") and drawn > 0:
            pts = _unwrap_points(draw_fn(drawn + batch, random=random))[drawn:]
            return pts, drawn + batch, False
        pts = _unwrap_points(draw_fn(batch, random=random))
        return pts, drawn + batch, False

    def random_boundary_points(self, n, random="pseudo"):
        out_dtype = paddle.get_default_dtype()
        if n < 0:
            raise ValueError(f"n must be non-negative, but got {n}.")
        if n == 0:
            sampler.sample(0, 1, random)
            return np.empty((0, self.ndim), dtype=out_dtype)

        # Flatten leaf boundaries and weight candidate counts by exact boundary measure
        # so surface sampling density is uniform regardless of operand size ratios or nesting.
        leaves = _collect_csg_leaves(self)
        measures = [leaf.boundary_measure for leaf in leaves]
        if all(m is not None and np.isfinite(m) and m > 0.0 for m in measures):
            weights = np.asarray(measures, dtype=np.float64)
        else:
            weights = np.ones(len(leaves), dtype=np.float64)
        probs = weights / float(np.sum(weights))

        max_qmc_drawn = max(n * 1024, 200_000)
        x = np.empty(shape=(n, self.ndim), dtype=out_dtype)
        _size, _ntry = 0, 0
        leaf_drawn = [0] * len(leaves)
        hammersley_batch = max(n, 32)

        while _size < n:
            if random == "Hammersley":
                if _ntry > 0:
                    hammersley_batch = min(hammersley_batch * 2, max_qmc_drawn)
                batch = hammersley_batch
                _size = 0
                counts = np.maximum(
                    (probs > 0.0).astype(np.int64),
                    np.round(batch * probs).astype(np.int64),
                )
            else:
                batch = max(n, 32)
                counts = np.random.multinomial(batch, probs)

            accepted_chunks = []
            for idx, (leaf, count) in enumerate(zip(leaves, counts)):
                c = int(count)
                if c == 0:
                    continue
                if random == "Hammersley":
                    pts = _unwrap_points(leaf.random_boundary_points(c, random=random))
                else:
                    pts, leaf_drawn[idx], _ = self._draw_from_operand(
                        leaf.random_boundary_points, leaf_drawn[idx], c, random
                    )
                if len(pts) == 0:
                    continue
                keep = self.on_boundary(pts)
                # Deduplicate coplanar shared boundaries by assigning them to the first owning leaf.
                if idx > 0 and np.any(keep):
                    k_idx = np.flatnonzero(keep)
                    k_pts = pts[k_idx]
                    claimed = np.zeros(len(k_pts), dtype=bool)
                    for prev_leaf in leaves[:idx]:
                        claimed |= prev_leaf.on_boundary(k_pts)
                    keep[k_idx[claimed]] = False
                if np.any(keep):
                    accepted_chunks.append(pts[keep])

            if accepted_chunks:
                points = np.concatenate(accepted_chunks, axis=0)
                points = points[np.random.permutation(len(points))]
                take = min(len(points), n - _size)
                x[_size : _size + take] = points[:take]
                _size += take

            _ntry += 1
            if (
                _ntry >= 1000
                or (random == "Hammersley" and hammersley_batch >= max_qmc_drawn and _size < n)
                or (random in ("Halton", "Sobol") and sum(leaf_drawn) >= max_qmc_drawn)
            ):
                break

        if _size < n:
            raise ValueError(
                f"Sample boundary points failed for {self.__class__.__name__}: "
                "resulting boundary may be empty."
            )
        return x

    def periodic_point(
        self,
        x: Union[Dict[str, np.ndarray], np.ndarray],
        component: int,
    ) -> Union[Dict[str, np.ndarray], np.ndarray]:
        is_dict = isinstance(x, dict)
        if is_dict:
            x_arr = misc.convert_to_array(x, self.dim_keys)
        else:
            x_arr = np.atleast_2d(np.asarray(x))

        m1, m2 = self._boundary_masks(x_arr)
        out_arr = (
            x_arr.copy()
            if np.issubdtype(x_arr.dtype, np.floating)
            else x_arr.astype(paddle.get_default_dtype())
        )

        if np.any(m1):
            sub1 = misc.convert_to_dict(x_arr[m1], self.dim_keys)
            p1 = self.geom1.periodic_point(sub1, component)
            out_arr[m1] = (
                misc.convert_to_array(p1, self.dim_keys)
                if isinstance(p1, dict)
                else p1
            )

        if self._periodic_uses_geom2 and np.any(m2):
            sub2 = misc.convert_to_dict(x_arr[m2], self.dim_keys)
            p2 = self.geom2.periodic_point(sub2, component)
            out_arr[m2] = (
                misc.convert_to_array(p2, self.dim_keys)
                if isinstance(p2, dict)
                else p2
            )

        if is_dict:
            normal = self.boundary_normal(out_arr)
            x_dict = misc.convert_to_dict(out_arr, self.dim_keys)
            n_dict = misc.convert_to_dict(
                normal, [f"normal_{k}" for k in self.dim_keys]
            )
            return {**x_dict, **n_dict}
        return out_arr


class CSGUnion(_CSGBase):
    """Construct an object by CSG Union(except for Mesh)."""

    _geom2_normal_sign = 1.0
    _periodic_uses_geom2 = True

    def __init__(self, geom1, geom2):
        _validate_csg_operands(geom1, geom2)
        bmin = np.minimum(geom1.bbox[0], geom2.bbox[0])
        bmax = np.maximum(geom1.bbox[1], geom2.bbox[1])
        super().__init__(geom1, geom2, (bmin, bmax), np.inf)

    def _combine_sdf(self, sdf1: np.ndarray, sdf2: np.ndarray) -> np.ndarray:
        return np.minimum(sdf1, sdf2)

    def _combine_sdf_grads(self, sdf1, sdf2, g1, g2, tol):
        tie = np.abs(sdf1 - sdf2) <= tol
        return np.where(
            tie[:, None], 0.5 * (g1 + g2), np.where((sdf1 <= sdf2)[:, None], g1, g2)
        )

    def is_inside(self, x):
        x_arr = np.atleast_2d(np.asarray(x))
        if x_arr.shape[0] == 0:
            return np.zeros(0, dtype=bool)
        in1 = np.asarray(self.geom1.is_inside(x_arr), dtype=bool)
        out = in1.copy()
        rem = ~in1
        if np.any(rem):
            out[rem] = np.asarray(self.geom2.is_inside(x_arr[rem]), dtype=bool)
        return out

    def _boundary_masks(self, x_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        on1 = np.asarray(self.geom1.on_boundary(x_arr), dtype=bool)
        on2 = np.asarray(self.geom2.on_boundary(x_arr), dtype=bool)
        m1 = np.zeros(len(x_arr), dtype=bool)
        m2 = np.zeros(len(x_arr), dtype=bool)

        only1 = on1 & ~on2
        if np.any(only1):
            in2 = np.asarray(self.geom2.is_inside(x_arr[only1]), dtype=bool)
            m1[only1] = ~in2

        only2 = on2 & ~on1
        if np.any(only2):
            in1 = np.asarray(self.geom1.is_inside(x_arr[only2]), dtype=bool)
            m2[only2] = ~in1

        both = on1 & on2
        if np.any(both):
            dot = self._shared_normal_dot(x_arr[both])
            # Exclude only opposing coplanar touching seams (dot < -1 + tol);
            # coplanar same-side faces and transversal intersections stay on the boundary.
            m1[both] = dot >= -_COLLINEAR_COS_TOL
        return m1, m2

    def random_points(self, n, random="pseudo"):
        out_dtype = paddle.get_default_dtype()
        if n < 0:
            raise ValueError(f"n must be non-negative, but got {n}.")
        if n == 0:
            sampler.sample(0, self.ndim, random)
            return np.empty((0, self.ndim), dtype=out_dtype)
        bmin = np.asarray(self.bbox[0], dtype=np.float64).ravel()
        bspan = np.asarray(self.bbox[1], dtype=np.float64).ravel() - bmin
        max_qmc_drawn = max(n * 1024, 200_000)
        x = np.empty(shape=(n, self.ndim), dtype=out_dtype)
        _size, _ntry, drawn = 0, 0, 0
        while _size < n:
            if random == "Hammersley":
                batch = n if _ntry == 0 else min(drawn * 2, max_qmc_drawn)
                if _ntry > 0 and batch <= drawn:
                    break
                u = sampler.sample(batch, self.ndim, random).astype(np.float64)
                drawn = batch
                _size = 0
            else:
                if random in ("Halton", "Sobol") and drawn >= max_qmc_drawn:
                    break
                u = sampler.sample(n, self.ndim, random, skip=drawn).astype(np.float64)
                drawn += n
            # Cast before is_inside so returned float32 points satisfy is_inside.
            points = (u * bspan + bmin).astype(out_dtype)
            points = points[self.is_inside(points)]
            take = min(len(points), n - _size)
            if take > 0:
                x[_size : _size + take] = points[:take]
                _size += take
            _ntry += 1
            if _ntry >= 1000:
                break
        if _size < n:
            raise ValueError(
                "Sample interior points failed for CSGUnion; check geometries."
            )
        return x


class CSGDifference(_CSGBase):
    """Construct an object by CSG Difference."""

    _geom2_normal_sign = -1.0
    _periodic_uses_geom2 = False

    def __init__(self, geom1, geom2):
        _validate_csg_operands(geom1, geom2)
        super().__init__(geom1, geom2, geom1.bbox, geom1.diam)

    def _combine_sdf(self, sdf1: np.ndarray, sdf2: np.ndarray) -> np.ndarray:
        return np.maximum(sdf1, -sdf2)

    def _combine_sdf_grads(self, sdf1, sdf2, g1, g2, tol):
        neg_s2 = -sdf2
        neg_g2 = -g2
        tie = np.abs(sdf1 - neg_s2) <= tol
        return np.where(
            tie[:, None],
            0.5 * (g1 + neg_g2),
            np.where((sdf1 >= neg_s2)[:, None], g1, neg_g2),
        )

    def _boundary_masks(self, x_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        on1 = np.asarray(self.geom1.on_boundary(x_arr), dtype=bool)
        on2 = np.asarray(self.geom2.on_boundary(x_arr), dtype=bool)
        m1 = np.zeros(len(x_arr), dtype=bool)
        m2 = np.zeros(len(x_arr), dtype=bool)

        only1 = on1 & ~on2
        if np.any(only1):
            in2 = np.asarray(self.geom2.is_inside(x_arr[only1]), dtype=bool)
            m1[only1] = ~in2

        only2 = on2 & ~on1
        if np.any(only2):
            in1 = np.asarray(self.geom1.is_inside(x_arr[only2]), dtype=bool)
            m2[only2] = in1

        both = on1 & on2
        if np.any(both):
            dot = self._shared_normal_dot(x_arr[both])
            # Excise only coplanar same-side faces (dot > 1 - tol); keep opposing
            # touching faces and transversal boundary corners.
            m1[both] = dot <= _COLLINEAR_COS_TOL
        return m1, m2

    def is_inside(self, x):
        x_arr = np.atleast_2d(np.asarray(x))
        if x_arr.shape[0] == 0:
            return np.zeros(0, dtype=bool)
        in1 = np.asarray(self.geom1.is_inside(x_arr), dtype=bool)
        out = np.zeros(len(x_arr), dtype=bool)
        if not np.any(in1):
            return out
        x1 = x_arr[in1]
        in2 = np.asarray(self.geom2.is_inside(x1), dtype=bool)
        keep = ~in2
        # Include all valid difference-boundary points (cut faces, transversal corners,
        # and opposing touching faces) so closed-set contract `on_boundary => is_inside` holds.
        if np.any(in2):
            keep[in2] = self.on_boundary(x1[in2])
        out[in1] = keep
        return out

    def random_points(self, n, random="pseudo"):
        out_dtype = paddle.get_default_dtype()
        if n < 0:
            raise ValueError(f"n must be non-negative, but got {n}.")
        if n == 0:
            sampler.sample(0, self.ndim, random)
            return np.empty((0, self.ndim), dtype=out_dtype)
        max_qmc_drawn = max(n * 1024, 200_000)
        x = np.empty(shape=(n, self.ndim), dtype=out_dtype)
        _size, _ntry, drawn = 0, 0, 0
        while _size < n:
            if random == "Hammersley" and _ntry > 0 and drawn >= max_qmc_drawn:
                break
            if random in ("Halton", "Sobol") and drawn >= max_qmc_drawn:
                break
            tmp, drawn, reset = self._draw_from_operand(
                self.geom1.random_points, drawn, n, random
            )
            if reset:
                _size = 0
            tmp = tmp[~self.geom2.is_inside(tmp)]
            take = min(len(tmp), n - _size)
            if take > 0:
                x[_size : _size + take] = tmp[:take]
                _size += take
            _ntry += 1
            if _ntry >= 1000:
                break
        if _size < n:
            raise ValueError(
                "Sample interior points failed for CSGDifference: "
                "resulting domain may be empty."
            )
        return x


class CSGIntersection(_CSGBase):
    """Construct an object by CSG Intersection."""

    _geom2_normal_sign = 1.0
    _periodic_uses_geom2 = True

    def __init__(self, geom1, geom2):
        _validate_csg_operands(geom1, geom2)
        bmin = np.maximum(geom1.bbox[0], geom2.bbox[0])
        bmax = np.minimum(geom1.bbox[1], geom2.bbox[1])
        disjoint = bool(np.any(bmin > bmax))
        if disjoint:
            bmax = np.maximum(bmin, bmax)
            diam = 0.0
        else:
            diam = min(geom1.diam, geom2.diam)
        super().__init__(geom1, geom2, (bmin, bmax), diam)
        self._disjoint_bbox = disjoint

    def _combine_sdf(self, sdf1: np.ndarray, sdf2: np.ndarray) -> np.ndarray:
        return np.maximum(sdf1, sdf2)

    def _combine_sdf_grads(self, sdf1, sdf2, g1, g2, tol):
        tie = np.abs(sdf1 - sdf2) <= tol
        return np.where(
            tie[:, None], 0.5 * (g1 + g2), np.where((sdf1 >= sdf2)[:, None], g1, g2)
        )

    def is_inside(self, x):
        x_arr = np.atleast_2d(np.asarray(x))
        if x_arr.shape[0] == 0:
            return np.zeros(0, dtype=bool)
        in1 = np.asarray(self.geom1.is_inside(x_arr), dtype=bool)
        out = np.zeros(len(x_arr), dtype=bool)
        if np.any(in1):
            out[in1] = np.asarray(self.geom2.is_inside(x_arr[in1]), dtype=bool)
        return out

    def _boundary_masks(self, x_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        on1 = np.asarray(self.geom1.on_boundary(x_arr), dtype=bool)
        on2 = np.asarray(self.geom2.on_boundary(x_arr), dtype=bool)
        m1 = np.zeros(len(x_arr), dtype=bool)
        m2 = np.zeros(len(x_arr), dtype=bool)

        only1 = on1 & ~on2
        if np.any(only1):
            in2 = np.asarray(self.geom2.is_inside(x_arr[only1]), dtype=bool)
            m1[only1] = in2

        only2 = on2 & ~on1
        if np.any(only2):
            in1 = np.asarray(self.geom1.is_inside(x_arr[only2]), dtype=bool)
            m2[only2] = in1

        both = on1 & on2
        if np.any(both):
            dot = self._shared_normal_dot(x_arr[both])
            # Keep coplanar same-side faces and transversal corners (owned by geom1);
            # exclude opposing touching interfaces with zero volume.
            m1[both] = dot >= -_COLLINEAR_COS_TOL
        return m1, m2

    def random_points(self, n, random="pseudo"):
        out_dtype = paddle.get_default_dtype()
        if n < 0:
            raise ValueError(f"n must be non-negative, but got {n}.")
        if n == 0:
            sampler.sample(0, self.ndim, random)
            return np.empty((0, self.ndim), dtype=out_dtype)
        if self._disjoint_bbox:
            raise ValueError(
                "Sample interior points failed for CSGIntersection: "
                "bounding boxes are disjoint."
            )

        # Sample from the tightest bounding box to minimize rejection iterations
        # while keeping the exact uniform conditional distribution.
        vol_inter = _bbox_volume_f64(self.bbox)
        vol1 = _bbox_volume_f64(self.geom1.bbox)
        vol2 = _bbox_volume_f64(self.geom2.bbox)
        use_bbox = vol_inter > 0.0 and vol_inter < min(vol1, vol2)
        bmin = np.asarray(self.bbox[0], dtype=np.float64).ravel()
        bspan = np.asarray(self.bbox[1], dtype=np.float64).ravel() - bmin
        smaller, other = (
            (self.geom1, self.geom2) if vol1 <= vol2 else (self.geom2, self.geom1)
        )

        max_qmc_drawn = max(n * 1024, 200_000)
        x = np.empty(shape=(n, self.ndim), dtype=out_dtype)
        _size, _ntry, drawn = 0, 0, 0
        while _size < n:
            if random == "Hammersley" and _ntry > 0 and drawn >= max_qmc_drawn:
                break
            if random in ("Halton", "Sobol") and drawn >= max_qmc_drawn:
                break
            if use_bbox:
                if random == "Hammersley":
                    batch = n if _ntry == 0 else min(drawn * 2, max_qmc_drawn)
                    u = sampler.sample(batch, self.ndim, random).astype(np.float64)
                    drawn = batch
                    _size = 0
                else:
                    u = sampler.sample(n, self.ndim, random, skip=drawn).astype(
                        np.float64
                    )
                    drawn += n
                points = (u * bspan + bmin).astype(out_dtype)
                points = points[self.is_inside(points)]
            else:
                points, drawn, reset = self._draw_from_operand(
                    smaller.random_points, drawn, n, random
                )
                if reset:
                    _size = 0
                points = points[other.is_inside(points)]
            take = min(len(points), n - _size)
            if take > 0:
                x[_size : _size + take] = points[:take]
                _size += take
            _ntry += 1
            if _ntry >= 1000:
                break
        if _size < n:
            raise ValueError(
                "Sample interior points failed for CSGIntersection: "
                "resulting domain may be empty."
            )
        return x
