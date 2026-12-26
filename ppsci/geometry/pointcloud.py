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

from __future__ import annotations

from typing import Dict
from typing import Optional
from typing import Tuple

import numpy as np
from scipy.spatial import cKDTree

from ppsci.geometry import geometry
from ppsci.utils import misc


class PointCloud(geometry.Geometry):
    """Class for point cloud geometry, i.e. a set of points from given file or array.

    Args:
        interior (Dict[str, np.ndarray]): Filepath or dict data, which store interior points of a point cloud, such as {"x": np.ndarray, "y": np.ndarray}.
        coord_keys (Tuple[str, ...]): Tuple of coordinate keys, such as ("x", "y").
        boundary (Dict[str, np.ndarray]): Boundary points of a point cloud. Defaults to None.
        boundary_normal (Dict[str, np.ndarray]): Boundary normal points of a point cloud. Defaults to None.

    Examples:
        >>> import ppsci
        >>> import numpy as np
        >>> interior_points = {"x": np.linspace(-1, 1, dtype="float32").reshape((-1, 1))}
        >>> geom = ppsci.geometry.PointCloud(interior_points, ("x",))
    """

    def __init__(
        self,
        interior: Dict[str, np.ndarray],
        coord_keys: Tuple[str, ...],
        boundary: Optional[Dict[str, np.ndarray]] = None,
        boundary_normal: Optional[Dict[str, np.ndarray]] = None,
    ):
        if len(coord_keys) == 0:
            raise ValueError("coord_keys must not be empty.")
        # Interior points
        self.interior = misc.convert_to_array(interior, coord_keys)
        if self.interior.shape[0] == 0:
            raise ValueError("interior points must not be empty.")
        self.len = self.interior.shape[0]

        # Boundary points
        self.boundary = boundary
        if self.boundary is not None:
            self.boundary = misc.convert_to_array(self.boundary, coord_keys)

        # Boundary normal points
        self.normal = boundary_normal
        if self.normal is not None:
            if self.boundary is None:
                raise ValueError(
                    "boundary must be provided when boundary_normal is specified."
                )
            suffix_keys = tuple(f"{key}_normal" for key in coord_keys)
            prefix_keys = tuple(f"normal_{key}" for key in coord_keys)
            if all(k in self.normal for k in suffix_keys):
                normal_keys = suffix_keys
            elif all(k in self.normal for k in prefix_keys):
                normal_keys = prefix_keys
            else:
                normal_keys = suffix_keys
            self.normal = misc.convert_to_array(self.normal, normal_keys)
            if list(self.normal.shape) != list(self.boundary.shape):
                raise ValueError(
                    f"boundary's shape({self.boundary.shape}) must equal "
                    f"to normal's shape({self.normal.shape})"
                )

        self.input_keys = coord_keys
        self._interior_tree: Optional[cKDTree] = None
        self._boundary_tree: Optional[cKDTree] = None
        bbox = self._compute_bbox()
        super().__init__(len(coord_keys), bbox, np.inf)

    def _compute_bbox(self) -> Tuple[np.ndarray, np.ndarray]:
        bmin = np.amin(self.interior, axis=0)
        bmax = np.amax(self.interior, axis=0)
        if self.boundary is not None and self.boundary.shape[0] > 0:
            bmin = np.minimum(bmin, np.amin(self.boundary, axis=0))
            bmax = np.maximum(bmax, np.amax(self.boundary, axis=0))
        return (bmin, bmax)

    def _invalidate_trees(self) -> None:
        self._interior_tree = None
        self._boundary_tree = None

    def _get_ref_and_tree(self, kind: str) -> Tuple[np.ndarray, cKDTree]:
        if kind == "interior":
            if self._interior_tree is None:
                self._interior_tree = cKDTree(
                    np.asarray(self.interior, dtype=np.float64)
                )
            return self.interior, self._interior_tree
        if self._boundary_tree is None:
            self._boundary_tree = cKDTree(np.asarray(self.boundary, dtype=np.float64))
        return self.boundary, self._boundary_tree

    def _match_points(
        self, x: np.ndarray, kind: str, atol: float = 1e-6
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Find exact nearest matches within `atol` using a cached Chebyshev KD-tree."""
        raw = np.asarray(x)
        if raw.size == 0:
            return np.zeros(0, dtype=bool), np.full(0, -1, dtype=np.int64)
        x_arr = np.atleast_2d(raw)
        n = x_arr.shape[0]
        ref, tree = self._get_ref_and_tree(kind)
        if ref.shape[0] == 0:
            return np.zeros(n, dtype=bool), np.full(n, -1, dtype=np.int64)

        finite = np.all(np.isfinite(x_arr), axis=1)
        matched = np.zeros(n, dtype=bool)
        indices = np.full(n, -1, dtype=np.int64)
        if not np.any(finite):
            return matched, indices

        f_idx = np.flatnonzero(finite)
        x_f64 = np.asarray(x_arr[f_idx], dtype=np.float64)
        # Small relative pad prevents float64 rounding from missing borderline exact hits;
        # the final `np.isclose` check preserves exact equality with elementwise comparison.
        _, nn_idx = tree.query(
            x_f64, k=1, p=np.inf, distance_upper_bound=atol * (1.0 + 1e-7)
        )
        valid = nn_idx < ref.shape[0]
        if np.any(valid):
            v_pos = np.flatnonzero(valid)
            cand_idx = nn_idx[v_pos]
            ok = np.isclose(
                x_arr[f_idx[v_pos]] - ref[cand_idx], 0, atol=atol
            ).all(axis=1)
            hit_pos = f_idx[v_pos[ok]]
            matched[hit_pos] = True
            indices[hit_pos] = cand_idx[ok]
        return matched, indices

    @property
    def dim_keys(self):
        return self.input_keys

    def is_inside(self, x):
        # NOTE: point on boundary is included
        inside, _ = self._match_points(x, "interior")
        if self.boundary is not None and self.boundary.shape[0] > 0:
            on_bnd, _ = self._match_points(x, "boundary")
            return inside | on_bnd
        return inside

    def on_boundary(self, x):
        if self.boundary is None:
            raise ValueError(
                "self.boundary must be initialized when call 'on_boundary' function"
            )
        on_bnd, _ = self._match_points(x, "boundary")
        return on_bnd

    def boundary_normal(self, x: np.ndarray) -> np.ndarray:
        if self.boundary is None or self.normal is None:
            raise ValueError(
                "Both self.boundary and self.normal must be initialized "
                "when calling 'boundary_normal'."
            )
        raw = np.asarray(x)
        if raw.size == 0:
            return np.empty((0, self.ndim), dtype=self.normal.dtype)
        x_arr = np.atleast_2d(raw)
        out = np.zeros((x_arr.shape[0], self.ndim), dtype=self.normal.dtype)
        on_bnd, idx = self._match_points(x_arr, "boundary")
        if np.any(on_bnd):
            out[on_bnd] = self.normal[idx[on_bnd]]
        return out

    def translate(self, translation: np.ndarray) -> "PointCloud":
        """
        Translate the geometry by the given offset.

        Args:
            translation (np.ndarray): Translation offset with length equal to ndim.

        Returns:
            PointCloud: Translated point cloud.

        Examples:
            >>> import ppsci
            >>> import numpy as np
            >>> interior_points = {"x": np.linspace(0, 2, 5, dtype="float32").reshape((-1, 1))}
            >>> geom = ppsci.geometry.PointCloud(interior_points, ("x",))
            >>> translation = np.array([1.0])
            >>> print(geom.translate(translation).interior)
            [[1. ]
             [1.5]
             [2. ]
             [2.5]
             [3. ]]
            >>> interior_points_2d = {"x": np.linspace(0, 2, 5, dtype="float32").reshape((-1, 1)),
            ...                       "y": np.linspace(0, 2, 5, dtype="float32").reshape((-1, 1))}
            >>> geom_2d = ppsci.geometry.PointCloud(interior_points_2d, ("x", "y"))
            >>> translation_2d = np.array([1.0, 3.0])
            >>> print(geom_2d.translate(translation_2d).interior)
            [[1.  3. ]
             [1.5 3.5]
             [2.  4. ]
             [2.5 4.5]
             [3.  5. ]]
        """
        offset = np.asarray(translation, dtype=np.float64).ravel()
        if offset.shape != (self.ndim,) or not np.all(np.isfinite(offset)):
            raise ValueError(
                f"translation must be finite with shape ({self.ndim},), "
                f"but got {np.asarray(translation).shape}."
            )
        self.interior += offset.astype(self.interior.dtype)
        if self.boundary is not None:
            self.boundary += offset.astype(self.boundary.dtype)
        self.bbox = self._compute_bbox()
        self._invalidate_trees()
        return self

    def scale(self, scale: np.ndarray) -> "PointCloud":
        """
        Scale the geometry by the given factor.

        Args:
            scale (np.ndarray): Non-zero finite scale factor with length equal to ndim.

        Returns:
            PointCloud: Scaled point cloud.

        Examples:
            >>> import ppsci
            >>> import numpy as np
            >>> interior_points = {"x": np.linspace(0, 2, 5, dtype="float32").reshape((-1, 1))}
            >>> geom = ppsci.geometry.PointCloud(interior_points, ("x",))
            >>> scale = np.array([2.0])
            >>> print(geom.scale(scale).interior)
            [[0.]
             [1.]
             [2.]
             [3.]
             [4.]]
            >>> interior_points_2d = {"x": np.linspace(0, 2, 5, dtype="float32").reshape((-1, 1)),
            ...                       "y": np.linspace(0, 2, 5, dtype="float32").reshape((-1, 1))}
            >>> geom_2d = ppsci.geometry.PointCloud(interior_points_2d, ("x", "y"))
            >>> scale_2d = np.array([2.0, 0.5])
            >>> print(geom_2d.scale(scale_2d).interior)
            [[0.   0.  ]
             [1.   0.25]
             [2.   0.5 ]
             [3.   0.75]
             [4.   1.  ]]
        """
        factors = np.asarray(scale, dtype=np.float64).ravel()
        if (
            factors.shape != (self.ndim,)
            or not np.all(np.isfinite(factors))
            or np.any(factors == 0.0)
        ):
            raise ValueError(
                f"scale must be finite and non-zero with shape ({self.ndim},), "
                f"but got {scale!r}."
            )
        self.interior *= factors.astype(self.interior.dtype)
        if self.boundary is not None:
            self.boundary *= factors.astype(self.boundary.dtype)
        if self.normal is not None:
            # Normals transform by the inverse-transpose of the linear map: n' = normalize(n / s).
            n_f64 = self.normal.astype(np.float64) / factors
            norms = np.linalg.norm(n_f64, axis=-1, keepdims=True)
            nonzero = norms > 0.0
            n_f64 = np.divide(n_f64, norms, out=np.zeros_like(n_f64), where=nonzero)
            self.normal = n_f64.astype(self.normal.dtype)
        self.bbox = self._compute_bbox()
        self.diam = float(
            np.linalg.norm(
                self.bbox[1].astype(np.float64) - self.bbox[0].astype(np.float64)
            )
        )
        self._invalidate_trees()
        return self

    def uniform_boundary_points(self, n: int):
        """Compute the equi-spaced points on the boundary."""
        raise NotImplementedError(
            "PointCloud do not have 'uniform_boundary_points' method"
        )

    def random_boundary_points(self, n: int, random: str = "pseudo") -> np.ndarray:
        """Randomly sample points on the boundary.

        Args:
            n (int): Number of sample points.
            random (str): Random method. Defaults to "pseudo".

        Returns:
            np.ndarray: Randomly sampled points on the boundary.The shape of the returned array is (n, ndim).

        Examples:
            >>> import ppsci
            >>> import numpy as np
            >>> np.random.seed(0)
            >>> interior_points = {"x": np.linspace(0, 2, 5, dtype="float32").reshape((-1, 1))}
            >>> boundary_points = {"x": np.array([0.0, 2.0], dtype="float32").reshape((-1, 1))}
            >>> geom = ppsci.geometry.PointCloud(interior_points, ("x",), boundary_points)
            >>> print(geom.random_boundary_points(1))
            [[2.]]
        """
        if self.boundary is None:
            raise ValueError(
                "boundary points can't be empty when calling "
                "'random_boundary_points' method."
            )
        if n > len(self.boundary):
            raise ValueError(
                f"number of sample points({n}) "
                f"can't be more than that in boundary({len(self.boundary)})."
            )
        return self.boundary[
            np.random.choice(len(self.boundary), size=n, replace=False)
        ]

    def random_points(self, n: int, random: str = "pseudo") -> np.ndarray:
        """Randomly sample points in the geometry.

        Args:
            n (int): Number of sample points.
            random (str): Random method. Defaults to "pseudo".

        Returns:
            np.ndarray: Randomly sampled points in the geometry.The shape of the returned array is (n, ndim).

        Examples:
            >>> import ppsci
            >>> import numpy as np
            >>> np.random.seed(0)
            >>> interior_points = {"x": np.linspace(0, 2, 5, dtype="float32").reshape((-1, 1))}
            >>> geom = ppsci.geometry.PointCloud(interior_points, ("x",))
            >>> print(geom.random_points(2))
            [[1.]
             [0.]]
        """
        if n > len(self.interior):
            raise ValueError(
                f"number of sample points({n}) "
                f"can't be more than that in points({len(self.interior)})."
            )
        return self.interior[
            np.random.choice(len(self.interior), size=n, replace=False)
        ]

    def uniform_points(self, n: int, boundary: bool = True) -> np.ndarray:
        """Compute the equi-spaced points in the geometry.

        Args:
            n (int): Number of sample points.
            boundary (bool): Whether to include boundary points. Defaults to True.

        Returns:
            np.ndarray: Equi-spaced points in the geometry.The shape of the returned array is (n, ndim).

        Examples:
            >>> import ppsci
            >>> import numpy as np
            >>> interior_points = {"x": np.linspace(0, 2, 5, dtype="float32").reshape((-1, 1))}
            >>> geom = ppsci.geometry.PointCloud(interior_points, ("x",))
            >>> print(geom.uniform_points(2))
            [[0. ]
             [0.5]]
        """
        if n < 0:
            raise ValueError(f"n must be non-negative, but got {n}.")
        if n > len(self.interior):
            raise ValueError(
                f"number of sample points({n}) "
                f"can't be more than that in points({len(self.interior)})."
            )
        return self.interior[:n].copy()

    def union(self, other):
        raise NotImplementedError(
            "Union operation for PointCloud is not supported yet."
        )

    def __or__(self, other):
        raise NotImplementedError(
            "Union operation for PointCloud is not supported yet."
        )

    def difference(self, other):
        raise NotImplementedError(
            "Subtraction operation for PointCloud is not supported yet."
        )

    def __sub__(self, other):
        raise NotImplementedError(
            "Subtraction operation for PointCloud is not supported yet."
        )

    def intersection(self, other):
        raise NotImplementedError(
            "Intersection operation for PointCloud is not supported yet."
        )

    def __and__(self, other):
        raise NotImplementedError(
            "Intersection operation for PointCloud is not supported yet."
        )

    def __str__(self) -> str:
        """Return the name of class."""
        return ", ".join(
            [
                self.__class__.__name__,
                f"num_points = {len(self.interior)}",
                f"ndim = {self.ndim}",
                f"bbox = {self.bbox}",
                f"dim_keys = {self.dim_keys}",
            ]
        )
