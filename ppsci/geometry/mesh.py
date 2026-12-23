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

import inspect
from typing import TYPE_CHECKING
from typing import Callable
from typing import Dict
from typing import NamedTuple
from typing import Optional
from typing import Tuple
from typing import Union

import numpy as np
import paddle
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from typing_extensions import Literal

from ppsci.geometry import geometry
from ppsci.geometry import sampler
from ppsci.geometry import sdf as sdf_module
from ppsci.utils import checker
from ppsci.utils import logger
from ppsci.utils import misc

if TYPE_CHECKING:
    import pymesh


class Mesh(geometry.Geometry):
    """Class for mesh geometry.

    Args:
        mesh (Union[str, Mesh]): Mesh file path or mesh object, such as "/path/to/mesh.stl".
        crease_angle (float, optional): Dihedral angle threshold in degrees for smooth
            corner-normal interpolation across shared manifold edges. Set to 0.0 to
            use flat per-face normals. Defaults to 30.0.

    Examples:
        >>> import ppsci
        >>> geom = ppsci.geometry.Mesh("/path/to/mesh.stl")  # doctest: +SKIP
    """

    _is_mesh = True

    def __init__(
        self,
        mesh: Union["pymesh.Mesh", str],
        crease_angle: float = 30.0,
        _corner_normals: Optional[np.ndarray] = None,
        _face_normals: Optional[np.ndarray] = None,
    ):
        if crease_angle < 0.0 or not np.isfinite(crease_angle):
            raise ValueError(
                f"arg `crease_angle` must be a finite non-negative number, "
                f"but got {crease_angle}"
            )
        # check if pymesh is installed when using Mesh Class
        if not checker.is_installed("pymesh"):
            raise ImportError(
                "Could not import pymesh python package."
                "Please install it as https://pymesh.readthedocs.io/en/latest/installation.html."
            )
        import pymesh

        if isinstance(mesh, str):
            self.py_mesh = pymesh.meshio.load_mesh(mesh)
        elif isinstance(mesh, pymesh.Mesh):
            self.py_mesh = mesh
        else:
            raise ValueError("arg `mesh` should be path string or `pymesh.Mesh`")

        self.crease_angle = float(crease_angle)
        self.init_mesh(
            _corner_normals=_corner_normals,
            _face_normals=_face_normals,
        )

    @classmethod
    def from_pymesh(cls, mesh: "pymesh.Mesh", crease_angle: float = 30.0) -> "Mesh":
        """Instantiate Mesh object with given PyMesh object.

        Args:
            mesh (pymesh.Mesh): PyMesh object.
            crease_angle (float, optional): Dihedral angle threshold in degrees for
                smooth corner normals. Defaults to 30.0.

        Returns:
            Mesh: Instantiated ppsci.geometry.Mesh object.

        Examples:
            >>> import ppsci
            >>> import pymesh  # doctest: +SKIP
            >>> import numpy as np  # doctest: +SKIP
            >>> box = pymesh.generate_box_mesh(np.array([0, 0, 0]), np.array([1, 1, 1]))  # doctest: +SKIP
            >>> mesh = ppsci.geometry.Mesh.from_pymesh(box)  # doctest: +SKIP
            >>> print(mesh.vertices)  # doctest: +SKIP
            [[0. 0. 0.]
             [1. 0. 0.]
             [1. 1. 0.]
             [0. 1. 0.]
             [0. 0. 1.]
             [1. 0. 1.]
             [1. 1. 1.]
             [0. 1. 1.]]
        """
        # check if pymesh is installed when using Mesh Class
        if not checker.is_installed("pymesh"):
            raise ImportError(
                "Could not import pymesh python package."
                "Please install it as https://pymesh.readthedocs.io/en/latest/installation.html."
            )
        import pymesh

        if isinstance(mesh, pymesh.Mesh):
            return cls(mesh, crease_angle=crease_angle)
        else:
            raise ValueError(
                f"arg `mesh` should be type of `pymesh.Mesh`, but got {type(mesh)}"
            )

    def init_mesh(
        self,
        _corner_normals: Optional[np.ndarray] = None,
        _face_normals: Optional[np.ndarray] = None,
    ):
        """Initialize necessary variables for mesh."""
        self.vertices = self.py_mesh.vertices
        self.faces = self.py_mesh.faces
        if self.faces.shape[0] == 0 or self.vertices.shape[0] == 0:
            raise ValueError(
                "Cannot initialize Mesh from an empty mesh with zero vertices or faces."
            )
        self.vectors = self.vertices[self.faces]
        if _face_normals is not None:
            self.face_normal = np.asarray(_face_normals, dtype=np.float64)
        else:
            self.face_normal = _compute_face_normals(self.vectors)
        if _corner_normals is not None:
            self._corner_normals = np.asarray(_corner_normals, dtype=np.float64)
        else:
            self._corner_normals = _compute_corner_normals(
                self.vertices, self.faces, self.face_normal, self.crease_angle
            )
        self._bvh = None
        self._igl_pseudonormals = None
        self._bvh_sign_cache = None
        self._voxel_prefilter = None
        self._voxel_prefilter_checked = False
        self._use_fast_sdf = True
        self._pysdf = None

        super().__init__(
            self.vertices.shape[-1],
            (np.amin(self.vertices, axis=0), np.amax(self.vertices, axis=0)),
            np.inf,
        )
        self.v0 = self.vectors[:, 0]
        self.v1 = self.vectors[:, 1]
        self.v2 = self.vectors[:, 2]
        self.num_vertices = self.py_mesh.num_vertices
        self.num_faces = self.py_mesh.num_faces
        self._triangle_areas = np.asarray(
            area_of_triangles(self.v0, self.v1, self.v2), dtype=np.float64
        )
        self.bounds = (
            (float(np.min(self.vectors[:, :, 0])), float(np.max(self.vectors[:, :, 0]))),
            (float(np.min(self.vectors[:, :, 1])), float(np.max(self.vectors[:, :, 1]))),
            (float(np.min(self.vectors[:, :, 2])), float(np.max(self.vectors[:, :, 2]))),
        )

    @property
    def pysdf(self):
        if self._pysdf is None:
            if not checker.is_installed("pysdf"):
                raise ImportError(
                    "Could not import pysdf python package. "
                    "Please install pysdf with `pip install pysdf`."
                )
            import pysdf

            self._pysdf = pysdf.SDF(self.vertices, self.faces)
        return self._pysdf

    @property
    def area(self) -> float:
        return float(self._triangle_areas.sum())

    @property
    def boundary_measure(self) -> float:
        return self.area

    def _get_igl_pseudonormals(
        self, pymesh
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self._igl_pseudonormals is None:
            fn = np.asarray(
                pymesh.face_normals(self.py_mesh.vertices, self.py_mesh.faces),
                dtype=np.float64,
            )
            vn = np.asarray(
                pymesh.vertex_normals(self.py_mesh.vertices, self.py_mesh.faces, fn),
                dtype=np.float64,
            )
            en, _, emap = pymesh.edge_normals(
                self.py_mesh.vertices, self.py_mesh.faces, fn
            )
            self._igl_pseudonormals = (
                fn,
                vn,
                np.asarray(en, dtype=np.float64),
                np.asarray(emap, dtype=np.int64).ravel(),
            )
        return self._igl_pseudonormals

    def _query_sdf_f64(
        self, points: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        import pymesh

        pts = np.ascontiguousarray(np.atleast_2d(np.asarray(points, dtype=np.float64)))
        if pts.ndim != 2 or pts.shape[1] != self.py_mesh.dim:
            raise ValueError(
                f"arg `points` must have shape [N, {self.py_mesh.dim}], "
                f"but got {pts.shape}"
            )
        num_points = pts.shape[0]
        if num_points == 0:
            return (
                np.empty((0,), dtype=np.float64),
                np.empty((0,), dtype=np.int64),
                np.empty((0, self.py_mesh.dim), dtype=np.float64),
                np.empty((0, self.py_mesh.dim), dtype=np.float64),
            )

        if self._bvh is None:
            bvh = pymesh.BVH("igl", self.py_mesh.dim)
            bvh.load_mesh(self.py_mesh)
            self._bvh = bvh

        if self._use_fast_sdf:
            try:
                pseudonormals = self._get_igl_pseudonormals(pymesh)
                if self._bvh_sign_cache is None:
                    self._bvh_sign_cache = _prepare_bvh_sign_cache(self.vectors)
                sq_dists, face_idx, closest = self._bvh.lookup(pts)
                sq_dists = np.asarray(sq_dists, dtype=np.float64).reshape(num_points)
                face_idx = np.asarray(face_idx, dtype=np.int64).reshape(num_points)
                closest = np.asarray(closest, dtype=np.float64).reshape(num_points, 3)
                sdf, closest_normal = _signed_distance_from_lookup_f64(
                    pts,
                    sq_dists,
                    face_idx,
                    closest,
                    self.vectors,
                    self.faces,
                    *pseudonormals,
                    cache=self._bvh_sign_cache,
                )
                return sdf, face_idx, closest, closest_normal
            except (RuntimeError, AttributeError) as exc:
                self._use_fast_sdf = False
                logger.warning(
                    f"Fast parallel SDF lookup failed ({exc}); falling back to "
                    "single-threaded signed_distance_to_mesh."
                )

        sdf, face_idx, closest, closest_normal = pymesh.signed_distance_to_mesh(
            self.py_mesh, pts, bvh=self._bvh
        )
        return (
            np.asarray(sdf, dtype=np.float64).reshape(num_points),
            np.asarray(face_idx, dtype=np.int64).reshape(num_points),
            np.asarray(closest, dtype=np.float64).reshape(num_points, 3),
            np.asarray(closest_normal, dtype=np.float64).reshape(num_points, 3),
        )

    def _sdf_grad_from_query(
        self,
        pts_f64: np.ndarray,
        sdf: np.ndarray,
        face_idx: np.ndarray,
        closest: np.ndarray,
        closest_normal: np.ndarray,
    ) -> np.ndarray:
        diff = pts_f64 - closest
        dist = np.linalg.norm(diff, axis=-1)
        eps = np.finfo(np.float64).eps
        coord_scale = np.maximum(
            np.max(np.abs(pts_f64), axis=-1),
            np.max(np.abs(closest), axis=-1),
        )
        scale = np.maximum(coord_scale, float(self.diam))
        near = dist <= 16.0 * eps * scale
        sign = np.where(sdf < 0.0, -1.0, 1.0)
        safe_dist = np.where(near, 1.0, dist)
        far_grad = (sign[:, None] * diff) / safe_dist[:, None]
        near_grad = _safe_normalize(
            closest_normal, fallback=self.face_normal[face_idx]
        )
        grad = np.where(near[:, None], near_grad, far_grad)
        return grad.astype(paddle.get_default_dtype())

    def sdf_func(self, points: np.ndarray) -> np.ndarray:
        """Compute signed distance field.

        Args:
            points (np.ndarray): The coordinate points used to calculate the SDF value,
                the shape is [N, 3]

        Returns:
            np.ndarray: SDF values of input points without squared, the shape is [N, 1].

        NOTE: This function usually returns ndarray with negative values, because
        according to the definition of SDF, the SDF value of the coordinate point inside
        the object(interior points) is negative, the outside is positive, and the edge
        is 0. Therefore, when used for weighting, a negative sign is often added before
        the result of this function.
        """
        sdf, _, _, _ = self._query_sdf_f64(points)
        return sdf[..., np.newaxis].astype(paddle.get_default_dtype())

    def sdf_derivatives(self, x: np.ndarray, epsilon: float = 1e-4) -> np.ndarray:
        """Compute exact outward unit gradient of the signed distance field.

        Args:
            x (np.ndarray): Query points of shape [N, 3].
            epsilon (float, optional): Kept for compatibility with
                `Geometry.sdf_derivatives`; ignored because exact analytical
                gradients are computed from closest-point queries. Defaults to 1e-4.

        Returns:
            np.ndarray: Outward unit SDF gradient of shape [N, 3].
        """
        pts_f64 = np.atleast_2d(np.asarray(x, dtype=np.float64))
        sdf, face_idx, closest, closest_normal = self._query_sdf_f64(pts_f64)
        return self._sdf_grad_from_query(pts_f64, sdf, face_idx, closest, closest_normal)

    def is_inside(self, x):
        # NOTE: point on boundary is included; uses the same float64 libigl SDF as
        # sdf_func and on_boundary for full consistency across scales.
        x_arr = _validate_points_3d(x, arg_name="x")
        if x_arr.shape[0] == 0:
            return np.zeros(0, dtype=bool)
        tol = _boundary_tol(x_arr, self.diam)
        sdf, _, _, _ = self._query_sdf_f64(x_arr)
        return (sdf <= tol).ravel()

    def on_boundary(self, x):
        x_arr = _validate_points_3d(x, arg_name="x")
        if x_arr.shape[0] == 0:
            return np.zeros(0, dtype=bool)
        tol = _boundary_tol(x_arr, self.diam)
        sdf, _, _, _ = self._query_sdf_f64(x_arr)
        return (np.abs(sdf) <= tol).ravel()

    def boundary_normal(self, x: np.ndarray) -> np.ndarray:
        out_dtype = paddle.get_default_dtype()
        x_arr = _validate_points_3d(x, arg_name="x")
        if x_arr.shape[0] == 0:
            return np.empty((0, 3), dtype=out_dtype)
        pts_f64 = np.asarray(x_arr, dtype=np.float64)
        sdf, face_idx, closest, closest_normal = self._query_sdf_f64(pts_f64)
        on_bnd = np.abs(sdf) <= _boundary_tol(x_arr, self.diam)
        grad = self._sdf_grad_from_query(pts_f64, sdf, face_idx, closest, closest_normal)
        return np.where(on_bnd[:, None], grad, 0.0).astype(out_dtype)

    def translate(self, translation: np.ndarray, relative: bool = True) -> "Mesh":
        """Translate by given offsets.

        NOTE: This API generate a completely new Mesh object with translated geometry,
        without modifying original Mesh object inplace.

        Args:
            translation (np.ndarray): Translation offsets, numpy array of shape (3,):
                [offset_x, offset_y, offset_z].
            relative (bool, optional): Whether translate relatively. Defaults to True.

        Returns:
            Mesh: Translated Mesh object.

        Examples:
            >>> import ppsci
            >>> import pymesh  # doctest: +SKIP
            >>> import numpy as np
            >>> box = pymesh.generate_box_mesh(np.array([0, 0, 0]), np.array([1, 1, 1]))  # doctest: +SKIP
            >>> mesh = ppsci.geometry.Mesh(box)  # doctest: +SKIP
            >>> print(mesh.vertices)  # doctest: +SKIP
            [[0. 0. 0.]
             [1. 0. 0.]
             [1. 1. 0.]
             [0. 1. 0.]
             [0. 0. 1.]
             [1. 0. 1.]
             [1. 1. 1.]
             [0. 1. 1.]]
            >>> print(mesh.translate((-0.5, 0, 0.5), False).vertices) # the center is moved to the translation vector.  # doctest: +SKIP
            [[-1.  -0.5  0. ]
             [ 0.  -0.5  0. ]
             [ 0.   0.5  0. ]
             [-1.   0.5  0. ]
             [-1.  -0.5  1. ]
             [ 0.  -0.5  1. ]
             [ 0.   0.5  1. ]
             [-1.   0.5  1. ]]
            >>> print(mesh.translate((-0.5, 0, 0.5), True).vertices) # the translation vector is directly added to the geometry coordinates  # doctest: +SKIP
            [[-0.5  0.   0.5]
             [ 0.5  0.   0.5]
             [ 0.5  1.   0.5]
             [-0.5  1.   0.5]
             [-0.5  0.   1.5]
             [ 0.5  0.   1.5]
             [ 0.5  1.   1.5]
             [-0.5  1.   1.5]]
        """
        import pymesh

        offset = np.asarray(translation, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(offset)):
            raise ValueError(
                f"arg `translation` must contain finite values, but got {translation}"
            )
        vertices = np.asarray(self.vertices, dtype=np.float64)
        if relative:
            new_vertices = vertices + offset
        else:
            new_vertices = vertices + (offset - vertices.mean(axis=0))

        translated_mesh = pymesh.form_mesh(new_vertices, np.array(self.faces, copy=True))
        return Mesh(
            translated_mesh,
            crease_angle=self.crease_angle,
            _corner_normals=self._corner_normals.copy(),
            _face_normals=self.face_normal.copy(),
        )

    def scale(
        self,
        scale: Union[float, Tuple[float, float, float], np.ndarray],
        center: Tuple[float, float, float] = (0, 0, 0),
    ) -> "Mesh":
        """Scale by given scale coefficient and center coordinate.

        NOTE: This API generate a completely new Mesh object with scaled geometry,
        without modifying original Mesh object inplace.

        Args:
            scale (Union[float, Tuple[float, float, float], np.ndarray]): Scalar or
                3-axis scale coefficient. Every axis must be finite and non-zero.
            center (Tuple[float,float,float], optional): Center coordinate, [x, y, z].
                Defaults to (0, 0, 0).

        Returns:
            Mesh: Scaled Mesh object.

        Examples:
            >>> import ppsci
            >>> import pymesh  # doctest: +SKIP
            >>> import numpy as np
            >>> box = pymesh.generate_box_mesh(np.array([0, 0, 0]), np.array([1, 1, 1]))  # doctest: +SKIP
            >>> mesh = ppsci.geometry.Mesh(box)  # doctest: +SKIP
            >>> print(mesh.vertices)  # doctest: +SKIP
            [[0. 0. 0.]
             [1. 0. 0.]
             [1. 1. 0.]
             [0. 1. 0.]
             [0. 0. 1.]
             [1. 0. 1.]
             [1. 1. 1.]
             [0. 1. 1.]]
            >>> mesh = mesh.scale(2, (0.25, 0.5, 0.75))  # doctest: +SKIP
            >>> print(mesh.vertices)  # doctest: +SKIP
            [[-0.25 -0.5  -0.75]
             [ 1.75 -0.5  -0.75]
             [ 1.75  1.5  -0.75]
             [-0.25  1.5  -0.75]
             [-0.25 -0.5   1.25]
             [ 1.75 -0.5   1.25]
             [ 1.75  1.5   1.25]
             [-0.25  1.5   1.25]]
        """
        import pymesh

        scale_arr, center_arr = _validate_scale_and_center(scale, center)
        vertices = np.asarray(self.vertices, dtype=np.float64)
        new_vertices = center_arr + (vertices - center_arr) * scale_arr
        new_faces = np.array(self.faces, copy=True)
        scaled_corner_normals = _safe_normalize(self._corner_normals / scale_arr)
        if int(np.count_nonzero(scale_arr < 0.0)) % 2 == 1:
            new_faces = new_faces[:, [0, 2, 1]]
            scaled_corner_normals = scaled_corner_normals[:, [0, 2, 1], :]

        scaled_pymesh = pymesh.form_mesh(new_vertices, new_faces)
        return Mesh(
            scaled_pymesh,
            crease_angle=self.crease_angle,
            _corner_normals=scaled_corner_normals,
        )

    def uniform_boundary_points(self, n: int):
        """Compute the equi-spaced points on the boundary."""
        return self.pysdf.sample_surface(n)

    def _approximate_area(
        self,
        random: Literal["pseudo"] = "pseudo",
        criteria: Optional[Callable] = None,
        n_appr: int = 10000,
    ) -> float:
        """Approximate area with given `criteria` and `n_appr` points by Monte Carlo
        algorithm.

        NOTE: Every triangle gets at least one sample (see
        `_stratified_triangle_counts`), so the estimate does not silently drop
        the area of triangles that receive no point, which biased small-mesh
        areas low.

        Args:
            random (str, optional): Random method. Defaults to "pseudo".
            criteria (Optional[Callable]): Criteria function. Defaults to None.
            n_appr (int): Approximate number of points for estimating area. Defaults to 10000.

        Returns:
            float: Approximation area with given criteria.
        """
        triangle_areas = self._triangle_areas
        total_area = float(triangle_areas.sum())
        if criteria is None:
            return total_area
        if total_area <= 0.0:
            return 0.0
        counts = _stratified_triangle_counts(triangle_areas, n_appr)
        points, triangle_index = _sample_in_triangles(
            self.v0, self.v1, self.v2, counts, random
        )

        passed = criteria(*np.split(points, self.ndim, axis=1)).ravel()
        passed = passed.astype(bool)

        passed_per_triangle = np.bincount(
            triangle_index[passed], minlength=triangle_areas.shape[0]
        )
        return float((triangle_areas * passed_per_triangle / counts).sum())

    def _triangle_area_and_prob(self) -> Tuple[np.ndarray, np.ndarray]:
        return _triangle_area_and_prob(self._triangle_areas)

    def _interpolate_boundary_normals(
        self, triangle_index: np.ndarray, bary: np.ndarray
    ) -> np.ndarray:
        return _interpolate_corner_normals(
            self._corner_normals,
            self.face_normal,
            triangle_index,
            bary,
            paddle.get_default_dtype(),
        )

    def random_boundary_points(self, n, random="pseudo"):
        out_dtype = paddle.get_default_dtype()
        if n < 0:
            raise ValueError(f"n must be non-negative, but got {n}.")
        if n == 0:
            return (
                np.empty((0, 3), dtype=out_dtype),
                np.empty((0, 3), dtype=out_dtype),
                np.empty((0, 1), dtype=out_dtype),
            )
        triangle_area, triangle_prob = self._triangle_area_and_prob()
        total_area = float(triangle_area.sum())
        npoint_per_triangle = np.random.multinomial(n, triangle_prob)

        points, triangle_index, bary = _sample_in_triangles(
            self.v0,
            self.v1,
            self.v2,
            npoint_per_triangle,
            random,
            return_barycentric=True,
        )
        normal = self._interpolate_boundary_normals(triangle_index, bary)
        # Unbiased Monte Carlo quadrature weight (always sums to total_area even when n < num_faces).
        areas = np.full((n, 1), total_area / float(n), dtype=out_dtype)

        # Shuffle so points are not grouped by triangle index.
        order = np.random.permutation(points.shape[0])
        return points[order], normal[order], areas[order]

    def sample_boundary(
        self,
        n: int,
        random: Literal["pseudo"] = "pseudo",
        criteria: Optional[Callable[..., np.ndarray]] = None,
        evenly: bool = False,
    ) -> Dict[str, np.ndarray]:
        # TODO(sensen): Support for time-dependent points(repeat data in time)
        if evenly:
            raise ValueError(
                "Can't sample evenly on mesh now, please set evenly=False."
            )
        out_dtype = paddle.get_default_dtype()
        if n < 0:
            raise ValueError(f"n must be non-negative, but got {n}.")
        if n == 0:
            x_dict = misc.convert_to_dict(np.empty((0, 3), dtype=out_dtype), self.dim_keys)
            normal_dict = misc.convert_to_dict(
                np.empty((0, 3), dtype=out_dtype),
                [f"normal_{key}" for key in self.dim_keys if key != "t"],
            )
            area_dict = misc.convert_to_dict(np.empty((0, 1), dtype=out_dtype), ["area"])
            return {**x_dict, **normal_dict, **area_dict}
        _, triangle_prob = self._triangle_area_and_prob()
        _size, _ntry, _nsuc = 0, 0, 0
        all_points = []
        all_tri_idx = []
        all_bary = []
        while _size < n:
            npoint_per_triangle = np.random.multinomial(n, triangle_prob)
            points, triangle_index, bary = _sample_in_triangles(
                self.v0,
                self.v1,
                self.v2,
                npoint_per_triangle,
                random,
                return_barycentric=True,
            )
            if criteria is not None:
                criteria_mask = (
                    criteria(*np.split(points, self.ndim, axis=1)).ravel().astype(bool)
                )
                points = points[criteria_mask]
                triangle_index = triangle_index[criteria_mask]
                bary = bary[criteria_mask]

            remaining = n - _size
            if len(points) > remaining:
                # Sample uniformly without replacement from kept points so
                # truncation does not bias toward low-index triangles.
                sel = np.random.choice(len(points), remaining, replace=False)
                points = points[sel]
                triangle_index = triangle_index[sel]
                bary = bary[sel]

            if len(points) > 0:
                all_points.append(points)
                all_tri_idx.append(triangle_index)
                all_bary.append(bary)
                _size += len(points)
                _nsuc += 1

            _ntry += 1
            if (_ntry >= 1000 and _nsuc == 0) or _ntry >= 10000:
                raise ValueError(
                    "Sample boundary points failed, "
                    "please check correctness of geometry and given criteria."
                )

        all_points = np.concatenate(all_points, axis=0)
        all_tri_idx = np.concatenate(all_tri_idx, axis=0)
        all_bary = np.concatenate(all_bary, axis=0)
        all_normal = self._interpolate_boundary_normals(all_tri_idx, all_bary)

        # Shuffle once on the final kept set so output order is independent of
        # triangle index.
        order = np.random.permutation(all_points.shape[0])
        all_points = all_points[order]
        all_normal = all_normal[order]

        appr_area = self._approximate_area(random, criteria)
        all_areas = np.full((n, 1), appr_area / n, out_dtype)

        x_dict = misc.convert_to_dict(all_points, self.dim_keys)
        normal_dict = misc.convert_to_dict(
            all_normal, [f"normal_{key}" for key in self.dim_keys if key != "t"]
        )
        area_dict = misc.convert_to_dict(all_areas, ["area"])
        return {**x_dict, **normal_dict, **area_dict}

    def _get_voxel_prefilter(self) -> Optional["_VoxelPrefilter"]:
        """Lazily build and cache a 1-Lipschitz exterior-rejection grid for closed meshes."""
        if self._voxel_prefilter_checked:
            return self._voxel_prefilter
        self._voxel_prefilter_checked = True

        if (
            np.any(self._triangle_areas <= 0.0)
            or not np.all(np.isfinite(self._triangle_areas))
            or not _is_closed_oriented_manifold(self.faces, self.vertices.shape[0])
        ):
            return None

        bmin = np.array([b[0] for b in self.bounds], dtype=np.float64)
        bmax = np.array([b[1] for b in self.bounds], dtype=np.float64)
        bspan = bmax - bmin
        if np.any(bspan <= 0.0) or not np.all(np.isfinite(bspan)):
            return None

        # Require strictly positive signed volume (rejects inverted or zero-thickness shells).
        inv_scale = 1.0 / float(np.max(bspan))
        if not np.isfinite(inv_scale):
            return None
        v0_s = (self.v0 - bmin) * inv_scale
        v1_s = (self.v1 - bmin) * inv_scale
        v2_s = (self.v2 - bmin) * inv_scale
        signed_vol6 = float(np.sum(_dot3(v0_s, np.cross(v1_s, v2_s))))
        if not np.isfinite(signed_vol6) or signed_vol6 <= 0.0:
            return None

        dims = _voxel_grid_dims(bspan)
        dx = bspan / np.asarray(dims, dtype=np.float64)
        inv_dx = 1.0 / dx
        if not np.all(np.isfinite(inv_dx)):
            return None

        xs = bmin[0] + (np.arange(dims[0], dtype=np.float64) + 0.5) * dx[0]
        ys = bmin[1] + (np.arange(dims[1], dtype=np.float64) + 0.5) * dx[1]
        zs = bmin[2] + (np.arange(dims[2], dtype=np.float64) + 0.5) * dx[2]
        gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
        centers = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))

        sdf_c, _, _, _ = self._query_sdf_f64(centers)
        if not np.all(np.isfinite(sdf_c)):
            return None
        if self._igl_pseudonormals is not None and not all(
            np.all(np.isfinite(arr)) for arr in self._igl_pseudonormals[:3]
        ):
            return None

        eps64 = float(np.finfo(np.float64).eps)
        box_scale = max(
            float(np.max(np.abs(np.concatenate((bmin, bmax))))), float(self.diam)
        )
        # Verify discrete 1-Lipschitz continuity across the voxel grid; rejects
        # self-intersecting, overlapping, misoriented multi-shell, or extreme-scale
        # meshes whose pseudonormal SDF jumps across medial axes.
        sdf_3d = sdf_c.reshape(dims)
        for axis in range(3):
            if dims[axis] > 1:
                step_bound = dx[axis] * (1.0 + 1e-5) + 128.0 * eps64 * box_scale
                if np.any(np.abs(np.diff(sdf_3d, axis=axis)) > step_bound):
                    return None

        s_dx = float(np.max(dx))
        r_half_diag = 0.5 * s_dx * float(np.linalg.norm(dx / s_dx))
        margin = r_half_diag * (1.0 + 1e-6) + 128.0 * eps64 * box_scale
        if not (r_half_diag > 0.0 and np.isfinite(margin)):
            return None

        maybe_inside_flat = sdf_c <= margin
        if float(maybe_inside_flat.mean()) >= _VOXEL_PREFILTER_MAX_KEEP_FRAC:
            return None

        self._voxel_prefilter = _VoxelPrefilter(
            bmin=bmin,
            inv_dx=inv_dx,
            dims=dims,
            maybe_inside_flat=maybe_inside_flat,
        )
        return self._voxel_prefilter

    def _random_points_core(
        self, n: int, random: str = "pseudo", criteria=None, return_query: bool = False
    ):
        out_dtype = paddle.get_default_dtype()
        if n < 0:
            raise ValueError(f"n must be non-negative, but got {n}.")
        if n == 0:
            empty_p = np.empty((0, 3), dtype=out_dtype)
            empty_a = np.empty((0, 1), dtype=out_dtype)
            if return_query:
                return (
                    empty_p,
                    empty_a,
                    np.empty((0,), dtype=np.float64),
                    np.empty((0,), dtype=np.int64),
                    np.empty((0, 3), dtype=np.float64),
                    np.empty((0, 3), dtype=np.float64),
                )
            return empty_p, empty_a

        bmin = np.array([b[0] for b in self.bounds], dtype=np.float64)
        bspan = np.array([b[1] - b[0] for b in self.bounds], dtype=np.float64)
        cuboid_volume = float(np.prod(bspan))
        if np.any(bspan <= 0.0) or cuboid_volume <= 0.0:
            raise ValueError(
                "Sample interior points failed: geometry bounding box has zero volume."
            )

        _size, _ntry, _nsuc = 0, 0, 0
        _nsample, _nvalid = 0, 0
        qmc_drawn = 0
        max_qmc_drawn = max(n * 1024, 200_000)
        eps64 = float(np.finfo(np.float64).eps)
        all_points = []
        all_sdf, all_fi, all_cp, all_cn = [], [], [], []
        while _size < n:
            if random == "Hammersley":
                batch = n if _ntry == 0 else min(qmc_drawn * 2, max_qmc_drawn)
                if _ntry > 0 and batch <= qmc_drawn:
                    break
                u = sampler.sample(batch, 3, random).astype(np.float64)
                qmc_drawn = batch
                _size = 0
                _nsample = 0
                _nvalid = 0
                all_points.clear()
                all_sdf.clear()
                all_fi.clear()
                all_cp.clear()
                all_cn.clear()
            else:
                if random in ("Halton", "Sobol") and qmc_drawn >= max_qmc_drawn:
                    break
                batch = n
                u = sampler.sample(batch, 3, random, skip=qmc_drawn).astype(np.float64)
                qmc_drawn += batch
            # Sample directly in float64 bounding box (avoids float32 Cuboid collapse
            # on shifted meshes), then cast to out_dtype before SDF evaluation.
            cand = (bmin + u * bspan).astype(out_dtype)
            if criteria is not None:
                criteria_mask = (
                    criteria(*np.split(cand, self.ndim, axis=1)).ravel().astype(bool)
                )
                cand = cand[criteria_mask]

            if len(cand) > 0:
                pf = self._voxel_prefilter
                if (
                    not self._voxel_prefilter_checked
                    and (_nsample + len(cand) >= _VOXEL_PREFILTER_MIN_CANDS)
                ):
                    pf = self._get_voxel_prefilter()
                if pf is not None:
                    cand = cand[_filter_candidates_by_voxels(cand, pf)]

            if len(cand) > 0:
                sdf_q, fi_q, cp_q, cn_q = self._query_sdf_f64(cand)
                cand_scale = np.maximum(
                    np.max(np.abs(cand.astype(np.float64)), axis=-1),
                    float(self.diam),
                )
                in_mask = sdf_q <= 16.0 * eps64 * cand_scale
                valid_points = cand[in_mask]
                if return_query:
                    sdf_q = sdf_q[in_mask]
                    fi_q = fi_q[in_mask]
                    cp_q = cp_q[in_mask]
                    cn_q = cn_q[in_mask]
            else:
                valid_points = cand
                if return_query:
                    sdf_q = np.empty((0,), dtype=np.float64)
                    fi_q = np.empty((0,), dtype=np.int64)
                    cp_q = np.empty((0, 3), dtype=np.float64)
                    cn_q = np.empty((0, 3), dtype=np.float64)

            _nvalid += len(valid_points)
            take = min(len(valid_points), n - _size)
            if take > 0:
                all_points.append(valid_points[:take])
                if return_query:
                    all_sdf.append(sdf_q[:take])
                    all_fi.append(fi_q[:take])
                    all_cp.append(cp_q[:take])
                    all_cn.append(cn_q[:take])
                _size += take
                _nsuc += 1

            _nsample += batch
            _ntry += 1
            if (_ntry >= 1000 and _nsuc == 0) or _ntry >= 10000:
                break

        if _size < n:
            raise ValueError(
                "Sample interior points failed, "
                "please check correctness of geometry and given criteria."
            )

        points = np.concatenate(all_points, axis=0)
        areas = np.full(
            (n, 1), cuboid_volume * (_nvalid / _nsample) / n, dtype=out_dtype
        )
        if return_query:
            return (
                points,
                areas,
                np.concatenate(all_sdf, axis=0),
                np.concatenate(all_fi, axis=0),
                np.concatenate(all_cp, axis=0),
                np.concatenate(all_cn, axis=0),
            )
        return points, areas

    def random_points(self, n, random="pseudo", criteria=None):
        return self._random_points_core(n, random, criteria, return_query=False)

    def sample_interior(
        self,
        n: int,
        random: Literal["pseudo"] = "pseudo",
        criteria: Optional[Callable[..., np.ndarray]] = None,
        evenly: bool = False,
        compute_sdf_derivatives: bool = False,
    ):
        """
        Sample random points in the geometry and return those meet criteria.

        NOTE: sdf values returned by this function are negated because the weight in
        loss function should be positive.
        """
        if evenly:
            # TODO(sensen): Implement uniform sample for mesh interior.
            raise NotImplementedError(
                "uniformly sample for interior in mesh is not support yet, "
                "you may need to set evenly=False in config dict of constraint"
            )
        # Reuse the exact float64 BVH query already computed during is_inside filtering.
        points, areas, sdf_f64, face_idx, closest, closest_normal = (
            self._random_points_core(n, random, criteria, return_query=True)
        )

        x_dict = misc.convert_to_dict(points, self.dim_keys)
        area_dict = misc.convert_to_dict(areas, ("area",))

        out_dtype = paddle.get_default_dtype()
        # NOTE: add negative to the sdf values because weight should be positive.
        sdf = (-sdf_f64[..., np.newaxis]).astype(out_dtype)
        sdf_dict = misc.convert_to_dict(sdf, ("sdf",))

        sdf_derives_dict = {}
        if compute_sdf_derivatives:
            if n == 0:
                sdf_derives = np.empty((0, 3), dtype=out_dtype)
            else:
                pts_f64 = np.asarray(points, dtype=np.float64)
                sdf_derives = -self._sdf_grad_from_query(
                    pts_f64, sdf_f64, face_idx, closest, closest_normal
                )
            sdf_derives_dict = misc.convert_to_dict(
                sdf_derives, tuple(f"sdf__{key}" for key in self.dim_keys)
            )

        return {**x_dict, **area_dict, **sdf_dict, **sdf_derives_dict}

    def _csg_op(
        self, other: "Mesh", op: Literal["union", "difference", "intersection"]
    ) -> "Mesh":
        if not isinstance(other, Mesh):
            raise TypeError(
                f"Mesh.{op} requires another Mesh operand, but got {type(other)}."
            )
        import pymesh

        csg = pymesh.CSGTree({op: [{"mesh": self.py_mesh}, {"mesh": other.py_mesh}]})
        csg_mesh = csg.mesh
        if csg_mesh.num_faces == 0 or csg_mesh.num_vertices == 0:
            raise ValueError(
                f"Mesh.{op} produced an empty mesh with zero faces."
            )
        if self.crease_angle == 0.0 and other.crease_angle == 0.0:
            child_crease = 0.0
        elif self.crease_angle == 0.0:
            child_crease = other.crease_angle
        elif other.crease_angle == 0.0:
            child_crease = self.crease_angle
        else:
            child_crease = min(self.crease_angle, other.crease_angle)

        child_vectors = np.asarray(csg_mesh.vertices, dtype=np.float64)[csg_mesh.faces]
        child_face_normals = _compute_face_normals(child_vectors)
        transferred_corner_normals = None
        if "source_face" in csg_mesh.get_attribute_names():
            transferred_corner_normals = _transfer_csg_corner_normals(
                child_vectors,
                child_face_normals,
                csg_mesh.get_attribute("source_face"),
                self.vectors,
                self.face_normal,
                self._corner_normals,
                other.vectors,
                other.face_normal,
                other._corner_normals,
                flip_m2=(op == "difference"),
            )
        return Mesh(
            csg_mesh,
            crease_angle=child_crease,
            _corner_normals=transferred_corner_normals,
            _face_normals=child_face_normals,
        )

    def union(self, other: "Mesh"):
        return self._csg_op(other, "union")

    def __or__(self, other: "Mesh"):
        return self.union(other)

    def __add__(self, other: "Mesh"):
        return self.union(other)

    def difference(self, other: "Mesh"):
        return self._csg_op(other, "difference")

    def __sub__(self, other: "Mesh"):
        return self.difference(other)

    def intersection(self, other: "Mesh"):
        return self._csg_op(other, "intersection")

    def __and__(self, other: "Mesh"):
        return self.intersection(other)

    def __str__(self) -> str:
        """Return the name of class"""
        return ", ".join(
            [
                self.__class__.__name__,
                f"num_vertices = {self.num_vertices}",
                f"num_faces = {self.num_faces}",
                f"bounds = {self.bounds}",
                f"dim_keys = {self.dim_keys}",
            ]
        )


class SDFMesh(geometry.Geometry):
    """Class for SDF geometry, a kind of implicit surface mesh.

    Args:
        vectors (np.ndarray): Triangle vertices of shape [M, 3, 3].
        normals (Optional[np.ndarray], optional): Unit normals of each triangle face
            with shape [M, 3]. Computed automatically in float64 when omitted.
            Defaults to None.
        sdf_func (Optional[Callable[..., Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]]], optional):
            Signed distance evaluator for the triangle mesh. Built automatically with
            Warp via `make_sdf` when omitted. Defaults to None.
        crease_angle (float, optional): Dihedral angle threshold in degrees for smooth
            corner-normal interpolation across shared manifold edges. Set to 0.0 to
            use flat per-face normals. Defaults to 30.0.
        sign_mode (Literal["winding", "normal"], optional): Sign determination strategy
            used when constructing the default Warp SDF. `"winding"` uses generalized
            fast winding numbers (robust for non-watertight, self-intersecting, and
            thin-walled meshes); `"normal"` uses angle-weighted pseudonormals.
            Defaults to "winding".

    Examples:
        >>> import ppsci
        >>> geom = ppsci.geometry.SDFMesh.from_stl("/path/to/mesh.stl")  # doctest: +SKIP
    """

    _is_mesh = True

    def __init__(
        self,
        vectors: np.ndarray,
        normals: Optional[np.ndarray] = None,
        sdf_func: Optional[
            Callable[..., Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]]
        ] = None,
        crease_angle: float = 30.0,
        sign_mode: Literal["winding", "normal"] = "winding",
    ):
        vectors_arr = np.asarray(vectors, dtype=np.float64)
        if vectors_arr.ndim != 3 or vectors_arr.shape[1:] != (3, 3):
            raise ValueError(
                f"The shape of `vectors` must be [M, 3, 3], but got {vectors_arr.shape}"
            )
        if vectors_arr.shape[0] == 0:
            raise ValueError("`vectors` must contain at least one triangle.")

        if normals is not None:
            normals_arr = np.asarray(normals, dtype=np.float64)
            if normals_arr.ndim != 2 or normals_arr.shape[1] != 3:
                raise ValueError(
                    f"The shape of `normals` must be [M, 3], but got {normals_arr.shape}"
                )
            if normals_arr.shape[0] != vectors_arr.shape[0]:
                raise ValueError(
                    f"Number of `normals` ({normals_arr.shape[0]}) must match "
                    f"number of triangles in `vectors` ({vectors_arr.shape[0]})."
                )
            normals_arr = _safe_normalize(normals_arr)
        else:
            normals_arr = _compute_face_normals(vectors_arr)

        if crease_angle < 0.0 or not np.isfinite(crease_angle):
            raise ValueError(
                f"arg `crease_angle` must be a finite non-negative number, "
                f"but got {crease_angle}"
            )
        if sign_mode not in ("winding", "normal"):
            raise ValueError(
                f"arg `sign_mode` must be 'winding' or 'normal', but got {sign_mode!r}"
            )

        vertices, faces = _weld_triangle_vectors(vectors_arr)
        corner_normals = _compute_corner_normals(
            vertices, faces, normals_arr, float(crease_angle)
        )

        if sdf_func is None:
            warp_sdf = _WarpSDF(
                vectors_arr,
                sign_mode=sign_mode,
                vertices=vertices,
                faces=faces,
            )
            evaluator = warp_sdf.eval_f64
            is_warp_sdf = True
            supports_derivatives = True
        elif isinstance(sdf_func, _WarpSDF):
            evaluator = sdf_func.eval_f64
            is_warp_sdf = True
            supports_derivatives = True
            sign_mode = sdf_func.sign_mode
        elif callable(sdf_func):
            evaluator = sdf_func
            is_warp_sdf = False
            supports_derivatives = _callable_accepts_derivatives(sdf_func)
        else:
            raise TypeError(
                f"arg `sdf_func` must be callable or None, but got {type(sdf_func)}"
            )

        b_min = np.amin(vectors_arr, axis=(0, 1))
        b_max = np.amax(vectors_arr, axis=(0, 1))
        bounds = (
            (float(b_min[0]), float(b_max[0])),
            (float(b_min[1]), float(b_max[1])),
            (float(b_min[2]), float(b_max[2])),
        )
        self._init_fields(
            vectors=vectors_arr,
            face_normal=normals_arr,
            corner_normals=corner_normals,
            vertices=vertices,
            faces=faces,
            bounds=bounds,
            crease_angle=float(crease_angle),
            sign_mode=sign_mode,
            sdf_evaluator=evaluator,
            is_warp_sdf=is_warp_sdf,
            supports_derivatives=supports_derivatives,
            csg_spec=None,
        )

    def _init_fields(
        self,
        *,
        vectors: np.ndarray,
        face_normal: np.ndarray,
        corner_normals: np.ndarray,
        vertices: np.ndarray,
        faces: np.ndarray,
        bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
        crease_angle: float,
        sign_mode: Literal["winding", "normal"],
        sdf_evaluator: Callable,
        is_warp_sdf: bool,
        supports_derivatives: bool,
        csg_spec: Optional[Tuple[str, "SDFMesh", "SDFMesh"]],
    ) -> None:
        self.vectors = vectors
        self.face_normal = face_normal
        self._corner_normals = corner_normals
        self.vertices = vertices
        self.faces = faces
        self.num_vertices = int(vertices.shape[0])
        self.num_faces = int(vectors.shape[0])
        self.crease_angle = crease_angle
        self._sign_mode = sign_mode
        self._sdf_evaluator = sdf_evaluator
        self._is_warp_sdf = is_warp_sdf
        self._evaluator_supports_derivatives = supports_derivatives
        self._csg_spec = csg_spec
        self.bounds = bounds
        self._triangle_areas = np.asarray(
            area_of_triangles(vectors[:, 0], vectors[:, 1], vectors[:, 2]),
            dtype=np.float64,
        )
        bbox_min = np.array([b[0] for b in bounds], dtype=np.float64)
        bbox_max = np.array([b[1] for b in bounds], dtype=np.float64)
        super().__init__(3, (bbox_min, bbox_max), np.inf)

    @property
    def area(self) -> float:
        if self._csg_spec is None:
            return float(self._triangle_areas.sum())
        return self._approximate_area(rng=np.random.default_rng(0))

    @property
    def boundary_measure(self) -> float:
        return self.area

    @classmethod
    def _from_internal(
        cls,
        *,
        vectors: np.ndarray,
        face_normal: np.ndarray,
        corner_normals: np.ndarray,
        vertices: np.ndarray,
        faces: np.ndarray,
        bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
        crease_angle: float,
        sign_mode: Literal["winding", "normal"],
        sdf_evaluator: Callable,
        is_warp_sdf: bool,
        supports_derivatives: bool,
        csg_spec: Optional[Tuple[str, "SDFMesh", "SDFMesh"]] = None,
    ) -> "SDFMesh":
        obj = cls.__new__(cls)
        obj._init_fields(
            vectors=vectors,
            face_normal=face_normal,
            corner_normals=corner_normals,
            vertices=vertices,
            faces=faces,
            bounds=bounds,
            crease_angle=crease_angle,
            sign_mode=sign_mode,
            sdf_evaluator=sdf_evaluator,
            is_warp_sdf=is_warp_sdf,
            supports_derivatives=supports_derivatives,
            csg_spec=csg_spec,
        )
        return obj

    @property
    def v0(self) -> np.ndarray:
        return self.vectors[:, 0]

    @property
    def v1(self) -> np.ndarray:
        return self.vectors[:, 1]

    @property
    def v2(self) -> np.ndarray:
        return self.vectors[:, 2]

    @classmethod
    def from_stl(
        cls,
        mesh_file: str,
        crease_angle: float = 30.0,
        sign_mode: Literal["winding", "normal"] = "winding",
    ) -> "SDFMesh":
        """Instantiate SDFMesh from an STL file (including multi-solid ASCII STL).

        Args:
            mesh_file (str): Path to triangle STL mesh file.
            crease_angle (float, optional): Dihedral angle threshold in degrees for
                smooth corner normals. Defaults to 30.0.
            sign_mode (Literal["winding", "normal"], optional): Sign determination
                strategy for Warp SDF. Defaults to "winding".

        Returns:
            SDFMesh: Instantiated `ppsci.geometry.SDFMesh` object.

        Examples:
            >>> import ppsci
            >>> import pymesh  # doctest: +SKIP
            >>> import numpy as np  # doctest: +SKIP
            >>> box = pymesh.generate_box_mesh(np.array([0, 0, 0]), np.array([1, 1, 1]))  # doctest: +SKIP
            >>> pymesh.save_mesh("box.stl", box)  # doctest: +SKIP
            >>> mesh = ppsci.geometry.SDFMesh.from_stl("box.stl")  # doctest: +SKIP
            >>> print(mesh.vectors.shape)  # doctest: +SKIP
            (12, 3, 3)
        """
        try:
            from stl import mesh as np_mesh_module
        except ImportError as e:
            raise ImportError(
                "Could not import stl python package. "
                "Please install numpy-stl with `pip install numpy-stl` first."
            ) from e

        solids = [
            np.asarray(part.vectors, dtype=np.float64)
            for part in np_mesh_module.Mesh.from_multi_file(mesh_file)
            if part.vectors.shape[0] > 0
        ]
        if not solids:
            raise ValueError(f"No triangles found in STL file: {mesh_file}")
        vectors = np.concatenate(solids, axis=0) if len(solids) > 1 else solids[0]
        return cls(vectors, crease_angle=crease_angle, sign_mode=sign_mode)

    @classmethod
    def from_file(
        cls,
        mesh_file: str,
        crease_angle: float = 30.0,
        sign_mode: Literal["winding", "normal"] = "winding",
    ) -> "SDFMesh":
        """Instantiate SDFMesh from a mesh file (STL, OBJ, PLY, OFF, VTK, MSH, etc.).

        Uses `meshio` when installed and falls back to `numpy-stl` for `.stl` files.

        Args:
            mesh_file (str): Path to triangle or quad surface mesh file.
            crease_angle (float, optional): Dihedral angle threshold in degrees for
                smooth corner normals. Defaults to 30.0.
            sign_mode (Literal["winding", "normal"], optional): Sign determination
                strategy for Warp SDF. Defaults to "winding".

        Returns:
            SDFMesh: Instantiated `ppsci.geometry.SDFMesh` object.
        """
        if checker.is_installed("meshio"):
            import meshio

            loaded = meshio.read(mesh_file)
            pts = np.asarray(loaded.points, dtype=np.float64)
            if pts.ndim != 2 or pts.shape[1] != 3:
                raise ValueError(
                    f"Mesh file {mesh_file!r} must have 3D vertices, got {pts.shape}"
                )
            tri_blocks = []
            for block in loaded.cells:
                if block.type == "triangle" and len(block.data) > 0:
                    tri_blocks.append(np.asarray(block.data, dtype=np.int64))
                elif block.type == "quad" and len(block.data) > 0:
                    q = np.asarray(block.data, dtype=np.int64)
                    tri_blocks.append(q[:, [0, 1, 2]])
                    tri_blocks.append(q[:, [0, 2, 3]])
            if not tri_blocks:
                raise ValueError(
                    f"No triangle or quad surface cells found in mesh file: {mesh_file}"
                )
            faces = np.concatenate(tri_blocks, axis=0)
            vectors = pts[faces]
            return cls(vectors, crease_angle=crease_angle, sign_mode=sign_mode)

        if str(mesh_file).lower().endswith(".stl"):
            return cls.from_stl(
                mesh_file, crease_angle=crease_angle, sign_mode=sign_mode
            )

        raise ImportError(
            "Could not import meshio python package to load non-STL mesh files. "
            "Please install meshio with: pip install meshio"
        )

    def _finite_diff_f64(
        self, pts_f64: np.ndarray, epsilon: Optional[float] = None
    ) -> np.ndarray:
        """Central finite-difference SDF gradient evaluated directly in float64."""
        if epsilon is None:
            scale = np.maximum(np.max(np.abs(pts_f64), axis=-1), float(self.diam))
            step_size = np.maximum(scale * 1e-6, 1e-12)
        else:
            eps_val = float(epsilon)
            if not np.isfinite(eps_val) or eps_val <= 0.0:
                raise ValueError(
                    f"arg `epsilon` must be finite and positive, but got {epsilon}"
                )
            step_size = np.full((pts_f64.shape[0],), eps_val, dtype=np.float64)

        grads = np.empty_like(pts_f64, dtype=np.float64)
        half = 0.5 * step_size
        for axis in range(3):
            offset = np.zeros_like(pts_f64)
            offset[:, axis] = half
            sdf_p = np.asarray(
                self._sdf_evaluator(pts_f64 + offset), dtype=np.float64
            ).reshape(-1)
            sdf_m = np.asarray(
                self._sdf_evaluator(pts_f64 - offset), dtype=np.float64
            ).reshape(-1)
            grads[:, axis] = (sdf_p - sdf_m) / step_size
        return grads

    def _eval_sdf_raw(
        self, points: np.ndarray, compute_sdf_derivatives: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        pts_f64 = _validate_points_3d(points, arg_name="points", dtype=np.float64)
        num_points = pts_f64.shape[0]
        if num_points == 0:
            empty_sdf = np.empty((0, 1), dtype=np.float64)
            if compute_sdf_derivatives:
                return empty_sdf, np.empty((0, 3), dtype=np.float64)
            return empty_sdf

        if not compute_sdf_derivatives:
            sdf = self._sdf_evaluator(pts_f64)
            return np.asarray(sdf, dtype=np.float64).reshape(num_points, 1)

        if self._evaluator_supports_derivatives:
            sdf, grads = self._sdf_evaluator(pts_f64, compute_sdf_derivatives=True)
            return (
                np.asarray(sdf, dtype=np.float64).reshape(num_points, 1),
                np.asarray(grads, dtype=np.float64).reshape(num_points, 3),
            )

        sdf = np.asarray(self._sdf_evaluator(pts_f64), dtype=np.float64).reshape(
            num_points, 1
        )
        grads = self._finite_diff_f64(pts_f64)
        return sdf, grads

    def sdf_func(
        self, points: np.ndarray, compute_sdf_derivatives: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Compute signed distance field (and optionally its outward unit gradient).

        Args:
            points (np.ndarray): Query coordinate points of shape [N, 3].
            compute_sdf_derivatives (bool, optional): Whether to also return outward
                unit SDF gradients of shape [N, 3]. Defaults to False.

        Returns:
            Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
            If `compute_sdf_derivatives` is True, returns `(sdf, sdf_derives)` with
            shapes `([N, 1], [N, 3])`; otherwise returns `sdf` with shape `[N, 1]`.

        NOTE: Interior points have negative SDF values, exterior points have positive
        values, and boundary points have value 0. Outward unit gradients point in the
        direction of increasing SDF everywhere.
        """
        out_dtype = paddle.get_default_dtype()
        if compute_sdf_derivatives:
            sdf, grads = self._eval_sdf_raw(points, compute_sdf_derivatives=True)
            return sdf.astype(out_dtype), grads.astype(out_dtype)
        sdf = self._eval_sdf_raw(points, compute_sdf_derivatives=False)
        return sdf.astype(out_dtype)

    def sdf_derivatives(
        self, x: np.ndarray, epsilon: Optional[float] = None
    ) -> np.ndarray:
        """Compute outward unit gradient of the signed distance field.

        Args:
            x (np.ndarray): Query points of shape [N, 3].
            epsilon (Optional[float], optional): Step size used only when falling
                back to central finite differences for a custom 1-argument `sdf_func`.
                When None, uses a scale-adaptive step in float64. Defaults to None.

        Returns:
            np.ndarray: Outward unit SDF gradient of shape [N, 3].
        """
        if self._evaluator_supports_derivatives:
            _, grads = self.sdf_func(x, compute_sdf_derivatives=True)
            return grads
        pts_f64 = _validate_points_3d(x, arg_name="x", dtype=np.float64)
        if pts_f64.shape[0] == 0:
            return np.empty((0, 3), dtype=paddle.get_default_dtype())
        return self._finite_diff_f64(pts_f64, epsilon=epsilon).astype(
            paddle.get_default_dtype()
        )

    def is_inside(self, x: np.ndarray) -> np.ndarray:
        # NOTE: point on boundary is included
        x_2d = _validate_points_3d(x, arg_name="x")
        if x_2d.shape[0] == 0:
            return np.empty((0,), dtype=bool)
        tol = _boundary_tol(x_2d, self.diam)
        sdf = self._eval_sdf_raw(x_2d, compute_sdf_derivatives=False).ravel()
        return (sdf <= tol).ravel()

    def on_boundary(self, x: np.ndarray) -> np.ndarray:
        x_2d = _validate_points_3d(x, arg_name="x")
        if x_2d.shape[0] == 0:
            return np.empty((0,), dtype=bool)
        tol = _boundary_tol(x_2d, self.diam)
        sdf = self._eval_sdf_raw(x_2d, compute_sdf_derivatives=False).ravel()
        return (np.abs(sdf) <= tol).ravel()

    def _two_sided_inside(
        self, points: np.ndarray, normals: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Classify membership on the +normal and -normal infinitesimal sides of `points`."""
        if self._csg_spec is not None:
            op, left, right = self._csg_spec
            lp, lm = left._two_sided_inside(points, normals)
            rp, rm = right._two_sided_inside(points, normals)
            if op == "union":
                return lp | rp, lm | rm
            if op == "difference":
                return lp & (~rp), lm & (~rm)
            return lp & rp, lm & rm

        tol = _boundary_tol(points, self.diam)
        sdf, grad = self._eval_sdf_raw(points, compute_sdf_derivatives=True)
        sdf = sdf.ravel()
        strict_in = sdf < -tol
        coplanar = np.abs(sdf) <= tol
        dot = np.einsum("ij,ij->i", normals, grad)
        in_plus = strict_in | (coplanar & (dot < 0.0))
        in_minus = strict_in | (coplanar & (dot > 0.0))
        return in_plus, in_minus

    def _csg_boundary_mask(
        self, points: np.ndarray, triangle_index: np.ndarray
    ) -> np.ndarray:
        """Filter CSG boundary samples using exact 2-sided occupancy.

        Left operands retain coplanar matching faces; right operands drop them so
        overlapping coplanar faces are never double-counted.
        """
        num_points = points.shape[0]
        if self._csg_spec is None or num_points == 0:
            return np.ones(num_points, dtype=bool)

        op, left, right = self._csg_spec
        n_left = left.num_faces
        keep = np.zeros(num_points, dtype=bool)

        from_left = triangle_index < n_left
        if np.any(from_left):
            l_idx = np.flatnonzero(from_left)
            l_tri = triangle_index[l_idx]
            l_sub = left._csg_boundary_mask(points[l_idx], l_tri)
            if np.any(l_sub):
                surv_idx = l_idx[l_sub]
                surv_tri = l_tri[l_sub]
                rp, rm = right._two_sided_inside(
                    points[surv_idx], left.face_normal[surv_tri]
                )
                if op == "union":
                    ok = ~rp
                elif op == "difference":
                    ok = ~rm
                else:  # intersection
                    ok = rm
                keep[surv_idx[ok]] = True

        from_right = ~from_left
        if np.any(from_right):
            r_idx = np.flatnonzero(from_right)
            r_tri = triangle_index[r_idx] - n_left
            r_sub = right._csg_boundary_mask(points[r_idx], r_tri)
            if np.any(r_sub):
                surv_idx = r_idx[r_sub]
                surv_tri = r_tri[r_sub]
                lp, lm = left._two_sided_inside(
                    points[surv_idx], right.face_normal[surv_tri]
                )
                if op == "union":
                    ok = (~lp) & (~lm)
                else:  # difference and intersection keep right strictly inside left
                    ok = lp & lm
                keep[surv_idx[ok]] = True

        return keep

    def translate(
        self,
        translation: Union[np.ndarray, Tuple[float, float, float]],
        relative: bool = True,
    ) -> "SDFMesh":
        """Translate by given offsets.

        NOTE: This API generates a completely new SDFMesh object with translated
        geometry without modifying the original object inplace.

        Args:
            translation (Union[np.ndarray, Tuple[float, float, float]]): Translation
                offsets of shape (3,): [offset_x, offset_y, offset_z].
            relative (bool, optional): Whether to translate relatively. If False,
                moves the vertex centroid to `translation`. Defaults to True.

        Returns:
            SDFMesh: Translated SDFMesh object.

        Examples:
            >>> import ppsci
            >>> import numpy as np
            >>> mesh = ppsci.geometry.SDFMesh.from_stl('/path/to/mesh.stl')  # doctest: +SKIP
            >>> mesh = mesh.translate(np.array([1, -1, 2]))  # doctest: +SKIP
        """
        offset = np.asarray(translation, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(offset)):
            raise ValueError(
                f"arg `translation` must contain finite values, but got {translation}"
            )
        if not relative:
            offset = offset - self.vertices.mean(axis=0)

        if self._csg_spec is not None:
            op, left, right = self._csg_spec
            t_left = left.translate(offset, relative=True)
            t_right = right.translate(offset, relative=True)
            return t_left._csg_op(t_right, op)

        new_vectors = self.vectors + offset.reshape(1, 1, 3)
        new_vertices = self.vertices + offset.reshape(1, 3)
        new_bounds = tuple(
            (
                self.bounds[axis][0] + float(offset[axis]),
                self.bounds[axis][1] + float(offset[axis]),
            )
            for axis in range(3)
        )
        new_sdf_fn = _wrap_translated_sdf(self._sdf_evaluator, offset)
        return SDFMesh._from_internal(
            vectors=new_vectors,
            face_normal=self.face_normal.copy(),
            corner_normals=self._corner_normals.copy(),
            vertices=new_vertices,
            faces=self.faces.copy(),
            bounds=new_bounds,
            crease_angle=self.crease_angle,
            sign_mode=self._sign_mode,
            sdf_evaluator=new_sdf_fn,
            is_warp_sdf=self._is_warp_sdf,
            supports_derivatives=self._evaluator_supports_derivatives,
        )

    def scale(
        self,
        scale: Union[float, Tuple[float, float, float], np.ndarray],
        center: Tuple[float, float, float] = (0, 0, 0),
    ) -> "SDFMesh":
        """Scale by given scale coefficient and center coordinate.

        NOTE: This API generates a completely new SDFMesh object with scaled
        geometry without modifying the original object inplace.

        Args:
            scale (Union[float, Tuple[float, float, float], np.ndarray]): Scalar or
                3-axis scale coefficient. Every axis must be finite and non-zero.
            center (Tuple[float, float, float], optional): Center coordinate,
                [x, y, z]. Defaults to (0, 0, 0).

        Returns:
            SDFMesh: Scaled SDFMesh object.

        Examples:
            >>> import ppsci
            >>> import numpy as np
            >>> mesh = ppsci.geometry.SDFMesh.from_stl('/path/to/mesh.stl')  # doctest: +SKIP
            >>> mesh = mesh.scale(np.array([1.3, 1.5, 2.0]))  # doctest: +SKIP
        """
        scale_arr, center_arr = _validate_scale_and_center(scale, center)

        if self._csg_spec is not None:
            op, left, right = self._csg_spec
            s_left = left.scale(scale_arr, center=center_arr)
            s_right = right.scale(scale_arr, center=center_arr)
            return s_left._csg_op(s_right, op)

        new_vectors = center_arr + (self.vectors - center_arr) * scale_arr
        new_vertices = center_arr + (self.vertices - center_arr) * scale_arr
        new_faces = self.faces.copy()
        scaled_face_normals = _safe_normalize(self.face_normal / scale_arr)
        scaled_corner_normals = _safe_normalize(self._corner_normals / scale_arr)
        if int(np.count_nonzero(scale_arr < 0.0)) % 2 == 1:
            new_vectors = new_vectors[:, [0, 2, 1], :]
            new_faces = new_faces[:, [0, 2, 1]]
            scaled_corner_normals = scaled_corner_normals[:, [0, 2, 1], :]

        abs_scale = np.abs(scale_arr)
        is_uniform = bool(np.allclose(abs_scale, abs_scale[0], rtol=1e-12, atol=0.0))
        if is_uniform:
            new_evaluator = _wrap_uniform_scaled_sdf(
                self._sdf_evaluator, scale_arr, center_arr
            )
            supports_derivatives = self._evaluator_supports_derivatives
        elif self._is_warp_sdf:
            warp_sdf = _WarpSDF(
                new_vectors,
                sign_mode=self._sign_mode,
                vertices=new_vertices,
                faces=new_faces,
            )
            new_evaluator = warp_sdf.eval_f64
            supports_derivatives = True
        else:
            raise NotImplementedError(
                "Anisotropic scaling is only supported for Warp-backed or CSG SDFMesh "
                "objects, not arbitrary custom `sdf_func` callables."
            )

        new_bounds = tuple(
            (
                float(
                    min(
                        center_arr[a] + (self.bounds[a][0] - center_arr[a]) * scale_arr[a],
                        center_arr[a] + (self.bounds[a][1] - center_arr[a]) * scale_arr[a],
                    )
                ),
                float(
                    max(
                        center_arr[a] + (self.bounds[a][0] - center_arr[a]) * scale_arr[a],
                        center_arr[a] + (self.bounds[a][1] - center_arr[a]) * scale_arr[a],
                    )
                ),
            )
            for a in range(3)
        )

        return SDFMesh._from_internal(
            vectors=new_vectors,
            face_normal=scaled_face_normals,
            corner_normals=scaled_corner_normals,
            vertices=new_vertices,
            faces=new_faces,
            bounds=new_bounds,
            crease_angle=self.crease_angle,
            sign_mode=self._sign_mode,
            sdf_evaluator=new_evaluator,
            is_warp_sdf=self._is_warp_sdf,
            supports_derivatives=supports_derivatives,
        )

    def uniform_boundary_points(self, n: int):
        """Compute the equi-spaced points on the boundary."""
        raise NotImplementedError(
            "'uniform_boundary_points' is not available in SDFMesh."
        )

    def _approximate_area(
        self,
        random: Literal["pseudo"] = "pseudo",
        criteria: Optional[Callable] = None,
        n_appr: int = 10000,
        rng: Optional[np.random.Generator] = None,
    ) -> float:
        """Approximate area with given `criteria` and `n_appr` points by Monte Carlo
        algorithm.

        NOTE: Every triangle gets at least one sample (see
        `_stratified_triangle_counts`), so the estimate does not silently drop
        the area of triangles that receive no point, which biased small-mesh
        areas low.

        Args:
            random (str, optional): Random method. Defaults to "pseudo".
            criteria (Optional[Callable]): Criteria function. Defaults to None.
            n_appr (int): Approximate number of points for estimating area. Defaults to 10000.
            rng (Optional[np.random.Generator]): Optional local random generator for pseudo sampling. Defaults to None.

        Returns:
            float: Approximation area with given criteria.
        """
        triangle_areas = self._triangle_areas
        total_area = float(triangle_areas.sum())
        if total_area <= 0.0:
            return 0.0
        if criteria is None and self._csg_spec is None:
            return total_area

        counts = _stratified_triangle_counts(triangle_areas, n_appr)
        # Keep float64 precision during CSG boundary classification so tiny features
        # next to a large operand's face are not erased by float32 tolerance inflation.
        points_f64, triangle_index = _sample_in_triangles(
            self.v0, self.v1, self.v2, counts, random, return_float64=True, rng=rng
        )

        passed = np.ones(points_f64.shape[0], dtype=bool)
        if criteria is not None:
            pts_crit = points_f64.astype(paddle.get_default_dtype())
            passed = criteria(*np.split(pts_crit, self.ndim, axis=1)).ravel().astype(bool)

        if self._csg_spec is not None and np.any(passed):
            kept = np.flatnonzero(passed)
            passed[kept] = self._csg_boundary_mask(points_f64[kept], triangle_index[kept])

        passed_per_triangle = np.bincount(
            triangle_index[passed], minlength=triangle_areas.shape[0]
        )
        return float((triangle_areas * passed_per_triangle / counts).sum())

    def _sample_boundary_core(
        self,
        n: int,
        random: str = "pseudo",
        criteria: Optional[Callable[..., np.ndarray]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Draw `n` valid boundary points, smooth normals, and per-point areas."""
        out_dtype = paddle.get_default_dtype()
        if n < 0:
            raise ValueError(f"n must be non-negative, but got {n}.")
        if n == 0:
            return (
                np.empty((0, 3), dtype=out_dtype),
                np.empty((0, 3), dtype=out_dtype),
                np.empty((0, 1), dtype=out_dtype),
            )

        triangle_area, triangle_prob = _triangle_area_and_prob(self._triangle_areas)
        total_area = float(triangle_area.sum())
        num_faces = len(triangle_prob)
        tri_cdf = np.cumsum(triangle_prob) if n < num_faces // 2 else None
        if tri_cdf is not None:
            tri_cdf[-1] = 1.0

        _size, _ntry, _nsuc = 0, 0, 0
        _nsample, _nvalid = 0, 0
        all_points = []
        all_tri_idx = []
        all_bary = []
        use_f64 = self._csg_spec is not None
        while _size < n:
            if tri_cdf is not None:
                chosen = np.searchsorted(tri_cdf, np.random.random(n), side="right")
                np.minimum(chosen, num_faces - 1, out=chosen)
                npoint_per_triangle = np.bincount(chosen, minlength=num_faces)
            else:
                npoint_per_triangle = np.random.multinomial(n, triangle_prob)

            points, triangle_index, bary = _sample_in_triangles(
                self.v0,
                self.v1,
                self.v2,
                npoint_per_triangle,
                random,
                return_barycentric=True,
                return_float64=use_f64,
            )

            if criteria is not None:
                pts_crit = points.astype(out_dtype) if use_f64 else points
                criteria_mask = (
                    criteria(*np.split(pts_crit, self.ndim, axis=1))
                    .ravel()
                    .astype(bool)
                )
                points = points[criteria_mask]
                triangle_index = triangle_index[criteria_mask]
                bary = bary[criteria_mask]

            if self._csg_spec is not None and len(points) > 0:
                csg_mask = self._csg_boundary_mask(points, triangle_index)
                points = points[csg_mask]
                triangle_index = triangle_index[csg_mask]
                bary = bary[csg_mask]

            if use_f64 and len(points) > 0:
                points = points.astype(out_dtype)

            _nsample += n
            _nvalid += len(points)

            remaining = n - _size
            if len(points) > remaining:
                sel = np.random.choice(len(points), remaining, replace=False)
                points = points[sel]
                triangle_index = triangle_index[sel]
                bary = bary[sel]

            if len(points) > 0:
                all_points.append(points)
                all_tri_idx.append(triangle_index)
                all_bary.append(bary)
                _size += len(points)
                _nsuc += 1

            _ntry += 1
            if (_ntry >= 1000 and _nsuc == 0) or _ntry >= 10000:
                raise ValueError(
                    "Sample boundary points failed, "
                    "please check correctness of geometry and given criteria."
                )

        final_points = np.concatenate(all_points, axis=0)
        final_tri_idx = np.concatenate(all_tri_idx, axis=0)
        final_bary = np.concatenate(all_bary, axis=0)

        final_normal = _interpolate_corner_normals(
            self._corner_normals,
            self.face_normal,
            final_tri_idx,
            final_bary,
            out_dtype,
        )

        # Shuffle once on the final kept set so output order is independent of
        # triangle index.
        order = np.random.permutation(n)
        final_points = final_points[order]
        final_normal = final_normal[order]

        if self._csg_spec is None and criteria is None:
            final_areas = np.full((n, 1), total_area / float(n), dtype=out_dtype)
        else:
            est_area = total_area * (_nvalid / _nsample)
            final_areas = np.full((n, 1), est_area / float(n), dtype=out_dtype)
        return final_points, final_normal, final_areas

    def random_boundary_points(
        self, n: int, random: str = "pseudo"
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self._sample_boundary_core(n, random)

    def sample_boundary(
        self,
        n: int,
        random: Literal["pseudo"] = "pseudo",
        criteria: Optional[Callable[..., np.ndarray]] = None,
        evenly: bool = False,
    ) -> Dict[str, np.ndarray]:
        # TODO(sensen): Support for time-dependent points(repeat data in time)
        if evenly:
            raise ValueError(
                "Can't sample evenly on mesh now, please set evenly=False."
            )
        out_dtype = paddle.get_default_dtype()
        all_points, all_normal, _ = self._sample_boundary_core(n, random, criteria)
        if n > 0:
            _appr_area = self._approximate_area(random, criteria)
            all_areas = np.full((n, 1), _appr_area / n, out_dtype)
        else:
            all_areas = np.empty((0, 1), dtype=out_dtype)

        x_dict = misc.convert_to_dict(all_points, self.dim_keys)
        normal_dict = misc.convert_to_dict(
            all_normal, [f"normal_{key}" for key in self.dim_keys if key != "t"]
        )
        area_dict = misc.convert_to_dict(all_areas, ["area"])
        return {**x_dict, **normal_dict, **area_dict}

    def _random_points_core(
        self, n: int, random: str = "pseudo", criteria=None, return_sdf: bool = False
    ):
        out_dtype = paddle.get_default_dtype()
        if n < 0:
            raise ValueError(f"n must be non-negative, but got {n}.")
        if n == 0:
            empty_p = np.empty((0, 3), dtype=out_dtype)
            empty_a = np.empty((0, 1), dtype=out_dtype)
            if return_sdf:
                return empty_p, empty_a, np.empty((0, 1), dtype=out_dtype)
            return empty_p, empty_a

        bmin = np.array([b[0] for b in self.bounds], dtype=np.float64)
        bspan = np.array([b[1] - b[0] for b in self.bounds], dtype=np.float64)
        cuboid_volume = float(np.prod(bspan))
        if np.any(bspan <= 0.0) or cuboid_volume <= 0.0:
            raise ValueError(
                "Sample interior points failed: geometry bounding box has zero volume."
            )

        _size, _ntry, _nsuc = 0, 0, 0
        _nsample, _nvalid = 0, 0
        qmc_drawn = 0
        max_qmc_drawn = max(n * 1024, 200_000)
        eps64 = float(np.finfo(np.float64).eps)
        all_points = []
        all_sdfs = []
        while _size < n:
            if random == "Hammersley":
                batch = n if _ntry == 0 else min(qmc_drawn * 2, max_qmc_drawn)
                if _ntry > 0 and batch <= qmc_drawn:
                    break
                u = sampler.sample(batch, 3, random).astype(np.float64)
                qmc_drawn = batch
                _size = 0
                _nsample = 0
                _nvalid = 0
                all_points.clear()
                all_sdfs.clear()
            else:
                if random in ("Halton", "Sobol") and qmc_drawn >= max_qmc_drawn:
                    break
                batch = n
                u = sampler.sample(batch, 3, random, skip=qmc_drawn).astype(np.float64)
                qmc_drawn += batch
            cand = (bmin + u * bspan).astype(out_dtype)
            if criteria is not None:
                criteria_mask = (
                    criteria(*np.split(cand, self.ndim, axis=1)).ravel().astype(bool)
                )
                cand = cand[criteria_mask]

            if len(cand) > 0:
                sdf_f64 = self._eval_sdf_raw(cand, compute_sdf_derivatives=False)
                cand_scale = np.maximum(
                    np.max(np.abs(cand.astype(np.float64)), axis=-1),
                    float(self.diam),
                )
                in_mask = sdf_f64.ravel() <= 16.0 * eps64 * cand_scale
                valid_points = cand[in_mask]
                valid_sdf = sdf_f64[in_mask] if return_sdf else None
            else:
                valid_points = cand
                valid_sdf = np.empty((0, 1), dtype=np.float64) if return_sdf else None

            _nvalid += len(valid_points)
            take = min(len(valid_points), n - _size)
            if take > 0:
                all_points.append(valid_points[:take])
                if return_sdf:
                    all_sdfs.append(valid_sdf[:take])
                _size += take
                _nsuc += 1

            _nsample += batch
            _ntry += 1
            if (_ntry >= 1000 and _nsuc == 0) or _ntry >= 10000:
                break

        if _size < n:
            raise ValueError(
                "Sample interior points failed, "
                "please check correctness of geometry and given criteria."
            )

        points = np.concatenate(all_points, axis=0)
        areas = np.full(
            (n, 1), cuboid_volume * (_nvalid / _nsample) / n, dtype=out_dtype
        )
        if return_sdf:
            sdf_out = np.concatenate(all_sdfs, axis=0).astype(out_dtype)
            return points, areas, sdf_out
        return points, areas

    def random_points(self, n: int, random: str = "pseudo", criteria=None):
        return self._random_points_core(n, random, criteria, return_sdf=False)

    def sample_interior(
        self,
        n: int,
        random: Literal["pseudo"] = "pseudo",
        criteria: Optional[Callable[..., np.ndarray]] = None,
        evenly: bool = False,
        compute_sdf_derivatives: bool = False,
    ):
        """
        Sample random points in the geometry and return those meet criteria.

        NOTE: sdf values returned by this function are negated because the weight in
        loss function should be positive.
        """
        if evenly:
            # TODO(sensen): Implement uniform sample for mesh interior.
            raise NotImplementedError(
                "uniformly sample for interior in mesh is not support yet, "
                "you may need to set evenly=False in config dict of constraint"
            )
        if compute_sdf_derivatives:
            points, areas = self._random_points_core(
                n, random, criteria, return_sdf=False
            )
            sdf, sdf_derives = self.sdf_func(points, compute_sdf_derivatives=True)
        else:
            # Reuse the exact SDF already evaluated during is_inside filtering (bit-identical).
            points, areas, sdf = self._random_points_core(
                n, random, criteria, return_sdf=True
            )

        x_dict = misc.convert_to_dict(points, self.dim_keys)
        area_dict = misc.convert_to_dict(areas, ("area",))

        # NOTE: add negative to the sdf values because weight should be positive.
        sdf_dict = misc.convert_to_dict(-sdf, ("sdf",))

        sdf_derives_dict = {}
        if compute_sdf_derivatives:
            # NOTE: Negate outward SDF derivatives to match grad(-sdf).
            sdf_derives_dict = misc.convert_to_dict(
                -sdf_derives, tuple(f"sdf__{key}" for key in self.dim_keys)
            )

        return {**x_dict, **area_dict, **sdf_dict, **sdf_derives_dict}

    def _csg_op(
        self,
        other: "SDFMesh",
        op: Literal["union", "difference", "intersection"],
    ) -> "SDFMesh":
        new_vectors = np.concatenate([self.vectors, other.vectors], axis=0)
        if op == "difference":
            new_normals = np.concatenate(
                [self.face_normal, -other.face_normal], axis=0
            )
            new_corner_normals = np.concatenate(
                [self._corner_normals, -other._corner_normals], axis=0
            )
        else:
            new_normals = np.concatenate([self.face_normal, other.face_normal], axis=0)
            new_corner_normals = np.concatenate(
                [self._corner_normals, other._corner_normals], axis=0
            )

        if op == "union":
            new_bounds = tuple(
                (
                    min(self.bounds[a][0], other.bounds[a][0]),
                    max(self.bounds[a][1], other.bounds[a][1]),
                )
                for a in range(3)
            )
        elif op == "difference":
            new_bounds = self.bounds
        else:  # intersection
            new_bounds = tuple(
                (
                    max(self.bounds[a][0], other.bounds[a][0]),
                    max(
                        max(self.bounds[a][0], other.bounds[a][0]),
                        min(self.bounds[a][1], other.bounds[a][1]),
                    ),
                )
                for a in range(3)
            )

        left_ref = self
        right_ref = other

        def new_sdf_func(points: np.ndarray, compute_sdf_derivatives: bool = False):
            # NOTE: Standard min/max CSG SDFs give exact zero-level sets and
            # exact outward gradients on smooth branches, while interior union
            # (and exterior difference/intersection) values are lower bounds.
            if compute_sdf_derivatives:
                sdf_self, deriv_self = left_ref._eval_sdf_raw(
                    points, compute_sdf_derivatives=True
                )
                sdf_other, deriv_other = right_ref._eval_sdf_raw(
                    points, compute_sdf_derivatives=True
                )
                if op == "union":
                    computed_sdf = np.minimum(sdf_self, sdf_other)
                    computed_deriv = np.where(
                        sdf_self <= sdf_other, deriv_self, deriv_other
                    )
                elif op == "difference":
                    computed_sdf = np.maximum(sdf_self, -sdf_other)
                    computed_deriv = np.where(
                        sdf_self >= -sdf_other, deriv_self, -deriv_other
                    )
                else:  # intersection
                    computed_sdf = np.maximum(sdf_self, sdf_other)
                    computed_deriv = np.where(
                        sdf_self >= sdf_other, deriv_self, deriv_other
                    )
                invalid = ~np.isfinite(computed_sdf).ravel()
                if np.any(invalid):
                    computed_deriv = np.array(computed_deriv, copy=True)
                    computed_deriv[invalid] = np.nan
                return computed_sdf, computed_deriv

            sdf_self = left_ref._eval_sdf_raw(points, compute_sdf_derivatives=False)
            sdf_other = right_ref._eval_sdf_raw(points, compute_sdf_derivatives=False)
            if op == "union":
                return np.minimum(sdf_self, sdf_other)
            if op == "difference":
                return np.maximum(sdf_self, -sdf_other)
            return np.maximum(sdf_self, sdf_other)

        vertices, faces = _weld_triangle_vectors(new_vectors)
        return SDFMesh._from_internal(
            vectors=new_vectors,
            face_normal=new_normals,
            corner_normals=new_corner_normals,
            vertices=vertices,
            faces=faces,
            bounds=new_bounds,
            crease_angle=min(self.crease_angle, other.crease_angle),
            sign_mode=self._sign_mode,
            sdf_evaluator=new_sdf_func,
            is_warp_sdf=self._is_warp_sdf and other._is_warp_sdf,
            supports_derivatives=True,
            csg_spec=(op, self, other),
        )

    def boundary_normal(self, x: np.ndarray) -> np.ndarray:
        out_dtype = paddle.get_default_dtype()
        x_arr = _validate_points_3d(x, arg_name="x")
        if x_arr.shape[0] == 0:
            return np.empty((0, 3), dtype=out_dtype)
        sdf, grads = self._eval_sdf_raw(x_arr, compute_sdf_derivatives=True)
        on_bnd = np.abs(sdf.ravel()) <= _boundary_tol(x_arr, self.diam)
        return np.where(on_bnd[:, None], grads, 0.0).astype(out_dtype)

    def union(self, other: geometry.Geometry):
        if isinstance(other, SDFMesh):
            return self._csg_op(other, "union")
        return super().union(other)

    def __or__(self, other: geometry.Geometry):
        return self.union(other)

    def __add__(self, other: geometry.Geometry):
        return self.union(other)

    def difference(self, other: geometry.Geometry):
        if isinstance(other, SDFMesh):
            return self._csg_op(other, "difference")
        return super().difference(other)

    def __sub__(self, other: geometry.Geometry):
        return self.difference(other)

    def intersection(self, other: geometry.Geometry):
        if isinstance(other, SDFMesh):
            return self._csg_op(other, "intersection")
        return super().intersection(other)

    def __and__(self, other: geometry.Geometry):
        return self.intersection(other)

    def __str__(self) -> str:
        """Return the name of class"""
        return ", ".join(
            [
                self.__class__.__name__,
                f"num_vertices = {self.num_vertices}",
                f"num_faces = {self.num_faces}",
                f"bounds = {self.bounds}",
                f"dim_keys = {self.dim_keys}",
            ]
        )


# Dihedral below this angle (degrees) treats adjacent faces as coplanar.
_COPLANAR_ANGLE_DEG = 0.05
# Minimum triangle count for a flat patch bordering curves (2-tri quads have count 2).
_MIN_FLAT_PATCH_FACES = 4
# Minimum area ratio of a flat patch over its largest smooth curved neighbor component.
_FLAT_PATCH_AREA_RATIO = 5.0
# Cosine threshold requiring donating flat-patch normals at a seam fan to agree.
_SEAM_DONOR_COS_TOL = 1.0 - 1e-4
# Chunk size for float64 BVH pseudonormal sign evaluation to stay cache-friendly.
_BVH_SIGN_CHUNK_SIZE = 65_536
# Chunk size for float64 Warp closest-point refinement to bound peak RAM.
_WARP_REFINE_CHUNK_SIZE = 250_000
# Relative Euclidean tolerance for classifying closest points onto vertices or edges.
_PSEUDONORMAL_DIST_TOL = 1e-12
# Target per-axis resolution (~64^3 voxels, ~262 KB bool mask) for conservative voxel prefiltering.
_VOXEL_PREFILTER_TARGET_RES = 64
# Minimum cumulative candidates before lazily building the conservative voxel prefilter.
_VOXEL_PREFILTER_MIN_CANDS = 250_000
# Skip voxel prefiltering when retained voxel fraction is too high to yield meaningful savings.
_VOXEL_PREFILTER_MAX_KEEP_FRAC = 0.85


class _VoxelPrefilter(NamedTuple):
    """Conservative 1-Lipschitz exterior-rejection grid for closed oriented meshes."""

    bmin: np.ndarray
    inv_dx: np.ndarray
    dims: Tuple[int, int, int]
    maybe_inside_flat: np.ndarray


def _is_closed_oriented_manifold(faces: np.ndarray, num_vertices: int) -> bool:
    """Return True if every undirected edge is shared by exactly 2 oppositely oriented faces."""
    if faces.size == 0 or num_vertices <= 0:
        return False
    half_edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    lo = np.minimum(half_edges[:, 0], half_edges[:, 1]).astype(np.int64)
    hi = np.maximum(half_edges[:, 0], half_edges[:, 1]).astype(np.int64)
    if np.any(lo == hi):
        return False
    keys = lo * (int(num_vertices) + 1) + hi
    _, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    if not np.all(counts == 2):
        return False
    orient = np.where(half_edges[:, 0] < half_edges[:, 1], 1, -1)
    return bool(np.all(np.bincount(inv, weights=orient) == 0))


def _voxel_grid_dims(bspan: np.ndarray) -> Tuple[int, int, int]:
    """Compute aspect-ratio-aware 3D voxel counts bounded by `_VOXEL_PREFILTER_TARGET_RES ** 3`."""
    log_budget = float(np.log(_VOXEL_PREFILTER_TARGET_RES**3))
    log_span = np.log(bspan)
    dims = np.ones(3, dtype=np.int64)
    free = np.ones(3, dtype=bool)
    for _ in range(3):
        free_idx = np.flatnonzero(free)
        log_raw = (
            log_span[free_idx]
            + (log_budget - float(np.sum(log_span[free_idx]))) / free_idx.size
        )
        clamped_low = log_raw < 0.0
        if np.any(clamped_low):
            free[free_idx[clamped_low]] = False
            continue
        dims[free_idx] = np.maximum(
            1, np.floor(np.exp(log_raw) + 1e-12).astype(np.int64)
        )
        break
    return int(dims[0]), int(dims[1]), int(dims[2])


def _filter_candidates_by_voxels(cand: np.ndarray, pf: _VoxelPrefilter) -> np.ndarray:
    """Return boolean mask keeping all bounding-box candidates not proven strictly exterior."""
    num_pts = cand.shape[0]
    keep = np.empty(num_pts, dtype=bool)
    nx, ny, nz = pf.dims
    bx, by, bz = float(pf.bmin[0]), float(pf.bmin[1]), float(pf.bmin[2])
    ix_s, iy_s, iz_s = float(pf.inv_dx[0]), float(pf.inv_dx[1]), float(pf.inv_dx[2])
    grid = pf.maybe_inside_flat

    # Process in cache-sized chunks to avoid allocating full-batch float64 copies.
    for start in range(0, num_pts, _BVH_SIGN_CHUNK_SIZE):
        end = min(start + _BVH_SIGN_CHUNK_SIZE, num_pts)
        c64 = cand[start:end].astype(np.float64)
        ix = np.clip((c64[:, 0] - bx) * ix_s, 0.0, float(nx - 1)).astype(np.int32)
        iy = np.clip((c64[:, 1] - by) * iy_s, 0.0, float(ny - 1)).astype(np.int32)
        iz = np.clip((c64[:, 2] - bz) * iz_s, 0.0, float(nz - 1)).astype(np.int32)
        keep[start:end] = grid[(ix * ny + iy) * nz + iz]
    return keep


class _BVHSignCache(NamedTuple):
    """Precomputed per-face geometry for vectorized BVH pseudonormal sign evaluation."""

    v0: np.ndarray
    v1: np.ndarray
    v2: np.ndarray
    e0: np.ndarray
    e1: np.ndarray
    e2: np.ndarray
    inv_e0: np.ndarray
    inv_e1: np.ndarray
    inv_e2: np.ndarray
    edge_scale: np.ndarray
    tri_max_abs: np.ndarray


class _TriangleGSBasis(NamedTuple):
    """Precomputed Gram-Schmidt orthogonal triangle bases for closest-point queries."""

    e1: np.ndarray
    e2: np.ndarray
    u1: np.ndarray
    u2: np.ndarray
    c: np.ndarray
    inv_l1: np.ndarray
    inv_l2p: np.ndarray
    degen: np.ndarray


def _validate_scale_and_center(scale, center) -> Tuple[np.ndarray, np.ndarray]:
    """Validate 3D scale factors (scalar or length-3 finite non-zero) and center."""
    scale_arr = np.asarray(scale, dtype=np.float64)
    if scale_arr.ndim == 0:
        scale_arr = np.full(3, float(scale_arr), dtype=np.float64)
    elif scale_arr.shape != (3,):
        raise ValueError(
            f"arg `scale` must be a scalar or shape-(3,) sequence, "
            f"but got shape {scale_arr.shape}"
        )
    if not np.all(np.isfinite(scale_arr)) or np.any(scale_arr == 0.0):
        raise ValueError(
            f"arg `scale` must be finite and non-zero in every axis, but got {scale}"
        )

    center_arr = np.asarray(center, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite(center_arr)):
        raise ValueError(
            f"arg `center` must contain finite values, but got {center}"
        )
    return scale_arr, center_arr


def _validate_points_3d(
    points: np.ndarray, arg_name: str = "points", dtype=None
) -> np.ndarray:
    """Validate and normalize 3D point input to a 2D array of shape [N, 3]."""
    raw = np.asarray(points, dtype=dtype) if dtype is not None else np.asarray(points)
    if raw.size == 0:
        if raw.ndim == 2 and raw.shape[1] != 3:
            raise ValueError(
                f"arg `{arg_name}` must have shape [N, 3], but got {raw.shape}"
            )
        return np.empty((0, 3), dtype=raw.dtype)
    pts = np.atleast_2d(raw)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(
            f"arg `{arg_name}` must have shape [N, 3], but got {pts.shape}"
        )
    return pts


def _triangle_area_and_prob(
    triangle_areas: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return per-triangle areas and normalized sampling probabilities."""
    total_area = float(triangle_areas.sum())
    if total_area <= 0.0:
        raise ValueError(
            "Cannot sample boundary points on a mesh with zero surface area."
        )
    prob = triangle_areas / total_area
    return triangle_areas, prob / float(prob.sum())


def _interpolate_corner_normals(
    corner_normals: np.ndarray,
    face_normal: np.ndarray,
    triangle_index: np.ndarray,
    bary: np.ndarray,
    out_dtype,
) -> np.ndarray:
    """Interpolate smooth corner normals with barycentric weights and normalize."""
    interp_normal = np.einsum("ij,ijk->ik", bary, corner_normals[triangle_index])
    return _safe_normalize(
        interp_normal, fallback=face_normal[triangle_index]
    ).astype(out_dtype)


def _dot3(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fast unrolled 3D row-wise dot product."""
    return a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1] + a[:, 2] * b[:, 2]


def _prepare_bvh_sign_cache(vectors: np.ndarray) -> _BVHSignCache:
    """Precompute per-face edge vectors, inverse squared lengths, and scales once."""
    v = np.asarray(vectors, dtype=np.float64)
    v0, v1, v2 = v[:, 0], v[:, 1], v[:, 2]
    e0 = v2 - v1
    e1 = v0 - v2
    e2 = v1 - v0
    d2_e0 = _dot3(e0, e0)
    d2_e1 = _dot3(e1, e1)
    d2_e2 = _dot3(e2, e2)
    inv_e0 = np.divide(1.0, d2_e0, out=np.zeros(len(v)), where=d2_e0 > 0.0)
    inv_e1 = np.divide(1.0, d2_e1, out=np.zeros(len(v)), where=d2_e1 > 0.0)
    inv_e2 = np.divide(1.0, d2_e2, out=np.zeros(len(v)), where=d2_e2 > 0.0)
    edge_scale = np.maximum(
        np.max(np.abs(e2), axis=-1),
        np.max(np.abs(e1), axis=-1),
    )
    tri_max_abs = np.max(np.abs(v), axis=(1, 2))
    return _BVHSignCache(
        v0=v0,
        v1=v1,
        v2=v2,
        e0=e0,
        e1=e1,
        e2=e2,
        inv_e0=inv_e0,
        inv_e1=inv_e1,
        inv_e2=inv_e2,
        edge_scale=edge_scale,
        tri_max_abs=tri_max_abs,
    )


def _point_to_segment_dist_sq_cached(
    points: np.ndarray, seg_a: np.ndarray, edge: np.ndarray, inv_len_sq: np.ndarray
) -> np.ndarray:
    offset = points - seg_a
    proj = np.clip(_dot3(offset, edge) * inv_len_sq, 0.0, 1.0)
    dx = offset[:, 0] - proj * edge[:, 0]
    dy = offset[:, 1] - proj * edge[:, 1]
    dz = offset[:, 2] - proj * edge[:, 2]
    return dx * dx + dy * dy + dz * dz


def _signed_distance_from_lookup_f64(
    pts_f64: np.ndarray,
    sq_dists: np.ndarray,
    face_idx: np.ndarray,
    closest: np.ndarray,
    vectors: np.ndarray,
    faces: np.ndarray,
    face_normals: np.ndarray,
    vertex_normals: np.ndarray,
    edge_normals: np.ndarray,
    edge_map: np.ndarray,
    cache: Optional[_BVHSignCache] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute signed distance and pseudonormals in float64 from BVH lookup outputs."""
    num_points = pts_f64.shape[0]
    num_faces = faces.shape[0]
    sdf = np.empty((num_points,), dtype=np.float64)
    closest_normal = np.empty((num_points, 3), dtype=np.float64)
    eps64 = float(np.finfo(np.float64).eps)
    if cache is None:
        cache = _prepare_bvh_sign_cache(vectors)

    # Process queries in cache-sized chunks to bound temporary memory.
    for start in range(0, num_points, _BVH_SIGN_CHUNK_SIZE):
        end = min(start + _BVH_SIGN_CHUNK_SIZE, num_points)
        p_chunk = pts_f64[start:end]
        fi_chunk = face_idx[start:end]
        cp_chunk = closest[start:end]

        v0 = cache.v0[fi_chunk]
        v1 = cache.v1[fi_chunk]
        v2 = cache.v2[fi_chunk]

        coord_scale = np.maximum(
            np.max(np.abs(cp_chunk), axis=-1), cache.tri_max_abs[fi_chunk]
        )
        tol = np.maximum(
            _PSEUDONORMAL_DIST_TOL * cache.edge_scale[fi_chunk],
            16.0 * eps64 * coord_scale,
        )
        tol_sq = tol * tol

        # Classify vertices first, then evaluate edges only on non-vertex points.
        dv0 = cp_chunk - v0
        dv1 = cp_chunk - v1
        dv2 = cp_chunk - v2
        d2_v0 = _dot3(dv0, dv0)
        d2_v1 = _dot3(dv1, dv1)
        d2_v2 = _dot3(dv2, dv2)
        is_vert = np.minimum(np.minimum(d2_v0, d2_v1), d2_v2) <= tol_sq

        n_pseudo = face_normals[fi_chunk].copy()

        non_vert = np.flatnonzero(~is_vert)
        if non_vert.size > 0:
            fi_nv = fi_chunk[non_vert]
            cp_nv = cp_chunk[non_vert]
            d2_e0 = _point_to_segment_dist_sq_cached(
                cp_nv, v1[non_vert], cache.e0[fi_nv], cache.inv_e0[fi_nv]
            )
            d2_e1 = _point_to_segment_dist_sq_cached(
                cp_nv, v2[non_vert], cache.e1[fi_nv], cache.inv_e1[fi_nv]
            )
            d2_e2 = _point_to_segment_dist_sq_cached(
                cp_nv, v0[non_vert], cache.e2[fi_nv], cache.inv_e2[fi_nv]
            )
            is_edge_nv = np.minimum(np.minimum(d2_e0, d2_e1), d2_e2) <= tol_sq[non_vert]
            if np.any(is_edge_nv):
                e_sub = np.flatnonzero(is_edge_nv)
                edge_pts = non_vert[e_sub]
                opp_corner = np.where(
                    d2_e0[e_sub] <= d2_e1[e_sub],
                    np.where(d2_e0[e_sub] <= d2_e2[e_sub], 0, 2),
                    np.where(d2_e1[e_sub] <= d2_e2[e_sub], 1, 2),
                )
                # libigl stores EMAP in column-major order: face + opp_corner * num_faces.
                n_pseudo[edge_pts] = edge_normals[
                    edge_map[fi_chunk[edge_pts] + opp_corner * num_faces]
                ]

        if np.any(is_vert):
            vert_pts = np.flatnonzero(is_vert)
            vert_corner = np.where(
                d2_v0[vert_pts] <= d2_v1[vert_pts],
                np.where(d2_v0[vert_pts] <= d2_v2[vert_pts], 0, 2),
                np.where(d2_v1[vert_pts] <= d2_v2[vert_pts], 1, 2),
            )
            n_pseudo[vert_pts] = vertex_normals[faces[fi_chunk[vert_pts], vert_corner]]

        dot = _dot3(p_chunk - cp_chunk, n_pseudo)
        dist = np.sqrt(np.maximum(sq_dists[start:end], 0.0))
        sdf[start:end] = np.where(dot >= 0.0, dist, -dist)
        closest_normal[start:end] = n_pseudo

    return sdf, closest_normal


def _safe_normalize(
    vectors: np.ndarray, fallback: Optional[np.ndarray] = None
) -> np.ndarray:
    """Normalize vectors along the last axis without overflow or underflow."""
    vecs = np.asarray(vectors, dtype=np.float64)
    scale = np.max(np.abs(vecs), axis=-1, keepdims=True)
    nonzero = scale > 0.0
    safe_scale = np.where(nonzero, scale, 1.0)
    scaled = vecs / safe_scale
    norm = np.linalg.norm(scaled, axis=-1, keepdims=True)
    valid = nonzero & (norm > 0.0)
    unit = np.where(valid, scaled / np.where(valid, norm, 1.0), 0.0)
    if fallback is not None:
        fallback_arr = np.broadcast_to(
            np.asarray(fallback, dtype=np.float64), vecs.shape
        )
        unit = np.where(valid, unit, fallback_arr)
    return unit


def _compute_face_normals(vectors: np.ndarray) -> np.ndarray:
    """Compute scale-invariant float64 unit face normals for triangles of shape [F, 3, 3]."""
    tri = np.asarray(vectors, dtype=np.float64)
    if tri.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float64)
    edge1 = tri[:, 1] - tri[:, 0]
    edge2 = tri[:, 2] - tri[:, 0]
    scale = np.maximum(
        np.max(np.abs(edge1), axis=-1, keepdims=True),
        np.max(np.abs(edge2), axis=-1, keepdims=True),
    )
    safe_scale = np.where(scale > 0.0, scale, 1.0)
    return _safe_normalize(np.cross(edge1 / safe_scale, edge2 / safe_scale))


def _find_manifold_edges(
    faces: np.ndarray, valid_face: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Find interior manifold edges (exactly two valid incident faces) and matched corners."""
    num_faces = faces.shape[0]
    edge_v0 = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    edge_v1 = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    edge_face = np.tile(np.arange(num_faces, dtype=np.int64), 3)
    edge_corner0 = np.repeat(np.array([0, 1, 2], dtype=np.int64), num_faces)
    edge_corner1 = (edge_corner0 + 1) % 3

    low_vert = np.minimum(edge_v0, edge_v1)
    high_vert = np.maximum(edge_v0, edge_v1)
    num_verts = int(faces.max()) + 1
    edge_key = low_vert * num_verts + high_vert
    order = np.argsort(edge_key, kind="mergesort")
    sorted_keys = edge_key[order]

    change = np.empty(sorted_keys.shape[0] + 1, dtype=bool)
    change[0] = True
    change[-1] = True
    change[1:-1] = sorted_keys[1:] != sorted_keys[:-1]
    boundaries = np.flatnonzero(change)
    starts = boundaries[:-1]
    counts = np.diff(boundaries)
    manifold_starts = starts[counts == 2]

    idx_a = order[manifold_starts]
    idx_b = order[manifold_starts + 1]
    face_a = edge_face[idx_a]
    face_b = edge_face[idx_b]
    valid_edge = (face_a != face_b) & valid_face[face_a] & valid_face[face_b]
    idx_a = idx_a[valid_edge]
    idx_b = idx_b[valid_edge]
    face_a = face_a[valid_edge]
    face_b = face_b[valid_edge]

    same_dir = edge_v0[idx_a] == edge_v0[idx_b]
    corner_a0 = 3 * face_a + edge_corner0[idx_a]
    corner_a1 = 3 * face_a + edge_corner1[idx_a]
    corner_b0 = 3 * face_b + np.where(same_dir, edge_corner0[idx_b], edge_corner1[idx_b])
    corner_b1 = 3 * face_b + np.where(same_dir, edge_corner1[idx_b], edge_corner0[idx_b])
    return face_a, face_b, corner_a0, corner_a1, corner_b0, corner_b1


def _classify_flat_faces(
    num_faces: int,
    face_a: np.ndarray,
    face_b: np.ndarray,
    dihedral_rad: np.ndarray,
    face_areas: np.ndarray,
    crease_rad: float,
) -> np.ndarray:
    """Identify planar patches whose normals should not bleed into curved neighbors."""
    coplanar_rad = np.radians(_COPLANAR_ANGLE_DEG)
    is_coplanar = dihedral_rad < coplanar_rad
    is_smooth_curved = (~is_coplanar) & (dihedral_rad <= crease_rad)

    coplanar_face_a = face_a[is_coplanar]
    coplanar_face_b = face_b[is_coplanar]
    coplanar_graph = sparse.coo_matrix(
        (
            np.ones(coplanar_face_a.shape[0], dtype=np.int8),
            (coplanar_face_a, coplanar_face_b),
        ),
        shape=(num_faces, num_faces),
    )
    num_comp, comp_id = connected_components(coplanar_graph, directed=False)
    comp_count = np.bincount(comp_id, minlength=num_comp)
    comp_area = np.bincount(comp_id, weights=face_areas, minlength=num_comp)

    max_curved_nbr_area = np.zeros(num_comp, dtype=np.float64)
    if np.any(is_smooth_curved):
        curved_comp_a = comp_id[face_a[is_smooth_curved]]
        curved_comp_b = comp_id[face_b[is_smooth_curved]]
        np.maximum.at(max_curved_nbr_area, curved_comp_a, comp_area[curved_comp_b])
        np.maximum.at(max_curved_nbr_area, curved_comp_b, comp_area[curved_comp_a])

    comp_is_flat = (max_curved_nbr_area == 0.0) | (
        (comp_count >= _MIN_FLAT_PATCH_FACES)
        & (comp_area > _FLAT_PATCH_AREA_RATIO * max_curved_nbr_area)
    )
    return comp_is_flat[comp_id]


def _compute_corner_normals(
    vertices: np.ndarray,
    faces: np.ndarray,
    face_normals: np.ndarray,
    crease_angle: float = 30.0,
) -> np.ndarray:
    """Compute per-face corner normals with crease splitting and planar-patch preservation."""
    num_faces = face_normals.shape[0]
    if num_faces == 0 or crease_angle == 0.0:
        return np.broadcast_to(face_normals[:, None, :], (num_faces, 3, 3)).copy()

    verts = np.asarray(vertices, dtype=np.float64)
    faces_i64 = np.asarray(faces, dtype=np.int64)
    valid_face = np.linalg.norm(face_normals, axis=-1) > 0.0

    (
        face_a,
        face_b,
        corner_a0,
        corner_a1,
        corner_b0,
        corner_b1,
    ) = _find_manifold_edges(faces_i64, valid_face)
    if face_a.shape[0] == 0:
        return np.broadcast_to(face_normals[:, None, :], (num_faces, 3, 3)).copy()

    tri_verts = verts[faces_i64]
    # Compute scale from referenced face vertices so unreferenced outlier vertices
    # cannot underflow face areas to zero.
    mesh_scale = float(
        np.max(tri_verts.max(axis=(0, 1)) - tri_verts.min(axis=(0, 1)))
    )
    if not np.isfinite(mesh_scale) or mesh_scale <= 0.0:
        mesh_scale = 1.0
    face_areas = 0.5 * np.linalg.norm(
        np.cross(
            (tri_verts[:, 1] - tri_verts[:, 0]) / mesh_scale,
            (tri_verts[:, 2] - tri_verts[:, 0]) / mesh_scale,
        ),
        axis=-1,
    )

    normal_a = face_normals[face_a]
    normal_b = face_normals[face_b]
    dihedral_rad = np.arctan2(
        np.linalg.norm(np.cross(normal_a, normal_b), axis=-1),
        np.sum(normal_a * normal_b, axis=-1),
    )
    crease_rad = np.radians(crease_angle)
    coplanar_rad = np.radians(_COPLANAR_ANGLE_DEG)
    is_smooth_curved = (dihedral_rad >= coplanar_rad) & (dihedral_rad <= crease_rad)

    is_flat_face = (
        _classify_flat_faces(
            num_faces, face_a, face_b, dihedral_rad, face_areas, crease_rad
        )
        & valid_face
    )

    keep_smooth = (
        (~is_flat_face[face_a]) & (~is_flat_face[face_b]) & (dihedral_rad <= crease_rad)
    )
    seam_mask = is_smooth_curved & (is_flat_face[face_a] != is_flat_face[face_b])
    if not np.any(keep_smooth) and not np.any(seam_mask):
        return np.broadcast_to(face_normals[:, None, :], (num_faces, 3, 3)).copy()

    # Smooth corner-fan connected components across non-flat smooth edges.
    num_corners = 3 * num_faces
    u_nodes = np.concatenate([corner_a0[keep_smooth], corner_a1[keep_smooth]])
    v_nodes = np.concatenate([corner_b0[keep_smooth], corner_b1[keep_smooth]])
    corner_graph = sparse.coo_matrix(
        (np.ones(u_nodes.shape[0], dtype=np.int8), (u_nodes, v_nodes)),
        shape=(num_corners, num_corners),
    )
    num_fans, fan_id = connected_components(corner_graph, directed=False)

    # Interior corner angles via stable atan2(|u x v|, u . v) for angle-weighted fans.
    corner_angles = np.zeros((num_faces, 3), dtype=np.float64)
    for k in range(3):
        edge_a = _safe_normalize(tri_verts[:, (k + 1) % 3] - tri_verts[:, k])
        edge_b = _safe_normalize(tri_verts[:, (k + 2) % 3] - tri_verts[:, k])
        corner_angles[:, k] = np.arctan2(
            np.linalg.norm(np.cross(edge_a, edge_b), axis=-1),
            np.sum(edge_a * edge_b, axis=-1),
        )

    weights = corner_angles.reshape(-1)
    face_normals_per_corner = np.repeat(face_normals, 3, axis=0)
    weighted_normals = face_normals_per_corner * weights[:, None]
    fan_sum = np.empty((num_fans, 3), dtype=np.float64)
    for axis in range(3):
        fan_sum[:, axis] = np.bincount(
            fan_id, weights=weighted_normals[:, axis], minlength=num_fans
        )
    corner_normals_flat = _safe_normalize(
        fan_sum[fan_id], fallback=face_normals_per_corner
    )

    # Preserve exact flat-patch normals.
    is_flat_corner = np.repeat(is_flat_face, 3)
    corner_normals_flat[is_flat_corner] = face_normals_per_corner[is_flat_corner]

    # Donate flat-patch normals to tangent curved seam fans when all donors agree.
    if np.any(seam_mask):
        a_is_flat = is_flat_face[face_a[seam_mask]]
        flat_faces = np.where(a_is_flat, face_a[seam_mask], face_b[seam_mask])
        curved_c0 = np.where(a_is_flat, corner_b0[seam_mask], corner_a0[seam_mask])
        curved_c1 = np.where(a_is_flat, corner_b1[seam_mask], corner_a1[seam_mask])

        donor_fan_ids = np.concatenate([fan_id[curved_c0], fan_id[curved_c1]])
        donor_normals = np.concatenate(
            [face_normals[flat_faces], face_normals[flat_faces]], axis=0
        )
        donor_count = np.bincount(donor_fan_ids, minlength=num_fans)
        donor_sum = np.empty((num_fans, 3), dtype=np.float64)
        for axis in range(3):
            donor_sum[:, axis] = np.bincount(
                donor_fan_ids, weights=donor_normals[:, axis], minlength=num_fans
            )
        donor_mean = _safe_normalize(donor_sum)
        donors_agree = (
            np.sum(donor_normals * donor_mean[donor_fan_ids], axis=-1)
            > _SEAM_DONOR_COS_TOL
        )
        fan_conflict = np.zeros(num_fans, dtype=bool)
        np.logical_or.at(fan_conflict, donor_fan_ids, ~donors_agree)

        valid_donated_fan = (donor_count > 0) & (~fan_conflict)
        apply_mask = valid_donated_fan[fan_id] & (~is_flat_corner)
        corner_normals_flat[apply_mask] = donor_mean[fan_id[apply_mask]]

    return corner_normals_flat.reshape(num_faces, 3, 3)


def _barycentric_coords(
    points: np.ndarray, v0: np.ndarray, v1: np.ndarray, v2: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Project points onto triangles via scale-normalized cross-product areas."""
    edge1 = v1 - v0
    edge2 = v2 - v0
    scale = np.maximum(
        np.max(np.abs(edge1), axis=-1, keepdims=True),
        np.max(np.abs(edge2), axis=-1, keepdims=True),
    )
    safe_scale = np.where(scale > 0.0, scale, 1.0)
    e1 = edge1 / safe_scale
    e2 = edge2 / safe_scale
    disp = (points - v0) / safe_scale
    normal = np.cross(e1, e2)
    normal_len = np.linalg.norm(normal, axis=-1)
    valid = (scale[..., 0] > 0.0) & (normal_len > 1e-12)
    safe_len = np.where(valid, normal_len, 1.0)
    unit_n = normal / safe_len[..., None]
    u = np.where(valid, np.sum(np.cross(disp, e2) * unit_n, axis=-1) / safe_len, 0.0)
    v = np.where(valid, np.sum(np.cross(e1, disp) * unit_n, axis=-1) / safe_len, 0.0)
    return np.stack([1.0 - u - v, u, v], axis=-1), valid


def _transfer_csg_corner_normals(
    child_vectors: np.ndarray,
    child_face_normals: np.ndarray,
    source_faces: np.ndarray,
    parent1_vectors: np.ndarray,
    parent1_face_normals: np.ndarray,
    parent1_corner_normals: np.ndarray,
    parent2_vectors: np.ndarray,
    parent2_face_normals: np.ndarray,
    parent2_corner_normals: np.ndarray,
    flip_m2: bool = False,
) -> Optional[np.ndarray]:
    """Transfer smooth corner normals from CSG parent meshes via `source_face`."""
    num_child = child_vectors.shape[0]
    if num_child == 0:
        return np.empty((0, 3, 3), dtype=np.float64)

    num_parent1 = parent1_vectors.shape[0]
    num_parent2 = parent2_vectors.shape[0]
    sf_f64 = np.asarray(source_faces, dtype=np.float64).ravel()
    if sf_f64.shape[0] != num_child or not np.all(np.isfinite(sf_f64)):
        return None
    source_face_idx = np.rint(sf_f64).astype(np.int64)
    if np.any(source_face_idx < 0) or np.any(
        source_face_idx >= num_parent1 + num_parent2
    ):
        return None

    all_vectors = np.concatenate(
        [
            np.asarray(parent1_vectors, dtype=np.float64),
            np.asarray(parent2_vectors, dtype=np.float64),
        ],
        axis=0,
    )
    all_face_normals = np.concatenate(
        [
            np.asarray(parent1_face_normals, dtype=np.float64),
            np.asarray(parent2_face_normals, dtype=np.float64),
        ],
        axis=0,
    )
    all_corner_normals = np.concatenate(
        [
            np.asarray(parent1_corner_normals, dtype=np.float64),
            np.asarray(parent2_corner_normals, dtype=np.float64),
        ],
        axis=0,
    )
    parent_v0 = all_vectors[source_face_idx, 0]
    parent_v1 = all_vectors[source_face_idx, 1]
    parent_v2 = all_vectors[source_face_idx, 2]
    parent_face_normals = all_face_normals[source_face_idx]
    parent_corner_normals = all_corner_normals[source_face_idx]

    bary, valid = _barycentric_coords(
        child_vectors,
        parent_v0[:, None, :],
        parent_v1[:, None, :],
        parent_v2[:, None, :],
    )
    interpolated = np.einsum("fck,fkd->fcd", bary, parent_corner_normals)

    dot_fn = np.sum(child_face_normals * parent_face_normals, axis=-1)
    from_m2 = source_face_idx >= num_parent1
    default_sign = np.where(flip_m2 & from_m2, -1.0, 1.0)
    sign = np.where(
        np.abs(dot_fn) > 1e-6,
        np.where(dot_fn < 0.0, -1.0, 1.0),
        default_sign,
    )
    interpolated = interpolated * sign[:, None, None]

    child_fn_corners = np.broadcast_to(
        child_face_normals[:, None, :], (num_child, 3, 3)
    )
    interpolated = np.where(valid[:, :, None], interpolated, child_fn_corners)
    return _safe_normalize(interpolated, fallback=child_fn_corners)


def area_of_triangles(v0, v1, v2):
    """Compute the area of triangles by the scale-normalized cross-product formula.

    NOTE: Heron's formula is not used here because the epsilon guards it needs
    (to stay real-valued) inflate the area of tiny/thin triangles by up to
    several times, which misallocates boundary samples across triangles.

    Args:
        v0 (np.ndarray): Coordinates of the first vertex of each triangle, shape [N, 3].
        v1 (np.ndarray): Coordinates of the second vertex of each triangle, shape [N, 3].
        v2 (np.ndarray): Coordinates of the third vertex of each triangle, shape [N, 3].

    Returns:
        np.ndarray: Area of each triangle with shape [N, ].
    """
    e1 = np.asarray(v1, dtype=np.float64) - np.asarray(v0, dtype=np.float64)
    e2 = np.asarray(v2, dtype=np.float64) - np.asarray(v0, dtype=np.float64)
    scale = np.maximum(
        np.max(np.abs(e1), axis=-1, keepdims=True),
        np.max(np.abs(e2), axis=-1, keepdims=True),
    )
    safe_scale = np.where(scale > 0.0, scale, 1.0)
    cross = np.cross(e1 / safe_scale, e2 / safe_scale)
    s = scale[..., 0]
    return 0.5 * s * s * np.linalg.norm(cross, axis=-1)


def _stratified_triangle_counts(triangle_areas: np.ndarray, n_appr: int) -> np.ndarray:
    """Area-proportional sample allocation per triangle with a floor of one point.

    Allocating samples to triangles by area alone leaves tiny triangles with
    zero samples with high probability, which biases a Monte Carlo area estimate
    low (their whole area is silently dropped). Giving every triangle at least
    one point avoids this.

    Args:
        triangle_areas (np.ndarray): Area of each triangle with shape of [N, ].
        n_appr (int): Approximate total number of points to allocate.

    Returns:
        np.ndarray: Number of points to sample in each triangle with shape of [N, ].
    """
    total_area = triangle_areas.sum()
    return np.maximum(
        1, np.floor(n_appr * triangle_areas / total_area).astype(np.int64)
    )


def _sample_in_triangles(
    v0,
    v1,
    v2,
    counts,
    random="pseudo",
    return_barycentric: bool = False,
    return_float64: bool = False,
    rng: Optional[np.random.Generator] = None,
):
    """Uniformly sample points inside many triangles in one vectorized pass."""
    triangle_index = np.repeat(np.arange(counts.shape[0]), counts)
    n_points = triangle_index.shape[0]
    pts_dtype = np.float64 if return_float64 else paddle.get_default_dtype()
    if n_points == 0:
        empty_pts = np.empty((0, 3), dtype=pts_dtype)
        if return_barycentric:
            return empty_pts, triangle_index, np.empty((0, 3), dtype=np.float64)
        return empty_pts, triangle_index

    if rng is not None and random == "pseudo":
        uv = rng.random((n_points, 2))
    else:
        uv = sampler.sample(n_points, 2, random).astype(np.float64)
    s1 = np.sqrt(uv[:, 0])
    r2 = uv[:, 1]
    w2 = s1 * r2
    w1 = s1 - w2

    # Compute per-face edge vectors on [F, 3] before gathering [N, 3] samples.
    v0_f64 = np.asarray(v0, dtype=np.float64)
    e1_all = np.asarray(v1, dtype=np.float64) - v0_f64
    e2_all = np.asarray(v2, dtype=np.float64) - v0_f64
    # NOTE: this form keeps points on planar triangles exactly on their plane:
    # the edge vectors (v1 - v0), (v2 - v0) have a zero component along the
    # plane normal, so the normal coordinate of every sample equals v0's.
    points = (
        v0_f64[triangle_index]
        + w1[:, None] * e1_all[triangle_index]
        + w2[:, None] * e2_all[triangle_index]
    )
    if not return_float64:
        points = points.astype(paddle.get_default_dtype())
    if return_barycentric:
        bary = np.column_stack((1.0 - s1, w1, w2))
        return points, triangle_index, bary
    return points, triangle_index


def sample_in_triangle(v0, v1, v2, n, random="pseudo", criteria=None):
    """Uniformly sample n points in a 3D triangle defined by vertices v0, v1, v2.

    https://math.stackexchange.com/questions/18686/uniform-random-point-in-triangle

    Args:
        v0 (np.ndarray): Coordinates of the first vertex of the triangle, shape [3, ].
        v1 (np.ndarray): Coordinates of the second vertex of the triangle, shape [3, ].
        v2 (np.ndarray): Coordinates of the third vertex of the triangle, shape [3, ].
        n (int): Number of points to be sampled.
        random (Literal["pseudo", "Halton", "Hammersley", "LHS", "Sobol"], optional):
            Random sampling method. Defaults to "pseudo".
        criteria (Optional[Callable[..., np.ndarray]], optional): Criteria function
            to filter sampled points. Defaults to None.

    Returns:
        np.ndarray: Coordinates of sampled points with shape [n, 3].
    """
    out_dtype = paddle.get_default_dtype()
    if n < 0:
        raise ValueError(f"n must be non-negative, but got {n}.")
    if n == 0:
        return np.empty((0, 3), dtype=out_dtype)
    _v0 = np.asarray(v0, dtype=np.float64)
    _e1 = np.asarray(v1, dtype=np.float64) - _v0
    _e2 = np.asarray(v2, dtype=np.float64) - _v0
    all_points = []
    _size, _ntry, _nsuc, qmc_drawn = 0, 0, 0, 0
    max_qmc_drawn = max(n * 1024, 200_000)
    while _size < n:
        if random == "Hammersley":
            batch = n if _ntry == 0 else min(qmc_drawn * 2, max_qmc_drawn)
            if _ntry > 0 and batch <= qmc_drawn:
                break
            uv = sampler.sample(batch, 2, random).astype(np.float64)
            qmc_drawn = batch
            _size = 0
            all_points.clear()
        else:
            if random in ("Halton", "Sobol") and qmc_drawn >= max_qmc_drawn:
                break
            uv = sampler.sample(n, 2, random, skip=qmc_drawn).astype(np.float64)
            qmc_drawn += n
        s1 = np.sqrt(uv[:, 0])
        w2 = s1 * uv[:, 1]
        w1 = s1 - w2
        pts = (_v0 + w1[:, None] * _e1 + w2[:, None] * _e2).astype(out_dtype)

        if criteria is not None:
            criteria_mask = (
                np.asarray(criteria(*np.split(pts, 3, axis=1))).ravel().astype(bool)
            )
            pts = pts[criteria_mask]

        take = min(len(pts), n - _size)
        if take > 0:
            all_points.append(pts[:take])
            _size += take
            _nsuc += 1
        _ntry += 1
        if (_ntry >= 1000 and _nsuc == 0) or _ntry >= 10000:
            break

    if _size < n:
        raise ValueError(
            "Sample points in triangle failed; check triangle and criteria."
        )
    return np.concatenate(all_points, axis=0)


def _boundary_tol(x_arr: np.ndarray, diam: float) -> np.ndarray:
    """Scale- and coordinate-precision-aware tolerance for boundary classification."""
    if np.issubdtype(x_arr.dtype, np.floating):
        eps_x = float(np.finfo(x_arr.dtype).eps)
    else:
        eps_x = float(np.finfo(np.float64).eps)
    coord_scale = np.max(np.abs(np.asarray(x_arr, dtype=np.float64)), axis=-1)
    tol = np.maximum(16.0 * eps_x * float(diam), 2.0 * eps_x * coord_scale)
    if diam > 0.0:
        tol = np.minimum(tol, 0.05 * float(diam))
    return tol


def _callable_accepts_derivatives(func: Callable) -> bool:
    """Check whether `func` declares a `compute_sdf_derivatives` parameter."""
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return False
    return "compute_sdf_derivatives" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def _weld_triangle_vectors(vectors: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Deduplicate triangle vertices `[M, 3, 3]` into indexed `(vertices, faces)`."""
    pts = np.ascontiguousarray(vectors, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.int64)
    # Canonicalize -0.0 to +0.0 before bitwise deduplication.
    pts = pts + 0.0
    row_view = (
        np.ascontiguousarray(pts)
        .view(np.dtype((np.void, pts.dtype.itemsize * 3)))
        .ravel()
    )
    _, unique_idx, inverse = np.unique(
        row_view, return_index=True, return_inverse=True
    )
    vertices = np.ascontiguousarray(pts[unique_idx], dtype=np.float64)
    faces = np.ascontiguousarray(inverse.reshape(-1, 3), dtype=np.int64)
    return vertices, faces


def _project_point_to_segment_f64(
    points: np.ndarray, seg_a: np.ndarray, seg_b: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Return closest point on segment `[seg_a, seg_b]` and squared distance."""
    edge = seg_b - seg_a
    offset = points - seg_a
    edge_len_sq = _dot3(edge, edge)
    proj = np.divide(
        _dot3(offset, edge),
        edge_len_sq,
        out=np.zeros_like(edge_len_sq),
        where=edge_len_sq > 0.0,
    )
    proj = np.clip(proj, 0.0, 1.0)
    closest = seg_a + proj[:, None] * edge
    diff = points - closest
    return closest, _dot3(diff, diff)


def _prepare_triangle_gs_basis(
    v0: np.ndarray, v1: np.ndarray, v2: np.ndarray
) -> _TriangleGSBasis:
    """Precompute Gram-Schmidt orthogonal triangle bases with O(1/sin(theta)) conditioning."""
    e1 = v1 - v0
    e2 = v2 - v0
    l1 = np.linalg.norm(e1, axis=-1)
    l2 = np.linalg.norm(e2, axis=-1)
    max_e = np.maximum(l1, l2)
    safe_l1 = np.where(l1 > 0.0, l1, 1.0)
    u1 = np.where((l1 > 0.0)[:, None], e1 / safe_l1[:, None], 0.0)
    c = _dot3(e2, u1)
    e2_perp = e2 - c[:, None] * u1
    l2p = np.linalg.norm(e2_perp, axis=-1)
    degen = (l1 <= 0.0) | (l2p <= 1e-12 * max_e)
    safe_l2p = np.where(degen, 1.0, l2p)
    u2 = np.where(degen[:, None], 0.0, e2_perp / safe_l2p[:, None])
    inv_l1 = np.where(degen, 0.0, 1.0 / safe_l1)
    inv_l2p = np.where(degen, 0.0, 1.0 / safe_l2p)
    return _TriangleGSBasis(
        e1=e1, e2=e2, u1=u1, u2=u2, c=c, inv_l1=inv_l1, inv_l2p=inv_l2p, degen=degen
    )


def _closest_point_on_triangles_f64(
    points: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    gs_basis: Optional[_TriangleGSBasis] = None,
) -> np.ndarray:
    """Exact float64 closest point on each 3D triangle using Gram-Schmidt orthogonal basis."""
    if gs_basis is None:
        gs_basis = _prepare_triangle_gs_basis(v0, v1, v2)

    ap = points - v0
    xp = _dot3(ap, gs_basis.u1)
    yp = _dot3(ap, gs_basis.u2)
    w_int = yp * gs_basis.inv_l2p
    v_int = (xp - w_int * gs_basis.c) * gs_basis.inv_l1
    u_int = 1.0 - v_int - w_int

    # Orthogonal projection onto the triangle plane is exact whenever all barycentric
    # coordinates are non-negative; otherwise the closest point lies on one of the 3 edges.
    in_tri = (~gs_basis.degen) & (u_int >= 0.0) & (v_int >= 0.0) & (w_int >= 0.0)
    out = v0 + v_int[:, None] * gs_basis.e1 + w_int[:, None] * gs_basis.e2

    outside = ~in_tri
    if np.any(outside):
        p_o = points[outside]
        a_o, b_o, c_o = v0[outside], v1[outside], v2[outside]
        q_ab, d_ab = _project_point_to_segment_f64(p_o, a_o, b_o)
        q_bc, d_bc = _project_point_to_segment_f64(p_o, b_o, c_o)
        q_ca, d_ca = _project_point_to_segment_f64(p_o, c_o, a_o)
        best = np.where((d_bc < d_ab)[:, None], q_bc, q_ab)
        best_d = np.minimum(d_ab, d_bc)
        best = np.where((d_ca < best_d)[:, None], q_ca, best)
        out[outside] = best
    return out


def _wrap_translated_sdf(base_sdf: Callable, offset: np.ndarray) -> Callable:
    """Shift an SDF evaluator by `offset` without rebuilding any BVH."""

    def translated_sdf(points: np.ndarray, compute_sdf_derivatives: bool = False):
        shifted = np.atleast_2d(np.asarray(points, dtype=np.float64)) - offset
        if compute_sdf_derivatives:
            return base_sdf(shifted, compute_sdf_derivatives=True)
        return base_sdf(shifted)

    return translated_sdf


def _wrap_uniform_scaled_sdf(
    base_sdf: Callable, scale_arr: np.ndarray, center_arr: np.ndarray
) -> Callable:
    """Uniformly scale (and optionally reflect) an SDF evaluator without BVH rebuild."""
    abs_s = float(abs(scale_arr[0]))
    inv_scale = 1.0 / scale_arr
    grad_sign = np.where(scale_arr < 0.0, -1.0, 1.0)

    def scaled_sdf(points: np.ndarray, compute_sdf_derivatives: bool = False):
        pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
        unscaled = center_arr + (pts - center_arr) * inv_scale
        if compute_sdf_derivatives:
            sdf, grads = base_sdf(unscaled, compute_sdf_derivatives=True)
            return np.asarray(sdf, dtype=np.float64) * abs_s, (
                np.asarray(grads, dtype=np.float64) * grad_sign
            )
        sdf = base_sdf(unscaled)
        return np.asarray(sdf, dtype=np.float64) * abs_s

    return scaled_sdf


class _WarpSDF:
    """Cached Warp-backed SDF evaluator with float64 closest-point refinement."""

    def __init__(
        self,
        vectors: np.ndarray,
        sign_mode: Literal["winding", "normal"] = "winding",
        device: Optional[str] = None,
        vertices: Optional[np.ndarray] = None,
        faces: Optional[np.ndarray] = None,
    ):
        tri_f64 = np.ascontiguousarray(vectors, dtype=np.float64)
        if tri_f64.ndim != 3 or tri_f64.shape[1:] != (3, 3) or tri_f64.shape[0] == 0:
            raise ValueError(
                f"arg `vectors` must have shape [M, 3, 3] with M > 0, but got {tri_f64.shape}"
            )
        if sign_mode not in ("winding", "normal"):
            raise ValueError(
                f"arg `sign_mode` must be 'winding' or 'normal', but got {sign_mode!r}"
            )

        if vertices is not None and faces is not None:
            verts_f64 = np.ascontiguousarray(vertices, dtype=np.float64)
            faces_i64 = np.ascontiguousarray(faces, dtype=np.int64)
        else:
            verts_f64, faces_i64 = _weld_triangle_vectors(tri_f64)

        v_min = verts_f64.min(axis=0)
        v_max = verts_f64.max(axis=0)
        max_dis = float(np.max(v_max - v_min))
        if not np.isfinite(max_dis) or max_dis <= 0.0:
            raise ValueError(
                "Cannot build SDF for a degenerate mesh with zero or non-finite extent."
            )

        self.sign_mode = sign_mode
        self._tri_f64 = tri_f64
        self._face_normals_f64 = _compute_face_normals(tri_f64)
        self._gs_basis = _prepare_triangle_gs_basis(
            tri_f64[:, 0], tri_f64[:, 1], tri_f64[:, 2]
        )
        self._v_min = v_min
        self._max_dis = max_dis
        norm_verts_f32 = np.ascontiguousarray(
            (verts_f64 - v_min) / max_dis, dtype=np.float32
        )
        indices_i32 = np.ascontiguousarray(faces_i64.ravel(), dtype=np.int32)
        self._warp_mesh = sdf_module.WarpMeshSDF(
            norm_verts_f32,
            indices_i32,
            use_sign_winding_number=(sign_mode == "winding"),
            device=device,
        )

    def eval_f64(
        self, points: np.ndarray, compute_sdf_derivatives: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        pts_f64 = _validate_points_3d(points, arg_name="points", dtype=np.float64)
        num_points = pts_f64.shape[0]
        if num_points == 0:
            empty_sdf = np.empty((0, 1), dtype=np.float64)
            if compute_sdf_derivatives:
                return empty_sdf, np.empty((0, 3), dtype=np.float64)
            return empty_sdf

        norm_pts_f32 = np.ascontiguousarray(
            (pts_f64 - self._v_min) / self._max_dis, dtype=np.float32
        )
        sdf_norm, _, hit_face = self._warp_mesh.query(norm_pts_f32)

        sdf_f64 = np.full((num_points,), np.nan, dtype=np.float64)
        grad_f64 = (
            np.full((num_points, 3), np.nan, dtype=np.float64)
            if compute_sdf_derivatives
            else None
        )
        eps32 = float(np.finfo(np.float32).eps)
        eps64 = float(np.finfo(np.float64).eps)

        # Refine Warp's float32 hit in float64 chunks to eliminate sliver-triangle
        # projection drift, resolve signs inside Warp's float32 quantization band,
        # and bound peak temporary memory.
        for start in range(0, num_points, _WARP_REFINE_CHUNK_SIZE):
            end = min(start + _WARP_REFINE_CHUNK_SIZE, num_points)
            fi_chunk = hit_face[start:end]
            sn_chunk = sdf_norm[start:end]
            valid = (fi_chunk >= 0) & np.isfinite(sn_chunk)
            if not np.any(valid):
                continue

            v_idx = np.flatnonzero(valid)
            p_v = pts_f64[start + v_idx]
            f_v = fi_chunk[v_idx]
            tri_v = self._tri_f64[f_v]
            gs_v = _TriangleGSBasis(*(arr[f_v] for arr in self._gs_basis))
            closest_v = _closest_point_on_triangles_f64(
                p_v, tri_v[:, 0], tri_v[:, 1], tri_v[:, 2], gs_basis=gs_v
            )
            diff_v = p_v - closest_v
            dist_v = np.linalg.norm(diff_v, axis=-1)
            # Preserve Warp's sign even when float32 distance rounded to -0.0.
            sign_v = np.where(np.signbit(sn_chunk[v_idx]), -1.0, 1.0)

            coord_scale = np.maximum(
                np.max(np.abs(p_v), axis=-1),
                np.max(np.abs(closest_v), axis=-1),
            )
            full_scale = np.maximum(coord_scale, self._max_dis)
            # Warp queries origin-shifted (p - v_min) / max_dis, so float32 quantization
            # scales with local offset from v_min rather than absolute world coordinates.
            local_scale = np.maximum(
                self._max_dis, np.max(np.abs(p_v - self._v_min), axis=-1)
            )
            n_hit = self._face_normals_f64[f_v]
            proj_v = _dot3(diff_v, n_hit)
            abs_proj = np.abs(proj_v)
            f32_band = 2.0 * eps32 * local_scale
            in_f32_band = dist_v <= f32_band
            face_interior = abs_proj >= (1.0 - 1e-6) * dist_v
            has_proj = abs_proj > 16.0 * eps64 * full_scale

            # Resolve float64 side inside Warp's float32 quantization band:
            # - sign_mode == "normal": local face orientation gives the exact sign.
            # - sign_mode == "winding": probe just outside the float32 noise band on
            #   both sides of the hit face so watertight, inverted, open, and buried
            #   self-intersecting faces all get exact global winding signs.
            ambiguous = in_f32_band & face_interior & has_proj
            if np.any(ambiguous):
                if self.sign_mode == "normal":
                    sign_v[ambiguous] = np.where(proj_v[ambiguous] < 0.0, -1.0, 1.0)
                else:
                    amb_idx = np.flatnonzero(ambiguous)
                    delta = (8.0 * eps32 * local_scale[amb_idx])[:, None]
                    base_a = closest_v[amb_idx]
                    n_a = n_hit[amb_idx]
                    p_plus = np.ascontiguousarray(
                        ((base_a + delta * n_a) - self._v_min) / self._max_dis,
                        dtype=np.float32,
                    )
                    p_minus = np.ascontiguousarray(
                        ((base_a - delta * n_a) - self._v_min) / self._max_dis,
                        dtype=np.float32,
                    )
                    sn_pm, _, _ = self._warp_mesh.query(np.vstack((p_plus, p_minus)))
                    m_amb = amb_idx.size
                    s_plus = np.where(np.signbit(sn_pm[:m_amb]), -1.0, 1.0)
                    s_minus = np.where(np.signbit(sn_pm[m_amb:]), -1.0, 1.0)
                    sign_v[amb_idx] = np.where(proj_v[amb_idx] < 0.0, s_minus, s_plus)

            sdf_f64[start + v_idx] = sign_v * dist_v

            if compute_sdf_derivatives:
                # Include mesh scale so tilted faces passing through the origin still
                # fall back cleanly to the signed face normal instead of 1e-16 noise.
                near = (dist_v <= 16.0 * eps64 * full_scale) | (
                    in_f32_band & face_interior
                )
                safe_dist = np.where(near, 1.0, dist_v)
                far_grad = (sign_v[:, None] * diff_v) / safe_dist[:, None]
                grad_dir = np.where(has_proj & (sign_v * proj_v < 0.0), -1.0, 1.0)
                grad_f64[start + v_idx] = np.where(
                    near[:, None], grad_dir[:, None] * n_hit, far_grad
                )

        if compute_sdf_derivatives:
            return sdf_f64[:, None], grad_f64
        return sdf_f64[:, None]

    def __call__(
        self, points: np.ndarray, compute_sdf_derivatives: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        out_dtype = paddle.get_default_dtype()
        if compute_sdf_derivatives:
            sdf_f64, grad_f64 = self.eval_f64(points, compute_sdf_derivatives=True)
            return sdf_f64.astype(out_dtype), grad_f64.astype(out_dtype)
        return self.eval_f64(points, compute_sdf_derivatives=False).astype(out_dtype)


def make_sdf(
    vectors: np.ndarray,
    sign_mode: Literal["winding", "normal"] = "winding",
    device: Optional[str] = None,
) -> Callable[..., Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]]:
    """Build a cached Warp-backed signed distance evaluator for triangle vectors.

    Args:
        vectors (np.ndarray): Triangle vertices of shape `[M, 3, 3]`.
        sign_mode (Literal["winding", "normal"], optional): Sign determination mode.
            `"winding"` uses generalized fast winding numbers (robust for
            non-watertight, self-intersecting, and thin-walled meshes); `"normal"`
            uses angle-weighted pseudonormals. Defaults to `"winding"`.
        device (Optional[str], optional): Optional Warp device (e.g. `"cpu"`,
            `"cuda:0"`). Defaults to None (Warp default device).

    Returns:
        Callable: Function `sdf_func(points, compute_sdf_derivatives=False)` returning
        signed distance `[N, 1]` (and optionally outward unit gradient `[N, 3]`) in
        `paddle.get_default_dtype()`.
    """
    return _WarpSDF(vectors, sign_mode=sign_mode, device=device)
