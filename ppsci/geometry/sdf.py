# SPDX-FileCopyrightText: Copyright (c) 2023 - 2024 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# ruff: noqa: F401

# modified from: https://github.com/NVIDIA/modulus/blob/main/modulus/utils/sdf.py

from __future__ import annotations

import importlib.util
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Optional
from typing import Sequence
from typing import Tuple
from typing import Union

import numpy as np
from numpy import ndarray
from typing_extensions import Literal
from typing_extensions import overload

_CPU_PARALLEL_MIN_POINTS = 4096
_CPU_CHUNK_MIN_POINTS = 2048
_MAX_CPU_WORKERS = 16
_WINDING_ACCURACY = 2.0
_WINDING_THRESHOLD = 0.5

try:
    import warp as wp

    @wp.kernel
    def _bvh_query_distance(
        mesh: wp.uint64,
        points: wp.array(dtype=wp.vec3f),
        offset: wp.int32,
        max_dist: wp.float32,
        use_winding: wp.int32,
        sdf: wp.array(dtype=wp.float32),
        sdf_hit_point: wp.array(dtype=wp.vec3f),
        sdf_hit_point_id: wp.array(dtype=wp.int32),
    ):
        """Compute signed distance, closest point, and face ID via Warp BVH."""
        tid = wp.tid() + offset

        if use_winding != 0:
            res = wp.mesh_query_point_sign_winding_number(
                mesh,
                points[tid],
                max_dist,
                _WINDING_ACCURACY,
                _WINDING_THRESHOLD,
            )
        else:
            res = wp.mesh_query_point_sign_normal(mesh, points[tid], max_dist)

        if res.result:
            mesh_ = wp.mesh_get(mesh)
            p0 = mesh_.points[mesh_.indices[3 * res.face + 0]]
            p1 = mesh_.points[mesh_.indices[3 * res.face + 1]]
            p2 = mesh_.points[mesh_.indices[3 * res.face + 2]]

            p_closest = res.u * p0 + res.v * p1 + (1.0 - res.u - res.v) * p2

            sdf[tid] = res.sign * wp.length(points[tid] - p_closest)
            sdf_hit_point[tid] = p_closest
            sdf_hit_point_id[tid] = res.face
        else:
            sdf[tid] = wp.nan
            sdf_hit_point[tid] = wp.vec3f(wp.nan, wp.nan, wp.nan)
            sdf_hit_point_id[tid] = -1

except ModuleNotFoundError:
    wp = None
except Exception:
    raise


def _require_warp() -> None:
    if not importlib.util.find_spec("warp") or wp is None:
        raise ModuleNotFoundError("Please install warp with: pip install warp-lang")


def _validate_mesh_arrays(
    mesh_vertices: Union[ndarray, Sequence[Tuple[float, float, float]]],
    mesh_indices: Union[ndarray, Sequence[int]],
    copy: bool = False,
) -> Tuple[ndarray, ndarray]:
    verts = np.array(mesh_vertices, dtype=np.float32, copy=copy, order="C")
    if verts.ndim != 2 or verts.shape[1] != 3 or verts.shape[0] == 0:
        raise ValueError(
            f"arg `mesh_vertices` must have shape [V, 3] with V > 0, "
            f"but got {verts.shape}"
        )

    indices = np.array(
        np.asarray(mesh_indices, dtype=np.int32).ravel(),
        dtype=np.int32,
        copy=copy,
        order="C",
    )
    if indices.size == 0 or indices.size % 3 != 0:
        raise ValueError(
            f"arg `mesh_indices` must have a positive multiple of 3 entries, "
            f"but got size {indices.size}"
        )
    if int(indices.min()) < 0 or int(indices.max()) >= verts.shape[0]:
        raise ValueError(
            f"arg `mesh_indices` contains out-of-range vertex index for "
            f"{verts.shape[0]} vertices"
        )
    return verts, indices


def _prepare_query_points(
    input_points: Union[ndarray, Sequence[Tuple[float, float, float]]]
) -> ndarray:
    pts = np.asarray(input_points, dtype=np.float32)
    if pts.size == 0:
        if pts.ndim == 2 and pts.shape[1] != 3:
            raise ValueError(
                f"arg `input_points` must have shape [N, 3], but got {pts.shape}"
            )
        return np.empty((0, 3), dtype=np.float32)
    pts = np.ascontiguousarray(np.atleast_2d(pts), dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(
            f"arg `input_points` must have shape [N, 3], but got {pts.shape}"
        )
    return pts


def _build_wp_mesh(
    verts_f32: ndarray,
    indices_i32: ndarray,
    use_sign_winding_number: bool,
    device: Optional[str],
) -> Tuple["wp.Mesh", "wp.array", "wp.array", "wp.Device"]:
    wp.init()
    wp_device = wp.get_device(device) if device is not None else wp.get_device()
    wp.load_module(module=wp.get_module(__name__), device=wp_device)
    wp_points = wp.from_numpy(verts_f32, dtype=wp.vec3f, device=wp_device)
    wp_indices = wp.from_numpy(indices_i32, dtype=wp.int32, device=wp_device)
    mesh = wp.Mesh(
        wp_points,
        wp_indices,
        support_winding_number=use_sign_winding_number,
    )
    return mesh, wp_points, wp_indices, wp_device


def _launch_bvh_query(
    mesh_id: int,
    points_wp: "wp.array",
    max_dist: float,
    use_sign_winding_number: bool,
    device: "wp.Device",
) -> Tuple["wp.array", "wp.array", "wp.array"]:
    num_points = len(points_wp)
    sdf = wp.empty(shape=(num_points,), dtype=wp.float32, device=device)
    sdf_hit_point = wp.empty(shape=(num_points,), dtype=wp.vec3f, device=device)
    sdf_hit_point_id = wp.empty(shape=(num_points,), dtype=wp.int32, device=device)
    if num_points == 0:
        return sdf, sdf_hit_point, sdf_hit_point_id

    max_dist_f32 = float(max_dist)
    use_winding_flag = 1 if use_sign_winding_number else 0

    def _run_slice(start: int, count: int) -> None:
        wp.launch(
            kernel=_bvh_query_distance,
            dim=count,
            inputs=[
                mesh_id,
                points_wp,
                start,
                max_dist_f32,
                use_winding_flag,
                sdf,
                sdf_hit_point,
                sdf_hit_point_id,
            ],
            device=device,
        )

    # Warp CPU kernels run single-threaded while releasing the GIL.
    # Chunking across a short-lived thread pool scales across CPU cores
    # without leaving persistent background threads before DataLoader fork().
    if device.is_cpu and num_points >= _CPU_PARALLEL_MIN_POINTS:
        n_workers = min(
            os.cpu_count() or 1,
            _MAX_CPU_WORKERS,
            max(1, num_points // _CPU_CHUNK_MIN_POINTS),
        )
    else:
        n_workers = 1

    if n_workers > 1:
        step = (num_points + n_workers - 1) // n_workers
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            futures = [
                executor.submit(_run_slice, start, min(step, num_points - start))
                for start in range(0, num_points, step)
            ]
            for fut in futures:
                fut.result()
    else:
        _run_slice(0, num_points)

    return sdf, sdf_hit_point, sdf_hit_point_id


class WarpMeshSDF:
    """Reusable Warp BVH handle for signed distance queries on a triangle mesh.

    Builds the `wp.Mesh` acceleration structure lazily on first query and caches
    it across calls, avoiding per-query BVH rebuilds and Python tuple copies.
    """

    def __init__(
        self,
        mesh_vertices: Union[ndarray, Sequence[Tuple[float, float, float]]],
        mesh_indices: Union[ndarray, Sequence[int]],
        use_sign_winding_number: bool = True,
        device: Optional[str] = None,
    ):
        _require_warp()
        # Own private copies so caller in-place mutation cannot corrupt BVH memory.
        self._verts_f32, self._indices_i32 = _validate_mesh_arrays(
            mesh_vertices, mesh_indices, copy=True
        )
        self.use_sign_winding_number = bool(use_sign_winding_number)
        self._device_spec = device
        self._device = None
        self._wp_points = None
        self._wp_indices = None
        self._mesh = None
        self._lock = threading.Lock()

    def _ensure_mesh(self) -> Tuple["wp.Mesh", "wp.Device"]:
        with self._lock:
            if self._mesh is None:
                (
                    self._mesh,
                    self._wp_points,
                    self._wp_indices,
                    self._device,
                ) = _build_wp_mesh(
                    self._verts_f32,
                    self._indices_i32,
                    self.use_sign_winding_number,
                    self._device_spec,
                )
            return self._mesh, self._device

    def query(
        self,
        input_points: Union[ndarray, Sequence[Tuple[float, float, float]]],
        max_dist: float = 1e18,
    ) -> Tuple[ndarray, ndarray, ndarray]:
        """Query signed distance, hit points, and hit face IDs as NumPy arrays."""
        pts = _prepare_query_points(input_points)
        if pts.shape[0] == 0:
            return (
                np.empty((0,), dtype=np.float32),
                np.empty((0, 3), dtype=np.float32),
                np.empty((0,), dtype=np.int32),
            )

        mesh, device = self._ensure_mesh()
        points_wp = wp.from_numpy(pts, dtype=wp.vec3f, device=device)
        sdf_wp, hit_wp, id_wp = _launch_bvh_query(
            mesh.id,
            points_wp,
            max_dist,
            self.use_sign_winding_number,
            device,
        )
        # `.numpy()` synchronizes CUDA streams before `points_wp` is released.
        return sdf_wp.numpy(), hit_wp.numpy(), id_wp.numpy()


@overload
def signed_distance_field(
    mesh_vertices: Union[ndarray, Sequence[Tuple[float, float, float]]],
    mesh_indices: ndarray,
    input_points: Union[ndarray, Sequence[Tuple[float, float, float]]],
    max_dist: float = 1e8,
    include_hit_points: Literal[False] = False,
    include_hit_points_id: Literal[False] = False,
    use_sign_winding_number: bool = False,
    device: Optional[str] = None,
) -> "wp.array":
    ...


@overload
def signed_distance_field(
    mesh_vertices: Union[ndarray, Sequence[Tuple[float, float, float]]],
    mesh_indices: ndarray,
    input_points: Union[ndarray, Sequence[Tuple[float, float, float]]],
    max_dist: float = 1e8,
    *,
    include_hit_points: Literal[True],
    include_hit_points_id: Literal[False] = False,
    use_sign_winding_number: bool = False,
    device: Optional[str] = None,
) -> Tuple["wp.array", "wp.array"]:
    ...


@overload
def signed_distance_field(
    mesh_vertices: Union[ndarray, Sequence[Tuple[float, float, float]]],
    mesh_indices: ndarray,
    input_points: Union[ndarray, Sequence[Tuple[float, float, float]]],
    max_dist: float = 1e8,
    include_hit_points: Literal[False] = False,
    *,
    include_hit_points_id: Literal[True],
    use_sign_winding_number: bool = False,
    device: Optional[str] = None,
) -> Tuple["wp.array", "wp.array"]:
    ...


@overload
def signed_distance_field(
    mesh_vertices: Union[ndarray, Sequence[Tuple[float, float, float]]],
    mesh_indices: ndarray,
    input_points: Union[ndarray, Sequence[Tuple[float, float, float]]],
    max_dist: float = 1e8,
    *,
    include_hit_points: Literal[True],
    include_hit_points_id: Literal[True],
    use_sign_winding_number: bool = False,
    device: Optional[str] = None,
) -> Tuple["wp.array", "wp.array", "wp.array"]:
    ...


@overload
def signed_distance_field(
    mesh_vertices: Union[ndarray, Sequence[Tuple[float, float, float]]],
    mesh_indices: ndarray,
    input_points: Union[ndarray, Sequence[Tuple[float, float, float]]],
    max_dist: float = 1e8,
    include_hit_points: bool = False,
    include_hit_points_id: bool = False,
    use_sign_winding_number: bool = False,
    device: Optional[str] = None,
) -> Union[
    "wp.array",
    Tuple["wp.array", "wp.array"],
    Tuple["wp.array", "wp.array", "wp.array"],
]:
    ...


def signed_distance_field(
    mesh_vertices: Union[ndarray, Sequence[Tuple[float, float, float]]],
    mesh_indices: ndarray,
    input_points: Union[ndarray, Sequence[Tuple[float, float, float]]],
    max_dist: float = 1e8,
    include_hit_points: bool = False,
    include_hit_points_id: bool = False,
    use_sign_winding_number: bool = False,
    device: Optional[str] = None,
):
    """
    Computes the signed distance field (SDF) for a given mesh and input points.

    Args:
        mesh_vertices (Union[ndarray, Sequence[Tuple[float, float, float]]]):
            Vertices defining the mesh with shape [V, 3].
        mesh_indices (ndarray): Flat or [F, 3] triangle vertex indices.
        input_points (Union[ndarray, Sequence[Tuple[float, float, float]]]):
            Query points with shape [N, 3].
        max_dist (float, optional): Maximum distance within which to search for
            the closest point on the mesh. Queries beyond `max_dist` return NaN
            with hit face ID -1. Defaults to 1e8.
        include_hit_points (bool, optional): Whether to include closest surface
            hit points in the output. Defaults to False.
        include_hit_points_id (bool, optional): Whether to include hit face IDs
            in the output. Defaults to False.
        use_sign_winding_number (bool, optional): If True, determine inside/outside
            sign with generalized fast winding numbers (robust for non-watertight,
            self-intersecting, and thin-walled meshes). If False, use angle-weighted
            pseudonormals. Defaults to False.
        device (Optional[str], optional): Warp device string (e.g. "cpu", "cuda:0").
            Defaults to None (Warp default device).

    Returns:
        Union[wp.array, Tuple[wp.array, ...]]: Computed signed distance field and
        optional hit points / hit face IDs.
    """
    _require_warp()
    verts, indices = _validate_mesh_arrays(mesh_vertices, mesh_indices)
    pts = _prepare_query_points(input_points)

    mesh, _mesh_pts_wp, _mesh_idx_wp, wp_device = _build_wp_mesh(
        verts, indices, bool(use_sign_winding_number), device
    )
    sdf_points = (
        wp.from_numpy(pts, dtype=wp.vec3f, device=wp_device)
        if pts.shape[0] > 0
        else wp.empty(shape=(0,), dtype=wp.vec3f, device=wp_device)
    )
    sdf, sdf_hit_point, sdf_hit_point_id = _launch_bvh_query(
        mesh.id,
        sdf_points,
        max_dist,
        bool(use_sign_winding_number),
        wp_device,
    )
    # Keep temporary `mesh` and `sdf_points` alive until async CUDA kernel finishes.
    if wp_device.is_cuda:
        wp.synchronize_device(wp_device)

    if include_hit_points and include_hit_points_id:
        return (sdf, sdf_hit_point, sdf_hit_point_id)
    elif include_hit_points:
        return (sdf, sdf_hit_point)
    elif include_hit_points_id:
        return (sdf, sdf_hit_point_id)
    else:
        return sdf
