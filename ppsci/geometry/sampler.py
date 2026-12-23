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

import numpy as np
import paddle
import skopt
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.spatial.distance import pdist
from scipy.stats import qmc
from typing_extensions import Literal

_QUASIRANDOM_METHODS = ("LHS", "Halton", "Hammersley", "Sobol")
_MAX_SOBOL_DIM = 40


def _validate_sample_args(n_samples: int, ndim: int, skip: int = 0) -> None:
    if n_samples < 0:
        raise ValueError(f"n_samples must be non-negative, but got {n_samples}.")
    if ndim <= 0:
        raise ValueError(f"ndim must be positive, but got {ndim}.")
    if skip < 0:
        raise ValueError(f"skip must be non-negative, but got {skip}.")


def _min_pairwise_dist_exceeds(points: np.ndarray, threshold: float) -> float:
    """Return exact minimum Euclidean distance if it exceeds `threshold`, else -1.0."""
    n, d = points.shape
    if n <= 256:
        min_d = float(pdist(points).min())
        return min_d if min_d > threshold else -1.0

    if d <= 10:
        tree = cKDTree(points)
        if threshold > 0.0 and tree.query_pairs(threshold, output_type="ndarray").size > 0:
            return -1.0
        min_d = float(tree.query(points, k=2)[0][:, 1].min())
        return min_d if min_d > threshold else -1.0

    # High-dimensional fallback: chunked pairwise Euclidean distances with early exit.
    min_d = np.inf
    chunk = 256
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        dists = cdist(points[start:end], points[start:], metric="euclidean")
        dists[np.tril_indices(end - start)] = np.inf
        block_min = float(np.min(dists))
        if block_min <= threshold:
            return -1.0
        if block_min < min_d:
            min_d = block_min
    return min_d if min_d > threshold else -1.0


def _lhs_maximin(n_samples: int, ndim: int, iterations: int = 1000) -> np.ndarray:
    """Classic maximin Latin Hypercube Sampling with O(N) memory for low dimensions."""
    if n_samples == 1:
        return np.random.random(size=(1, ndim))

    step = 1.0 / n_samples
    base = np.arange(n_samples, dtype=np.float64) * step
    best_dist = -1.0
    best_h = None
    h = np.empty((n_samples, ndim), dtype=np.float64)
    for _ in range(iterations):
        u = np.random.random(size=(n_samples, ndim)) * step + base[:, None]
        for j in range(ndim):
            h[:, j] = u[np.random.permutation(n_samples), j]
        min_d = _min_pairwise_dist_exceeds(h, best_dist)
        if min_d > best_dist:
            best_dist = min_d
            best_h = h.copy()
    return best_h


def sample(
    n_samples: int,
    ndim: int,
    method: Literal["pseudo", "LHS", "Halton", "Hammersley", "Sobol"] = "pseudo",
    *,
    skip: int = 0,
) -> np.ndarray:
    """Generate pseudorandom or quasi-random samples in [0, 1]^ndim.

    Args:
        n_samples (int): The number of samples.
        ndim (int): Number of dimension.
        method (Literal["pseudo", "LHS", "Halton", "Hammersley", "Sobol"], optional):
            One of: "pseudo" (pseudorandom), "LHS" (Latin hypercube sampling),
            "Halton" (Halton sequence), "Hammersley" (Hammersley sequence),
            or "Sobol" (Sobol sequence). Defaults to "pseudo".
        skip (int, optional): Number of leading quasi-random samples to skip.
            Defaults to 0.

    Returns:
        np.ndarray: Generated random samples with shape of [n_samples, ndim].
    """
    if method == "pseudo":
        return pseudorandom(n_samples, ndim)
    if method in _QUASIRANDOM_METHODS:
        return quasirandom(n_samples, ndim, method, skip=skip)
    raise ValueError(f"Sampling method({method}) is not available.")


def pseudorandom(n_samples: int, ndim: int) -> np.ndarray:
    """Pseudo random in [0, 1)^ndim."""
    _validate_sample_args(n_samples, ndim)
    out_dtype = np.dtype(paddle.get_default_dtype())
    if n_samples == 0:
        return np.empty((0, ndim), dtype=out_dtype)
    # Keep float32 samples strictly < 1.0 even when float64 rounds up at 1 - 2^-25.
    out = np.random.random(size=(n_samples, ndim)).astype(dtype=out_dtype)
    if np.issubdtype(out_dtype, np.floating):
        upper = np.nextafter(out_dtype.type(1.0), out_dtype.type(0.0))
        np.minimum(out, upper, out=out)
    return out


def quasirandom(
    n_samples: int,
    ndim: int,
    method: Literal["LHS", "Halton", "Hammersley", "Sobol"],
    *,
    skip: int = 0,
) -> np.ndarray:
    """Quasi random in (0, 1)^ndim."""
    if method not in _QUASIRANDOM_METHODS:
        raise ValueError(f"Sampling method({method}) is not available.")
    _validate_sample_args(n_samples, ndim, skip)
    out_dtype = np.dtype(paddle.get_default_dtype())
    if n_samples == 0:
        return np.empty((0, ndim), dtype=out_dtype)

    # Certain points should be removed:
    # - Boundary points such as [..., 0, ...]
    # - Special points [0, 0, 0, ...] and [0.5, 0.5, 0.5, ...], which cause error in
    #   Hypersphere.random_points() and Hypersphere.random_boundary_points()
    if method == "LHS":
        return _lhs_maximin(n_samples, ndim).astype(out_dtype)

    if method == "Halton" or (method == "Hammersley" and ndim == 1):
        # Skip the leading [0, 0, ...] origin point.
        halton = qmc.Halton(d=ndim, scramble=False)
        halton.fast_forward(1 + skip)
        return halton.random(n_samples).astype(out_dtype)

    if method == "Hammersley":
        halton = qmc.Halton(d=ndim - 1, scramble=False)
        halton.fast_forward(1 + skip)
        last_col = (np.arange(1, n_samples + 1, dtype=np.float64) / (n_samples + 1))[
            :, None
        ]
        return np.hstack((halton.random(n_samples), last_col)).astype(out_dtype)

    # method == "Sobol"
    if ndim > _MAX_SOBOL_DIM:
        raise ValueError(
            f"Sobol sampler supports at most {_MAX_SOBOL_DIM} dimensions, "
            f"but got {ndim}."
        )
    # 1st point: [0, 0, ...], 2nd point: [0.5, 0.5, ...] for all dimensions >= 1.
    total_skip = 2 + skip
    sobol = skopt.sampler.Sobol(randomize=False)
    space = [(0.0, 1.0)] * ndim
    return np.asarray(
        sobol.generate(space, n_samples + total_skip)[total_skip:],
        dtype=out_dtype,
    )
