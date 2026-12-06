# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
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

"""Physical latitude-weighted errors used by the Mosaic compiler benchmark."""

import numpy as np
from presets import VARIABLES


def weighted_mse(prediction, target, latitude):
    if prediction.shape != target.shape or prediction.shape[-1] != len(VARIABLES):
        raise ValueError("Forecast/target shape or variable ordering mismatch")
    if not np.isfinite(prediction).all() or not np.isfinite(target).all():
        raise ValueError("Non-finite weather values")
    latitude = np.asarray(latitude, dtype="float64")
    weights = np.cos(np.deg2rad(latitude))
    if (
        weights.ndim != 1
        or not np.isfinite(weights).all()
        or np.any(np.abs(latitude) > 90)
        or len(weights) != prediction.shape[-2]
        or weights.sum() <= 0
    ):
        raise ValueError("Invalid latitude weights")
    weights /= weights.mean()
    return np.mean(
        (prediction.astype("float64") - target.astype("float64")) ** 2
        * weights.reshape([1] * (prediction.ndim - 2) + [-1, 1]),
        axis=tuple(range(prediction.ndim - 1)),
    )
