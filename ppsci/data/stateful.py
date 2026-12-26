# Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.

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

from typing import Any
from typing import Dict
from typing import Protocol
from typing import runtime_checkable

import numpy as np


@runtime_checkable
class Stateful(Protocol):
    """Objects that implement ``state_dict`` and ``load_state_dict``."""

    def state_dict(self) -> Dict[str, Any]:
        ...

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        ...


def capture_numpy_rng_state(rng) -> Dict[str, Any]:
    """Return a NumPy RandomState-compatible RNG state as plain values.

    `paddle.load` converts nested `np.ndarray` objects back to tensors, so the
    key array is stored as a list.
    """
    state = rng.get_state()
    return {
        "name": state[0],
        "keys": state[1].tolist(),
        "pos": int(state[2]),
        "has_gauss": int(state[3]),
        "cached": float(state[4]),
    }


def restore_numpy_rng_state(rng, saved: Dict[str, Any]) -> None:
    """Restore a state produced by `capture_numpy_rng_state`."""
    rng.set_state(
        (
            saved["name"],
            np.array(saved["keys"], dtype=np.uint32),
            saved["pos"],
            saved["has_gauss"],
            saved["cached"],
        )
    )
