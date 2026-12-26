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

from typing import Iterator
from typing import Optional

import numpy as np
from paddle import io

from ppsci.data import stateful


class RandomSampler(io.Sampler):
    """Random sampler with an independent NumPy RNG."""

    def __init__(
        self,
        data_source,
        replacement: bool = False,
        num_samples: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(data_source)
        if not isinstance(replacement, bool):
            raise TypeError(
                "replacement should be a boolean value, "
                f"but got replacement={replacement}"
            )
        self.data_source = data_source
        self.replacement = replacement
        self._num_samples = num_samples
        if seed is None:
            seed = int(np.random.randint(0, np.iinfo(np.int32).max))
        self._rng = np.random.RandomState(seed)

        num_samples = self.num_samples
        if not isinstance(num_samples, int) or num_samples <= 0:
            raise ValueError(
                "num_samples should be a positive integer, "
                f"but got num_samples={num_samples}"
            )
        if not replacement and num_samples > len(data_source):
            raise ValueError(
                "num_samples should be smaller than or equal to length of "
                f"data_source, but got num_samples={num_samples} > "
                f"data_source={len(data_source)}"
            )

    @property
    def num_samples(self) -> int:
        if self._num_samples is None:
            return len(self.data_source)
        return self._num_samples

    def __iter__(self) -> Iterator[int]:
        n = len(self.data_source)
        if self.replacement:
            indices = self._rng.randint(0, n, size=self.num_samples)
        else:
            indices = self._rng.permutation(n)[: self.num_samples]
        return iter(indices.tolist())

    def __len__(self) -> int:
        return self.num_samples

    def state_dict(self):
        return {"rng_state": stateful.capture_numpy_rng_state(self._rng)}

    def load_state_dict(self, state_dict):
        stateful.restore_numpy_rng_state(self._rng, state_dict["rng_state"])


class BatchSampler(io.BatchSampler):
    """BatchSampler that uses a stateful shuffle sampler."""

    def __init__(
        self,
        dataset=None,
        sampler=None,
        shuffle: bool = False,
        batch_size: int = 1,
        drop_last: bool = False,
        seed: Optional[int] = None,
    ) -> None:
        if dataset is not None and shuffle:
            sampler = RandomSampler(dataset, seed=seed)
            super().__init__(
                sampler=sampler,
                batch_size=batch_size,
                drop_last=drop_last,
            )
        else:
            super().__init__(
                dataset=dataset,
                sampler=sampler,
                shuffle=shuffle,
                batch_size=batch_size,
                drop_last=drop_last,
            )
        self.shuffle = shuffle

    def state_dict(self):
        if isinstance(self.sampler, stateful.Stateful):
            return self.sampler.state_dict()
        return None

    def load_state_dict(self, state_dict):
        if state_dict is not None and isinstance(self.sampler, stateful.Stateful):
            self.sampler.load_state_dict(state_dict)


class DistributedBatchSampler(io.DistributedBatchSampler):
    """DistributedBatchSampler whose epoch can be saved and restored."""

    def state_dict(self):
        return {"epoch": int(self.epoch)}

    def load_state_dict(self, state_dict):
        self.set_epoch(int(state_dict["epoch"]))
