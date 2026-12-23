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

import gc
from typing import Union

import paddle.distributed as dist
from paddle import io

from ppsci.utils import misc


class InfiniteLoaderWrapper:
    """A wrapper that re-iterates a finite loader forever.

    Restarting an exhausted Paddle ``DataLoader`` naively is not safe in a
    distributed run: every rank tears down and rebuilds its reader thread on
    its own schedule, and the resulting cross-rank skew in reader teardown can
    abort the process inside Paddle's allocator (see PaddleScience PR #1251).
    This wrapper releases the exhausted iterator and builds the next one
    inside a barrier, so no rank starts a fresh reader while another is still
    releasing the old one.

    On the distributed path an explicit ``gc.collect()`` runs between the two
    barriers to force the exhausted reader's finalizers to complete before a
    new reader captures the same process state. It is skipped in single-device
    training, where the restart is safe without a process-wide collection.

    NOTE: forked workers inherit glog's native SIGTERM handler, which can
    deadlock inside malloc if a SIGTERM arrives while the child is allocating.
    See `ppsci.utils.sigterm_guard` for the guard that resets it.

    Args:
        dataloader (Union[io.DataLoader, io.IterableDataset]): A finite and
            iterable loader or iterable dataset to be wrapped.

    Examples:
        >>> import ppsci
        >>> loader = ppsci.data.build_dataloader(dataset, dataloader_cfg)
        >>> loader = ppsci.data.dataloader.InfiniteLoaderWrapper(loader)
        >>> for input_dict, label_dict, weight_dict in loader:
        ...     ...
    """

    def __init__(self, dataloader: Union[io.DataLoader, io.IterableDataset]):
        self.dataloader = dataloader
        # Expose `.dataset` so wrapping does not hide the underlying dataset:
        # examples reach through `constraint.data_loader.dataset` for fields
        # like `_preprocess`/`marker_dict`, and iterable datasets are their own
        # loader.
        if isinstance(dataloader, io.DataLoader):
            self.dataset = dataloader.dataset
        elif isinstance(dataloader, io.IterableDataset):
            self.dataset = dataloader
        elif hasattr(dataloader, "__iter__"):
            # e.g. the PGL dataloader, which is not a `paddle.io.DataLoader`
            self.dataset = getattr(dataloader, "dataset", dataloader)
        else:
            raise TypeError(
                f"dataloader should be io.DataLoader or io.IterableDataset, but got {type(dataloader)}"
            )

    def __iter__(self):
        data_iter = iter(self.dataloader)
        while True:
            try:
                batch = next(data_iter)
            except StopIteration:
                # Evaluated here, not in __init__: constraints (and thus this
                # loader) are built before `Solver.__init__` calls `fleet.init`,
                # so an early snapshot would always read "not distributed".
                distributed = dist.is_initialized() and dist.get_world_size() > 1
                # The reader already shut itself down while raising. Serialize
                # dropping it and building its successor across ranks.
                with misc.Synchronized(distributed):
                    del data_iter
                    if distributed:
                        gc.collect()
                    data_iter = iter(self.dataloader)
                # An empty loader would restart forever; fail loudly instead.
                try:
                    batch = next(data_iter)
                except StopIteration:
                    raise RuntimeError(
                        "InfiniteLoaderWrapper: the wrapped loader yielded no batch, "
                        "is the dataset empty?"
                    )
            yield batch

    def __len__(self):
        return len(self.dataloader)
