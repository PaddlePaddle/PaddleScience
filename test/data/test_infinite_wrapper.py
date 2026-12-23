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

import numpy as np
import paddle
import pytest

from ppsci.data import dataloader as dataloader_module


def _make_loader():
    rng = np.random.default_rng(0)
    dataset = paddle.io.TensorDataset(
        [paddle.to_tensor(rng.random((6, 1), dtype="float32"))]
    )
    return paddle.io.DataLoader(dataset, batch_size=2)


def test_wrapper_exposes_dataset_and_length():
    loader = _make_loader()
    wrapped = dataloader_module.InfiniteLoaderWrapper(loader)

    assert wrapped.dataset is loader.dataset
    assert len(wrapped) == len(loader)


def test_wrapper_accepts_iterable_dataset_as_loader():
    """An `IterableDataset` is its own loader, so `.dataset` is the object."""

    class Iterable(paddle.io.IterableDataset):
        def __iter__(self):
            for i in range(4):
                yield (paddle.full([1], float(i)),)

        def __len__(self):
            return 4

    dataset = Iterable()
    wrapped = dataloader_module.InfiniteLoaderWrapper(dataset)
    assert wrapped.dataset is dataset
    assert len(wrapped) == 4


def test_wrapper_accepts_duck_typed_loader():
    """PGL-style loaders are not `io.DataLoader` but are iterable."""

    class DuckLoader:
        dataset = "inner-dataset"

        def __iter__(self):
            return iter([(paddle.zeros([1]),)])

        def __len__(self):
            return 1

    duck = DuckLoader()
    assert dataloader_module.InfiniteLoaderWrapper(duck).dataset == "inner-dataset"

    class DuckLoaderWithoutDataset(DuckLoader):
        dataset = None

    # falls back to the loader itself when `.dataset` is missing
    no_ds = type("NoDs", (), {"__iter__": lambda self: iter([])})
    assert dataloader_module.InfiniteLoaderWrapper(no_ds()).dataset.__class__ is no_ds


def test_wrapper_rejects_non_iterable():
    with pytest.raises(TypeError, match="dataloader should be"):
        dataloader_module.InfiniteLoaderWrapper(123)


def test_wrapper_repeats_batches_forever():
    wrapped = dataloader_module.InfiniteLoaderWrapper(_make_loader())
    it = iter(wrapped)
    shapes = [tuple(next(it)[0].shape) for _ in range(7)]
    assert shapes == [(2, 1)] * 7


if __name__ == "__main__":
    pytest.main()
