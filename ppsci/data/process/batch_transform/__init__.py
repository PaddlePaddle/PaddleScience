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

import copy
import numbers
from collections.abc import Mapping
from collections.abc import Sequence
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
from typing import List
from typing import Optional

import numpy as np
import paddle
from paddle import vision

from ppsci.data.process.batch_transform.preprocess import FunctionalBatchTransform

if TYPE_CHECKING:
    from omegaconf import DictConfig


try:
    import pgl
except ModuleNotFoundError:
    pass


__all__ = [
    "build_batch_transforms",
    "default_collate_fn",
    "FunctionalBatchTransform",
]


def default_collate_fn(batch: List[Any]) -> Any:
    """Default_collate_fn for paddle dataloader.

    NOTE: This `default_collate_fn` is different from official `default_collate_fn`
    which specially adapt case where sample is `None` and `pgl.Graph`.

    ref: https://github.com/PaddlePaddle/Paddle/blob/develop/python/paddle/io/dataloader/collate.py#L25

    Args:
        batch (List[Any]): Batch of samples to be collated.

    Returns:
        Any: Collated batch data.
    """
    sample = batch[0]
    if sample is None:
        return None
    elif isinstance(sample, np.ndarray):
        batch = np.stack(batch, axis=0)
        return batch
    elif isinstance(sample, (paddle.Tensor, paddle.framework.core.eager.Tensor)):
        return paddle.stack(batch, axis=0)
    elif isinstance(sample, numbers.Number):
        batch = np.array(batch)
        return batch
    elif isinstance(sample, (str, bytes)):
        return batch
    elif isinstance(sample, Mapping):
        return {key: default_collate_fn([d[key] for d in batch]) for key in sample}
    elif isinstance(sample, Sequence):
        sample_fields_num = len(sample)
        if not all(len(sample) == sample_fields_num for sample in iter(batch)):
            raise RuntimeError("Fields number not same among samples in a batch")
        return [default_collate_fn(fields) for fields in zip(*batch)]
    elif str(type(sample)) == "<class 'pgl.graph.Graph'>":
        # use str(type()) instead of isinstance() in case of pgl is not installed.
        if len(batch) != 1:
            raise ValueError(
                "pgl.Graph in default_collate_fn currently only supports batch_size=1, "
                f"but got {len(batch)}."
            )
        graph = pgl.Graph(num_nodes=sample.num_nodes, edges=sample.edges)
        graph.x = sample.x
        graph.y = sample.y
        graph.edge_index = sample.edge_index
        graph.edge_attr = sample.edge_attr
        graph.pos = sample.pos
        if hasattr(sample, "aoa"):
            graph.aoa = sample.aoa
        if hasattr(sample, "mach_or_reynolds"):
            graph.mach_or_reynolds = sample.mach_or_reynolds
        graph.tensor()
        graph.shape = [1]
        return graph
    elif (
        str(type(sample))
        == "<class 'ppsci.data.dataset.atmospheric_dataset.GraphGridMesh'>"
    ):
        if len(batch) != 1:
            raise ValueError(
                "GraphGridMesh in default_collate_fn currently only supports "
                f"batch_size=1, but got {len(batch)}."
            )
        graph = sample
        graph.tensor()
        graph.shape = [1]
        return graph
    raise TypeError(
        "batch data can only contains: paddle.Tensor, numpy.ndarray, "
        f"dict, list, number, None, pgl.Graph, GraphGridMesh, but got {type(sample)}"
    )


def build_transforms(cfg: DictConfig):
    if not cfg:
        return vision.Compose([])
    cfg = copy.deepcopy(cfg)

    transform_list = []
    for _item in cfg:
        transform_cls = next(iter(_item.keys()))
        transform_cfg = _item[transform_cls]
        transform_obj = eval(transform_cls)(**transform_cfg)
        transform_list.append(transform_obj)

    return vision.Compose(transform_list)


def build_batch_transforms(cfg, collate_fn: Optional[Callable]):
    cfg = copy.deepcopy(cfg)
    batch_transforms: Callable[[List[Any]], List[Any]] = build_transforms(cfg)
    if collate_fn is None:
        collate_fn = default_collate_fn

    def collate_fn_batch_transforms(batch: List[Any]):
        # apply batch transform on separate samples
        batch = batch_transforms(batch)

        # then collate separate samples into batched data
        return collate_fn(batch)

    return collate_fn_batch_transforms
