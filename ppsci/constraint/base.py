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

from typing import TYPE_CHECKING
from typing import Any
from typing import Dict

from paddle import io

from ppsci import data
from ppsci.data import dataloader

if TYPE_CHECKING:
    from ppsci import loss


class Constraint:
    """Base class for constraint.

    Args:
        dataset (io.Dataset): Dataset.
        dataloader_cfg (Dict[str, Any]): Dataloader config.
        loss (loss.Loss): Loss functor.
        name (str): Name of constraint.
    """

    # Whether CUDA Graph is enabled for this run. When True, the DataLoader is
    # built with a CPU place so that its background GPU prefetch cannot overlap
    # with an outer CUDA Graph capture. Set by `InitCallback.on_job_start` from
    # `cfg.cuda_graph`, which runs before any Constraint is constructed.
    USE_CUDA_GRAPH: bool = False

    def __init__(
        self,
        dataset: io.Dataset,
        dataloader_cfg: Dict[str, Any],
        loss: "loss.Loss",
        name: str,
    ):
        self.data_loader = data.build_dataloader(
            dataset, dataloader_cfg, stage_on_host=self.USE_CUDA_GRAPH
        )
        # Training consumes a fixed number of batches per epoch from a finite
        # loader, so loop it forever. Restarting an exhausted Paddle reader
        # needs cross-rank synchronization, which the wrapper owns (PR #1251).
        self.data_loader = dataloader.InfiniteLoaderWrapper(self.data_loader)
        self.data_iter = iter(self.data_loader)
        self.loss = loss
        self.name = name

    def __str__(self):
        return ", ".join(
            [
                self.__class__.__name__,
                f"name = {self.name}",
                f"input_keys = {self.input_keys}",
                f"output_keys = {self.output_keys}",
                f"output_expr = {self.output_expr}",
                f"label_dict = {self.label_dict}",
                f"loss = {self.loss}",
            ]
        )
