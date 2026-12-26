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

from typing import Tuple

import paddle
from paddle import nn

from ppsci.arch import base


class ModelList(base.Arch):
    """ModelList layer which wrap more than one model that shares inputs.

    Args:
        model_list (Tuple[base.Arch, ...]): Model(s) nested in tuple.

    Examples:
        >>> import paddle
        >>> import ppsci
        >>> model1 = ppsci.arch.MLP(("x", "y"), ("u", "v"), 10, 128)
        >>> model2 = ppsci.arch.MLP(("x", "y"), ("w", "p"), 5, 128)
        >>> model = ppsci.arch.ModelList((model1, model2))
        >>> input_dict = {"x": paddle.rand([64, 64, 1]),"y": paddle.rand([64, 64, 1])}
        >>> output_dict = model(input_dict)
        >>> for k, v in output_dict.items():
        ...     print(k, v.shape)
        u [64, 64, 1]
        v [64, 64, 1]
        w [64, 64, 1]
        p [64, 64, 1]
    """

    def __init__(
        self,
        model_list: Tuple[base.Arch, ...],
    ):
        super().__init__()
        # Keep the deterministic first-seen order instead of the arbitrary
        # iteration order of a set (which depends on PYTHONHASHSEED).
        self.input_keys = tuple(
            dict.fromkeys(key for model in model_list for key in model.input_keys)
        )

        output_keys = []
        output_keys_set = set()
        for model in model_list:
            keys = tuple(model.output_keys)
            duplicate_keys = output_keys_set & set(keys)
            if duplicate_keys:
                raise ValueError(
                    "output_keys of model from model_list should be unique,"
                    f"but got duplicate keys: {sorted(duplicate_keys)}"
                )
            output_keys.extend(keys)
            output_keys_set.update(keys)
        # Keep the deterministic first-seen order instead of the arbitrary
        # iteration order of a set (which depends on PYTHONHASHSEED).
        self.output_keys = tuple(dict.fromkeys(output_keys))

        self.model_list = nn.LayerList(model_list)

    def forward(self, x):
        y_all = {}
        for model in self.model_list:
            # DataParallel.forward reads framework._dygraph_tracer()._has_grad,
            # which is None during paddle.jit.to_static tracing; keep model(x)
            # in dynamic mode for standalone DDP calls.
            if not paddle.in_dynamic_mode() and isinstance(model, paddle.DataParallel):
                y = model._layers(x)
            else:
                y = model(x)
            y_all.update(y)

        return y_all
