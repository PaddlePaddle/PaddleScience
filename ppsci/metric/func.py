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
from typing import Callable
from typing import Dict

from ppsci.metric import base

if TYPE_CHECKING:
    import paddle


class FunctionalMetric(base.Metric):
    r"""Functional metric class, which allows to use custom metric computing function from given metric_expr for complex computation cases.

    Args:
        metric_expr (Callable): Expression of metric calculation.
        keep_batch (bool, optional): Whether keep batch axis. Defaults to False.

    Examples:
        >>> import paddle
        >>> from ppsci.metric import FunctionalMetric
        >>> def metric_expr(output_dict, *args):
        ...     rel_l2 = 0
        ...     for key in output_dict:
        ...         length = int(len(output_dict[key])/2)
        ...         out_dict = output_dict[key][:length]
        ...         label_dict = output_dict[key][length:]
        ...         rel_l2 += paddle.norm(out_dict - label_dict) / paddle.norm(label_dict)
        ...     return {"rel_l2": rel_l2}
        >>> metric_dict = FunctionalMetric(metric_expr)
        >>> output_dict = {'u': paddle.to_tensor([[0.5, 0.9], [1.1, -1.3], [-0.2, 1.5], [-0.1, -0.3]]),
        ...                'v': paddle.to_tensor([[0.5, 0.9], [1.1, -1.3], [-1.8, 1.0], [-0.2, 2.5]])}
        >>> result = metric_dict(output_dict)
        >>> print(result)
        {'rel_l2': Tensor(shape=[], dtype=float32, place=Place(gpu:0), stop_gradient=True,
               2.59985542)}
    """

    def __init__(
        self,
        metric_expr: Callable[
            [Dict[str, "paddle.Tensor"], Dict[str, "paddle.Tensor"]],
            Dict[str, "paddle.Tensor"],
        ],
        keep_batch: bool = False,
    ):
        super().__init__(keep_batch)
        self.metric_expr = metric_expr

    def forward(self, output_dict, label_dict=None) -> Dict[str, "paddle.Tensor"]:
        metric: Dict[str, "paddle.Tensor"] = self.metric_expr(output_dict, label_dict)
        if self.keep_batch:
            for name, value in metric.items():
                if hasattr(value, "ndim") and value.ndim < 1:
                    raise AssertionError(
                        f"metric[{name!r}].shape should be like [batch_size, ...], "
                        f"but got {value.shape} when keep_batch is True, please check "
                        "the return value of your metric_expr function."
                    )
        return metric
