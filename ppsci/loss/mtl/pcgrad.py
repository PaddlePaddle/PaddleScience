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

from typing import ClassVar
from typing import List

import numpy as np
import paddle
from paddle import nn

from ppsci.loss.mtl import base


class PCGrad(base.LossAggregator):
    r"""
    **P**rojecting **C**onflicting Gradients

    [Gradient Surgery for Multi-Task Learning](https://papers.nips.cc/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html)

    Code reference: [https://github.com/tianheyu927/PCGrad/blob/master/PCGrad_tf.py](https://github.com/tianheyu927/PCGrad/blob/master/PCGrad_tf.py)

    Attributes:
        should_persist (bool): Whether to persist the loss aggregator when saving.
            Those loss aggregators with parameters and/or buffers should be persisted.

    Args:
        model (nn.Layer): Training model.

    Examples:
        >>> import paddle
        >>> from ppsci.loss import mtl
        >>> model = paddle.nn.Linear(3, 4)
        >>> loss_aggregator = mtl.PCGrad(model)
        >>> for i in range(5):
        ...     x1 = paddle.randn([8, 3])
        ...     x2 = paddle.randn([8, 3])
        ...     y1 = model(x1)
        ...     y2 = model(x2)
        ...     loss1 = paddle.sum(y1)
        ...     loss2 = paddle.sum((y2 - 2) ** 2)
        ...     loss_aggregator({'loss1': loss1, 'loss2': loss2}).backward()
    """
    should_persist: ClassVar[bool] = False

    def __init__(self, model: nn.Layer) -> None:
        super().__init__(model)
        self._zero = paddle.zeros([])

    def __float__(self) -> float:
        """Return the summed loss as a float for logging.

        `__call__` returns the aggregator itself so that `Solver` can drive its
        own `backward()`, which leaves no tensor loss for logging. Summing the
        per-task losses gives a comparable scalar for `float(total_loss)`.
        """
        with paddle.no_grad():
            return float(sum(self.losses.values()))

    def backward(self, retain_graph: bool = False) -> None:
        # shuffle order of losses
        keys = list(self.losses.keys())
        np.random.shuffle(keys)
        self.losses = {key: self.losses[key] for key in keys}

        grads_list = self._compute_grads(retain_graph=retain_graph)
        with paddle.no_grad():
            refined_grads = self._refine_grads(grads_list)
            self._set_grads(refined_grads)
        if not retain_graph:
            self.losses = {k: v.detach() for k, v in self.losses.items()}

    def _compute_grads(self, retain_graph: bool = False) -> List[paddle.Tensor]:
        # compute all gradients derived by each loss
        #
        # NOTE: use `paddle.grad(..., allow_unused=True)` instead of repeated
        # `loss.backward()`, so the per-parameter gradients are only computed and
        # never accumulate into `.grad`, leaving the optimizer state untouched.
        # Every trainable parameter must receive a gradient from every loss so
        # `_refine_grads` unpacks against `params` cleanly; otherwise raise.
        params = [p for p in self.model.parameters() if not p.stop_gradient]
        grads_list = []  # num_params x num_losses
        num_losses = len(self.losses)
        for idx, key in enumerate(self.losses):
            grads = paddle.grad(
                self.losses[key],
                params,
                create_graph=False,
                # retain the shared forward graph until the final loss is differentiated
                retain_graph=True if idx < num_losses - 1 else retain_graph,
                allow_unused=True,
            )
            if any(g is None for g in grads):
                raise NotImplementedError(
                    "PCGrad does not currently support models with parameters "
                    f"that receive None gradient (for loss '{key}')."
                )
            grads_list.append(paddle.concat([g.reshape([-1]) for g in grads]))

        return grads_list

    def _refine_grads(self, grads_list: List[paddle.Tensor]) -> List[paddle.Tensor]:
        def proj_grad(grad: paddle.Tensor):
            for k in range(self.loss_num):
                inner_product = paddle.sum(grad * grads_list[k])
                proj_direction = inner_product / paddle.sum(
                    grads_list[k] * grads_list[k]
                )
                grad = grad - paddle.minimum(proj_direction, self._zero) * grads_list[k]
            return grad

        grads_list = [proj_grad(grad) for grad in grads_list]

        # Unpack flattened projected gradients back to their original shapes.
        params = [p for p in self.model.parameters() if not p.stop_gradient]
        proj_grads: List[paddle.Tensor] = []
        for j in range(self.loss_num):
            start_idx = 0
            for idx, var in enumerate(params):
                grad_shape = var.shape
                flatten_dim = var.numel()
                refined_grad = grads_list[j][start_idx : start_idx + flatten_dim]
                refined_grad = paddle.reshape(refined_grad, grad_shape)
                if len(proj_grads) < len(params):
                    proj_grads.append(refined_grad)
                else:
                    proj_grads[idx] += refined_grad
                start_idx += flatten_dim
        return proj_grads

    def _set_grads(self, grads_list: List[paddle.Tensor]) -> None:
        params = [p for p in self.model.parameters() if not p.stop_gradient]
        for i, param in enumerate(params):
            param.grad = grads_list[i]
