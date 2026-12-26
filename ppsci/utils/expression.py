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
from typing import Optional
from typing import Tuple

import paddle
import paddle.profiler as paddle_profiler
from paddle import nn
from paddle.framework import core

if TYPE_CHECKING:
    from ppsci import constraint
    from ppsci import validate
    from ppsci import arch

from ppsci.autodiff import clear
from ppsci.utils import symbolic

__all__ = [
    "ExpressionSolver",
]


@paddle.jit.not_to_static
def _find_jet_node(
    expr_dict: Optional[Dict[str, Callable]], model: "arch.Arch"
) -> Optional[symbolic.JetNode]:
    """Find the JetNode of `model` in expressions converted by `lambdify`."""
    if not expr_dict:
        return None
    target = model._layers if isinstance(model, paddle.DataParallel) else model
    for expr in expr_dict.values():
        if isinstance(expr, symbolic.ComposedNode):
            for node in expr.callable_nodes:
                if isinstance(node, symbolic.JetNode) and node.model is target:
                    return node
    return None


def _model_forward(
    model: "arch.Arch",
    input_dict: Dict[str, "paddle.Tensor"],
    expr_dict: Optional[Dict[str, Callable]],
) -> Tuple[Dict[str, "paddle.Tensor"], Dict[str, "paddle.Tensor"]]:
    """Run model forward, return output dict and data dict for equation forward.

    If expressions contain a JetNode of `model`(`lambdify` with `jet=True`),
    the jet forward already gives model outputs together with their derivatives,
    so the plain model forward is skipped.
    """
    data_dict = dict(input_dict)
    jet_node = _find_jet_node(expr_dict, model)
    if jet_node is None:
        output_dict = model(input_dict)
        data_dict.update(output_dict)
    else:
        data_dict = jet_node(data_dict)
        # NOTE: avoid comprehensions here, see FusedDerivativeNode.forward
        output_dict = {}
        for key in jet_node.model.output_keys:
            output_dict[key] = data_dict[key]
    return output_dict, data_dict


class ExpressionSolver(nn.Layer):
    """Expression computing helper, which compute named result according to corresponding
    function and related inputs.

    Examples:
        >>> import ppsci
        >>> model = ppsci.arch.MLP(("x", "y"), ("u", "v"), 5, 128)
        >>> expr_solver = ExpressionSolver()
    """

    nvtx_flag: bool  # only for nsight analysis
    profiler_flag: bool  # only for paddle profiler analysis

    def __init__(self):
        super().__init__()
        self.nvtx_flag = False
        self.profiler_flag = False

    def forward(self, *args, **kwargs):
        raise NotImplementedError(
            "Use train_forward/eval_forward/visu_forward instead of forward."
        )

    def train_forward(
        self,
        expr_dicts: Tuple[Dict[str, Callable], ...],
        input_dicts: Tuple[Dict[str, "paddle.Tensor"], ...],
        model: arch.Arch,
        constraint: Dict[str, "constraint.Constraint"],
        label_dicts: Tuple[Dict[str, "paddle.Tensor"], ...],
        weight_dicts: Tuple[Dict[str, "paddle.Tensor"], ...],
    ) -> Tuple[Dict[str, "paddle.Tensor"], Dict[str, "paddle.Tensor"]]:
        """Forward computation for training, including model forward and equation
        forward.

        Args:
            expr_dicts (Tuple[Dict[str, Callable], ...]): Tuple of expression dicts.
            input_dicts (Tuple[Dict[str, paddle.Tensor], ...]): Tuple of input dicts.
            model (arch.Arch): NN model.
            constraint (Dict[str, "constraint.Constraint"]): Constraint dict.
            label_dicts (Tuple[Dict[str, paddle.Tensor], ...]): Tuple of label dicts.
            weight_dicts (Tuple[Dict[str, paddle.Tensor], ...]): Tuple of weight dicts.

        Returns:
            Tuple[Dict[str, "paddle.Tensor"], Dict[str, "paddle.Tensor"]]:
                losses_all: A flat dictionary of all individual loss components.
                    This will be sent to the loss aggregator for computing the final scalar loss.
                losses_constraint: A grouped dictionary of detached scalar tensors (or 0.0 when
                    a constraint produces no losses) aggregated by constraint for logging,
                    avoiding mid-step D2H synchronization before backward.
        """
        losses_all: Dict[str, "paddle.Tensor"] = {}
        losses_constraint: Dict[str, "paddle.Tensor"] = {}

        for i, cst_name in enumerate(constraint):
            cst_obj = constraint[cst_name]

            if self.nvtx_flag:  # only for nsight analysis
                core.nvprof_nvtx_push(f"Constraint {cst_name}")
            profiler_event = (
                paddle_profiler.RecordEvent(f"Constraint {cst_name}")
                if self.profiler_flag
                else None
            )
            if profiler_event is not None:
                profiler_event.begin()

            try:
                # model forward
                output_dict, data_dict = _model_forward(
                    model, input_dicts[i], expr_dicts[i]
                )

                # equation forward
                for name, expr in expr_dicts[i].items():
                    output_dict[name] = expr(data_dict)

                # put field 'area' into output_dict
                if "area" in input_dicts[i]:
                    output_dict["area"] = input_dicts[i]["area"]

                # clear differentiation cache
                clear()

                # compute loss for each constraint according to its' own output, label and weight
                losses: Dict[str, "paddle.Tensor"] = cst_obj.loss(
                    output_dict,
                    label_dicts[i],
                    weight_dicts[i],
                )

                # Update losses into two dictionaries: 'losses_all' and 'losses_constraint'
                #
                # - 'losses_all': A flat dictionary of all individual loss components.
                #   This will be sent to the loss aggregator for computing the final scalar loss.
                # - 'losses_constraint': A grouped dictionary where losses are aggregated by constraint.
                #   This will mainly be used for logging and monitoring purposes.
                #
                # NOTE: Structure overview
                """
                | Constraints       | constraint_1(name=pde)   | constraint_2 (name=bc)               | Usage          |
                |-------------------|--------------------------|--------------------------------------|----------------|
                | Loss items        | loss_1, loss_2           | loss_3, loss_4                       | /              |
                | losses_all        | {loss_1: loss_1, loss_2: loss_2, loss_3: loss_3, loss_4:loss_4} | loss computing |
                | losses_constraint | {pde: loss_1 + loss_2}   | {bc: loss_3 + loss_4}                | logging        |
                """
                losses_constraint[cst_name] = 0.0
                for key in losses:
                    losses_constraint[cst_name] = (
                        losses_constraint[cst_name] + losses[key].detach()
                    )
                    if key in losses_all:
                        losses_all[key] = losses_all[key] + losses[key]
                    else:
                        losses_all[key] = losses[key]
            finally:
                if profiler_event is not None:
                    profiler_event.end()
                if self.nvtx_flag:  # only for nsight analysis
                    core.nvprof_nvtx_pop()

        return losses_all, losses_constraint

    def eval_forward(
        self,
        expr_dict: Dict[str, Callable],
        input_dict: Dict[str, "paddle.Tensor"],
        model: arch.Arch,
        validator: "validate.Validator",
        label_dict: Dict[str, "paddle.Tensor"],
        weight_dict: Dict[str, "paddle.Tensor"],
    ) -> Tuple[Dict[str, "paddle.Tensor"], Dict[str, "paddle.Tensor"]]:
        """Forward computation for evaluation, including model forward and equation
        forward.

        Args:
            expr_dict (Dict[str, Callable]): Expression dict.
            input_dict (Dict[str, paddle.Tensor]): Input dict.
            model (arch.Arch): NN model.
            validator (validate.Validator): Validator.
            label_dict (Dict[str, paddle.Tensor]): Label dict.
            weight_dict (Dict[str, paddle.Tensor]): Weight dict.

        Returns:
            Tuple[Dict[str, paddle.Tensor], Dict[str, paddle.Tensor]]: Result dict and loss for
                given validator.
        """
        # model forward
        output_dict, data_dict = _model_forward(model, input_dict, expr_dict)

        # equation forward
        for name, expr in expr_dict.items():
            output_dict[name] = expr(data_dict)

        # put field 'area' into output_dict
        if "area" in input_dict:
            output_dict["area"] = input_dict["area"]

        # clear differentiation cache
        clear()

        # compute loss for each validator according to its' own output, label and weight
        validator_losses: Dict[str, "paddle.Tensor"] = {}
        if callable(validator.loss):
            validator_losses = validator.loss(
                output_dict,
                label_dict,
                weight_dict,
            )
        return output_dict, validator_losses

    def visu_forward(
        self,
        expr_dict: Optional[Dict[str, Callable]],
        input_dict: Dict[str, "paddle.Tensor"],
        model: arch.Arch,
    ) -> Dict[str, "paddle.Tensor"]:
        """Forward computation for visualization, including model forward and equation
        forward.

        Args:
            expr_dict (Optional[Dict[str, Callable]]): Expression dict.
            input_dict (Dict[str, paddle.Tensor]): Input dict.
            model (arch.Arch): NN model.

        Returns:
            Dict[str, paddle.Tensor]: Result dict for given expression dict.
        """
        # model forward
        output_dict, data_dict = _model_forward(model, input_dict, expr_dict)

        if isinstance(expr_dict, dict):
            # equation forward
            for name, expr in expr_dict.items():
                output_dict[name] = expr(data_dict)

        # clear differentiation cache
        clear()

        return output_dict
