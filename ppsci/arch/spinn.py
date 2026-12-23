# Copyright (c) 2024 PaddlePaddle Authors. All Rights Reserved.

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

import math
from typing import Dict
from typing import List
from typing import Optional
from typing import Sequence
from typing import Tuple
from typing import Union

import paddle
import paddle.nn as nn

from ppsci.arch import base
from ppsci.arch.mlp import ModifiedMLP
from ppsci.autodiff import jet
from ppsci.utils import initializer


class SPINN(base.Arch):
    """Separable Physics-Informed Neural Networks.

    Args:
        input_keys (Tuple[str, ...]): Keys of input variables.
        output_keys (Tuple[str, ...]): Keys of output variables.
        r (int): Number of features for each output dimension.
        num_layers (int): Number of layers.
        hidden_size (int): Size of hidden layer.
        activation (str, optional): Name of activation function.
        skip_connection (bool, optional): Whether to use skip connection.
        weight_norm (bool, optional): Whether to use weight normalization.
        periods (Optional[Dict[str, Tuple[float, bool]]], optional): Periodicity of input variables.
        fourier (Optional[Dict[str, Union[float, int]]], optional): Frequency of input variables.
        random_weight (Optional[Dict[str, float]], optional): Random weight of linear layer.

    Examples:
        >>> from ppsci.arch import SPINN
        >>> model = SPINN(
        ...     input_keys=('x', 'y', 'z'),
        ...     output_keys=('u', 'v'),
        ...     r=32,
        ...     num_layers=4,
        ...     hidden_size=32,
        ... )
        >>> input_dict = {"x": paddle.rand([3, 1]),
        ...               "y": paddle.rand([4, 1]),
        ...               "z": paddle.rand([5, 1])}
        >>> output_dict = model(input_dict)
        >>> print(output_dict["u"].shape)
        [3, 4, 5, 1]
        >>> print(output_dict["v"].shape)
        [3, 4, 5, 1]
    """

    # Separable forward jet outperforms reverse mode starting from 1st-order derivatives.
    jet_min_deriv_order: int = 1

    def __init__(
        self,
        input_keys: Tuple[str, ...],
        output_keys: Tuple[str, ...],
        r: int,
        num_layers: int,
        hidden_size: int,
        activation: str = "tanh",
        skip_connection: bool = False,
        weight_norm: bool = False,
        periods: Optional[Dict[str, Tuple[float, bool]]] = None,
        fourier: Optional[Dict[str, Union[float, int]]] = None,
        random_weight: Optional[Dict[str, float]] = None,
    ):

        super().__init__()
        self.input_keys = input_keys
        self.output_keys = output_keys
        self.r = r

        if periods:
            unknown_keys = [k for k in periods if k not in self.input_keys]
            if unknown_keys:
                raise ValueError(
                    f"Keys in periods {unknown_keys} must be in input_keys {self.input_keys}."
                )

        self.branch_nets = nn.LayerList()
        for key in self.input_keys:
            branch_periods = {key: periods[key]} if periods and key in periods else None
            self.branch_nets.append(
                ModifiedMLP(
                    input_keys=(key,),
                    output_keys=("f",),
                    num_layers=num_layers,
                    hidden_size=hidden_size,
                    activation=activation,
                    skip_connection=skip_connection,
                    weight_norm=weight_norm,
                    output_dim=r * len(output_keys),
                    periods=branch_periods,
                    fourier=fourier,
                    random_weight=random_weight,
                )
            )

        self._init_weights()

    def _init_weights(self):
        for m in self.sublayers(True):
            if isinstance(m, nn.Linear):
                initializer.glorot_normal_(m.weight)
                initializer.zeros_(m.bias)

    def _tensor_contraction(self, x: paddle.Tensor, y: paddle.Tensor) -> paddle.Tensor:
        """Tensor contraction between two tensors along the last channel.

        Args:
            x (Tensor): Input tensor with shape [*N, C].
            y (Tensor): Input tensor with shape [*M, C]

        Returns:
            Tensor: Output tensor with shape [*N, *M, C].
        """
        x_ndim = x.ndim
        y_ndim = y.ndim
        out_dim = x_ndim + y_ndim - 1

        # Align the dimensions of x and y to out_dim
        if x_ndim < out_dim:
            # Add singleton dimensions to x at the end of dimensions
            x = x.unsqueeze([-2] * (out_dim - x_ndim))
        if y_ndim < out_dim:
            # Add singleton dimensions to y at the begin of dimensions
            y = y.unsqueeze([0] * (out_dim - y_ndim))

        # Multiply x and y with implicit broadcasting
        out = x * y

        return out

    def _contract_features(
        self, features: List[paddle.Tensor]
    ) -> List[paddle.Tensor]:
        """Contract per-axis branch features [N_j, r * out_dim] into [N_0, ..., N_{d-1}, 1]."""
        num_inputs = len(features)
        num_outputs = len(self.output_keys)
        output = []
        for i in range(num_outputs):
            st, ed = i * self.r, (i + 1) * self.r
            acc = features[0] if num_outputs == 1 else features[0][:, st:ed]
            if num_inputs == 1:
                output.append(acc.sum(-1, keepdim=True))
                continue
            for j in range(1, num_inputs - 1):
                feat_j = features[j] if num_outputs == 1 else features[j][:, st:ed]
                acc = self._tensor_contraction(acc, feat_j)
            last_feat = features[-1] if num_outputs == 1 else features[-1][:, st:ed]
            # Contract the last axis with matmul to avoid materializing [N_0, ..., N_{d-1}, r].
            output.append(paddle.matmul(acc, last_feat, transpose_y=True).unsqueeze(-1))
        return output

    def forward_tensor(self, *xs) -> List[paddle.Tensor]:
        # forward each dim branch
        feature_f = []
        for i, input_var in enumerate(xs):
            input_i = {self.input_keys[i]: input_var}
            output_f_i = self.branch_nets[i](input_i)
            feature_f.append(output_f_i["f"])  # [N_i, r*output_dim]

        return self._contract_features(feature_f)

    @paddle.jit.not_to_static
    def jet_supported(self) -> Tuple[bool, str]:
        """Whether `forward_jet` gives the same result as `forward`.

        Returns:
            Tuple[bool, str]: Whether jet is supported, and why it is not.
        """
        if type(self).forward is not SPINN.forward:
            return False, "forward is overridden by a subclass"
        if type(self).forward_tensor is not SPINN.forward_tensor:
            return False, "forward_tensor is overridden by a subclass"
        if self._input_transform is not None:
            return False, "an input transform is registered"
        if self._output_transform is not None:
            return False, "an output transform is registered"
        for branch in self.branch_nets:
            if type(branch) is not ModifiedMLP:
                return False, f"branch {type(branch).__name__} is not ModifiedMLP"
            ok, reason = branch.jet_supported(check_output_dim=False)
            if not ok:
                return False, f"branch: {reason}"
        return True, ""

    @paddle.jit.not_to_static
    def _parse_jet_derivatives(
        self,
        derivatives: Union[Dict[str, int], Sequence[Tuple[str, ...]], jet.Plan],
    ) -> Tuple[
        List[Optional[jet.Plan]],
        List[Tuple[Tuple[int, ...], Tuple[str, ...]]],
    ]:
        """Parse derivatives into per-axis 1D jet plans and grouped contractions."""
        if isinstance(derivatives, dict):
            raw_items: List[Tuple[str, ...]] = []
            for name, order in derivatives.items():
                if name not in self.input_keys:
                    raise KeyError(
                        f"Direction '{name}' is not in inputs {self.input_keys}."
                    )
                if order < 0:
                    raise ValueError(
                        f"Derivative order for '{name}' must be non-negative, but got {order}."
                    )
                for k in range(1, order + 1):
                    raw_items.append((name,) * k)
        elif isinstance(derivatives, jet.Plan):
            raw_items = [tuple(s[2:].split("__")) for s in derivatives.suffixes]
        else:
            raw_items = [tuple(item) for item in derivatives if item]

        if not raw_items:
            raise ValueError("No derivative is given to make a jet plan.")

        groups: Dict[Tuple[int, ...], List[str]] = {(0,) * len(self.input_keys): [""]}
        for item in raw_items:
            for name in item:
                if name not in self.input_keys:
                    raise KeyError(
                        f"Direction '{name}' is not in inputs {self.input_keys}."
                    )
            orders = tuple(item.count(k) for k in self.input_keys)
            suffix = "__" + "__".join(item)
            suffixes = groups.setdefault(orders, [])
            if suffix not in suffixes:
                suffixes.append(suffix)

        branch_plans: List[Optional[jet.Plan]] = []
        for j, key in enumerate(self.input_keys):
            max_order = max(o[j] for o in groups)
            branch_plans.append(
                None if max_order == 0 else jet.make_plan({key: max_order})
            )
        return branch_plans, [(o, tuple(s)) for o, s in groups.items()]

    def forward_jet(
        self,
        x: Dict[str, paddle.Tensor],
        derivatives: Union[Dict[str, int], Sequence[Tuple[str, ...]], jet.Plan],
    ) -> Dict[str, paddle.Tensor]:
        """Compute outputs and requested derivatives by separable 1D branch jets.

        Because each branch depends only on one input coordinate, any pure or
        mixed partial derivative equals the tensor contraction of the matching
        1D branch derivatives.

        Args:
            x (Dict[str, paddle.Tensor]): Input dict with per-axis tensors of
                shape ``[N_j, 1]``.
            derivatives (Union[Dict[str, int], Sequence[Tuple[str, ...]], jet.Plan]):
                Highest pure order of each input key, e.g. ``{"t": 1, "x": 2}``;
                or exact derivative tuples, e.g. ``[("t", "t"), ("x", "x")]``;
                or a ``jet.Plan``.

        Returns:
            Dict[str, paddle.Tensor]: Outputs and requested derivatives, each
                with shape ``[N_0, ..., N_{d-1}, 1]``.
        """
        supported, reason = self.jet_supported()
        if not supported:
            raise NotImplementedError(f"forward_jet is unavailable: {reason}.")

        branch_plans, groups = self._parse_jet_derivatives(derivatives)
        num_inputs = len(self.input_keys)

        branch_derivs: List[List[paddle.Tensor]] = []
        for j, branch in enumerate(self.branch_nets):
            key = self.input_keys[j]
            plan = branch_plans[j]
            if plan is None:
                branch_derivs.append([branch({key: x[key]})["f"]])
            else:
                y_jet, _ = branch._forward_jet({key: x[key]}, plan)
                derivs_j = [y_jet.coeffs[0]]
                for k in range(1, y_jet.order + 1):
                    coeff = y_jet.coeffs[k][0]
                    derivs_j.append(
                        coeff if k == 1 else coeff * float(math.factorial(k))
                    )
                branch_derivs.append(derivs_j)

        out: Dict[str, paddle.Tensor] = {}
        for orders, suffixes in groups:
            feats = []
            for j in range(num_inputs):
                feats.append(branch_derivs[j][orders[j]])
            d_outs = self._contract_features(feats)
            for suffix in suffixes:
                for i in range(len(self.output_keys)):
                    out[self.output_keys[i] + suffix] = d_outs[i]

        return out

    def forward(self, x):
        if self._input_transform is not None:
            x = self._input_transform(x)

        output = self.forward_tensor(*[x[key] for key in self.input_keys])

        output = {key: output[i] for i, key in enumerate(self.output_keys)}

        if self._output_transform is not None:
            output = self._output_transform(x, output)

        return output
