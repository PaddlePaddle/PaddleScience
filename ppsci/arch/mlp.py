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

from typing import Dict
from typing import Optional
from typing import Sequence
from typing import Tuple
from typing import Union

import numpy as np
import paddle
import paddle.nn as nn

from ppsci.arch import activation as act_mod
from ppsci.arch import base
from ppsci.autodiff import jet
from ppsci.utils import initializer


class WeightNormLinear(nn.Layer):
    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight_v = self.create_parameter((in_features, out_features))
        self.weight_g = self.create_parameter((out_features,))
        if bias:
            self.bias = self.create_parameter((out_features,))
        else:
            self.bias = None
        self._init_weights()

    def _init_weights(self) -> None:
        initializer.xavier_uniform_(self.weight_v)
        initializer.constant_(self.weight_g, 1.0)
        if self.bias is not None:
            initializer.constant_(self.bias, 0.0)

    def forward(self, input):
        # Reduce along the contiguous axis so the L2 reduction matches PyTorch's
        # WeightNormLinear (weight stored as [out_features, in_features], norm
        # over dim=1) instead of reducing the strided axis 0 of [in, out].
        norm = (
            self.weight_v.transpose([1, 0])
            .norm(p=2, axis=1, keepdim=True)
            .transpose([1, 0])
        )
        weight = self.weight_g * self.weight_v / norm
        return nn.functional.linear(input, weight, self.bias)


class RandomWeightFactorization(nn.Layer):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        mean: float = 0.5,
        std: float = 0.1,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight_v = self.create_parameter((in_features, out_features))
        self.weight_g = self.create_parameter((out_features,))
        if bias:
            self.bias = self.create_parameter((out_features,))
        else:
            self.bias = None

        self._init_weights(mean, std)

    def _init_weights(self, mean, std):
        with paddle.no_grad():
            initializer.glorot_normal_(self.weight_v)

            nn.initializer.Normal(mean, std)(self.weight_g)
            paddle.assign(paddle.exp(self.weight_g), self.weight_g)
            paddle.assign(self.weight_v / self.weight_g, self.weight_v)
            if self.bias is not None:
                initializer.constant_(self.bias, 0.0)

        self.weight_g.stop_gradient = False
        self.weight_v.stop_gradient = False
        if self.bias is not None:
            self.bias.stop_gradient = False

    def forward(self, input):
        return nn.functional.linear(input, self.weight_g * self.weight_v, self.bias)


class PeriodEmbedding(nn.Layer):
    def __init__(self, periods: Dict[str, Tuple[float, bool]]):
        super().__init__()
        self.freqs_dict = {
            k: self.create_parameter(
                [],
                attr=paddle.ParamAttr(trainable=trainable),
                default_initializer=nn.initializer.Constant(2 * np.pi / float(p)),
            )  # mu = 2*pi / period for sin/cos function
            for k, (p, trainable) in periods.items()
        }
        self.freqs = nn.ParameterList(list(self.freqs_dict.values()))

    def forward(self, x: Dict[str, paddle.Tensor]):
        y = {k: v for k, v in x.items()}  # shallow copy to avoid modifying input dict

        for k, w in self.freqs_dict.items():
            y[k] = paddle.concat([paddle.cos(w * x[k]), paddle.sin(w * x[k])], axis=-1)

        return y


class FourierEmbedding(nn.Layer):
    def __init__(self, in_features, out_features, scale):
        super().__init__()
        if out_features % 2 != 0:
            raise ValueError(f"out_features must be even, but got {out_features}.")

        self.kernel = self.create_parameter(
            [in_features, out_features // 2],
            default_initializer=nn.initializer.Normal(std=scale),
        )

    def forward(self, x: paddle.Tensor):
        y = paddle.concat(
            [
                paddle.cos(x @ self.kernel),
                paddle.sin(x @ self.kernel),
            ],
            axis=-1,
        )
        return y


def _jet_io_matched(
    model: base.Arch, first_layer: nn.Layer, check_output_dim: bool = True
) -> bool:
    """Whether `model` takes one column per input key and (optionally) gives
    one column per output key, as assumed by `jet.make_jets` and `jet.extract`.

    Args:
        model (base.Arch): MLP, ModifiedMLP, or PirateNet.
        first_layer (nn.Layer): Layer applied on the concatenated inputs.
        check_output_dim (bool, optional): Whether to require output columns to
            match `len(model.output_keys)`. Defaults to True.
    """
    # weight of Linear, WeightNormLinear, RandomWeightFactorization and
    # FourierEmbedding all have shape [in_features, ...]
    in_shape = _weight_shape(first_layer)
    num_inputs = len(model.input_keys) + (len(model.periods) if model.periods else 0)
    if len(in_shape) != 2 or in_shape[0] != num_inputs:
        return False
    if not check_output_dim:
        return True
    out_shape = _weight_shape(model.last_fc)
    return len(out_shape) == 2 and out_shape[1] == len(model.output_keys)


def _weight_shape(layer: nn.Layer) -> Tuple[int, ...]:
    # NOTE: avoid looping over attribute names, which fails under to_static
    if hasattr(layer, "weight"):
        return tuple(layer.weight.shape)
    if hasattr(layer, "weight_v"):
        return tuple(layer.weight_v.shape)
    if hasattr(layer, "kernel"):
        return tuple(layer.kernel.shape)
    return ()


class MLP(base.Arch):
    """Multi layer perceptron network.

    Args:
        input_keys (Tuple[str, ...]): Name of input keys, such as ("x", "y", "z").
        output_keys (Tuple[str, ...]): Name of output keys, such as ("u", "v", "w").
        num_layers (int): Number of hidden layers.
        hidden_size (Union[int, Tuple[int, ...]]): Number of hidden size.
            An integer for all layers, or list of integer specify each layer's size.
        activation (str, optional): Name of activation function. Defaults to "tanh".
        skip_connection (bool, optional): Whether to use skip connection. All
            hidden layers at even indices (the skip sources) must have the same
            width. Defaults to False.
        weight_norm (bool, optional): Whether to apply weight norm on parameter(s). Defaults to False.
        input_dim (Optional[int]): Number of input's dimension. Defaults to None.
        output_dim (Optional[int]): Number of output's dimension. Defaults to None.
        periods (Optional[Dict[int, Tuple[float, bool]]]): Period of each input key,
            input in given channel will be period embedded if specified, each tuple of
            periods list is [period, trainable]. Defaults to None.
        fourier (Optional[Dict[str, Union[float, int]]]): Random fourier feature embedding,
            e.g. {'dim': 256, 'scale': 1.0}. Defaults to None.
        random_weight (Optional[Dict[str, float]]): Mean and std of random weight
            factorization layer, e.g. {"mean": 0.5, "std: 0.1"}. Defaults to None.

    Examples:
        >>> import paddle
        >>> import ppsci
        >>> model = ppsci.arch.MLP(
        ...     input_keys=("x", "y"),
        ...     output_keys=("u", "v"),
        ...     num_layers=5,
        ...     hidden_size=128
        ... )
        >>> input_dict = {"x": paddle.rand([64, 1]),
        ...               "y": paddle.rand([64, 1])}
        >>> output_dict = model(input_dict)
        >>> print(output_dict["u"].shape)
        [64, 1]
        >>> print(output_dict["v"].shape)
        [64, 1]
    """

    def __init__(
        self,
        input_keys: Tuple[str, ...],
        output_keys: Tuple[str, ...],
        num_layers: int,
        hidden_size: Union[int, Tuple[int, ...]],
        activation: str = "tanh",
        skip_connection: bool = False,
        weight_norm: bool = False,
        input_dim: Optional[int] = None,
        output_dim: Optional[int] = None,
        periods: Optional[Dict[int, Tuple[float, bool]]] = None,
        fourier: Optional[Dict[str, Union[float, int]]] = None,
        random_weight: Optional[Dict[str, float]] = None,
    ):
        super().__init__()
        self.input_keys = input_keys
        self.output_keys = output_keys
        self.linears = []
        self.acts = []
        self.periods = periods
        self.fourier = fourier
        if periods:
            self.period_emb = PeriodEmbedding(periods)

        if isinstance(hidden_size, (tuple, list)):
            if num_layers is not None:
                raise ValueError(
                    "num_layers should be None when hidden_size is specified"
                )
        elif isinstance(hidden_size, int):
            if not isinstance(num_layers, int):
                raise ValueError(
                    "num_layers should be an int when hidden_size is an int"
                )
            hidden_size = [hidden_size] * num_layers
        else:
            raise ValueError(
                f"hidden_size should be list of int or int, but got {type(hidden_size)}"
            )

        if skip_connection:
            skip_sizes = list(hidden_size)[0::2]
            if len(set(skip_sizes)) > 1:
                raise ValueError(
                    "skip_connection=True requires all hidden sizes at even "
                    f"layer indices (0, 2, 4, ...) to be equal, but got {skip_sizes}"
                )

        # initialize FC layer(s)
        cur_size = len(self.input_keys) if input_dim is None else input_dim
        if input_dim is None and periods:
            # period embedded channel(s) will be doubled automatically
            # if input_dim is not specified
            cur_size += len(periods)

        if fourier:
            self.fourier_emb = FourierEmbedding(
                cur_size, fourier["dim"], fourier["scale"]
            )
            cur_size = fourier["dim"]

        for i, _size in enumerate(hidden_size):
            if weight_norm:
                self.linears.append(WeightNormLinear(cur_size, _size))
            elif random_weight:
                self.linears.append(
                    RandomWeightFactorization(
                        cur_size,
                        _size,
                        mean=random_weight["mean"],
                        std=random_weight["std"],
                    )
                )
            else:
                self.linears.append(nn.Linear(cur_size, _size))

            # initialize activation function
            self.acts.append(
                act_mod.get_activation(activation)
                if activation != "stan"
                else act_mod.get_activation(activation)(_size)
            )
            # special initialization for certain activation
            # TODO: Adapt code below to a more elegant style
            if activation == "siren":
                if i == 0:
                    act_mod.Siren.init_for_first_layer(self.linears[-1])
                else:
                    act_mod.Siren.init_for_hidden_layer(self.linears[-1])

            cur_size = _size

        self.linears = nn.LayerList(self.linears)
        self.acts = nn.LayerList(self.acts)
        if random_weight:
            self.last_fc = RandomWeightFactorization(
                cur_size,
                len(self.output_keys) if output_dim is None else output_dim,
                mean=random_weight["mean"],
                std=random_weight["std"],
            )
        else:
            self.last_fc = nn.Linear(
                cur_size,
                len(self.output_keys) if output_dim is None else output_dim,
            )

        self.skip_connection = skip_connection

    def forward_tensor(self, x):
        y = x
        skip = None
        for i, linear in enumerate(self.linears):
            y = linear(y)
            if self.skip_connection and i % 2 == 0:
                if skip is not None:
                    y = y + skip
                skip = y
            y = self.acts[i](y)

        y = self.last_fc(y)

        return y

    def jet_supported(self) -> Tuple[bool, str]:
        """Whether `forward_jet` gives the same result as `forward`.

        Returns:
            Tuple[bool, str]: Whether jet is supported, and why it is not.
        """
        if type(self).forward is not MLP.forward:
            return False, "forward is overridden by a subclass"
        if type(self).forward_tensor is not MLP.forward_tensor:
            return False, "forward_tensor is overridden by a subclass"
        if self._input_transform is not None:
            return False, "an input transform is registered"
        if self._output_transform is not None:
            return False, "an output transform is registered"
        first = self.fourier_emb if self.fourier else self.linears[0]
        if not _jet_io_matched(self, first):
            return False, (
                "input/output columns do not match input_keys/output_keys, "
                "e.g. input_dim or output_dim is set"
            )
        for act in self.acts:
            if not jet.is_supported_activation(act):
                return False, f"activation {type(act).__name__} is not supported"
        return True, ""

    def forward_jet(
        self,
        x: Dict[str, paddle.Tensor],
        derivatives: Union[Dict[str, int], Sequence[Tuple[str, ...]], jet.Plan],
    ) -> Dict[str, paddle.Tensor]:
        """Compute outputs and their derivatives in one Taylor-mode forward pass.

        Args:
            x (Dict[str, paddle.Tensor]): Input dict.
            derivatives (Union[Dict[str, int], Sequence[Tuple[str, ...]], jet.Plan]):
                Highest pure order of each input key, e.g. {"x": 4} for "u__x", ...,
                "u__x__x__x__x"; or derivatives as tuples of input keys, e.g.
                [("x", "x", "y", "y")] for "u__x__x__y__y", see `jet.make_plan`.

        Returns:
            Dict[str, paddle.Tensor]: Outputs and derivatives named like
                "u", "u__x", "u__x__x__y__y".
        """
        supported, reason = self.jet_supported()
        if not supported:
            raise NotImplementedError(f"forward_jet is unavailable: {reason}.")
        x, plan = jet.make_jets(x, derivatives)
        if self.periods:
            x = jet.period_embedding(x, self.period_emb)
        y = jet.concat([x[key] for key in self.input_keys], axis=-1)
        if self.fourier:
            y = jet.fourier_embedding(y, self.fourier_emb)

        skip = None
        for i, linear in enumerate(self.linears):
            y = jet.linear(y, linear)
            if self.skip_connection and i % 2 == 0:
                if skip is not None:
                    y = jet.add(y, skip)
                skip = y
            y = jet.activation(y, self.acts[i])
        y = jet.linear(y, self.last_fc)
        return jet.extract(y, self.output_keys, plan)

    def forward(self, x):
        if self._input_transform is not None:
            x = self._input_transform(x)

        if self.periods:
            x = self.period_emb(x)

        y = self.concat_to_tensor(x, self.input_keys, axis=-1)

        if self.fourier:
            y = self.fourier_emb(y)

        y = self.forward_tensor(y)
        y = self.split_to_dict(y, self.output_keys, axis=-1)

        if self._output_transform is not None:
            y = self._output_transform(x, y)
        return y


class ModifiedMLP(base.Arch):
    """Modified Multi layer perceptron network.

    Understanding and mitigating gradient pathologies in physics-informed
    neural networks. https://arxiv.org/pdf/2001.04536.pdf.

    Args:
        input_keys (Tuple[str, ...]): Name of input keys, such as ("x", "y", "z").
        output_keys (Tuple[str, ...]): Name of output keys, such as ("u", "v", "w").
        num_layers (int): Number of hidden layers.
        hidden_size (int): Number of hidden size, an integer for all layers.
        activation (str, optional): Name of activation function. Defaults to "tanh".
        skip_connection (bool, optional): Whether to use skip connection. Defaults to False.
        weight_norm (bool, optional): Whether to apply weight norm on parameter(s). Defaults to False.
        input_dim (Optional[int]): Number of input's dimension. Defaults to None.
        output_dim (Optional[int]): Number of output's dimension. Defaults to None.

    Examples:
        >>> import paddle
        >>> import ppsci
        >>> model = ppsci.arch.ModifiedMLP(
        ...     input_keys=("x", "y"),
        ...     output_keys=("u", "v"),
        ...     num_layers=5,
        ...     hidden_size=128
        ... )
        >>> input_dict = {"x": paddle.rand([64, 1]),
        ...               "y": paddle.rand([64, 1])}
        >>> output_dict = model(input_dict)
        >>> print(output_dict["u"].shape)
        [64, 1]
        >>> print(output_dict["v"].shape)
        [64, 1]
    """

    def __init__(
        self,
        input_keys: Tuple[str, ...],
        output_keys: Tuple[str, ...],
        num_layers: int,
        hidden_size: int,
        activation: str = "tanh",
        skip_connection: bool = False,
        weight_norm: bool = False,
        input_dim: Optional[int] = None,
        output_dim: Optional[int] = None,
        periods: Optional[Dict[int, Tuple[float, bool]]] = None,
        fourier: Optional[Dict[str, Union[float, int]]] = None,
        random_weight: Optional[Dict[str, float]] = None,
    ):
        super().__init__()
        self.input_keys = input_keys
        self.output_keys = output_keys
        self.linears = []
        self.acts = []
        self.periods = periods
        self.fourier = fourier
        if periods:
            self.period_emb = PeriodEmbedding(periods)
        if isinstance(hidden_size, int):
            if not isinstance(num_layers, int):
                raise ValueError("num_layers should be an int")
            hidden_size = [hidden_size] * num_layers
        else:
            raise ValueError(f"hidden_size should be int, but got {type(hidden_size)}")

        # initialize FC layer(s)
        cur_size = len(self.input_keys) if input_dim is None else input_dim
        if input_dim is None and periods:
            # period embedded channel(s) will be doubled automatically
            # if input_dim is not specified
            cur_size += len(periods)

        if fourier:
            self.fourier_emb = FourierEmbedding(
                cur_size, fourier["dim"], fourier["scale"]
            )
            cur_size = fourier["dim"]

        self.embed_u = nn.Sequential(
            (
                WeightNormLinear(cur_size, hidden_size[0])
                if weight_norm
                else (
                    nn.Linear(cur_size, hidden_size[0])
                    if random_weight is None
                    else RandomWeightFactorization(
                        cur_size,
                        hidden_size[0],
                        mean=random_weight["mean"],
                        std=random_weight["std"],
                    )
                )
            ),
            (
                act_mod.get_activation(activation)
                if activation != "stan"
                else act_mod.get_activation(activation)(hidden_size[0])
            ),
        )
        self.embed_v = nn.Sequential(
            (
                WeightNormLinear(cur_size, hidden_size[0])
                if weight_norm
                else (
                    nn.Linear(cur_size, hidden_size[0])
                    if random_weight is None
                    else RandomWeightFactorization(
                        cur_size,
                        hidden_size[0],
                        mean=random_weight["mean"],
                        std=random_weight["std"],
                    )
                )
            ),
            (
                act_mod.get_activation(activation)
                if activation != "stan"
                else act_mod.get_activation(activation)(hidden_size[0])
            ),
        )

        for i, _size in enumerate(hidden_size):
            if weight_norm:
                self.linears.append(WeightNormLinear(cur_size, _size))
            elif random_weight:
                self.linears.append(
                    RandomWeightFactorization(
                        cur_size,
                        _size,
                        mean=random_weight["mean"],
                        std=random_weight["std"],
                    )
                )
            else:
                self.linears.append(nn.Linear(cur_size, _size))

            # initialize activation function
            self.acts.append(
                act_mod.get_activation(activation)
                if activation != "stan"
                else act_mod.get_activation(activation)(_size)
            )
            # special initialization for certain activation
            # TODO: Adapt code below to a more elegant style
            if activation == "siren":
                if i == 0:
                    act_mod.Siren.init_for_first_layer(self.linears[-1])
                else:
                    act_mod.Siren.init_for_hidden_layer(self.linears[-1])

            cur_size = _size

        self.linears = nn.LayerList(self.linears)
        self.acts = nn.LayerList(self.acts)
        if random_weight:
            self.last_fc = RandomWeightFactorization(
                cur_size,
                len(self.output_keys) if output_dim is None else output_dim,
                mean=random_weight["mean"],
                std=random_weight["std"],
            )
        else:
            self.last_fc = nn.Linear(
                cur_size,
                len(self.output_keys) if output_dim is None else output_dim,
            )

        self.skip_connection = skip_connection

    def forward_tensor(self, x):
        u = self.embed_u(x)
        v = self.embed_v(x)

        y = x
        skip = None
        for i, linear in enumerate(self.linears):
            y = linear(y)
            y = self.acts[i](y)
            y = y * u + (1 - y) * v
            if self.skip_connection and i % 2 == 0:
                if skip is not None:
                    y = y + skip
                skip = y

        y = self.last_fc(y)

        return y

    @paddle.jit.not_to_static
    def jet_supported(self, check_output_dim: bool = True) -> Tuple[bool, str]:
        """Whether `forward_jet` gives the same result as `forward`.

        Args:
            check_output_dim (bool, optional): Whether to require output columns to
                match `len(self.output_keys)`. Defaults to True.

        Returns:
            Tuple[bool, str]: Whether jet is supported, and why it is not.
        """
        if type(self).forward is not ModifiedMLP.forward:
            return False, "forward is overridden by a subclass"
        if type(self).forward_tensor is not ModifiedMLP.forward_tensor:
            return False, "forward_tensor is overridden by a subclass"
        if self._input_transform is not None:
            return False, "an input transform is registered"
        if self._output_transform is not None:
            return False, "an output transform is registered"
        first = self.fourier_emb if self.fourier else self.embed_u[0]
        if not _jet_io_matched(self, first, check_output_dim=check_output_dim):
            return False, (
                "input/output columns do not match input_keys/output_keys, "
                "e.g. input_dim or output_dim is set"
            )
        for act in (self.embed_u[1], self.embed_v[1], *self.acts):
            if not jet.is_supported_activation(act):
                return False, f"activation {type(act).__name__} is not supported"
        return True, ""

    def _forward_jet(
        self,
        x: Dict[str, paddle.Tensor],
        derivatives: Union[Dict[str, int], Sequence[Tuple[str, ...]], jet.Plan],
    ) -> Tuple[jet.Jet, jet.Plan]:
        x, plan = jet.make_jets(x, derivatives)
        if self.periods:
            x = jet.period_embedding(x, self.period_emb)
        y = jet.concat([x[key] for key in self.input_keys], axis=-1)
        if self.fourier:
            y = jet.fourier_embedding(y, self.fourier_emb)

        u = jet.activation(jet.linear(y, self.embed_u[0]), self.embed_u[1])
        v = jet.activation(jet.linear(y, self.embed_v[0]), self.embed_v[1])
        # y * u + (1 - y) * v == v + y * (u - v)
        u_v = jet.sub(u, v)

        skip = None
        for i, linear in enumerate(self.linears):
            y = jet.activation(jet.linear(y, linear), self.acts[i])
            y = jet.add(v, jet.mul(y, u_v))
            if self.skip_connection and i % 2 == 0:
                if skip is not None:
                    y = jet.add(y, skip)
                skip = y

        y = jet.linear(y, self.last_fc)
        return y, plan

    def forward_jet(
        self,
        x: Dict[str, paddle.Tensor],
        derivatives: Union[Dict[str, int], Sequence[Tuple[str, ...]], jet.Plan],
    ) -> Dict[str, paddle.Tensor]:
        """Compute outputs and their derivatives in one Taylor-mode forward pass.

        Args:
            x (Dict[str, paddle.Tensor]): Input dict.
            derivatives (Union[Dict[str, int], Sequence[Tuple[str, ...]], jet.Plan]):
                Highest pure order of each input key, e.g. {"t": 1, "x": 2} for
                "u__t", "u__x" and "u__x__x"; or derivatives as tuples of input
                keys, e.g. [("x", "x", "y", "y")], see `jet.make_plan`.

        Returns:
            Dict[str, paddle.Tensor]: Outputs and derivatives named like
                "u", "u__t", "u__x__x".
        """
        supported, reason = self.jet_supported()
        if not supported:
            raise NotImplementedError(f"forward_jet is unavailable: {reason}.")
        y, plan = self._forward_jet(x, derivatives)
        return jet.extract(y, self.output_keys, plan)

    def forward(self, x):
        x_identity = x
        if self._input_transform is not None:
            x = self._input_transform(x)

        if self.periods:
            x = self.period_emb(x)

        y = self.concat_to_tensor(x, self.input_keys, axis=-1)

        if self.fourier:
            y = self.fourier_emb(y)

        y = self.forward_tensor(y)
        y = self.split_to_dict(y, self.output_keys, axis=-1)

        if self._output_transform is not None:
            y = self._output_transform(x_identity, y)
        return y


class PirateNetBlock(nn.Layer):
    r"""Basic block of PirateNet.

    $$
    \begin{align*}
        \Phi(\mathbf{x})=\left[\begin{array}{l}
        \cos (\mathbf{B} \mathbf{x}) \\
        \sin (\mathbf{B} \mathbf{x})
        \end{array}\right] \\
        \mathbf{f}^{(l)} & =\sigma\left(\mathbf{W}_1^{(l)} \mathbf{x}^{(l)}+\mathbf{b}_1^{(l)}\right) \\
        \mathbf{z}_1^{(l)} & =\mathbf{f}^{(l)} \odot \mathbf{U}+\left(1-\mathbf{f}^{(l)}\right) \odot \mathbf{V} \\
        \mathbf{g}^{(l)} & =\sigma\left(\mathbf{W}_2^{(l)} \mathbf{z}_1^{(l)}+\mathbf{b}_2^{(l)}\right) \\
        \mathbf{z}_2^{(l)} & =\mathbf{g}^{(l)} \odot \mathbf{U}+\left(1-\mathbf{g}^{(l)}\right) \odot \mathbf{V} \\
        \mathbf{h}^{(l)} & =\sigma\left(\mathbf{W}_3^{(l)} \mathbf{z}_2^{(l)}+\mathbf{b}_3^{(l)}\right) \\
        \mathbf{x}^{(l+1)} & =\alpha^{(l)} \cdot \mathbf{h}^{(l)}+\left(1-\alpha^{(l)}\right) \cdot \mathbf{x}^{(l)}
    \end{align*}
    $$

    Args:
        input_dim (int): Input dimension.
        embed_dim (int): Embedding dimension.
        activation (str, optional): Name of activation function. Defaults to "tanh".
        random_weight (Optional[Dict[str, float]]): Mean and std of random weight
            factorization layer, e.g. {"mean": 0.5, "std: 0.1"}. Defaults to None.
    """

    def __init__(
        self,
        input_dim: int,
        embed_dim: int,
        activation: str = "tanh",
        random_weight: Optional[Dict[str, float]] = None,
    ):
        super().__init__()
        self.linear1 = (
            nn.Linear(input_dim, embed_dim)
            if random_weight is None
            else RandomWeightFactorization(
                input_dim,
                embed_dim,
                mean=random_weight["mean"],
                std=random_weight["std"],
            )
        )
        self.linear2 = (
            nn.Linear(embed_dim, embed_dim)
            if random_weight is None
            else RandomWeightFactorization(
                embed_dim,
                embed_dim,
                mean=random_weight["mean"],
                std=random_weight["std"],
            )
        )
        self.linear3 = (
            nn.Linear(embed_dim, embed_dim)
            if random_weight is None
            else RandomWeightFactorization(
                embed_dim,
                embed_dim,
                mean=random_weight["mean"],
                std=random_weight["std"],
            )
        )
        self.alpha = self.create_parameter(
            [
                1,
            ],
            default_initializer=nn.initializer.Constant(0),
        )
        self.act1 = (
            act_mod.get_activation(activation)
            if activation != "stan"
            else act_mod.get_activation(activation)(embed_dim)
        )
        self.act2 = (
            act_mod.get_activation(activation)
            if activation != "stan"
            else act_mod.get_activation(activation)(embed_dim)
        )
        self.act3 = (
            act_mod.get_activation(activation)
            if activation != "stan"
            else act_mod.get_activation(activation)(embed_dim)
        )

    def forward(self, x, u, v):
        f = self.act1(self.linear1(x))
        z1 = f * u + (1 - f) * v
        g = self.act2(self.linear2(z1))
        z2 = g * u + (1 - g) * v
        h = self.act3(self.linear3(z2))
        out = self.alpha * h + (1 - self.alpha) * x
        return out

    def forward_jet(self, x: jet.Jet, u: jet.Jet, v: jet.Jet) -> jet.Jet:
        # f * u + (1 - f) * v == v + f * (u - v)
        u_v = jet.sub(u, v)
        f = jet.activation(jet.linear(x, self.linear1), self.act1)
        z1 = jet.add(v, jet.mul(f, u_v))
        g = jet.activation(jet.linear(z1, self.linear2), self.act2)
        z2 = jet.add(v, jet.mul(g, u_v))
        h = jet.activation(jet.linear(z2, self.linear3), self.act3)
        return jet.add(jet.scale(h, self.alpha), jet.scale(x, 1 - self.alpha))


class PirateNet(base.Arch):
    r"""PirateNet.

    [PIRATENETS: PHYSICS-INFORMED DEEP LEARNING WITHRESIDUAL ADAPTIVE NETWORKS](https://arxiv.org/pdf/2402.00326.pdf)

    $$
    \begin{align*}
        \Phi(\mathbf{x}) &= \left[\begin{array}{l}
        \cos (\mathbf{B} \mathbf{x}) \\
        \sin (\mathbf{B} \mathbf{x})
        \end{array}\right] \\
        \mathbf{f}^{(l)} &= \sigma\left(\mathbf{W}_1^{(l)} \mathbf{x}^{(l)}+\mathbf{b}_1^{(l)}\right) \\
        \mathbf{z}_1^{(l)} &= \mathbf{f}^{(l)} \odot \mathbf{U}+\left(1-\mathbf{f}^{(l)}\right) \odot \mathbf{V} \\
        \mathbf{g}^{(l)} &= \sigma\left(\mathbf{W}_2^{(l)} \mathbf{z}_1^{(l)}+\mathbf{b}_2^{(l)}\right) \\
        \mathbf{z}_2^{(l)} &= \mathbf{g}^{(l)} \odot \mathbf{U}+\left(1-\mathbf{g}^{(l)}\right) \odot \mathbf{V} \\
        \mathbf{h}^{(l)} &= \sigma\left(\mathbf{W}_3^{(l)} \mathbf{z}_2^{(l)}+\mathbf{b}_3^{(l)}\right) \\
        \mathbf{x}^{(l+1)} &= \text{PirateBlock}^{(l)}\left(\mathbf{x}^{(l)}\right), l=1...L-1\\
        \mathbf{u}_\theta &= \mathbf{W}^{(L+1)} \mathbf{x}^{(L)}
    \end{align*}
    $$

    Args:
        input_keys (Tuple[str, ...]): Name of input keys, such as ("x", "y", "z").
        output_keys (Tuple[str, ...]): Name of output keys, such as ("u", "v", "w").
        num_blocks (int): Number of PirateBlocks.
        hidden_size (Union[int, Tuple[int, ...]]): Number of hidden size.
            An integer for all layers, or list of integer specify each layer's size.
        activation (str, optional): Name of activation function. Defaults to "tanh".
        weight_norm (bool, optional): Whether to apply weight norm on parameter(s). Defaults to False.
        input_dim (Optional[int]): Number of input's dimension. Defaults to None.
        output_dim (Optional[int]): Number of output's dimension. Defaults to None.
        periods (Optional[Dict[int, Tuple[float, bool]]]): Period of each input key,
            input in given channel will be period embedded if specified, each tuple of
            periods list is [period, trainable]. Defaults to None.
        fourier (Optional[Dict[str, Union[float, int]]]): Random fourier feature embedding,
            e.g. {'dim': 256, 'scale': 1.0}. Defaults to None.
        random_weight (Optional[Dict[str, float]]): Mean and std of random weight
            factorization layer, e.g. {"mean": 0.5, "std: 0.1"}. Defaults to None.

    Examples:
        >>> import paddle
        >>> import ppsci
        >>> model = ppsci.arch.PirateNet(
        ...     input_keys=("x", "y"),
        ...     output_keys=("u", "v"),
        ...     num_blocks=3,
        ...     hidden_size=256,
        ...     fourier={'dim': 256, 'scale': 1.0},
        ... )
        >>> input_dict = {"x": paddle.rand([64, 1]),
        ...               "y": paddle.rand([64, 1])}
        >>> output_dict = model(input_dict)
        >>> print(output_dict["u"].shape)
        [64, 1]
        >>> print(output_dict["v"].shape)
        [64, 1]
    """

    def __init__(
        self,
        input_keys: Tuple[str, ...],
        output_keys: Tuple[str, ...],
        num_blocks: int,
        hidden_size: int,
        activation: str = "tanh",
        weight_norm: bool = False,
        input_dim: Optional[int] = None,
        output_dim: Optional[int] = None,
        periods: Optional[Dict[int, Tuple[float, bool]]] = None,
        fourier: Optional[Dict[str, Union[float, int]]] = None,
        random_weight: Optional[Dict[str, float]] = None,
    ):
        super().__init__()
        self.input_keys = input_keys
        self.output_keys = output_keys
        self.blocks = []
        self.periods = periods
        self.fourier = fourier
        if periods:
            self.period_emb = PeriodEmbedding(periods)

        if isinstance(hidden_size, int):
            if not isinstance(num_blocks, int):
                raise ValueError("num_blocks should be an int")
            hidden_size = [hidden_size] * num_blocks
        else:
            raise ValueError(f"hidden_size should be int, but got {type(hidden_size)}")

        # initialize FC layer(s)
        cur_size = len(self.input_keys) if input_dim is None else input_dim
        if input_dim is None and periods:
            # period embedded channel(s) will be doubled automatically
            # if input_dim is not specified
            cur_size += len(periods)

        if fourier:
            self.fourier_emb = FourierEmbedding(
                cur_size, fourier["dim"], fourier["scale"]
            )
            cur_size = fourier["dim"]
        else:
            self.linear_emb = nn.Linear(cur_size, hidden_size[0])
            cur_size = hidden_size[0]

        self.embed_u = nn.Sequential(
            (
                WeightNormLinear(cur_size, hidden_size[0])
                if weight_norm
                else (
                    nn.Linear(cur_size, hidden_size[0])
                    if random_weight is None
                    else RandomWeightFactorization(
                        cur_size,
                        hidden_size[0],
                        mean=random_weight["mean"],
                        std=random_weight["std"],
                    )
                )
            ),
            (
                act_mod.get_activation(activation)
                if activation != "stan"
                else act_mod.get_activation(activation)(hidden_size[0])
            ),
        )
        self.embed_v = nn.Sequential(
            (
                WeightNormLinear(cur_size, hidden_size[0])
                if weight_norm
                else (
                    nn.Linear(cur_size, hidden_size[0])
                    if random_weight is None
                    else RandomWeightFactorization(
                        cur_size,
                        hidden_size[0],
                        mean=random_weight["mean"],
                        std=random_weight["std"],
                    )
                )
            ),
            (
                act_mod.get_activation(activation)
                if activation != "stan"
                else act_mod.get_activation(activation)(hidden_size[0])
            ),
        )

        for i, _size in enumerate(hidden_size):
            self.blocks.append(
                PirateNetBlock(
                    cur_size,
                    _size,
                    activation=activation,
                    random_weight=random_weight,
                )
            )
            cur_size = _size

        self.blocks = nn.LayerList(self.blocks)
        if random_weight:
            self.last_fc = RandomWeightFactorization(
                cur_size,
                len(self.output_keys) if output_dim is None else output_dim,
                mean=random_weight["mean"],
                std=random_weight["std"],
            )
        else:
            self.last_fc = nn.Linear(
                cur_size,
                len(self.output_keys) if output_dim is None else output_dim,
            )

    def forward_tensor(self, x):
        u = self.embed_u(x)
        v = self.embed_v(x)

        y = x
        for i, block in enumerate(self.blocks):
            y = block(y, u, v)

        y = self.last_fc(y)
        return y

    def jet_supported(self) -> Tuple[bool, str]:
        """Whether `forward_jet` gives the same result as `forward`.

        Returns:
            Tuple[bool, str]: Whether jet is supported, and why it is not.
        """
        if type(self).forward is not PirateNet.forward:
            return False, "forward is overridden by a subclass"
        if type(self).forward_tensor is not PirateNet.forward_tensor:
            return False, "forward_tensor is overridden by a subclass"
        if self._input_transform is not None:
            return False, "an input transform is registered"
        if self._output_transform is not None:
            return False, "an output transform is registered"
        if not _jet_io_matched(
            self, self.fourier_emb if self.fourier else self.linear_emb
        ):
            return False, (
                "input/output columns do not match input_keys/output_keys, "
                "e.g. input_dim or output_dim is set"
            )
        acts = [self.embed_u[1], self.embed_v[1]]
        for block in self.blocks:
            acts += [block.act1, block.act2, block.act3]
        for act in acts:
            if not jet.is_supported_activation(act):
                return False, f"activation {type(act).__name__} is not supported"
        return True, ""

    def forward_jet(
        self,
        x: Dict[str, paddle.Tensor],
        derivatives: Union[Dict[str, int], Sequence[Tuple[str, ...]], jet.Plan],
    ) -> Dict[str, paddle.Tensor]:
        """Compute outputs and their derivatives in one Taylor-mode forward pass.

        Args:
            x (Dict[str, paddle.Tensor]): Input dict.
            derivatives (Union[Dict[str, int], Sequence[Tuple[str, ...]], jet.Plan]):
                Highest pure order of each input key, e.g. {"t": 1, "x": 2} for
                "u__t", "u__x" and "u__x__x"; or derivatives as tuples of input
                keys, e.g. [("x", "x", "y", "y")], see `jet.make_plan`.

        Returns:
            Dict[str, paddle.Tensor]: Outputs and derivatives named like
                "u", "u__t", "u__x__x".
        """
        supported, reason = self.jet_supported()
        if not supported:
            raise NotImplementedError(f"forward_jet is unavailable: {reason}.")
        x, plan = jet.make_jets(x, derivatives)
        if self.periods:
            x = jet.period_embedding(x, self.period_emb)
        y = jet.concat([x[key] for key in self.input_keys], axis=-1)
        if self.fourier:
            y = jet.fourier_embedding(y, self.fourier_emb)
        else:
            y = jet.linear(y, self.linear_emb)

        u = jet.activation(jet.linear(y, self.embed_u[0]), self.embed_u[1])
        v = jet.activation(jet.linear(y, self.embed_v[0]), self.embed_v[1])
        for block in self.blocks:
            y = block.forward_jet(y, u, v)
        y = jet.linear(y, self.last_fc)
        return jet.extract(y, self.output_keys, plan)

    def forward(self, x):
        if self._input_transform is not None:
            x = self._input_transform(x)

        if self.periods:
            x = self.period_emb(x)

        y = self.concat_to_tensor(x, self.input_keys, axis=-1)

        if self.fourier:
            y = self.fourier_emb(y)
        else:
            y = self.linear_emb(y)

        y = self.forward_tensor(y)
        y = self.split_to_dict(y, self.output_keys, axis=-1)

        if self._output_transform is not None:
            y = self._output_transform(x, y)
        return y
