# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.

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

import paddle

from ppsci.equation.pde import base
from ppsci.equation.pde.helmholtz import hvp_revrev


class KleinGordon(base.PDE):
    r"""Class for time-dependent nonlinear Klein-Gordon equation.

    $$
    \frac{\partial^2 u}{\partial t^2} - \nabla^2 u + u^2 = f
    $$

    $$
    \text{where } f \text{ is the source term}.
    $$

    Args:
        dim (int): Spatial dimension of equation (1, 2, or 3).
        model (paddle.nn.Layer): Separable neural network model implementing
            ``forward_tensor(*xs)``, such as ``SPINN``.

    Examples:
        >>> import ppsci
        >>> model = ppsci.arch.SPINN(("t", "x", "y", "z"), ("u",), r=32, num_layers=3, hidden_size=64)
        >>> pde = ppsci.equation.KleinGordon(3, model)
    """

    def __init__(self, dim: int, model: paddle.nn.Layer):
        super().__init__()
        if dim not in (1, 2, 3):
            raise ValueError(f"dim should be 1, 2, or 3, but got {dim}.")
        self.dim = dim
        self.model = model._layers if isinstance(model, paddle.DataParallel) else model

        self._invar_names = ("t", "x", "y", "z")[: dim + 1]

        def klein_gordon(data_dict: Dict[str, paddle.Tensor]) -> paddle.Tensor:
            xs = tuple(data_dict[name] for name in self._invar_names)
            u__t__t = hvp_revrev(
                lambda t_: self.model.forward_tensor(t_, *xs[1:]), (xs[0],)
            )
            laplacian = hvp_revrev(
                lambda x_: self.model.forward_tensor(xs[0], x_, *xs[2:]), (xs[1],)
            )
            if self.dim >= 2:
                laplacian = laplacian + hvp_revrev(
                    lambda y_: self.model.forward_tensor(xs[0], xs[1], y_, *xs[3:]),
                    (xs[2],),
                )
            if self.dim == 3:
                laplacian = laplacian + hvp_revrev(
                    lambda z_: self.model.forward_tensor(xs[0], xs[1], xs[2], z_),
                    (xs[3],),
                )
            u = data_dict["u"]
            return u__t__t - laplacian + u * u

        self.add_equation("klein_gordon", klein_gordon)

    def u_t(self, data_dict: Dict[str, paddle.Tensor]) -> paddle.Tensor:
        """Compute first-order time derivative du/dt for initial-condition constraints."""
        xs = tuple(data_dict[name] for name in self._invar_names)
        return paddle.incubate.autograd.jvp(
            lambda t_: self.model.forward_tensor(t_, *xs[1:])[0], (xs[0],)
        )[1]
