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

import math
from typing import Callable
from typing import Union

import numpy as np
import paddle

from ppsci.equation.pde import PDE


class Volterra(PDE):
    r"""A second kind of volterra integral equation with Gaussian quadrature algorithm.

    $$
    x(t) - f(t)=\int_a^t K(t, s) x(s) d s
    $$

    [Volterra integral equation](https://en.wikipedia.org/wiki/Volterra_integral_equation)

    [Gaussian quadrature](https://en.wikipedia.org/wiki/Gaussian_quadrature#Change_of_interval)

    Args:
        bound (float): Lower bound `a` for Volterra integral equation.
        num_points (int): Sampled points in integral interval.
        quad_deg (int): Number of quadrature.
        kernel_func (Callable): Kernel func `K(t,s)`.
        func (Callable): `x(t) - f(t)` in Volterra integral equation.

    Examples:
        >>> import ppsci
        >>> import numpy as np
        >>> vol_eq = ppsci.equation.Volterra(
        ...     0, 12, 20, lambda t, s: np.exp(s - t), lambda out: out["u"],
        ... )
    """

    def __init__(
        self,
        bound: float,
        num_points: int,
        quad_deg: int,
        kernel_func: Callable,
        func: Callable,
    ):
        super().__init__()
        self.dtype = paddle.get_default_dtype()
        self.bound = bound
        self.num_points = num_points
        self.quad_deg = quad_deg
        self.kernel_func = kernel_func
        self.func = func

        self.quad_x, self.quad_w = np.polynomial.legendre.leggauss(quad_deg)
        self.quad_x = self.quad_x.astype(self.dtype).reshape([-1, 1])  # [Q, 1]
        self.quad_x = paddle.to_tensor(self.quad_x)  # [Q, 1]

        self.quad_w = self.quad_w.astype(self.dtype)  # [Q, ]
        self._quad_w_tensor = paddle.to_tensor(self.quad_w)  # [Q, ]
        self._use_tensor_kernel = False
        self._cached_x_np = None
        self._cached_int_mat = None

        def compute_volterra_func(out):
            x, u = out["x"], out["u"]
            lhs = self.func(out)

            use_tensor_path = not paddle.in_dynamic_mode() or (
                isinstance(x, paddle.Tensor)
                and (
                    self._use_tensor_kernel
                    or paddle.base.core.is_cuda_graph_capturing()
                )
            )
            if use_tensor_path:
                return lhs[: self.num_points] - self._compute_rhs_tensor(x, u)

            if self._quad_w_tensor.place != u.place:
                self._quad_w_tensor = self._quad_w_tensor.to(u.place)

            x_np = x.numpy() if isinstance(x, paddle.Tensor) else np.asarray(x)
            if (
                self._cached_int_mat is None
                or self._cached_int_mat.dtype != u.dtype
                or self._cached_int_mat.place != u.place
                or not np.array_equal(self._cached_x_np, x_np)
            ):
                try:
                    int_mat = self._get_int_matrix(x_np)
                except (TypeError, AttributeError, ValueError):
                    if not isinstance(x, paddle.Tensor):
                        raise
                    rhs = self._compute_rhs_tensor(x, u)
                    self._use_tensor_kernel = True
                    return lhs[: self.num_points] - rhs
                self._cached_int_mat = paddle.to_tensor(
                    int_mat,
                    dtype=u.dtype,
                    place=u.place,
                    stop_gradient=True,
                )
                self._cached_x_np = x_np.copy()
            rhs = paddle.mm(self._cached_int_mat, u)  # (N, 1)

            volterra = lhs[: self.num_points] - rhs
            return volterra

        self.add_equation("volterra", compute_volterra_func)

    def get_quad_points(self, t: paddle.Tensor) -> paddle.Tensor:
        """Scale and transform quad_x from [-1, 1] to range [a, b].

        reference: https://en.wikipedia.org/wiki/Gaussian_quadrature#Change_of_interval

        Args:
            t (paddle.Tensor): Tensor array of upper bounds 't' for integral.

        Returns:
            paddle.Tensor: Transformed points in desired range with shape of [N, Q].
        """
        a, b = self.bound, t
        quad_x = (
            self.quad_x.astype(t.dtype) if self.quad_x.dtype != t.dtype else self.quad_x
        )
        return ((b - a) / 2) @ quad_x.T + (b + a) / 2

    def _get_quad_weights(self, t: Union[float, np.ndarray]) -> np.ndarray:
        """Scale weights to range according to given t and lower bound of integral.

        reference: https://en.wikipedia.org/wiki/Gaussian_quadrature#Change_of_interval

        Args:
            t (Union[float, np.ndarray]): Array of upper bound 't' for integral.

        Returns:
            np.ndarray: Transformed weights in desired range with shape of [Q, ] or [N, Q].
        """
        a, b = self.bound, t
        return (b - a) / 2 * self.quad_w

    def _compute_rhs_tensor(self, x, u):
        n = self.num_points
        q = self.quad_deg
        x_det = x.detach()
        t = x_det[:n].reshape([n, 1])
        t_rep = t.expand([n, q]).reshape([n * q, 1])
        s = x_det[n : n + n * q].reshape([n * q, 1])
        require_tensor_kernel = (
            not paddle.in_dynamic_mode()
            or paddle.base.core.is_cuda_graph_capturing()
        )
        try:
            K = self.kernel_func(t_rep, s)
        except (TypeError, AttributeError, ValueError) as e:
            if require_tensor_kernel:
                raise TypeError(
                    "Volterra.kernel_func must use Paddle tensor operations "
                    "(e.g. paddle.exp instead of np.exp) under static graph / CUDA Graph mode."
                ) from e
            raise
        if isinstance(K, np.ndarray):
            raise TypeError(
                "Volterra.kernel_func must return a Paddle Tensor or scalar "
                "(not np.ndarray) under static graph / CUDA Graph mode."
            )
        if paddle.is_tensor(K) or isinstance(K, paddle.pir.Value):
            if (
                paddle.in_dynamic_mode()
                and not paddle.base.core.is_cuda_graph_capturing()
                and K.place != u.place
            ):
                K = K.to(u.place)
            if K.dtype != u.dtype:
                K = K.astype(u.dtype)
            is_scalar = (
                all(isinstance(d, int) and d >= 0 for d in K.shape)
                and math.prod(K.shape) == 1
            )
            K = K.reshape([1, 1]) if is_scalar else K.reshape([n, q])
        else:
            K = float(K)
        if paddle.in_dynamic_mode():
            quad_w = self._quad_w_tensor
            if quad_w.place != u.place:
                quad_w = quad_w.to(u.place)
                self._quad_w_tensor = quad_w
            if quad_w.dtype != u.dtype:
                quad_w = quad_w.astype(u.dtype)
        else:
            quad_w = paddle.to_tensor(self.quad_w, dtype=u.dtype)
        t_cast = t.astype(u.dtype) if t.dtype != u.dtype else t
        weights = ((t_cast - self.bound) / 2) * quad_w
        u_quad = u[n : n + n * q].reshape([n, q])
        return paddle.sum(weights * K * u_quad, axis=1, keepdim=True)

    def _get_int_matrix(self, x: np.ndarray) -> np.ndarray:
        n = self.num_points
        q = self.quad_deg
        int_mat = np.zeros((n, n + n * q), dtype=self.dtype)
        t = x[:n].reshape(n, 1)
        t_rep = np.repeat(t, q, axis=0)
        s = x[n : n + n * q].reshape(n * q, 1)
        K = np.asarray(self.kernel_func(t_rep, s))
        K = K.reshape(n, q) if K.size > 1 else K.reshape(())
        int_mat[np.arange(n)[:, None], n + np.arange(n * q).reshape(n, q)] = (
            self._get_quad_weights(t) * K
        )
        return int_mat
