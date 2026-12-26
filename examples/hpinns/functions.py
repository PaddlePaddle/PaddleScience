# Copyright (c) 2023 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
This module is heavily adapted from https://github.com/lululxvi/hpinn
"""

from typing import Dict
from typing import List

import numpy as np
import paddle
import paddle.nn.functional as F

"""All functions used in hpinns example, including functions of transform and loss."""

# define constants
BOX = np.array([[-2, -2], [2, 3]])
DPML = 1
OMEGA = 2 * np.pi
SIGMA0 = -np.log(1e-20) / (4 * DPML**3 / 3)
l_BOX = BOX + np.array([[-DPML, -DPML], [DPML, DPML]])
beta = 2.0
mu = 2

# define variables which will be updated during training
lambda_re: paddle.Tensor = None
lambda_im: paddle.Tensor = None
bound: int = None
loss_weight: List[float] = None
train_mode: str = None

# define log variables for plotting
loss_log = []  # record all losses, [pde, lag, obj]
loss_obj = 0.0  # record last objective loss of each k
lambda_log = []  # record all lambdas


# transform
def transform_in(input):
    # Periodic BC in x
    P = BOX[1][0] - BOX[0][0] + 2 * DPML
    w = 2 * np.pi / P
    x, y = input["x"], input["y"]
    input_transformed = {}
    for t in range(1, 7):
        input_transformed[f"x_cos_{t}"] = paddle.cos(t * w * x)
        input_transformed[f"x_sin_{t}"] = paddle.sin(t * w * x)
    input_transformed["y"] = y
    input_transformed["y_cos_1"] = paddle.cos(OMEGA * y)
    input_transformed["y_sin_1"] = paddle.sin(OMEGA * y)

    return input_transformed


def transform_out_all(input, var):
    y = input["y"]
    # Zero Dirichlet BC
    a, b = BOX[0][1] - DPML, BOX[1][1] + DPML
    t = (1 - paddle.exp(a - y)) * (1 - paddle.exp(y - b))
    return t * var


def transform_out_real_part(input, out):
    re = out["e_re"]
    trans_out = transform_out_all(input, re)
    return {"e_real": trans_out}


def transform_out_imaginary_part(input, out):
    im = out["e_im"]
    trans_out = transform_out_all(input, im)
    return {"e_imaginary": trans_out}


def transform_out_epsilon(input, out):
    eps = out["eps"]
    # 1 <= eps <= 12
    eps = F.sigmoid(eps) * 11 + 1
    return {"epsilon": eps}


# loss
def init_lambda(output_dict: Dict[str, paddle.Tensor], bound: int):
    """Init lambdas of Lagrangian and weights of losses.

    Args:
        output_dict (Dict[str, paddle.Tensor]): Dict of outputs contains tensor.
        bound (int): The bound of the data range that should be used.
    """
    global lambda_re, lambda_im, loss_weight
    x, y = output_dict["x"], output_dict["y"]
    lambda_re = paddle.zeros((len(x[bound:]), 1), paddle.get_default_dtype())
    lambda_im = paddle.zeros((len(y[bound:]), 1), paddle.get_default_dtype())
    # loss_weight: [PDE loss 1, PDE loss 2, Lagrangian loss 1, Lagrangian loss 2, objective loss]
    if train_mode == "aug_lag":
        loss_weight = [0.5 * mu] * 2 + [1.0, 1.0] + [1.0]
    else:
        loss_weight = [0.5 * mu] * 2 + [0.0, 0.0] + [1.0]


def update_lambda(output_dict: Dict[str, paddle.Tensor], bound: int):
    """Update lambdas of Lagrangian.

    Args:
        output_dict (Dict[str, paddle.Tensor]): Dict of outputs contains tensor.
        bound (int): The bound of the data range that should be used.
    """
    global lambda_re, lambda_im, lambda_log
    loss_re, loss_im = compute_real_and_imaginary_loss(output_dict)
    loss_re = loss_re[bound:]
    loss_im = loss_im[bound:]
    if lambda_re.place != loss_re.place:
        lambda_re = lambda_re.to(loss_re.place)
        lambda_im = lambda_im.to(loss_im.place)
    lambda_re = lambda_re + mu * loss_re.detach().astype(lambda_re.dtype)
    lambda_im = lambda_im + mu * loss_im.detach().astype(lambda_im.dtype)
    lambda_log.append([lambda_re.numpy().squeeze(), lambda_im.numpy().squeeze()])


def update_mu():
    """Update mu."""
    global mu, loss_weight
    mu *= beta
    loss_weight[:2] = [0.5 * mu] * 2


def _sigma_1(d):
    d_pos = F.relu(d)
    return SIGMA0 * d_pos * d_pos


def _sigma_2(d):
    return 2 * SIGMA0 * F.relu(d)


def sigma(x, a, b):
    """sigma(x) = 0 if a < x < b, else grows cubically from zero."""
    return _sigma_1(a - x) + _sigma_1(x - b)


def dsigma(x, a, b):
    return -_sigma_2(a - x) + _sigma_2(x - b)


def _pml_coeffs(coord: paddle.Tensor, a: float, b: float):
    # Closed-form real/imag parts of:
    #   AB1 = 1 / (1 + i * s)^2
    #   AB2 = -i * ds / (1 + i * s)^3
    # where s = sigma(coord) / OMEGA and ds = dsigma(coord) / OMEGA.
    s = sigma(coord, a, b) / OMEGA
    ds = dsigma(coord, a, b) / OMEGA
    s2 = s * s
    denom = 1.0 + s2
    denom2 = denom * denom
    denom3 = denom2 * denom
    A1 = (1.0 - s2) / denom2
    B1 = -2.0 * s / denom2
    A2 = ds * s * (s2 - 3.0) / denom3
    B2 = ds * (3.0 * s2 - 1.0) / denom3
    return A1, B1, A2, B2


def perfectly_matched_layers(x: paddle.Tensor, y: paddle.Tensor):
    """Apply the technique of perfectly matched layers(PMLs) proposed by paper arXiv:2108.05348.

    Args:
        x (paddle.Tensor): one of input contains tensor.
        y (paddle.Tensor): one of input contains tensor.

    Returns:
        Tuple[paddle.Tensor, ...]: Parameters of pde formula.
    """
    x_det = x.detach()
    y_det = y.detach()
    A1, B1, A2, B2 = _pml_coeffs(x_det, float(BOX[0][0]), float(BOX[1][0]))
    A3, B3, A4, B4 = _pml_coeffs(y_det, float(BOX[0][1]), float(BOX[1][1]))
    return A1, B1, A2, B2, A3, B3, A4, B4


def obj_func_J(y):
    # Approximate the objective function
    y_shift = y.detach() + 1.5
    h = 0.2
    mask = (paddle.abs(y_shift) < 0.5).astype(y_shift.dtype)
    return (1.0 / (h * np.pi**0.5)) * paddle.exp(-((y_shift / h) ** 2)) * mask


def compute_real_and_imaginary_loss(
    output_dict: Dict[str, paddle.Tensor]
) -> paddle.Tensor:
    """Compute real and imaginary_loss.

    Args:
        output_dict (Dict[str, paddle.Tensor]): Dict of outputs contains tensor.

    Returns:
        paddle.Tensor: Real and imaginary_loss.
    """
    x, y = output_dict["x"], output_dict["y"]
    e_re = output_dict["e_real"]
    e_im = output_dict["e_imaginary"]
    eps = output_dict["epsilon"]

    y_det = y.detach()
    condition = paddle.logical_and(y_det < 0, y_det > -1).astype(eps.dtype)

    eps = eps * condition + 1 - condition

    de_re_x = output_dict["de_re_x"]
    de_re_y = output_dict["de_re_y"]
    de_re_xx = output_dict["de_re_xx"]
    de_re_yy = output_dict["de_re_yy"]
    de_im_x = output_dict["de_im_x"]
    de_im_y = output_dict["de_im_y"]
    de_im_xx = output_dict["de_im_xx"]
    de_im_yy = output_dict["de_im_yy"]

    a1, b1, a2, b2, a3, b3, a4, b4 = perfectly_matched_layers(x, y)

    loss_re = (
        (a1 * de_re_xx + a2 * de_re_x + a3 * de_re_yy + a4 * de_re_y) / OMEGA
        - (b1 * de_im_xx + b2 * de_im_x + b3 * de_im_yy + b4 * de_im_y) / OMEGA
        + eps * OMEGA * e_re
    )
    loss_im = (
        (a1 * de_im_xx + a2 * de_im_x + a3 * de_im_yy + a4 * de_im_y) / OMEGA
        + (b1 * de_re_xx + b2 * de_re_x + b3 * de_re_yy + b4 * de_re_y) / OMEGA
        + eps * OMEGA * e_im
        + obj_func_J(y)
    )
    return loss_re, loss_im


def pde_loss_fun(output_dict: Dict[str, paddle.Tensor], *args) -> paddle.Tensor:
    """Compute pde loss and lagrangian loss.

    Args:
        output_dict (Dict[str, paddle.Tensor]): Dict of outputs contains tensor.

    Returns:
        paddle.Tensor: PDE loss (and lagrangian loss if using Augmented Lagrangian method).
    """
    bound_idx = bound if bound is not None else int(output_dict["bound"])
    loss_re, loss_im = compute_real_and_imaginary_loss(output_dict)
    loss_re = loss_re[bound_idx:]
    loss_im = loss_im[bound_idx:]

    loss_eqs1 = paddle.mean(loss_re**2)
    loss_eqs2 = paddle.mean(loss_im**2)
    # augmented_Lagrangian
    if lambda_im is None:
        init_lambda(output_dict, bound_idx)
    if paddle.in_dynamic_mode():
        lambda_re_t = lambda_re
        lambda_im_t = lambda_im
        if lambda_re_t.place != loss_re.place:
            lambda_re_t = lambda_re_t.to(loss_re.place)
            # Avoid `global` so dy2static does not rewrite it into invalid `nonlocal`.
            globals()["lambda_re"] = lambda_re_t
        if lambda_im_t.place != loss_im.place:
            lambda_im_t = lambda_im_t.to(loss_im.place)
            globals()["lambda_im"] = lambda_im_t
        if lambda_re_t.dtype != loss_re.dtype:
            lambda_re_t = lambda_re_t.astype(loss_re.dtype)
        if lambda_im_t.dtype != loss_im.dtype:
            lambda_im_t = lambda_im_t.astype(loss_im.dtype)
    else:
        lambda_re_t = paddle.to_tensor(lambda_re.numpy(), dtype=loss_re.dtype)
        lambda_im_t = paddle.to_tensor(lambda_im.numpy(), dtype=loss_im.dtype)
    loss_lag1 = paddle.mean(loss_re * lambda_re_t)
    loss_lag2 = paddle.mean(loss_im * lambda_im_t)

    losses = (
        loss_weight[0] * loss_eqs1
        + loss_weight[1] * loss_eqs2
        + loss_weight[2] * loss_lag1
        + loss_weight[3] * loss_lag2
    )
    if paddle.in_dynamic_mode() and not paddle.base.core.is_cuda_graph_capturing():
        loss_log.append(float(loss_eqs1 + loss_eqs2))  # for plotting
        loss_log.append(float(loss_lag1 + loss_lag2))  # for plotting
    return {"pde": losses}


def obj_loss_fun(output_dict: Dict[str, paddle.Tensor], *args) -> paddle.Tensor:
    """Compute objective loss.

    Args:
        output_dict (Dict[str, paddle.Tensor]): Dict of outputs contains tensor.

    Returns:
        paddle.Tensor: Objective loss.
    """
    x, y = output_dict["x"], output_dict["y"]
    bound_idx = bound if bound is not None else int(output_dict["bound"])
    e_re = output_dict["e_real"]
    e_im = output_dict["e_imaginary"]

    f1 = paddle.heaviside((x + 0.5) * (0.5 - x), paddle.full([], 0.5))
    f2 = paddle.heaviside((y - 1) * (2 - y), paddle.full([], 0.5))
    j = e_re[:bound_idx] ** 2 + e_im[:bound_idx] ** 2 - f1[:bound_idx] * f2[:bound_idx]
    loss_opt_area = paddle.mean(j**2)

    if lambda_im is None:
        init_lambda(output_dict, bound_idx)
    losses = loss_weight[4] * loss_opt_area
    if paddle.in_dynamic_mode() and not paddle.base.core.is_cuda_graph_capturing():
        loss_log.append(float(loss_opt_area))  # for plotting
        # Avoid `global loss_obj` so dy2static does not rewrite it into invalid `nonlocal`.
        globals()["loss_obj"] = float(loss_opt_area)  # for plotting
    return {"obj": losses}


def eval_loss_fun(output_dict: Dict[str, paddle.Tensor], *args) -> paddle.Tensor:
    """Compute objective loss for evaluation.

    Args:
        output_dict (Dict[str, paddle.Tensor]): Dict of outputs contains tensor.

    Returns:
        paddle.Tensor: Objective loss.
    """
    x, y = output_dict["x"], output_dict["y"]
    e_re = output_dict["e_real"]
    e_im = output_dict["e_imaginary"]

    f1 = paddle.heaviside((x + 0.5) * (0.5 - x), paddle.full([], 0.5))
    f2 = paddle.heaviside((y - 1) * (2 - y), paddle.full([], 0.5))
    j = e_re**2 + e_im**2 - f1 * f2
    losses = paddle.mean(j**2)

    return {"eval": losses}


def eval_metric_fun(
    output_dict: Dict[str, paddle.Tensor], *args
) -> Dict[str, paddle.Tensor]:
    """Compute metric for evaluation.

    Args:
        output_dict (Dict[str, paddle.Tensor]): Dict of outputs contains tensor.

    Returns:
        Dict[str, paddle.Tensor]: MSE metric.
    """
    loss_re, loss_im = compute_real_and_imaginary_loss(output_dict)
    eps_opt = paddle.concat([loss_re, loss_im], axis=-1)
    metric = paddle.mean(eps_opt**2)

    metric_dict = {"eval_metric": metric}
    return metric_dict
