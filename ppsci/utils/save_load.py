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

import os
import os.path as osp
from typing import TYPE_CHECKING
from typing import Any
from typing import Dict
from typing import Optional

import paddle
import requests

from ppsci.utils import download
from ppsci.utils import logger
from ppsci.utils import misc

if TYPE_CHECKING:
    from paddle import amp
    from paddle import nn
    from paddle import optimizer

    from ppsci import equation
    from ppsci.constraint import Constraint
    from ppsci.loss import mtl
    from ppsci.utils import ema


__all__ = [
    "load_checkpoint",
    "save_checkpoint",
    "load_pretrain",
]


def _load_pretrain_from_path(
    path: str,
    model: nn.Layer,
    equation: Optional[Dict[str, equation.PDE]] = None,
):
    """Load pretrained model from given path.

    Args:
        path (str): File path of pretrained model, i.e. `/path/to/model.pdparams`.
        model (nn.Layer): Model with parameters.
        equation (Optional[Dict[str, equation.PDE]]): Equations. Defaults to None.
    """
    if not (osp.isdir(path) or osp.exists(f"{path}.pdparams")):
        raise FileNotFoundError(
            f"Pretrained model path {path}.pdparams does not exists."
        )

    param_state_dict = paddle.load(f"{path}.pdparams")
    model.set_state_dict(param_state_dict)
    logger.message(f"Finish loading pretrained model from: {path}.pdparams")
    if equation is not None:
        num_learnable_params = sum(
            [len(eq.learnable_parameters) for eq in equation.values()]
        )
        if num_learnable_params > 0:
            if not osp.exists(f"{path}.pdeqn"):
                logger.warning(
                    f"There are a total of {num_learnable_params} learnable parameters"
                    f" in the equation, but {path}.pdeqn not found."
                )
            else:
                equation_dict = paddle.load(f"{path}.pdeqn")
                for name, _equation in equation.items():
                    _equation.set_state_dict(equation_dict[name])
                logger.message(
                    f"Finish loading pretrained equation parameters from: {path}.pdeqn"
                )


def load_pretrain(
    model: nn.Layer,
    path: str,
    equation: Optional[Dict[str, equation.PDE]] = None,
):
    """
    Load pretrained model from given path or url.

    Args:
        model (nn.Layer): Model with parameters.
        path (str): File path or url of pretrained model, i.e. `/path/to/model.pdparams`
            or `http://xxx.com/model.pdparams`.
        equation (Optional[Dict[str, equation.PDE]]): Equations. Defaults to None.

    Examples:
        >>> import ppsci
        >>> from ppsci.utils import save_load
        >>> model = ppsci.arch.MLP(("x", "y"), ("u", "v", "p"), 9, 50, "tanh")
        >>> save_load.load_pretrain(
        ...     model=model,
        ...     path="path/to/pretrain_model") # doctest: +SKIP
    """
    if path.startswith("http"):
        # download from path(url) and get its' physical path
        url = path
        path = download.get_weights_path_from_url(url)

        # automatically download additional equation weights if available
        has_learnable_eqn = equation is not None and any(
            len(eq.learnable_parameters) > 0 for eq in equation.values()
        )
        if has_learnable_eqn and url.endswith(".pdparams"):
            eqn_url = f"{url[:-9]}.pdeqn"
            eqn_local_path = download._map_path(eqn_url, download.WEIGHTS_HOME)
            rank_id_curr_node = int(os.environ.get("PADDLE_RANK_IN_NODE", 0))
            with misc.RankZeroOnly(rank_id_curr_node) as is_master:
                if is_master and not osp.exists(eqn_local_path):
                    response = requests.head(eqn_url, timeout=5)
                    if response.status_code == 200:
                        download._download(eqn_url, download.WEIGHTS_HOME)
                    elif response.status_code != 404:
                        raise RuntimeError(
                            f"Failed to check {eqn_url}: HTTP {response.status_code}"
                        )

    # remove ".pdparams" in suffix of path for convenient
    if path.endswith(".pdparams"):
        path = path[:-9]
    _load_pretrain_from_path(path, model, equation)


def load_checkpoint(
    path: str,
    model: nn.Layer,
    optimizer: optimizer.Optimizer,
    grad_scaler: Optional[amp.GradScaler] = None,
    equation: Optional[Dict[str, equation.PDE]] = None,
    ema_model: Optional[ema.AveragedModel] = None,
    aggregator: Optional[mtl.LossAggregator] = None,
    constraint: Optional[Dict[str, Constraint]] = None,
) -> Dict[str, Any]:
    """Load from checkpoint.

    Args:
        path (str): Path for checkpoint.
        model (nn.Layer): Model with parameters.
        optimizer (optimizer.Optimizer): Optimizer for model.
        grad_scaler (Optional[amp.GradScaler]): GradScaler for AMP. Defaults to None.
        equation (Optional[Dict[str, equation.PDE]]): Equations. Defaults to None.
        ema_model (Optional[ema.AveragedModel]): Average model. Defaults to None.
        aggregator (Optional[mtl.LossAggregator]): Loss aggregator. Defaults to None.
        constraint (Optional[Dict[str, Constraint]]): Named training constraints.
            When given, also restore the data state saved next to the checkpoint.
            Defaults to None.

    Returns:
        Dict[str, Any]: Loaded metric information.
    """
    if not osp.exists(f"{path}.pdparams"):
        raise FileNotFoundError(f"{path}.pdparams not exist.")
    if not osp.exists(f"{path}.pdopt"):
        raise FileNotFoundError(f"{path}.pdopt not exist.")
    if grad_scaler is not None and not osp.exists(f"{path}.pdscaler"):
        raise FileNotFoundError(f"{path}.scaler not exist.")

    # load state dict
    model_dict = paddle.load(f"{path}.pdparams")
    optim_dict = paddle.load(f"{path}.pdopt")
    metric_dict = {}
    if osp.exists(f"{path}.pdstates"):
        logger.message(f"* Loading metric checkpoint from {path}.pdstates")
        metric_dict = paddle.load(f"{path}.pdstates")

    if grad_scaler is not None:
        logger.message(f"* Loading scaler checkpoint from {path}.pdscaler")
        scaler_dict = paddle.load(f"{path}.pdscaler")

    if equation is not None:
        num_learnable_params = sum(
            [len(eq.learnable_parameters) for eq in equation.values()]
        )
        if num_learnable_params == 0:
            equation_dict = None
        elif not osp.exists(f"{path}.pdeqn"):
            logger.warning(f"{path}.pdeqn not found.")
            equation_dict = None
        else:
            equation_dict = paddle.load(f"{path}.pdeqn")

    # set model state dict
    logger.message(f"* Loading model checkpoint from {path}.pdparams")
    missing_keys, unexpected_keys = model.set_state_dict(model_dict)
    if missing_keys:
        logger.warning(
            f"There are missing keys when loading checkpoint: {missing_keys}, "
            "and corresponding parameters will be initialized by default."
        )
    if unexpected_keys:
        logger.warning(
            f"There are redundant keys: {unexpected_keys}, "
            "and corresponding weights will be ignored."
        )

    # set optimizer state dict
    logger.message(f"* Loading optimizer checkpoint from {path}.pdopt")
    optimizer.set_state_dict(optim_dict)

    # set grad scaler state dict
    if grad_scaler is not None:
        logger.message(f"* Loading grad scaler checkpoint from {path}.pdscaler")
        grad_scaler.load_state_dict(scaler_dict)

    # set equation state dict
    if equation is not None and equation_dict is not None:
        logger.message(f"* Loading equation checkpoint from {path}.pdeqn")
        for name, _equation in equation.items():
            _equation.set_state_dict(equation_dict[name])

    # set ema model state dict
    if ema_model is not None:
        logger.message(f"* Loading EMA checkpoint from {path}_ema.pdparams")
        avg_model_dict = paddle.load(f"{path}_ema.pdparams")
        ema_model.set_state_dict(avg_model_dict)

    # set loss aggregator state dict
    if aggregator is not None and aggregator.should_persist:
        logger.message(f"* Loading loss aggregator checkpoint from {path}.pdagg")
        aggregator_dict = paddle.load(f"{path}.pdagg")
        aggregator.set_state_dict(aggregator_dict)

    if constraint is not None:
        from ppsci.data import dataloader

        dataloader.load_data_state(path, constraint)

    logger.message(f"Finish loading checkpoint from {path}")
    return metric_dict


def save_checkpoint(
    model: nn.Layer,
    optimizer: Optional[optimizer.Optimizer],
    metric: Optional[Dict[str, float]] = None,
    grad_scaler: Optional[amp.GradScaler] = None,
    output_dir: Optional[str] = None,
    prefix: str = "model",
    equation: Optional[Dict[str, equation.PDE]] = None,
    print_log: bool = True,
    ema_model: Optional[ema.AveragedModel] = None,
    aggregator: Optional[mtl.LossAggregator] = None,
    constraint: Optional[Dict[str, Constraint]] = None,
):
    """
    Save checkpoint, including model params, optimizer params, metric information.

    Args:
        model (nn.Layer): Model with parameters.
        optimizer (Optional[optimizer.Optimizer]): Optimizer for model.
        metric (Optional[Dict[str, float]]): Metric information, such as {"RMSE": 0.1, "MAE": 0.2}. Defaults to None.
        grad_scaler (Optional[amp.GradScaler]): GradScaler for AMP. Defaults to None.
        output_dir (Optional[str]): Directory for checkpoint storage.
        prefix (str, optional): Prefix for storage. Defaults to "model".
        equation (Optional[Dict[str, equation.PDE]]): Equations. Defaults to None.
        print_log (bool, optional): Whether print saving log information, mainly for
            keeping log tidy without duplicate 'Finish saving checkpoint ...' log strings.
            Defaults to True.
        ema_model (Optional[ema.AveragedModel]): Average model. Defaults to None.
        aggregator (Optional[mtl.LossAggregator]): Loss aggregator. Defaults to None.
        constraint (Optional[Dict[str, Constraint]]): Named training constraints.
            When given, also save the data-reading state. Defaults to None.

    Examples:
        >>> import ppsci
        >>> import paddle
        >>> from ppsci.utils import save_load
        >>> model = ppsci.arch.MLP(("x", "y", "z"), ("u", "v", "w"), 5, 64, "tanh")
        >>> optimizer = ppsci.optimizer.Adam(0.001)(model)
        >>> save_load.save_checkpoint(model, optimizer, {"RMSE": 0.1}, output_dir="path/to/output/dir") # doctest: +SKIP
    """
    if paddle.distributed.get_rank() != 0:
        return

    if output_dir is None:
        logger.warning("output_dir is None, skip save_checkpoint")
        return

    ckpt_dir = osp.join(output_dir, "checkpoints")
    ckpt_path = osp.join(ckpt_dir, prefix)
    os.makedirs(ckpt_dir, exist_ok=True)

    paddle.save(model.state_dict(), f"{ckpt_path}.pdparams")

    if optimizer is not None:
        paddle.save(optimizer.state_dict(), f"{ckpt_path}.pdopt")

    if metric is not None and len(metric) > 0:
        paddle.save(metric, f"{ckpt_path}.pdstates")

    if grad_scaler is not None:
        paddle.save(grad_scaler.state_dict(), f"{ckpt_path}.pdscaler")

    if equation is not None:
        num_learnable_params = sum(
            [len(eq.learnable_parameters) for eq in equation.values()]
        )
        if num_learnable_params > 0:
            paddle.save(
                {key: eq.state_dict() for key, eq in equation.items()},
                f"{ckpt_path}.pdeqn",
            )

    if ema_model is not None:
        paddle.save(ema_model.state_dict(), f"{ckpt_path}_ema.pdparams")

    if aggregator is not None and aggregator.should_persist:
        paddle.save(aggregator.state_dict(), f"{ckpt_path}.pdagg")

    if constraint is not None:
        from ppsci.data import dataloader

        paddle.save(
            dataloader.capture_data_state(constraint), f"{ckpt_path}.pddata"
        )

    if print_log:
        log_str = f"Finish saving checkpoint to: {ckpt_path}"
        if prefix == "latest":
            log_str += (
                "(latest checkpoint will be saved every epoch as expected, "
                "but this log will be printed only once for tidy logging)"
            )
        logger.message(log_str)
