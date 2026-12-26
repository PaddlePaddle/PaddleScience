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

import contextlib
import importlib
import itertools
import os
import sys
from os import path as osp
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
from typing import Dict
from typing import Iterator
from typing import List
from typing import Mapping
from typing import Optional
from typing import Tuple
from typing import Union

import numpy as np
import paddle
import paddle.distributed as dist
import paddle.profiler as paddle_profiler
import sympy as sp
from omegaconf import DictConfig
from omegaconf import OmegaConf
from packaging import version
from paddle import amp
from paddle import jit
from paddle import nn
from paddle import optimizer as optim
from paddle.distributed import fleet
from paddle.framework import core
from typing_extensions import Literal

import ppsci
from ppsci.loss import mtl
from ppsci.utils import ema
from ppsci.utils import expression
from ppsci.utils import logger
from ppsci.utils import misc
from ppsci.utils import save_load

if TYPE_CHECKING:
    from types import ModuleType

    from paddle.static import InputSpec


_CUDA_GRAPH_AGGREGATORS = (mtl.Sum, mtl.NTK, mtl.GradNorm)


class Solver:
    """Class for solver.

    Args:
        model (nn.Layer): Model.
        constraint (Optional[Dict[str, ppsci.constraint.Constraint]]): Constraint(s) applied on model. Defaults to None.
        output_dir (Optional[str]): Output directory. Defaults to "./output/".
        optimizer (Optional[optimizer.Optimizer]): Optimizer object. Defaults to None.
        lr_scheduler (Optional[optimizer.lr.LRScheduler]): Learning rate scheduler. Defaults to None.
        epochs (int, optional): Training epoch(s). Defaults to 5.
        iters_per_epoch (int, optional): Number of iterations within an epoch. If set to -1,
            than will be automatically set to the length of dataloader of given constraint.
            Defaults to 20.
        update_freq (int, optional): Update frequency of parameters. Defaults to 1.
        save_freq (int, optional): Saving frequency for checkpoint. Defaults to 0.
        log_freq (int, optional): Logging frequency. Defaults to 10.
        eval_during_train (bool, optional): Whether evaluate model during training. Defaults to False.
        start_eval_epoch (int, optional): Epoch number evaluation applied begin after. Defaults to 1.
        eval_freq (int, optional): Evaluation frequency. Defaults to 1.
        seed (int, optional): Random seed. Defaults to 42.
        use_vdl (Optional[bool]): Whether use VisualDL to log scalars. Defaults to False.
        use_wandb (Optional[bool]): Whether use wandb to log data. Defaults to False.
        use_tbd (Optional[bool]): Whether use tensorboardX to log data. Defaults to False.
        wandb_config (Optional[Dict[str, str]]): Config dict of WandB. Defaults to None.
        device (Literal["cpu", "gpu", "xpu", "sdaa", None], optional): Runtime device. Defaults to None, which means use default device on current platform.
        equation (Optional[Dict[str, ppsci.equation.PDE]]): Equation dict. Defaults to None.
        geom (Optional[Dict[str, ppsci.geometry.Geometry]]): Geometry dict. Defaults to None.
        validator (Optional[Dict[str, ppsci.validate.Validator]]): Validator dict. Defaults to None.
        visualizer (Optional[Dict[str, ppsci.visualize.Visualizer]]): Visualizer dict. Defaults to None.
        use_amp (bool, optional): Whether use AMP. Defaults to False.
        amp_level (Literal["O0", "O1", "O2", "OD"], optional): AMP level. Defaults to "O1".
        pretrained_model_path (Optional[str]): Pretrained model path. Defaults to None.
        checkpoint_path (Optional[str]): Checkpoint path. Defaults to None.
        compute_metric_by_batch (bool, optional): Whether calculate metrics after each batch during evaluation. Defaults to False.
        eval_with_no_grad (bool, optional): Whether set `stop_gradient=True` for every Tensor if no differentiation
            involved during computation, generally for save GPU memory and accelerate computing. Defaults to False.
        to_static (bool, optional): Whether enable to_static for forward pass. Defaults to False.
        loss_aggregator (Optional[mtl.LossAggregator]): Loss aggregator, such as a multi-task learning loss aggregator. Defaults to None.
        cfg: (Optional[DictConfig]): Running config dict. Defaults to None. NOTE: This will be required in the future.
            The options `jet`, `cuda_graph` and `cinn` are only configurable through
            this config dict, not as arguments of `Solver.__init__`.

    Examples:
        >>> import ppsci
        >>> model = ppsci.arch.MLP(("x",), ("u",), 5, 20)
        >>> opt = ppsci.optimizer.AdamW(1e-3)(model)
        >>> geom = ppsci.geometry.Rectangle((0, 0), (1, 1))
        >>> pde_constraint = ppsci.constraint.InteriorConstraint(
        ...     {"u": lambda out: out["u"]},
        ...     {"u": 0},
        ...     geom,
        ...     {
        ...         "dataset": "IterableNamedArrayDataset",
        ...         "iters_per_epoch": 1,
        ...         "batch_size": 16,
        ...     },
        ...     ppsci.loss.MSELoss("mean"),
        ...     name="EQ",
        ... )  # doctest: +SKIP
        >>> solver = ppsci.solver.Solver(
        ...     model,
        ...     {"EQ": pde_constraint},
        ...     "./output",
        ...     opt,
        ...     None,
        ... )  # doctest: +SKIP
    """

    def __init__(
        self,
        model: nn.Layer,
        constraint: Optional[Dict[str, ppsci.constraint.Constraint]] = None,
        output_dir: Optional[str] = "./output/",
        optimizer: Optional[optim.Optimizer] = None,
        lr_scheduler: Optional[optim.lr.LRScheduler] = None,
        epochs: int = 5,
        iters_per_epoch: int = 20,
        update_freq: int = 1,
        save_freq: int = 0,
        log_freq: int = 10,
        eval_during_train: bool = False,
        start_eval_epoch: int = 1,
        eval_freq: int = 1,
        seed: int = 42,
        use_vdl: bool = False,
        use_wandb: bool = False,
        use_tbd: bool = False,
        wandb_config: Optional[Mapping] = None,
        device: Literal["cpu", "gpu", "xpu", "sdaa", None] = None,
        equation: Optional[Dict[str, ppsci.equation.PDE]] = None,
        geom: Optional[Dict[str, ppsci.geometry.Geometry]] = None,
        validator: Optional[Dict[str, ppsci.validate.Validator]] = None,
        visualizer: Optional[Dict[str, ppsci.visualize.Visualizer]] = None,
        use_amp: bool = False,
        amp_level: Literal["O0", "O1", "O2", "OD"] = "O1",
        pretrained_model_path: Optional[str] = None,
        checkpoint_path: Optional[str] = None,
        compute_metric_by_batch: bool = False,
        eval_with_no_grad: bool = False,
        to_static: bool = False,
        loss_aggregator: Optional[mtl.LossAggregator] = None,
        *,
        cfg: Optional[DictConfig] = None,
    ):
        self.cfg = cfg
        if isinstance(cfg, DictConfig):
            # (Recommended)Params can be passed within cfg
            # rather than passed to 'Solver.__init__' one-by-one.
            self._parse_params_from_cfg(cfg)

        # set model
        self.model = model
        # set constraint
        self.constraint = constraint
        # set output directory
        if not cfg:
            self.output_dir = output_dir

        # set optimizer
        self.optimizer = optimizer
        # set learning rate scheduler
        if lr_scheduler is not None:
            logger.warning(
                "The argument: 'lr_scheduler' now automatically retrieves from "
                "'optimizer._learning_rate' when 'optimizer' is given, so it is "
                "recommended to remove it from the Solver's initialization arguments."
            )
        self.lr_scheduler = (
            optimizer._learning_rate
            if (
                isinstance(optimizer, optim.Optimizer)
                and isinstance(optimizer._learning_rate, optim.lr.LRScheduler)
            )
            else None
        )
        if isinstance(self.optimizer, ppsci.optimizer.OptimizerList):
            self.lr_scheduler = ppsci.optimizer.lr_scheduler.SchedulerList(
                tuple(
                    opt._learning_rate
                    for opt in self.optimizer
                    if isinstance(opt._learning_rate, optim.lr.LRScheduler)
                )
            )

        # set training hyper-parameter
        if not cfg:
            self.epochs = epochs
            self.iters_per_epoch = iters_per_epoch
            # set update_freq for gradient accumulation
            self.update_freq = update_freq
            # set checkpoint saving frequency
            self.save_freq = save_freq
            # 'save_latest' is only configurable through cfg
            self.save_latest = True
            # set logging frequency
            self.log_freq = log_freq

            # set evaluation hyper-parameter
            self.eval_during_train = eval_during_train
            self.start_eval_epoch = start_eval_epoch
            self.eval_freq = eval_freq
            # 'find_unused_parameters' is only configurable through cfg
            self.find_unused_parameters = False

        if self.iters_per_epoch == -1 and self.constraint is not None:
            if len(self.constraint) != 1:
                raise NotImplementedError(
                    f"Multiple({len(self.constraint)}) constraints are detected, "
                    "which is not supported yet, when 'iters_per_epoch' is set to -1."
                )
            self.iters_per_epoch = len(next(iter(self.constraint.values())).data_loader)
            logger.message(
                "Detected 'iters_per_epoch' is set to -1, 'iters_per_epoch' is now "
                f"reset to the length of dataloader({self.iters_per_epoch}) of given constraint."
            )

        # initialize training log(training loss, time cost, etc.) recorder during one epoch
        self.train_output_info: Dict[str, misc.AverageMeter] = {}
        self.train_time_info = {
            "batch_cost": misc.AverageMeter("batch_cost", ".5f", postfix="s"),
            "reader_cost": misc.AverageMeter("reader_cost", ".5f", postfix="s"),
            # Cumulative meters for eta, see printer.log_train_info: they are
            # neither reset per log window nor printed with the step costs.
            "post_cost": misc.AverageMeter("post_cost", ".5f", postfix="s"),
            "eval_cost": misc.AverageMeter("eval_cost", ".5f", postfix="s"),
        }
        self.train_loss_info: Dict[str, misc.AverageMeter] = {}

        # initialize evaluation log(evaluation loss, metric, etc.) recorder.
        self.eval_output_info: Dict[str, misc.AverageMeter] = {}
        self.eval_time_info = {
            "batch_cost": misc.AverageMeter("batch_cost", ".5f", postfix="s"),
            "reader_cost": misc.AverageMeter("reader_cost", ".5f", postfix="s"),
        }

        # set running device
        if not cfg:
            self.device = device
        if self.device is None:
            # set to default device if not specified
            self.device: str = paddle.device.get_device()

        if self.device != "cpu" and paddle.device.get_device() == "cpu":
            # fall back to cpu if no other device available
            logger.warning(f"Set device({device}) to 'cpu' for only cpu available.")
            self.device = "cpu"
        self.device = paddle.device.set_device(self.device)

        # set equations for physics-driven or data-physics hybrid driven task, such as PINN
        self.equation = equation

        # set validator
        self.validator = validator

        # set visualizer
        self.visualizer = visualizer

        # set automatic mixed precision(AMP) configuration
        if not cfg:
            self.use_amp = use_amp
            self.amp_level = amp_level
        self.scaler = amp.GradScaler(True) if self.use_amp else None

        # whether calculate metrics by each batch during evaluation, mainly for memory efficiency
        if not cfg:
            self.compute_metric_by_batch = compute_metric_by_batch
        if validator is not None:
            for metric in itertools.chain(
                *[_v.metric.values() for _v in self.validator.values() if _v.metric]
            ):
                if metric.keep_batch ^ self.compute_metric_by_batch:
                    """
                    Evaluation has two modes:
                    1. compute_metric_by_batch=True:
                        - The metric is computed for each batch separately, and the results
                            are averaged across all batches.
                        - Suitable for metrics that support additive aggregation (e.g. accuracy).
                        - Saves memory since batch outputs are not stored.
                        - In this mode, metric.keep_batch should be True.

                    2. compute_metric_by_batch=False:
                        - The outputs and labels of all batches are cached.
                        - Metric is computed once on the concatenated results at the end.
                        - Needed for metrics that cannot be computed additively (e.g. L2 relative error).
                        - In this mode, metric.keep_batch should be False.
                    """
                    raise ValueError(
                        f"{misc.typename(metric)}.keep_batch should be "
                        f"{self.compute_metric_by_batch} when compute_metric_by_batch is "
                        f"{self.compute_metric_by_batch}."
                    )

            # check metric name uniqueness over all validators
            _count = {}
            for _validator in validator.values():
                if _validator.metric:
                    for metric_name in _validator.metric:
                        if metric_name in _count:
                            logger.warning(
                                f"Metric name({metric_name}) is duplicated, please ensure "
                                "all metric names are unique over all given validators."
                            )
                        _count[metric_name] = 1
            del _count

        # whether set `stop_gradient=True` for every Tensor if no differentiation involved during evaluation
        if not cfg:
            self.eval_with_no_grad = eval_with_no_grad

        self.rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        # initialize distributed environment
        if self.world_size > 1:
            strategy = fleet.DistributedStrategy()
            strategy.find_unused_parameters = bool(self.find_unused_parameters)
            fleet.init(is_collective=True, strategy=strategy)
            logger.warning(
                f"Detected 'world_size'({self.world_size}) > 1, it is recommended to "
                "scale up the learning rate and reduce the 'epochs' or "
                "'iters_per_epoch' according to the 'world_size' both linearly if you "
                "are training model."
            )

        # load pretrained model, usually used for transfer learning
        if not cfg:
            self.pretrained_model_path = pretrained_model_path
        if self.pretrained_model_path is not None:
            save_load.load_pretrain(
                self.model, self.pretrained_model_path, self.equation
            )

        # set moving average model(optional)
        self.ema_model = None
        if self.cfg and "TRAIN" in self.cfg and self.cfg.TRAIN is not None:
            ema_cfg = self.cfg.TRAIN.get("ema", None)
            swa_cfg = self.cfg.TRAIN.get("swa", None)
            if ema_cfg is not None and ema_cfg.get("use_ema", False):
                self.ema_model = ema.ExponentialMovingAverage(self.model, ema_cfg.decay)
            elif swa_cfg is not None and swa_cfg.get("use_swa", False):
                self.ema_model = ema.StochasticWeightAverage(self.model)

        self.cur_metric = float("inf")
        # initialize an dict for tracking best metric during training
        self.best_metric = {
            "metric": float("inf"),
            "epoch": 0,
        }

        # use loss aggregator, use Sum if None
        if isinstance(loss_aggregator, (mtl.AGDA, mtl.PCGrad)):
            if self.use_amp:
                raise ValueError(
                    "Auto Mix Precision do not support AGDA, PCGrad loss aggregator yet, "
                    "please set use_amp=False."
                )
            if self.update_freq > 1:
                raise ValueError(
                    f"Gradient accumulation (update_freq={self.update_freq} > 1) is not "
                    "supported for AGDA, PCGrad loss aggregator, please set update_freq=1."
                )
        self.loss_aggregator = loss_aggregator or mtl.Sum()

        # 'cuda_graph' is only configurable through cfg
        if not cfg:
            self.cuda_graph = False
        if self.cuda_graph:
            # update_freq > 1 (gradient accumulation) is supported: the captured
            # backward accumulates into pre-existing zeroed gradient buffers and
            # the buffers are zeroed in place after each optimizer step (see
            # _CudaGraphStepRunner / train.py).
            # Sum replays statically. NTK and GradNorm update their weight buffer
            # in place on eager fallback steps (`step % update_freq == 0`) while
            # other steps replay the captured graph. Relobralo (random sampling),
            # AGDA, and PCGrad (custom gradient transforms) remain unsupported.
            if not isinstance(self.loss_aggregator, _CUDA_GRAPH_AGGREGATORS):
                supported = ", ".join(agg.__name__ for agg in _CUDA_GRAPH_AGGREGATORS)
                raise ValueError(
                    f"CUDA Graph supports only {supported} loss aggregation, "
                    f"but got '{type(self.loss_aggregator).__name__}'."
                )
            if (
                isinstance(self.loss_aggregator, (mtl.NTK, mtl.GradNorm))
                and self.loss_aggregator.update_freq == 1
            ):
                logger.warning(
                    f"CUDA Graph is enabled with {type(self.loss_aggregator).__name__}"
                    "(update_freq=1); every step updates loss weights eagerly, so "
                    "no CUDA Graph will be captured."
                )

        # load model checkpoint, usually used for resume training
        if not cfg:
            self.checkpoint_path = checkpoint_path
        if self.checkpoint_path is not None:
            if self.pretrained_model_path is not None:
                logger.warning(
                    "Detected 'pretrained_model_path' is given, weights in which might be"
                    "overridden by weights loaded from given 'checkpoint_path'."
                )
            loaded_metric = save_load.load_checkpoint(
                self.checkpoint_path,
                self.model,
                self.optimizer,
                self.scaler,
                self.equation,
                self.ema_model,
                self.loss_aggregator,
                constraint=self.constraint,
            )
            if isinstance(loaded_metric, dict):
                self.best_metric.update(loaded_metric)

        # decorate model(s) and optimizer(s) for AMP
        if self.use_amp:
            self.model, self.optimizer = amp.decorate(
                self.model,
                self.optimizer,
                self.amp_level,
                save_dtype="float32",
            )
            if self.ema_model is not None:
                self.ema_model.model = self.model

        # choosing an appropriate training function for different optimizers
        if misc.typename(self.optimizer) == "LBFGS":
            if self.use_amp:
                raise ValueError(
                    "Auto Mix Precision is not supported for L-BFGS optimizer."
                )
            if not isinstance(self.loss_aggregator, mtl.Sum):
                raise ValueError(
                    "L-BFGS optimizer only supports 'Sum' loss aggregator, "
                    f"but got '{misc.typename(self.loss_aggregator)}'."
                )
            self.train_epoch_func = ppsci.solver.train.train_LBFGS_epoch_func
            if self.update_freq != 1:
                self.update_freq = 1
                logger.warning("Set 'update_freq' to to 1 when using L-BFGS optimizer.")
        else:
            self.train_epoch_func = ppsci.solver.train.train_epoch_func

        # wrap model and optimizer to parallel object
        if self.world_size > 1:
            if isinstance(self.model, paddle.DataParallel):
                raise ValueError(
                    "Given model is already wrapped by paddle.DataParallel."
                    "Please do not wrap your model with DataParallel "
                    "before 'Solver.__init__' and keep it's type as 'nn.Layer'."
                )

            def dist_wrapper(model: nn.Layer) -> paddle.DataParallel:
                dist_model = fleet.distributed_model(model)
                if hasattr(model, "input_keys"):
                    dist_model.input_keys = dist_model._layers.input_keys
                if hasattr(model, "output_keys"):
                    dist_model.output_keys = dist_model._layers.output_keys
                return dist_model

            if isinstance(self.model, ppsci.arch.ModelList):
                for i in range(len(self.model.model_list)):
                    # NOTE: Convert each model in model_list to DataParallel
                    self.model.model_list[i] = dist_wrapper(self.model.model_list[i])
            else:
                self.model = dist_wrapper(self.model)

            # Skip fleet.distributed_optimizer for L-BFGS because
            # HybridParallelOptimizer.step() rejects a closure;
            # train_LBFGS_epoch_func syncs DDP gradients.
            if self.optimizer is not None and misc.typename(self.optimizer) != "LBFGS":
                self.optimizer = fleet.distributed_optimizer(self.optimizer)

        # set VisualDL tool
        self.vdl_writer = None
        if not cfg:
            self.use_vdl = use_vdl
        if self.use_vdl:
            if not self.output_dir:
                raise ValueError(
                    "'output_dir' must be a non-empty path when 'use_vdl' is True."
                )
            try:
                import visualdl as vdl
            except ModuleNotFoundError as e:
                raise ModuleNotFoundError(
                    "Please install 'visualdl' with `pip install visualdl` first."
                ) from e
            with misc.RankZeroOnly(self.rank) as is_master:
                if is_master:
                    self.vdl_writer = vdl.LogWriter(osp.join(self.output_dir, "vdl"))
                    logger.info(
                        "VisualDL is enabled for logging, you can view it by "
                        f"running:\nvisualdl --logdir {self.vdl_writer._logdir} --port 8080"
                    )

        # set WandB tool
        self.wandb_writer = None
        if not cfg:
            self.use_wandb = use_wandb
            self.wandb_config = wandb_config or {}
        if self.use_wandb:
            try:
                import wandb
            except ModuleNotFoundError as e:
                raise ModuleNotFoundError(
                    "Please install 'wandb' with `pip install wandb` first."
                ) from e
            with misc.RankZeroOnly(self.rank) as is_master:
                for key in ("http_proxy", "https_proxy"):
                    if f"{key}_original" in os.environ and os.environ.get(
                        "WANDB_MODE"
                    ) not in ["offline", "disabled"]:
                        os.environ[key] = os.environ.get(f"{key}_original")
                        logger.warning(
                            f"Environment variable '{key}' was restored from "
                            f"'{key}_original' to avoid wandb online initialization.",
                        )
                if is_master:
                    self.wandb_writer = wandb.init(**self.wandb_config)

        # set TensorBoardX tool
        self.tbd_writer = None
        if not cfg:
            self.use_tbd = use_tbd
        if self.use_tbd:
            if not self.output_dir:
                raise ValueError(
                    "'output_dir' must be a non-empty path when 'use_tbd' is True."
                )
            try:
                import tensorboardX
            except ModuleNotFoundError as e:
                raise ModuleNotFoundError(
                    "Please install 'tensorboardX' with `pip install tensorboardX` first."
                ) from e
            # NOTE: To prevent program hangs, initialize the tensorboardX writer across all processes,
            # but it will only be used in rank 0
            self.tbd_writer = tensorboardX.SummaryWriter(
                osp.join(self.output_dir, "tensorboard")
            )
            logger.message(
                "TensorboardX is enabled for logging, you can view it by "
                f"running:\ntensorboard --logdir {self.tbd_writer.logdir}"
            )

        self.global_step = 0

        # log paddlepaddle's version
        if version.Version(paddle.__version__) != version.Version("0.0.0"):
            if version.Version(paddle.__version__) < version.Version("2.6.0"):
                logger.warning(
                    f"Detected paddlepaddle version is '{paddle.__version__}', "
                    "currently it is recommended to use paddlepaddle >= 2.6 or develop version."
                )

        logger.info(
            f"Using paddlepaddle {paddle.version.full_version}({paddle.version.commit[:7]}) on device {self.device}"
        )

        self.forward_helper = expression.ExpressionSolver()

        # whether enable static for forward pass. Defaults to False
        if not cfg:
            self.to_static = to_static
        # 'jet', 'cinn' and 'full_graph' are only configurable through cfg
        if not hasattr(self, "jet"):
            self.jet = False
            self.cinn = False
            self.full_graph = False

        if self.to_static and isinstance(self.loss_aggregator, (mtl.GradNorm, mtl.NTK)):
            agg_name = type(self.loss_aggregator).__name__
            raise NotImplementedError(
                f"mtl.{agg_name} is currently incompatible with "
                f"to_static=True/PIR. {agg_name} calls "
                "paddle.grad(..., retain_graph=True) for each loss, which "
                "cannot be safely executed on to_static graph tensors in "
                "the current Paddle backend. Set to_static=False or use "
                "mtl.Sum() as the loss aggregator."
            )

        if self.to_static:
            # Enable primitive decomposition before static graph conversion.
            # `paddle.grad` used by symbolic derivatives otherwise may fail on
            # current Paddle builds (e.g. "linear_v2_grad has no grad op").
            core.set_prim_eager_enabled(True)
            core._set_prim_all_enabled(True)
            if self.full_graph and hasattr(core, "_clear_prim_vjp_skip_default_ops"):
                # Paddle skips matmul_grad VJP decomposition by default for
                # CINN performance. Full-graph higher-order derivatives need
                # it to avoid unsupported matmul_triple_grad in the outer
                # backward graph.
                core._clear_prim_vjp_skip_default_ops()
            logger.message("Primitive op decomposition is enabled in to_static mode.")

            jit.enable_to_static(self.to_static)
            logger.message("Enable jit.to_static for computational optimization.")
            self.forward_helper.train_forward = paddle.jit.to_static(
                self.forward_helper.train_forward,
                full_graph=self.full_graph,
                backend="CINN",
            )
            # self.forward_helper.eval_forward = paddle.jit.to_static(
            #     self.forward_helper.eval_forward,
            #     full_graph=self.full_graph,
            #     backend="CINN",
            # )

        # convert sympy to callable object if exist
        extra_parameters = []
        if self.equation:
            for equation in self.equation.values():
                extra_parameters += list(equation.learnable_parameters)

        def convert_expr(
            container_dict: Union[
                Dict[str, ppsci.constraint.Constraint],
                Dict[str, ppsci.validate.Validator],
                Dict[str, ppsci.visualize.Visualizer],
            ]
        ) -> None:
            for container in container_dict.values():
                exprs = [
                    expr
                    for expr in container.output_expr.values()
                    if isinstance(expr, sp.Basic)
                ]
                if len(exprs) > 0:
                    funcs = ppsci.lambdify(
                        exprs,
                        self.model,
                        extra_parameters=extra_parameters,
                        # graph_filename=osp.join(self.output_dir, "symbolic_graph_visual"),  # HACK: Activate it for DEBUG.
                        fuse_derivative=True,
                        jet=self.jet,
                    )
                    ind = 0
                    for name in container.output_expr:
                        if isinstance(container.output_expr[name], sp.Basic):
                            container.output_expr[name] = funcs[ind]
                            # FIXME: Equation with parameter not support yet.
                            # if self.world_size > 1:
                            #     container.output_expr[name] = dist_wrapper(
                            #         container.output_expr[name]
                            #     )
                            ind += 1

        if self.constraint:
            convert_expr(self.constraint)

        if self.validator:
            convert_expr(self.validator)

        if self.visualizer:
            convert_expr(self.visualizer)

        # set up benchmark flag, will print memory stat if enabled
        self.benchmark_flag: bool = os.getenv("BENCHMARK_ROOT", None) is not None

        # set up nvtx flag for nsight analysis
        self.nvtx_flag: bool = misc.check_flag_enabled("NVTX")
        self.forward_helper.nvtx_flag = self.nvtx_flag

        # set up paddle profiler flag for performance analysis
        self.profiler_flag: bool = misc.check_flag_enabled("PROFILER")
        self._profiler: Optional[paddle_profiler.Profiler] = None

        # for callbacks
        self.callbacks_on_epoch_begin: List[Callable[[Solver], Any]] = []
        self.callbacks_on_epoch_end: List[Callable[[Solver], Any]] = []
        self.callbacks_on_iter_begin: List[Callable[[Solver], Any]] = []
        self.callbacks_on_iter_end: List[Callable[[Solver], Any]] = []

    def train(self) -> None:
        """Training."""
        self.global_step = self.best_metric["epoch"] * self.iters_per_epoch
        if self.cfg is not None and self.cfg.TRAIN.get("max_steps"):
            self.max_steps = self.cfg.TRAIN.max_steps
            logger.warning(
                f"Using specified TRAIN.max_steps={self.max_steps}, "
                f"training will stop early after {self.max_steps} steps."
            )
        else:
            self.max_steps = self.epochs * self.iters_per_epoch

        start_epoch = self.best_metric["epoch"] + 1

        if isinstance(self.cfg, DictConfig):
            if self.use_tbd:
                with misc.RankZeroOnly(self.rank) as is_master:
                    if is_master:
                        self.tbd_writer.add_text(
                            "config", f"<pre>{str(OmegaConf.to_yaml(self.cfg))}</pre>"
                        )
            if self.use_wandb:
                import wandb

                with misc.RankZeroOnly(self.rank) as is_master:
                    if is_master:
                        self.wandb_writer.log(
                            {
                                "config": wandb.Html(
                                    f"<pre>{str(OmegaConf.to_yaml(self.cfg))}</pre>"
                                )
                            }
                        )

        if self.nvtx_flag:
            core.nvprof_start()
            core.nvprof_enable_record_event()

        for epoch_id in range(start_epoch, self.epochs + 1):
            self._invoke_callbacks_on_epoch_begin()  # [optional]
            # train_epoch_func may return True to request early termination, e.g.
            # train_LBFGS_epoch_func does so once L-BFGS converges
            with self.profiler_context_manager(
                self.profiler_flag and epoch_id == start_epoch
            ):
                stop_training = self.train_epoch_func(self, epoch_id, self.log_freq)
            with misc.Timer(auto_print=False, sync=False) as t_post:
                self._invoke_callbacks_on_epoch_end()  # [optional]

                self.train_output_info.clear()

                # update average model if exist
                if (
                    self.ema_model
                    and epoch_id % self.avg_freq == 0
                    and (
                        self.avg_range is None
                        or self.avg_range[0] <= epoch_id <= self.avg_range[1]
                    )
                ):
                    self.ema_model.update()

                # evaluate during training
                if (
                    self.eval_during_train
                    and epoch_id % self.eval_freq == 0
                    and epoch_id >= self.start_eval_epoch
                ):
                    with misc.Timer(auto_print=False, sync=False) as t_eval:
                        self.cur_metric, metric_dict_group = self.eval(epoch_id)
                        if self.cur_metric < self.best_metric["metric"]:
                            self.best_metric["metric"] = self.cur_metric
                            self.best_metric["epoch"] = epoch_id
                            save_load.save_checkpoint(
                                self.model,
                                self.optimizer,
                                self.best_metric,
                                self.scaler,
                                self.output_dir,
                                "best_model",
                                self.equation,
                                ema_model=self.ema_model,
                                aggregator=self.loss_aggregator,
                                constraint=self.constraint,
                            )
                        logger.info(
                            f"[Eval][Epoch {epoch_id}]"
                            f"[best metric: {self.best_metric['metric']}]"
                        )
                        for metric_name, metric_dict in metric_dict_group.items():
                            logger.scalar(
                                {
                                    f"eval/{metric_name}/{k}": v
                                    for k, v in metric_dict.items()
                                },
                                epoch_id,
                                self.vdl_writer,
                                self.wandb_writer,
                                self.tbd_writer,
                            )

                        # visualize after evaluation
                        if self.visualizer is not None:
                            self.visualize(epoch_id)

                        # evaluation for moving average evaluation(almost same procedure)
                        if (
                            self.ema_model
                            and epoch_id % self.avg_freq == 0
                            and (
                                self.avg_range is None
                                or self.avg_range[0] <= epoch_id <= self.avg_range[1]
                            )
                        ):
                            self.ema_model.apply_shadow()
                            try:
                                logger.info("Evaluating metric of averaging model...")
                                cur_metric_ema, metric_dict_group_ema = self.eval(
                                    epoch_id
                                )
                            finally:
                                self.ema_model.restore()

                            if cur_metric_ema < self.best_metric["metric"]:
                                self.best_metric["metric"] = cur_metric_ema
                                self.best_metric["epoch"] = epoch_id
                                save_load.save_checkpoint(
                                    self.ema_model,
                                    None,
                                    metric=self.best_metric,
                                    output_dir=self.output_dir,
                                    prefix="best_ema_model",
                                )
                            logger.info(
                                f"[Eval][Epoch {epoch_id}]"
                                f"[best metric: {self.best_metric['metric']}]"
                            )
                            for (
                                metric_name,
                                metric_dict,
                            ) in metric_dict_group_ema.items():
                                logger.scalar(
                                    {
                                        f"eval_ema/{metric_name}/{k}": v
                                        for k, v in metric_dict.items()
                                    },
                                    epoch_id,
                                    self.vdl_writer,
                                    self.wandb_writer,
                                    self.tbd_writer,
                                )

                    self.train_time_info["eval_cost"].update(t_eval.interval)

                # update learning rate by epoch
                if self.lr_scheduler is not None:
                    if isinstance(
                        self.lr_scheduler, ppsci.optimizer.lr_scheduler.SchedulerList
                    ):
                        self.lr_scheduler.step(by_epoch=True)
                    elif getattr(self.lr_scheduler, "by_epoch", False):
                        self.lr_scheduler.step()

                # save epoch model every save_freq epochs
                if self.save_freq > 0 and epoch_id % self.save_freq == 0:
                    save_load.save_checkpoint(
                        self.model,
                        self.optimizer,
                        {"metric": self.cur_metric, "epoch": epoch_id},
                        self.scaler,
                        self.output_dir,
                        f"epoch_{epoch_id}",
                        self.equation,
                        ema_model=self.ema_model,
                        aggregator=self.loss_aggregator,
                        constraint=self.constraint,
                    )

                # save the latest model for convenient resume training, unless
                # disabled to avoid per-epoch disk I/O (e.g. speed benchmarks)
                if self.save_latest:
                    save_load.save_checkpoint(
                        self.model,
                        self.optimizer,
                        {"metric": self.cur_metric, "epoch": epoch_id},
                        self.scaler,
                        self.output_dir,
                        "latest",
                        self.equation,
                        print_log=(epoch_id == start_epoch),
                        ema_model=self.ema_model,
                        aggregator=self.loss_aggregator,
                        constraint=self.constraint,
                    )

            self.train_time_info["post_cost"].update(t_post.interval)

            if stop_training:
                break

    def finetune(self, pretrained_model_path: str) -> None:
        """Finetune model based on given pretrained model path.

        Args:
            pretrained_model_path (str): Pretrained model path or url.
        """
        # load pretrained model
        save_load.load_pretrain(self.model, pretrained_model_path, self.equation)

        # call train program
        self.train()

    @misc.run_on_eval_mode
    def eval(
        self, epoch_id: Optional[int] = None
    ) -> Tuple[float, Dict[str, Dict[str, float]]]:
        """Evaluation.

        Args:
            epoch_id (Optional[int]): Epoch id. Defaults to None.

        Returns:
            Tuple[float, Dict[str, Dict[str, float]]]: A targe metric value(float) and
                all metric(s)(dict) of evaluation, used to judge the quality of the model.
        """
        # set eval func
        self.eval_func = ppsci.solver.eval.eval_func

        result = self.eval_func(self, epoch_id, self.log_freq)
        metric_msg = ", ".join(
            [self.eval_output_info[key].mean for key in self.eval_output_info]
        )

        if isinstance(epoch_id, int):
            logger.info(f"[Eval][Epoch {epoch_id}][Avg] {metric_msg}")
        else:
            logger.info(f"[Eval][Avg] {metric_msg}")
        self.eval_output_info.clear()

        # Evaluation can clear or replace gradient storage referenced by the
        # captured training graph. Recapture only when those handles are invalid.
        graph_runner = getattr(self, "_cuda_graph_runner", None)
        if graph_runner is not None and not graph_runner.gradient_handles_valid():
            graph_runner.invalidate()

        return result

    @misc.run_on_eval_mode
    def visualize(self, epoch_id: Optional[int] = None):
        """Visualization.

        Args:
            epoch_id (Optional[int]): Epoch id. Defaults to None.
        """
        # set visualize func
        self.visu_func = ppsci.solver.visu.visualize_func

        self.visu_func(self, epoch_id)
        if isinstance(epoch_id, int):
            logger.info(f"[Visualize][Epoch {epoch_id}] Finish visualization")
        else:
            logger.info("[Visualize] Finish visualization")

    @misc.run_on_eval_mode
    def predict(
        self,
        input_dict: Dict[str, Union[np.ndarray, paddle.Tensor]],
        expr_dict: Optional[Dict[str, Callable]] = None,
        batch_size: Optional[int] = 64,
        no_grad: bool = True,
        return_numpy: bool = False,
    ) -> Dict[str, Union[paddle.Tensor, np.ndarray]]:
        """Pure prediction using model.forward(...) and expression(optional, if given).

        Args:
            input_dict (Dict[str, Union[np.ndarray, paddle.Tensor]]): Input data in dict.
            expr_dict (Optional[Dict[str, Callable]]): Expression dict, which guide to
                compute equation variable with callable function. Defaults to None.
            batch_size (Optional[int]): Predicting by batch size. If None, data in
                `input_dict` will be used directly for inference without any batch slicing.
                Defaults to 64.
            no_grad (bool): Whether set stop_gradient=True for entire prediction, mainly
                for memory-efficiency. Defaults to True.
            return_numpy (bool): Whether convert result from Tensor to numpy ndarray.
                Defaults to False.

        Returns:
            Dict[str, Union[paddle.Tensor, np.ndarray]]: Prediction in dict.

        Examples:
            >>> import paddle
            >>> import ppsci
            >>> model = ppsci.arch.MLP(('x', 'y'), ('u', 'v'), num_layers=None, hidden_size=[32, 8])
            >>> solver = ppsci.solver.Solver(model) # doctest: +SKIP
            >>> input_dict = {'x': paddle.rand([32, 1]),
            ...               'y': paddle.rand([32, 1])}
            >>> pred = solver.predict(input_dict) # doctest: +SKIP
            >>> for k, v in pred.items(): # doctest: +SKIP
            ...     print(k, v.shape) # doctest: +SKIP
            u [32, 1]
            v [32, 1]
        """
        num_samples = len(next(iter(input_dict.values())))
        num_pad = (self.world_size - num_samples % self.world_size) % self.world_size
        # pad with last element if `num_samples` is not divisible by `world_size`
        # ensuring every device get same number of data.
        if num_pad > 0:
            for k, v in input_dict.items():
                repeat_times = (num_pad, *(1 for _ in range(v.ndim - 1)))
                if isinstance(v, np.ndarray):
                    input_dict[k] = np.concatenate(
                        (
                            v,
                            np.tile(v[num_samples - 1 : num_samples], repeat_times),
                        ),
                    )
                elif isinstance(v, paddle.Tensor):
                    input_dict[k] = paddle.concat(
                        (
                            v,
                            paddle.tile(v[num_samples - 1 : num_samples], repeat_times),
                        ),
                    )
                else:
                    raise ValueError(f"Unsupported data type {type(v)}.")

        num_samples_pad = num_samples + num_pad
        local_num_samples_pad = num_samples_pad // self.world_size
        local_input_dict = (
            {k: v[self.rank :: self.world_size] for k, v in input_dict.items()}
            if self.world_size > 1
            else input_dict
        )
        local_batch_num = (
            (local_num_samples_pad + (batch_size - 1)) // batch_size
            if batch_size is not None
            else 1
        )

        pred_dict = misc.Prettydefaultdict(list)
        with self.no_grad_context_manager(no_grad), self.no_sync_context_manager(
            self.world_size > 1, self.model
        ):
            for batch_id in range(local_batch_num):
                # prepare local batch input
                if batch_size is not None:
                    st = batch_id * batch_size
                    ed = min(local_num_samples_pad, (batch_id + 1) * batch_size)
                    batch_input_dict = {
                        k: v[st:ed] for k, v in local_input_dict.items()
                    }
                else:
                    batch_input_dict = {**local_input_dict}
                # Keep dtype unchanged as all dtype be correct when given into predict function
                for key in batch_input_dict:
                    value = batch_input_dict[key]
                    if not paddle.is_tensor(value):
                        tensor_val = paddle.to_tensor(value, stop_gradient=True)
                        if not no_grad and (
                            paddle.is_floating_point(tensor_val)
                            or paddle.is_complex(tensor_val)
                        ):
                            tensor_val.stop_gradient = False
                        batch_input_dict[key] = tensor_val
                    elif (
                        not no_grad
                        and value.stop_gradient
                        and (
                            paddle.is_floating_point(value)
                            or paddle.is_complex(value)
                        )
                    ):
                        value = value.detach()
                        value.stop_gradient = False
                        batch_input_dict[key] = value

                # forward
                with self.autocast_context_manager(self.use_amp, self.amp_level):
                    batch_output_dict = self.forward_helper.visu_forward(
                        expr_dict, batch_input_dict, self.model
                    )

                # collect local batch output
                for key, batch_output in batch_output_dict.items():
                    pred_dict[key].append(
                        batch_output.detach() if no_grad else batch_output
                    )

            # concatenate local output
            pred_dict = {key: paddle.concat(value) for key, value in pred_dict.items()}

            if self.world_size > 1:
                # gather global output from all devices if world_size > 1
                pred_dict = {
                    key: misc.all_gather(value) for key, value in pred_dict.items()
                }
                # rearrange output as the same order of input_dict according
                # to inverse permutation
                perm = np.arange(num_samples_pad, dtype="int64")
                perm = np.concatenate(
                    [perm[rank :: self.world_size] for rank in range(self.world_size)],
                    axis=0,
                )
                perm_inv = np.empty_like(perm)
                perm_inv[perm] = np.arange(num_samples_pad, dtype="int64")
                perm_inv = paddle.to_tensor(perm_inv)
                pred_dict = {key: value[perm_inv] for key, value in pred_dict.items()}
                # then discard output of padding data at the end if num_pad > 0
                if num_pad > 0:
                    pred_dict = {
                        key: value[:num_samples] for key, value in pred_dict.items()
                    }
                    # NOTE: Discard padding data in input_dict for consistency
                    for k in input_dict:
                        input_dict[k] = input_dict[k][:num_samples]

        # convert to numpy ndarray if specified
        if return_numpy:
            pred_dict = {
                k: (v.numpy() if paddle.is_tensor(v) else v)
                for k, v in pred_dict.items()
            }

        return pred_dict

    @misc.run_on_eval_mode
    def export(
        self,
        input_spec: List[Dict[str, InputSpec]],
        export_path: str,
        with_onnx: bool = False,
        skip_prune_program: bool = False,
        *,
        full_graph: bool = True,
        ignore_modules: Optional[List[ModuleType]] = None,
    ):
        """
        Convert model to static graph model and export to files.

        Args:
            input_spec (List[Dict[str, InputSpec]]): InputSpec describes the signature
                information of the model input.
            export_path (str): The path prefix to save model.
            with_onnx (bool, optional): Whether to export model into onnx after
                paddle inference models are exported. Defaults to False.
            skip_prune_program (bool, optional): Whether prune program, prunning program
                may cause unexpectable result, e.g. llm-inference. Defaults to False.
            full_graph (bool, optional): Symbolic OpCode Translator(SOT) will be used
                when set to True, where otherwise use Abstract Syntax Tree(AST) if False.
                Defaults to True.
            ignore_modules (Optional[List[ModuleType]]): Adds modules that should be ignored during
                conversion. Builtin modules that have been ignored are collections, pdb,
                copy, inspect, re, numpy, logging, six. For example, einops can be added
                here. Defaults to None.
        """
        if self.pretrained_model_path is None:
            logger.warning(
                "'INFER.pretrained_model_path' is not given, so the weights of exported "
                "model will be random initialized."
            )

        if ignore_modules is not None:
            jit.ignore_module(ignore_modules)

        jit.enable_to_static(True)

        try:
            # convert model to static graph model
            static_model = jit.to_static(
                self.model,
                input_spec=input_spec,
                full_graph=full_graph,
            )

            # save static graph model to disk
            if len(osp.dirname(export_path)):
                os.makedirs(osp.dirname(export_path), exist_ok=True)
            try:
                jit.save(
                    static_model, export_path, skip_prune_program=skip_prune_program
                )
            except Exception as e:
                raise e
            logger.message(
                f"Inference model has been exported to: {export_path}, including "
                + (
                    "*.json, *.pdiparams files."
                    if paddle.framework.use_pir_api()
                    else "*.pdmodel, *.pdiparams and *.pdiparams.info files."
                )
            )
        finally:
            jit.enable_to_static(False)

        if with_onnx:
            # TODO: support pir + onnx
            if not importlib.util.find_spec("paddle2onnx"):
                raise ModuleNotFoundError(
                    "Please install paddle2onnx with `pip install paddle2onnx`"
                    " before exporting onnx model."
                )
            import paddle2onnx

            DEFAULT_OPSET_VERSION = 19

            paddle2onnx.export(
                model_filename=export_path
                + (".json" if paddle.framework.use_pir_api() else ".pdmodel"),
                params_filename=export_path + ".pdiparams",
                save_file=export_path + ".onnx",
                opset_version=DEFAULT_OPSET_VERSION,
                enable_onnx_checker=True,
            )
            logger.message(f"ONNX model has been exported to: {export_path}.onnx")

    def autocast_context_manager(
        self, enable: bool, level: Literal["O0", "O1", "O2", "OD"] = "O1"
    ) -> contextlib.AbstractContextManager:
        """Smart autocast context manager for Auto Mix Precision.

        Args:
            enable (bool): Enable autocast.
            level (Literal["O0", "O1", "O2", "OD"]): Autocast level.

        Returns:
            contextlib.AbstractContextManager: Smart autocast context manager.
        """
        if enable:
            ctx_manager = amp.auto_cast(level=level)
        else:
            ctx_manager = (
                contextlib.nullcontext()
                if sys.version_info >= (3, 7)
                else contextlib.suppress()
            )
        return ctx_manager

    def no_grad_context_manager(
        self, enable: bool
    ) -> contextlib.AbstractContextManager:
        """Smart no_grad context manager.

        Args:
            enable (bool): Enable no_grad.

        Returns:
            contextlib.AbstractContextManager: Smart no_grad context manager.
        """
        if enable:
            ctx_manager = paddle.no_grad()
        else:
            ctx_manager = (
                contextlib.nullcontext()
                if sys.version_info >= (3, 7)
                else contextlib.suppress()
            )
        return ctx_manager

    def no_sync_context_manager(
        self,
        enable: bool,
        ddp_model: Union[paddle.DataParallel, ppsci.arch.ModelList],
    ) -> contextlib.AbstractContextManager:
        """Smart no_sync context manager for given model.
        NOTE: Only `paddle.DataParallel` object has `no_sync` interface.

        Args:
            enable (bool): Enable no_sync.
            ddp_model (Union[paddle.DataParallel, ppsci.arch.ModelList]): Model to
                apply `no_sync` on.

        Returns:
            contextlib.AbstractContextManager: Smart no_sync context manager.
        """
        if enable:
            if isinstance(ddp_model, ppsci.arch.ModelList):
                for model in ddp_model.model_list:
                    if not isinstance(model, paddle.DataParallel):
                        raise TypeError(
                            "no_sync interface is only for model with type "
                            "paddle.DataParallel, but got type "
                            f"{misc.typename(model)}"
                        )

                @contextlib.contextmanager
                def _model_list_no_sync() -> Iterator[None]:
                    with contextlib.ExitStack() as stack:
                        for model in ddp_model.model_list:
                            stack.enter_context(model.no_sync())
                        yield

                ctx_manager = _model_list_no_sync()
            else:
                if not isinstance(ddp_model, paddle.DataParallel):
                    raise TypeError(
                        "no_sync interface is only for model with type "
                        f"paddle.DataParallel, but got type {misc.typename(ddp_model)}"
                    )
                ctx_manager = ddp_model.no_sync()
        else:
            ctx_manager = (
                contextlib.nullcontext()
                if sys.version_info >= (3, 7)
                else contextlib.suppress()
            )
        return ctx_manager

    @contextlib.contextmanager
    def profiler_context_manager(
        self,
        enable: bool,
    ) -> Iterator[None]:
        """Smart Paddle profiler context manager.

        Args:
            enable (bool): Enable Paddle profiler.

        Yields:
            None: Control to the wrapped training block.
        """
        if not enable:
            yield
            return

        # If no training steps remain in this epoch, skip profiling.
        available = min(self.iters_per_epoch, self.max_steps - self.global_step)
        if available <= 0:
            yield
            return

        # Match targets to self.device so CPU runs do not trace idle GPUs.
        targets = [paddle_profiler.ProfilerTarget.CPU]
        if self.device.is_gpu_place():
            targets.append(paddle_profiler.ProfilerTarget.GPU)
        elif self.device.is_xpu_place():
            targets.append(paddle_profiler.ProfilerTarget.XPU)

        # Warm up for up to 2 steps, then record up to 5 steps.
        # Reserve at least 1 step because make_scheduler requires record > 0.
        ready = min(2, available - 1)
        record = min(5, available - ready)

        profiler = paddle_profiler.Profiler(
            targets=targets,
            scheduler=paddle_profiler.make_scheduler(
                closed=0, ready=ready, record=record, repeat=1
            ),
            on_trace_ready=paddle_profiler.export_chrome_tracing(
                osp.join(self.output_dir or ".", "profiler_log")
            ),
        )
        # If another Profiler is alive, Paddle leaves profiler.profiler as None.
        if profiler.profiler is None:
            raise RuntimeError(
                "Failed to create paddle.profiler.Profiler: a Profiler instance "
                "is already alive in this process."
            )

        self._profiler = profiler
        self.forward_helper.profiler_flag = True
        try:
            with profiler:
                yield
        finally:
            self.forward_helper.profiler_flag = False
            self._profiler = None

    def plot_loss_history(
        self,
        by_epoch: bool = False,
        smooth_step: int = 1,
        use_semilogy: bool = True,
    ) -> None:
        """Plotting iteration/epoch-loss curve.

        Args:
            by_epoch (bool, optional): Whether the abscissa axis of the curve is epoch or iteration. Defaults to False.
            smooth_step (int, optional): How many steps of loss are squeezed to one point to smooth the curve. Defaults to 1.
            use_semilogy (bool, optional): Whether to set non-uniform coordinates for the y-axis. Defaults to True.
        """
        if by_epoch and self.iters_per_epoch <= 0:
            raise ValueError(
                f"'iters_per_epoch' must be a positive integer when 'by_epoch' is True, "
                f"but got {self.iters_per_epoch}."
            )

        loss_dict = {}
        for key in self.train_loss_info:
            loss_arr = np.asarray(self.train_loss_info[key].history)
            if len(loss_arr) == 0:
                continue
            if by_epoch:
                loss_dict[key] = [
                    np.mean(loss_arr[i : i + self.iters_per_epoch])
                    for i in range(0, len(loss_arr), self.iters_per_epoch)
                ]
            else:
                loss_dict[key] = list(loss_arr)

        misc.plot_curve(
            data=loss_dict,
            xlabel="Epoch" if by_epoch else "Iteration",
            ylabel="Loss",
            output_dir=self.output_dir,
            smooth_step=smooth_step,
            use_semilogy=use_semilogy,
        )

    def _parse_params_from_cfg(self, cfg: DictConfig):
        """
        Parse hyper-parameters from DictConfig.
        """
        self.output_dir = cfg.output_dir
        self.log_freq = cfg.log_freq
        self.use_tbd = cfg.use_tbd
        self.use_vdl = cfg.use_vdl
        self.wandb_config = cfg.wandb_config
        self.use_wandb = cfg.use_wandb
        self.device = cfg.device
        self.to_static = cfg.to_static
        self.full_graph = cfg.full_graph
        self.cinn = cfg.get("cinn", False)
        self.jet = cfg.get("jet", False)

        self.use_amp = cfg.use_amp
        self.amp_level = cfg.amp_level
        self.cuda_graph = cfg.get("cuda_graph", False)

        self.epochs = cfg.TRAIN.epochs
        self.iters_per_epoch = cfg.TRAIN.iters_per_epoch
        self.update_freq = cfg.TRAIN.update_freq
        self.save_freq = cfg.TRAIN.save_freq
        self.save_latest = cfg.TRAIN.get("save_latest", True)
        self.eval_during_train = cfg.TRAIN.eval_during_train
        self.start_eval_epoch = cfg.TRAIN.start_eval_epoch
        self.eval_freq = cfg.TRAIN.eval_freq
        self.checkpoint_path = cfg.TRAIN.checkpoint_path
        self.find_unused_parameters = cfg.TRAIN.get("find_unused_parameters", False)

        self.avg_range = None
        ema_cfg = cfg.TRAIN.get("ema", None)
        swa_cfg = cfg.TRAIN.get("swa", None)
        if ema_cfg is not None and ema_cfg.get("use_ema", False):
            self.avg_freq = ema_cfg.avg_freq
        elif swa_cfg is not None and swa_cfg.get("use_swa", False):
            self.avg_freq = swa_cfg.avg_freq
            avg_range = swa_cfg.get("avg_range", None)
            self.avg_range = tuple(avg_range) if avg_range is not None else None

        self.compute_metric_by_batch = cfg.EVAL.compute_metric_by_batch
        self.eval_with_no_grad = cfg.EVAL.eval_with_no_grad

        if cfg.mode == "train":
            self.pretrained_model_path = cfg.TRAIN.pretrained_model_path
        elif cfg.mode == "eval":
            self.pretrained_model_path = cfg.EVAL.pretrained_model_path
        elif cfg.mode in ["export", "infer"]:
            self.pretrained_model_path = cfg.INFER.pretrained_model_path

    def register_callback_on_epoch_begin(
        self: Solver, callback_fn: Callable[[Solver], Any]
    ) -> None:
        """
        Registers a callback function to be executed at the beginning of each training epoch.

        Args:
            callback_fn (Callable[[Solver], Any]):
                A function that takes a Solver instance as an argument. This function
                will be called at the start of every epoch.
        """
        self.callbacks_on_epoch_begin.append(callback_fn)

    def register_callback_on_epoch_end(
        self: Solver, callback_fn: Callable[[Solver], Any]
    ) -> None:
        """
        Registers a callback function to be executed at the end of each training epoch.

        Args:
            callback_fn (Callable[[Solver], Any]):
                A function that takes a Solver instance as an argument. This function
                will be called at the end of every epoch.
        """
        self.callbacks_on_epoch_end.append(callback_fn)

    def register_callback_on_iter_begin(
        self: Solver, callback_fn: Callable[[Solver], Any]
    ) -> None:
        """
        Registers a callback function to be executed at the beginning of each training iteration.

        Args:
            callback_fn (Callable[[Solver], Any]):
                A function that takes a Solver instance as an argument. This function
                will be called at the start of every iteration.
        """
        self.callbacks_on_iter_begin.append(callback_fn)

    def register_callback_on_iter_end(
        self: Solver, callback_fn: Callable[[Solver], Any]
    ) -> None:
        """
        Registers a callback function to be executed at the end of each training iteration.

        Args:
            callback_fn (Callable[[Solver], Any]):
                A function that takes a Solver instance as an argument. This function
                will be called at the start of every iteration.
        """
        self.callbacks_on_iter_end.append(callback_fn)

    def _invoke_callbacks_on_epoch_begin(self: Solver) -> None:
        """
        Invokes all registered callbacks at the beginning of an epoch.
        """
        for callback in self.callbacks_on_epoch_begin:
            callback(self)

    def _invoke_callbacks_on_epoch_end(self: Solver) -> None:
        """
        Invokes all registered callbacks at the end of an epoch.
        """
        for callback in self.callbacks_on_epoch_end:
            callback(self)

    def _invoke_callbacks_on_iter_begin(self: Solver) -> None:
        """
        Invokes all registered callbacks at the beginning of an iteration.
        """
        for callback in self.callbacks_on_iter_begin:
            callback(self)

    def _invoke_callbacks_on_iter_end(self: Solver) -> None:
        """
        Invokes all registered callbacks at the end of an iteration.
        """
        for callback in self.callbacks_on_iter_end:
            callback(self)
