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
import gc
import sys
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
from typing import Dict
from typing import Optional
from typing import Sequence
from typing import Tuple
from typing import Union

import paddle
from paddle.distributed.fleet.utils import hybrid_parallel_util as hpu
from paddle.framework import core

from ppsci.solver import printer
from ppsci.utils import misc
from ppsci.utils.cuda_graph import _CudaGraphStepRunner
from ppsci.utils.cuda_graph import _move_batch_to_device
from ppsci.utils.cuda_graph import _zero_grads_inplace

if TYPE_CHECKING:
    from ppsci import solver


class _StepTimer:
    """Tracks per-iteration batch/stage wall time and optional NVTX ranges."""

    def __init__(
        self,
        meters: Dict[str, misc.AverageMeter],
        nvtx: bool = False,
        sync: bool = False,
    ):
        self._meters = meters
        self._nvtx = nvtx
        self._sync = sync
        self._accum: Dict[str, float] = {}

    @contextlib.contextmanager
    def step(self):
        self._accum = {"reader_cost": 0.0}
        with misc.Timer(auto_print=False, sync=self._sync) as timer:
            yield
        self._meters["batch_cost"].update(timer.interval)
        for name, cost in self._accum.items():
            self._meters[name].update(cost)

    def range(self, nvtx_name: str, meter: Optional[str] = None):
        if not self._nvtx and meter is None:
            return contextlib.nullcontext()
        return self._range(nvtx_name, meter)

    @contextlib.contextmanager
    def _range(self, nvtx_name: str, meter: Optional[str]):
        if self._nvtx:
            core.nvprof_nvtx_push(nvtx_name)
        try:
            with misc.Timer(auto_print=False, sync=False) as timer:
                yield
        finally:
            if meter is not None:
                self._accum[meter] = self._accum.get(meter, 0.0) + timer.interval
            if self._nvtx:
                core.nvprof_nvtx_pop()


def _compute_batch_size(
    input_dict: Dict[str, Union[paddle.Tensor, Sequence[paddle.Tensor]]]
) -> int:
    """Compute batch size from given input dict.

    NOTE: Returned `batch_size` might be inaccurate, but it won't affect the correctness
    of the training results because `batch_size` is now only used for timing.

    Args:
        input_dict (Dict[str, Union[paddle.Tensor, Sequence[paddle.Tensor]]]): Given input dict.

    Returns:
        int: Batch size of input dict.
    """
    sample = next(iter(input_dict.values()))
    if hasattr(sample, "shape"):
        return sample.shape[0]
    elif hasattr(sample, "__len__"):  # Might be inaccurate here.
        return len(sample)
    else:
        raise ValueError("Unsupported type of input dict value.")


def _fetch_batch(solver: "solver.Solver", timer: _StepTimer):
    """Fetch one training batch from every constraint."""
    input_dicts = []
    label_dicts = []
    weight_dicts = []
    total_batch_size = 0

    for _constraint in solver.constraint.values():
        with timer.range("Data load", meter="reader_cost"):
            try:
                input_dict, label_dict, weight_dict = next(_constraint.data_iter)
            except StopIteration:
                with misc.Synchronized(solver.world_size > 1):
                    if hasattr(_constraint, "data_iter"):
                        del _constraint.data_iter
                        # Preserve the distributed reader cleanup workaround
                        # from PR #1251. Avoid full-process GC on every loader
                        # restart in single-device training.
                        if solver.world_size > 1:
                            gc.collect()
                    _constraint.data_iter = iter(_constraint.data_loader)
                input_dict, label_dict, weight_dict = next(_constraint.data_iter)

            # a DataLoader built with a CPU `places` stages batches on the host,
            # so transfer them here while still outside of any capture region
            if solver.cuda_graph:
                for _dict in (input_dict, label_dict, weight_dict):
                    _move_batch_to_device(_dict, solver.device)

        for v in input_dict.values():
            if hasattr(v, "stop_gradient"):
                v.stop_gradient = False

        input_dicts.append(input_dict)
        label_dicts.append(label_dict)
        weight_dicts.append(weight_dict)
        total_batch_size += _compute_batch_size(input_dict)

    return input_dicts, label_dicts, weight_dicts, total_batch_size


def _forward_backward(
    solver: "solver.Solver",
    expr_dicts: Sequence[Dict[str, Callable]],
    input_dicts: Sequence[Optional[Dict[str, Any]]],
    label_dicts: Sequence[Optional[Dict[str, Any]]],
    weight_dicts: Sequence[Optional[Dict[str, Any]]],
    timer: _StepTimer,
    retain_graph: bool = False,
) -> Tuple[
    paddle.Tensor, Dict[str, Union[paddle.Tensor, float]], Optional[paddle.Tensor]
]:
    """Run all computation between batch fetching and parameter updating.

    This includes every Constraint's forward and loss computation, aggregation
    of all component losses, optional loss scaling for AMP, and backward
    propagation. Optimizer stepping and gradient clearing are intentionally left
    to the caller.

    Args:
        solver: Solver owning the model, Constraints, and loss aggregator.
        expr_dicts: Output expression mappings for all Constraints.
        input_dicts: Input mappings for all Constraints.
        label_dicts: Label mappings for all Constraints.
        weight_dicts: Weight mappings for all Constraints.
        timer: Timer used to instrument loss computation, aggregation, and backward.
        retain_graph: Whether to retain the autograd graph after backward.

    Returns:
        A tuple containing the aggregated total loss, detached losses keyed by
        Constraint name, and the scaled total loss used by AMP. The last item is
        None when AMP is disabled.
    """
    # forward for every constraint, including model and equation expression
    with solver.no_sync_context_manager(solver.world_size > 1, solver.model):
        with solver.autocast_context_manager(solver.use_amp, solver.amp_level):
            with timer.range("Loss computation"):
                losses_all, losses_constraint = solver.forward_helper.train_forward(
                    expr_dicts,
                    input_dicts,
                    solver.model,
                    solver.constraint,
                    label_dicts,
                    weight_dicts,
                )
                assert "loss" not in losses_all, (
                    "Key 'loss' is not allowed in loss_dict for it is an preserved key"
                    " representing total loss, please use other name instead."
                )

            # accumulate all losses
            with timer.range("Loss aggregator"):
                total_loss = solver.loss_aggregator(losses_all, solver.global_step)
                if solver.update_freq > 1:
                    total_loss = total_loss / solver.update_freq

        # backward
        with timer.range("Loss backward"):
            total_loss_scaled: Optional[paddle.Tensor] = None
            if solver.use_amp:
                total_loss_scaled = solver.scaler.scale(total_loss)
                total_loss_scaled.backward(retain_graph=retain_graph)
            else:
                total_loss.backward(retain_graph=retain_graph)

    return total_loss, losses_constraint, total_loss_scaled


def train_epoch_func(solver: "solver.Solver", epoch_id: int, log_freq: int):
    """Train program for one epoch.

    Args:
        solver (solver.Solver): Main solver.
        epoch_id (int): Epoch id.
        log_freq (int): Log training information every `log_freq` steps.
    """
    # collect output expressions for every constraint
    expr_dicts = tuple(
        _constraint.output_expr for _constraint in solver.constraint.values()
    )
    timer = _StepTimer(solver.train_time_info, solver.nvtx_flag, solver.benchmark_flag)

    # create the graph runner once and reuse it across epochs
    graph_runner = getattr(solver, "_cuda_graph_runner", None)
    if graph_runner is None and solver.cuda_graph:
        graph_runner = _CudaGraphStepRunner(_forward_backward, solver.update_freq)
        solver._cuda_graph_runner = graph_runner

    # select CUDA Graph execution or the ordinary eager path
    forward_backward = (
        graph_runner.run if graph_runner is not None else _forward_backward
    )

    for iter_id in range(1, solver.iters_per_epoch + 1):
        solver._invoke_callbacks_on_iter_begin()
        with timer.range(f"Training iteration {solver.global_step + 1}"):
            with timer.step():
                input_dicts, label_dicts, weight_dicts, total_batch_size = _fetch_batch(
                    solver, timer
                )

                # forward and backward for every constraint, including loss aggregation
                total_loss, losses_constraint, total_loss_scaled = forward_backward(
                    solver,
                    expr_dicts,
                    input_dicts,
                    label_dicts,
                    weight_dicts,
                    timer,
                )

                # update parameters
                if (
                    iter_id % solver.update_freq == 0
                    or iter_id == solver.iters_per_epoch
                ):
                    with timer.range("Optimizer update"):
                        if solver.world_size > 1:
                            # fuse + allreduce manually before optimization if use DDP + no_sync
                            # details in https://github.com/PaddlePaddle/Paddle/issues/48898#issuecomment-1343838622
                            hpu.fused_allreduce_gradients(
                                list(solver.model.parameters()), None
                            )
                        if solver.use_amp:
                            assert total_loss_scaled is not None
                            solver.scaler.minimize(solver.optimizer, total_loss_scaled)
                        else:
                            solver.optimizer.step()

                    if graph_runner is None:
                        solver.optimizer.clear_grad()
                    elif solver.update_freq > 1:
                        # CUDA Graph with gradient accumulation: the captured
                        # backward accumulates into the pre-existing gradient
                        # buffers, so zero them in place (not clear_grad, which
                        # would release them) to start the next accumulation cycle.
                        _zero_grads_inplace(solver)

                # update learning rate by step
                if solver.lr_scheduler is not None and not solver.lr_scheduler.by_epoch:
                    solver.lr_scheduler.step()

                # Single end-of-step D2H loss sync: drains GPU backward/step before
                # timer.step() finishes batch_cost so the next iteration's reader_cost is accurate.
                loss_dict = {"loss": total_loss, **losses_constraint}
                printer.update_train_loss(solver, loss_dict, total_batch_size)

            # log training information (excluded from batch_cost)
            solver.global_step += 1
            if (
                solver.global_step % log_freq == 0
                or solver.global_step == 1
                or solver.global_step == solver.max_steps
            ):
                printer.log_train_info(solver, total_batch_size, epoch_id, iter_id)

        if solver.nvtx_flag:  # only for nsight analysis
            NVTX_STOP_ITER = 25
            if solver.global_step >= NVTX_STOP_ITER:
                print(
                    f"Only run {NVTX_STOP_ITER} steps when 'NVTX' is set in environment"
                    " for nsight analysis. Exit now ......\n"
                )
                core.nvprof_stop()
                sys.exit(0)

        solver._invoke_callbacks_on_iter_end()


def train_LBFGS_epoch_func(solver: "solver.Solver", epoch_id: int, log_freq: int):
    """Train function for one epoch with L-BFGS optimizer.

    NOTE: L-BFGS training program do not support AMP now.

    Args:
        solver (solver.Solver): Main solver.
        epoch_id (int): Epoch id.
        log_freq (int): Log training information every `log_freq` steps.
    """
    expr_dicts = tuple(
        _constraint.output_expr for _constraint in solver.constraint.values()
    )
    train_forward = solver.forward_helper.train_forward
    timer = _StepTimer(solver.train_time_info, sync=solver.benchmark_flag)

    for iter_id in range(1, solver.iters_per_epoch + 1):
        solver._invoke_callbacks_on_iter_begin()
        with timer.step():
            input_dicts, label_dicts, weight_dicts, total_batch_size = _fetch_batch(
                solver, timer
            )

            # filled by closure, which LBFGS calls at least once per step
            loss_dict = {}

            def closure() -> paddle.Tensor:
                """Forward-backward closure function for LBFGS optimizer.

                Returns:
                    paddle.Tensor: Computed loss scalar.
                """
                with solver.no_sync_context_manager(
                    solver.world_size > 1, solver.model
                ):
                    with solver.autocast_context_manager(
                        solver.use_amp, solver.amp_level
                    ):
                        # forward for every constraint, including model and equation expression
                        losses_all, losses_constraint = train_forward(
                            expr_dicts,
                            input_dicts,
                            solver.model,
                            solver.constraint,
                            label_dicts,
                            weight_dicts,
                        )

                        # accumulate all losses
                        total_loss = solver.loss_aggregator(
                            losses_all, solver.global_step
                        )
                        loss_dict.update(
                            {"loss": total_loss.detach(), **losses_constraint}
                        )

                    # backward
                    solver.optimizer.clear_grad()
                    total_loss.backward()

                if solver.world_size > 1:
                    # fuse + allreduce manually before optimization if use DDP model
                    # details in https://github.com/PaddlePaddle/Paddle/issues/48898#issuecomment-1343838622
                    hpu.fused_allreduce_gradients(list(solver.model.parameters()), None)

                return total_loss

            # update parameters
            solver.optimizer.step(closure)

            # update learning rate by step
            if solver.lr_scheduler is not None and not solver.lr_scheduler.by_epoch:
                solver.lr_scheduler.step()

            printer.update_train_loss(solver, loss_dict, total_batch_size)

        # log training information (excluded from batch_cost)
        solver.global_step += 1
        if (
            solver.global_step % log_freq == 0
            or solver.global_step == 1
            or solver.global_step == solver.max_steps
        ):
            printer.log_train_info(solver, total_batch_size, epoch_id, iter_id)

        solver._invoke_callbacks_on_iter_end()
