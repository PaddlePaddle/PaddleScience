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
import paddle.distributed as dist
import paddle.profiler as paddle_profiler
from paddle.distributed.fleet.utils import hybrid_parallel_util as hpu
from paddle.framework import core

from ppsci.loss import mtl
from ppsci.solver import printer
from ppsci.utils import logger
from ppsci.utils import misc
from ppsci.utils.cuda_graph import _CudaGraphStepRunner
from ppsci.utils.cuda_graph import _move_batch_to_device
from ppsci.utils.cuda_graph import _zero_grads_inplace

if TYPE_CHECKING:
    from ppsci import solver


class _StepTimer:
    """Measure wall time for training batches and stages.

    `step` wraps one training iteration and updates `batch_cost` and stage meters.
    If `profiler` is not None, `_StepTimer` records a `PythonUserDefined`
    "Training iteration" span, records each `range` span, and steps the profiler
    once per iteration.
    """

    def __init__(
        self,
        meters: Dict[str, misc.AverageMeter],
        nvtx: bool = False,
        sync: bool = False,
        profiler: Optional[paddle_profiler.Profiler] = None,
    ):
        self._meters = meters
        self._nvtx = nvtx
        self._sync = sync
        self._profiler = profiler
        self._accum: Dict[str, float] = {}

    @contextlib.contextmanager
    def step(self, nvtx_name: str = ""):
        """Wrap one training iteration to time it and step the profiler.

        Args:
            nvtx_name (str, optional): NVTX span label for this iteration.
                Defaults to "".
        """
        # Reset stage totals and seed reader_cost so its meter always updates.
        self._accum = {"reader_cost": 0.0}

        with self._nvtx_span(nvtx_name, enabled=bool(nvtx_name)):
            # Close the profiler span before profiler.step() runs.
            with self._profiler_span("Training iteration"):
                with misc.Timer(auto_print=False, sync=self._sync) as timer:
                    yield

            # Update meters and step the profiler only if the iteration succeeds.
            self._meters["batch_cost"].update(timer.interval)
            for name, cost in self._accum.items():
                self._meters[name].update(cost)
            if self._profiler is not None:
                self._profiler.step()

    @contextlib.contextmanager
    def range(self, name: str, meter: Optional[str] = None):
        """Measure wall time and emit NVTX/profiler spans for one stage.

        Args:
            name (str): NVTX and Paddle profiler span name.
            meter (Optional[str], optional): AverageMeter key to accumulate wall
                time into. Defaults to None.
        """
        # Skip context setup if NVTX, profiler, and meter are off.
        if not self._nvtx and meter is None and self._profiler is None:
            yield
            return

        with self._nvtx_span(name), self._profiler_span(name):
            if meter is None:
                yield
                return

            # Skip per-stage GPU sync to avoid sync overhead.
            # Wrap timer in try so finally still records timer.interval on error.
            timer = misc.Timer(auto_print=False, sync=False)
            try:
                with timer:
                    yield
            finally:
                self._accum[meter] = self._accum.get(meter, 0.0) + timer.interval

    @contextlib.contextmanager
    def _nvtx_span(self, name: str, enabled: bool = True):
        """Push and pop an NVTX span if `self._nvtx` and `enabled` are True."""
        if not (self._nvtx and enabled):
            yield
            return

        core.nvprof_nvtx_push(name)
        try:
            yield
        finally:
            core.nvprof_nvtx_pop()

    def _profiler_span(self, name: str):
        """Return a Paddle profiler span, or a no-op if `self._profiler` is None."""
        if self._profiler is None:
            return contextlib.nullcontext()
        return paddle_profiler.RecordEvent(name)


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
            # `data_loader` is an `InfiniteLoaderWrapper` for training constraints,
            # so it never raises StopIteration; restarting the underlying finite
            # loader happens inside it with the required cross-rank barrier.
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


def _can_use_ddp_reducer(solver: "solver.Solver", loss: Any) -> bool:
    """Return True if `solver.model._reducer` can sync gradients for `loss`.

    Only handles a single `paddle.DataParallel` model with an autograd-backed
    `Tensor` loss and no reentrant `recompute` nodes (which hide parameters
    under `no_grad()`). `ModelList`, custom non-Tensor losses (e.g. `PCGrad`),
    and reentrant `recompute` fall back to `hpu.fused_allreduce_gradients`.
    """
    if not (
        isinstance(solver.model, paddle.DataParallel)
        and hasattr(solver.model, "_reducer")
        and isinstance(loss, paddle.Tensor)
        and not loss.stop_gradient
        and loss.grad_fn is not None
    ):
        return False

    cached = getattr(solver, "_can_use_ddp_reducer", None)
    if cached is not None:
        return cached

    visited = set()
    stack = [loss.grad_fn]
    while stack:
        node = stack.pop()
        if node is None:
            continue
        ptr = node.node_ptr()
        if ptr in visited:
            continue
        visited.add(ptr)
        if "RecomputeFunction" in node.name():
            solver._can_use_ddp_reducer = False
            return False
        stack.extend(node.next_functions)

    solver._can_use_ddp_reducer = True
    return True


def _forward_backward(
    solver: "solver.Solver",
    expr_dicts: Sequence[Dict[str, Callable]],
    input_dicts: Sequence[Optional[Dict[str, Any]]],
    label_dicts: Sequence[Optional[Dict[str, Any]]],
    weight_dicts: Sequence[Optional[Dict[str, Any]]],
    timer: _StepTimer,
    retain_graph: bool = False,
    sync_grads: bool = False,
) -> Tuple[paddle.Tensor, Dict[str, paddle.Tensor], Optional[paddle.Tensor]]:
    """Run all computation between batch fetching and parameter updating.

    This includes every Constraint's forward and loss computation, aggregation
    of all component losses, optional loss scaling for AMP, backward
    propagation, and optional DDP gradient synchronization. Optimizer stepping
    and gradient clearing are intentionally left to the caller.

    Args:
        solver: Solver owning the model, Constraints, and loss aggregator.
        expr_dicts: Output expression mappings for all Constraints.
        input_dicts: Input mappings for all Constraints.
        label_dicts: Label mappings for all Constraints.
        weight_dicts: Weight mappings for all Constraints.
        timer: Timer used to instrument loss computation, aggregation, and backward.
        retain_graph: Whether to retain the autograd graph after backward.
        sync_grads: Whether to synchronize DDP gradients during backward.
            When True, call `EagerReducer.prepare_for_backward` on the final
            loss before `backward()` to overlap AllReduce with backward
            computation. Fall back to `hpu.fused_allreduce_gradients` when
            `EagerReducer` cannot run safely.

    Returns:
        A tuple containing the aggregated total loss, detached losses keyed by
        Constraint name, and the scaled total loss used by AMP. The last item is
        None when AMP is disabled.
    """
    # Unwrap `DataParallel` for `train_forward` because `DataParallel.forward`
    # accesses `framework._dygraph_tracer()._has_grad`, which is None during
    # `paddle.jit.to_static` tracing; DDP sync still runs via `solver.model`.
    forward_model = (
        solver.model._layers
        if isinstance(solver.model, paddle.DataParallel)
        else solver.model
    )
    total_loss_scaled: Optional[paddle.Tensor] = None
    use_ddp_reducer = False

    # Keep `no_sync` active across both forward and backward so neither
    # multi-constraint forward passes nor mid-backward recomputation re-enters
    # `DataParallel.forward` and arms `EagerReducer` prematurely.
    with solver.no_sync_context_manager(solver.world_size > 1, solver.model):
        with solver.autocast_context_manager(solver.use_amp, solver.amp_level):
            with timer.range("Loss computation"):
                losses_all, losses_constraint = solver.forward_helper.train_forward(
                    expr_dicts,
                    input_dicts,
                    forward_model,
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

        # backward (and overlapped DDP gradient reduction when `sync_grads` is True)
        with timer.range("Loss backward"):
            if solver.use_amp:
                total_loss_scaled = solver.scaler.scale(total_loss)
                loss_for_backward = total_loss_scaled
            else:
                loss_for_backward = total_loss

            use_ddp_reducer = sync_grads and _can_use_ddp_reducer(
                solver, loss_for_backward
            )
            if use_ddp_reducer:
                solver.model._reducer.prepare_for_backward([loss_for_backward])

            loss_for_backward.backward(retain_graph=retain_graph)

    if sync_grads and not use_ddp_reducer:
        with timer.range("Gradient allreduce"):
            hpu.fused_allreduce_gradients(list(solver.model.parameters()), None)

    return total_loss, losses_constraint, total_loss_scaled


def _requires_eager_step(loss_aggregator: Any, step: int) -> bool:
    """Whether `loss_aggregator` must run eagerly instead of replaying a graph."""
    return isinstance(
        loss_aggregator, (mtl.NTK, mtl.GradNorm)
    ) and loss_aggregator.should_update_weight(step)


def _get_cuda_graph_runner(
    solver: "solver.Solver",
) -> Optional[_CudaGraphStepRunner]:
    """Return the Solver's CUDA Graph runner when enabled, creating it once."""
    if not solver.cuda_graph:
        return None
    graph_runner = getattr(solver, "_cuda_graph_runner", None)
    if graph_runner is None:
        graph_runner = _CudaGraphStepRunner(_forward_backward, solver.update_freq)
        solver._cuda_graph_runner = graph_runner
    return graph_runner


def train_epoch_func(solver: "solver.Solver", epoch_id: int, log_freq: int) -> bool:
    """Train program for one epoch.

    Args:
        solver (solver.Solver): Main solver.
        epoch_id (int): Epoch id.
        log_freq (int): Log training information every `log_freq` steps.

    Returns:
        bool: Whether training reached `solver.max_steps` and should stop early.
    """
    # collect output expressions for every constraint
    expr_dicts = tuple(
        _constraint.output_expr for _constraint in solver.constraint.values()
    )
    timer = _StepTimer(
        solver.train_time_info,
        solver.nvtx_flag,
        solver.benchmark_flag,
        profiler=solver._profiler,
    )

    # create the graph runner once and reuse it across epochs
    graph_runner = _get_cuda_graph_runner(solver)

    for iter_id in range(1, solver.iters_per_epoch + 1):
        if solver.global_step >= solver.max_steps:
            break
        solver._invoke_callbacks_on_iter_begin()
        with timer.step(f"Training iteration {solver.global_step + 1}"):
            input_dicts, label_dicts, weight_dicts, total_batch_size = _fetch_batch(
                solver, timer
            )

            is_update_step = (
                iter_id % solver.update_freq == 0 or iter_id == solver.iters_per_epoch
            )

            # forward and backward for every constraint, including loss aggregation
            if graph_runner is not None:
                total_loss, losses_constraint, total_loss_scaled = graph_runner.run(
                    solver,
                    expr_dicts,
                    input_dicts,
                    label_dicts,
                    weight_dicts,
                    timer,
                    force_eager=_requires_eager_step(
                        solver.loss_aggregator, solver.global_step
                    ),
                )
                # Replay skips Python __call__, so keep aggregator.step aligned.
                solver.loss_aggregator.step = solver.global_step
            else:
                total_loss, losses_constraint, total_loss_scaled = _forward_backward(
                    solver,
                    expr_dicts,
                    input_dicts,
                    label_dicts,
                    weight_dicts,
                    timer,
                    sync_grads=solver.world_size > 1 and is_update_step,
                )

            # update parameters
            if is_update_step:
                if solver.world_size > 1 and graph_runner is not None:
                    # CUDA Graph capture disables Paddle's stream-safe allocator,
                    # so multi-bucket EagerReducer capture is not stream-safe;
                    # keep gradient allreduce outside the captured graph.
                    with timer.range("Gradient allreduce"):
                        hpu.fused_allreduce_gradients(
                            list(solver.model.parameters()), None
                        )

                with timer.range("Optimizer update"):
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
            # a plain `paddle.optimizer.lr.LRScheduler` has no `by_epoch` attribute;
            # treat it as iter-based (Paddle steps it per iteration)
            if solver.lr_scheduler is not None and not getattr(
                solver.lr_scheduler, "by_epoch", False
            ):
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

    return solver.global_step >= solver.max_steps


def _lbfgs_inner_iters(optimizer) -> Optional[int]:
    """Return L-BFGS' cumulative inner-iteration counter, or None if unknown."""
    state = optimizer.state_dict().get("state", {})
    if "n_iter" not in state:
        return None
    n_iter = state["n_iter"]
    # paddle stores the counter as a python int, but older/torch-style state
    # dicts may hold a 0-dim tensor
    if isinstance(n_iter, paddle.Tensor):
        n_iter = n_iter.item()
    return int(n_iter)


def _lbfgs_should_stop(spent_inner_iters: Optional[int]) -> bool:
    """Decide whether an outer step shows L-BFGS has converged.

    `optimizer.step` evaluates the closure once, then returns immediately when
    the gradient optimality check (`flat_grad.abs().max() <= tolerance_grad`)
    passes; such a step consumes zero inner iterations. A non-zero spend means
    the optimizer is still making progress (or at least still iterating).

    NOTE: DeepXDE additionally treats a step that consumes exactly one inner
    iteration as converged. That is only safe when `max_eval` is much larger
    than the line-search budget: a single strong-Wolfe line search can consume
    up to 25 evaluations and exhaust a small `max_eval`, ending the step after
    one iteration without any convergence. PaddleScience's default
    `max_iter=1` means every productive step also spends exactly one
    iteration, so only the zero-spend case is used here.
    """
    return spent_inner_iters is not None and spent_inner_iters <= 0


def _sync_stop_flag(solver: "solver.Solver", flag: bool) -> bool:
    """Synchronize the early-stop decision across ranks.

    Every rank must agree, otherwise the ranks that stop would skip the
    collectives inside the next step's closure and deadlock the rest.
    """
    if solver.world_size > 1 and dist.is_initialized():
        tensor = paddle.to_tensor([1 if flag else 0], dtype="int32")
        dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
        return bool(tensor.item())
    return flag


def train_LBFGS_epoch_func(
    solver: "solver.Solver", epoch_id: int, log_freq: int
) -> bool:
    """Train function for one epoch with L-BFGS optimizer.

    NOTE: L-BFGS training program do not support AMP now.

    NOTE: L-BFGS runs a double loop in PaddleScience:

    - the outer loop is the regular training loop, which calls
      ``optimizer.step(closure)`` once per iteration on one batch, i.e.
      ``epochs * iters_per_epoch`` times in total;
    - the inner loop lives in ``optimizer.step``, where at most ``max_iter``
      L-BFGS iterations (and ``max_eval`` function evaluations) are performed
      on that same batch.

    Total parameter updates are therefore bounded by
    ``epochs * iters_per_epoch * max_iter``. Keep ``max_iter`` small (e.g. 1,
    the default) when batches are randomly sampled, since all inner iterations
    reuse the same batch; use the outer loop to control logging/evaluation/
    checkpoint granularity.

    Training stops early (this function returns ``True``) once an outer step
    consumes no inner L-BFGS iteration, i.e. the optimizer returns straight from
    its gradient optimality check without updating parameters, or when
    ``solver.global_step`` reaches ``solver.max_steps``.

    Args:
        solver (solver.Solver): Main solver.
        epoch_id (int): Epoch id.
        log_freq (int): Log training information every `log_freq` steps.

    Returns:
        bool: Whether training should stop early because L-BFGS converged or
            ``solver.global_step`` reached ``solver.max_steps``.
    """
    expr_dicts = tuple(
        _constraint.output_expr for _constraint in solver.constraint.values()
    )
    timer = _StepTimer(
        solver.train_time_info,
        sync=solver.benchmark_flag,
        profiler=solver._profiler,
    )
    # empty optimizer state before the first step means the counter is 0
    prev_n_iter = _lbfgs_inner_iters(solver.optimizer) or 0
    graph_runner = _get_cuda_graph_runner(solver)

    for iter_id in range(1, solver.iters_per_epoch + 1):
        if solver.global_step >= solver.max_steps:
            break

        solver._invoke_callbacks_on_iter_begin()
        with timer.step(f"Training iteration {solver.global_step + 1}"):
            input_dicts, label_dicts, weight_dicts, total_batch_size = _fetch_batch(
                solver, timer
            )

            # filled by closure, which LBFGS calls at least once per step
            loss_dict = {}
            # LBFGS reuses one batch across all inner closure calls, so copy
            # into static CUDA Graph buffers only once per outer iteration.
            batch_copied = False

            def closure() -> paddle.Tensor:
                """Forward-backward closure function for LBFGS optimizer.

                Returns:
                    paddle.Tensor: Computed loss scalar.
                """
                nonlocal batch_copied
                if graph_runner is not None:
                    # Capture uses overwrite semantics (update_freq=1), so skip
                    # clear_grad on replay; warmup and capture clear grads internally.
                    total_loss, losses_constraint, _ = graph_runner.run(
                        solver,
                        expr_dicts,
                        input_dicts,
                        label_dicts,
                        weight_dicts,
                        timer,
                        copy_inputs=not batch_copied,
                        force_eager=_requires_eager_step(
                            solver.loss_aggregator, solver.global_step
                        ),
                    )
                    # Replay skips Python __call__, so keep aggregator.step aligned.
                    solver.loss_aggregator.step = solver.global_step
                    batch_copied = True
                    if solver.world_size > 1:
                        # CUDA Graph capture disables Paddle's stream-safe
                        # allocator, so keep gradient allreduce outside capture.
                        with timer.range("Gradient allreduce"):
                            hpu.fused_allreduce_gradients(
                                list(solver.model.parameters()), None
                            )
                else:
                    # LBFGS calls the closure multiple times per step (initial
                    # evaluation plus line search), and backward accumulates grads,
                    # so clear the previous call's grads before this one.
                    solver.optimizer.clear_grad()

                    # forward for every constraint, including loss aggregation, and backward
                    total_loss, losses_constraint, _ = _forward_backward(
                        solver,
                        expr_dicts,
                        input_dicts,
                        label_dicts,
                        weight_dicts,
                        timer,
                        sync_grads=solver.world_size > 1,
                    )

                loss_dict.update({"loss": total_loss.detach(), **losses_constraint})

                # Average the scalar loss across ranks so L-BFGS line search and
                # tolerance checks see the global objective matching averaged grads.
                loss_for_lbfgs = total_loss.detach()
                if solver.world_size > 1 and dist.is_initialized():
                    loss_for_lbfgs = loss_for_lbfgs.clone()
                    dist.all_reduce(loss_for_lbfgs, op=dist.ReduceOp.SUM)
                    loss_for_lbfgs = loss_for_lbfgs / solver.world_size
                elif graph_runner is not None:
                    # Clone scalar loss so subsequent line-search replays cannot
                    # overwrite the tensor returned by LBFGS.step(closure).
                    loss_for_lbfgs = loss_for_lbfgs.clone()

                return loss_for_lbfgs

            # update parameters
            with timer.range("Optimizer update"):
                solver.optimizer.step(closure)

            curr_n_iter = _lbfgs_inner_iters(solver.optimizer)
            spent_inner_iters = (
                None if curr_n_iter is None else curr_n_iter - prev_n_iter
            )
            if curr_n_iter is not None:
                prev_n_iter = curr_n_iter

            # update learning rate by step
            # a plain `paddle.optimizer.lr.LRScheduler` has no `by_epoch` attribute;
            # treat it as iter-based (Paddle steps it per iteration)
            if solver.lr_scheduler is not None and not getattr(
                solver.lr_scheduler, "by_epoch", False
            ):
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

        # stop the outer loop once L-BFGS spends no more inner iterations, i.e.
        # its gradient optimality check passed on this batch
        if _sync_stop_flag(solver, _lbfgs_should_stop(spent_inner_iters)):
            logger.info(
                f"[Train][Epoch {epoch_id}][Iter {iter_id}] "
                "L-BFGS converged, stop training early."
            )
            return True

    return solver.global_step >= solver.max_steps
