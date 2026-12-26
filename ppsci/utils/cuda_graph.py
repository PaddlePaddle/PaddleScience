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

import copy
import gc
import os
import time
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
from typing import Dict
from typing import Iterator
from typing import Optional
from typing import Sequence
from typing import Tuple

import numpy as np
import paddle

from ppsci.utils import logger

if TYPE_CHECKING:
    from paddle.device.cuda import graphs

    from ppsci import solver
    from ppsci.solver.train import _StepTimer


def _move_batch_to_device(data_dict: Optional[Dict[str, Any]], device: Any) -> None:
    """Move every host tensor of a batch data_dict onto the given device in place.

    CUDA Graph capture cannot overlap with the asynchronous GPU prefetch that a
    GPU-placed DataLoader runs on its own stream and thread, so such a DataLoader
    is built with a CPU `places` in its `dataloader_cfg`. Capture and replay steps
    copy host tensors directly into static GPU buffers; eager warmup and fallback
    steps move them onto `device` via this helper.

    Args:
        data_dict: Batch data_dict to transfer in place, or None when absent.
        device: Target device, e.g. the Solver's `self.device` place object.
    """
    # optional data_dicts carry no tensors
    if data_dict is None:
        return

    # only host-resident tensors need a transfer; already-placed ones are kept
    for key, value in data_dict.items():
        if paddle.is_tensor(value) and (
            value.place.is_cpu_place() or value.place.is_cuda_pinned_place()
        ):
            data_dict[key] = value.to(device=device)


def _move_batches_to_device(
    solver: "solver.Solver",
    input_dicts: Sequence[Optional[Dict[str, Any]]],
    label_dicts: Sequence[Optional[Dict[str, Any]]],
    weight_dicts: Sequence[Optional[Dict[str, Any]]],
) -> None:
    """Move any host-staged batch tensors onto the Solver's target device."""
    target_device = getattr(solver, "device", None) or paddle.device.get_device()
    for dicts in (input_dicts, label_dicts, weight_dicts):
        for data_dict in dicts:
            _move_batch_to_device(data_dict, target_device)


def _clone_tensor(value: paddle.Tensor) -> paddle.Tensor:
    """Clone a tensor as a detached leaf while preserving `stop_gradient`.

    Without `detach()`, cloning an input tensor with `stop_gradient=False`
    under `enable_grad()` attaches an `AssignGradNode` back to the warmup
    batch tensor, causing captured backward passes to write into the transient
    warmup batch's gradient buffer.
    """
    cloned = value.detach().clone()
    cloned.stop_gradient = value.stop_gradient
    return cloned


def _clone_cuda_mapping(mapping: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Clone a batch mapping for use as static CUDA Graph storage.

    Tensor and ndarray values are copied with their native copy methods. Other
    values are deep-copied so that later dataloader updates cannot mutate the
    stored batch.

    Args:
        mapping: Batch mapping to clone, or None when the batch has no mapping.

    Returns:
        An independent batch mapping with the same keys, or None.
    """
    # optional mappings do not require static storage
    if mapping is None:
        return None

    # detach static values from dataloader-owned buffers
    return {
        key: (
            _clone_tensor(value)
            if paddle.is_tensor(value)
            else value.copy()
            if isinstance(value, np.ndarray)
            else copy.deepcopy(value)
        )
        for key, value in mapping.items()
    }


def _clear_mapping_grads(
    mappings: Optional[Dict[str, Optional[Dict[str, Any]]]]
) -> None:
    """Release `.grad` buffers on static batch tensors before capture or reset."""
    if mappings is None:
        return
    for mapping in mappings.values():
        if mapping is None:
            continue
        for value in mapping.values():
            if paddle.is_tensor(value) and value.grad is not None:
                value.clear_gradient(False)


def _copy_cuda_mapping(
    static: Optional[Dict[str, Any]], new: Optional[Dict[str, Any]]
) -> None:
    """Copy a new batch into static storage without replacing tensor objects.

    Args:
        static: Existing static batch mapping, or None for an absent mapping.
        new: Newly fetched batch mapping with identical keys and value shapes.

    Raises:
        ValueError: If the keys or any tensor/ndarray shapes differ from those
            used to initialize the static mapping.
    """
    # optional mappings require no copy
    if static is None:
        return

    # keys must remain identical to those used during capture
    if static.keys() != new.keys():
        raise ValueError("CUDA Graph batch keys changed between iterations")

    # copy values in place to preserve tensor addresses used by the graph
    for key, static_value in static.items():
        new_value = new[key]
        if paddle.is_tensor(static_value):
            if static_value.shape != new_value.shape:
                raise ValueError("CUDA Graph requires a fixed batch shape")
            # Blocking on pinned host buffers prevents caller reuse/freeing
            # from racing with async DMA before the stream completes the copy.
            static_value.copy_(
                new_value, blocking=new_value.place.is_cuda_pinned_place()
            )
        elif isinstance(static_value, np.ndarray):
            if static_value.shape != new_value.shape:
                raise ValueError("CUDA Graph requires a fixed batch shape")
            np.copyto(static_value, new_value)
        else:
            static[key] = copy.deepcopy(new_value)


def _mapping_shapes_match(
    static: Optional[Dict[str, Any]], new: Optional[Dict[str, Any]]
) -> bool:
    """Return True if all tensor/ndarray values match the static shapes.

    Key or optional-mapping presence changes raise `ValueError`; only
    tensor/ndarray shape changes return False so the caller can fall back to
    eager execution for a single step (e.g. a shorter `drop_last=False` tail).
    """
    if static is None and new is None:
        return True
    if static is None or new is None or static.keys() != new.keys():
        raise ValueError("CUDA Graph batch keys changed between iterations")

    for key, static_value in static.items():
        if paddle.is_tensor(static_value) or isinstance(static_value, np.ndarray):
            if static_value.shape != new[key].shape:
                return False
    return True


def _iter_solver_parameters(solver: "solver.Solver") -> Iterator[paddle.Tensor]:
    """Yield unique parameters from the model and any equation learnable parameters."""
    seen = set()
    for parameter in solver.model.parameters():
        pid = id(parameter)
        if pid not in seen:
            seen.add(pid)
            yield parameter
    if solver.equation:
        for equation in solver.equation.values():
            for parameter in equation.learnable_parameters:
                pid = id(parameter)
                if pid not in seen:
                    seen.add(pid)
                    yield parameter


def _zero_grads_inplace(solver: "solver.Solver") -> None:
    """Zero every parameter's gradient in place, keeping the gradient buffers alive.

    Used for gradient accumulation under CUDA Graph: the captured backward writes
    into the *same* gradient buffers on every replay with ``+=`` semantics (they
    already exist), so clearing must zero their contents rather than release them
    (``clear_grad`` would set ``param.grad = None`` and break the captured writes).
    Requires the buffers to already exist (a warmup backward has created them).

    ``param.grad`` is a non-stop-gradient leaf Var, so a bare in-place ``fill_`` is
    rejected by autograd; ``detach()`` detaches it from the autograd graph and lets
    ``fill_(0)`` zero the storage in place (cheaper than allocating a fresh zero
    tensor for ``set_value``).
    """
    for parameter in _iter_solver_parameters(solver):
        if parameter.grad is not None:
            parameter.grad.detach().fill_(0.0)


class _CudaGraphStepRunner:
    """Manage warmup, capture, and replay of a Solver-level CUDA Graph.

    The captured graph contains every Constraint's forward computation, loss
    aggregation, and backward propagation. Static batch handles are kept
    separately for each Constraint so replay never changes tensor addresses.
    The optimizer step remains outside the graph.

    Args:
        forward_backward: Callable that performs Constraint forward computation,
            loss aggregation, and backward propagation.
    """

    def __init__(self, forward_backward: Callable, update_freq: int = 1) -> None:
        """Initialize the forward-backward callable and empty graph state.

        Args:
            forward_backward: Callable to invoke for eager warmup and capture.
            update_freq: Gradient-accumulation steps. When > 1, the graph backward
                accumulates into pre-existing zeroed gradient buffers (``+=``
                semantics) and the buffers are zeroed in place after each optimizer
                step, so gradients from all micro-batches survive replay. With the
                default of 1 the graph uses overwrite semantics (grad buffers are
                released before capture).
        """
        self.forward_backward = forward_backward
        self.update_freq = update_freq

        # allocate independent batch buffers for each constraint during warmup
        self.static_inputs: Optional[Dict[str, Optional[Dict[str, Any]]]] = None
        self.static_labels: Optional[Dict[str, Optional[Dict[str, Any]]]] = None
        self.static_weights: Optional[Dict[str, Optional[Dict[str, Any]]]] = None

        # populated during capture and retained for replay and logging
        self.graph: Optional["graphs.CUDAGraph"] = None
        self.losses: Optional[
            Tuple[
                paddle.Tensor,
                Dict[str, paddle.Tensor],
                Optional[paddle.Tensor],
            ]
        ] = None

        # retain capture-time gradient and AMP scale storage for invalidation/sync
        self._gradient_handles: Tuple[
            Tuple[paddle.Tensor, paddle.Tensor, int], ...
        ] = ()
        self._scale_handle: Optional[paddle.Tensor] = None
        self._logged_shape_fallback: bool = False

    @staticmethod
    def _clone_handles(
        solver: "solver.Solver",
        input_dicts: Sequence[Optional[Dict[str, Any]]],
        label_dicts: Sequence[Optional[Dict[str, Any]]],
        weight_dicts: Sequence[Optional[Dict[str, Any]]],
    ) -> Tuple[
        Dict[str, Optional[Dict[str, Any]]],
        Dict[str, Optional[Dict[str, Any]]],
        Dict[str, Optional[Dict[str, Any]]],
    ]:
        """Create static batch handles keyed by Constraint name.

        Args:
            solver: Solver whose Constraint order defines the batch order.
            input_dicts: Input mappings for all Constraints.
            label_dicts: Label mappings for all Constraints.
            weight_dicts: Weight mappings for all Constraints.

        Returns:
            Static input, label, and weight dictionaries keyed by Constraint name.
        """
        # create one static handle for every constraint's batch mapping
        inputs: Dict[str, Optional[Dict[str, Any]]] = {}
        labels: Dict[str, Optional[Dict[str, Any]]] = {}
        weights: Dict[str, Optional[Dict[str, Any]]] = {}

        # preserve the constraint order used by the fetched batch lists
        for i, name in enumerate(solver.constraint):
            inputs[name] = _clone_cuda_mapping(input_dicts[i])
            labels[name] = _clone_cuda_mapping(label_dicts[i])
            weights[name] = _clone_cuda_mapping(weight_dicts[i])

        return inputs, labels, weights

    def _matches_static_shapes(
        self,
        input_dicts: Sequence[Optional[Dict[str, Any]]],
        label_dicts: Sequence[Optional[Dict[str, Any]]],
        weight_dicts: Sequence[Optional[Dict[str, Any]]],
    ) -> bool:
        """Check whether every Constraint batch matches the initial static shapes."""
        assert self.static_inputs is not None
        assert self.static_labels is not None
        assert self.static_weights is not None
        return all(
            _mapping_shapes_match(self.static_inputs[name], input_dicts[i])
            and _mapping_shapes_match(self.static_labels[name], label_dicts[i])
            and _mapping_shapes_match(self.static_weights[name], weight_dicts[i])
            for i, name in enumerate(self.static_inputs)
        )

    def _run_eager_fallback(
        self,
        solver: "solver.Solver",
        expr_dicts: Sequence[Dict[str, Callable]],
        input_dicts: Sequence[Optional[Dict[str, Any]]],
        label_dicts: Sequence[Optional[Dict[str, Any]]],
        weight_dicts: Sequence[Optional[Dict[str, Any]]],
        timer: _StepTimer,
    ) -> Tuple[paddle.Tensor, Dict[str, paddle.Tensor], Optional[paddle.Tensor]]:
        """Execute a single step eagerly while keeping the captured graph valid."""
        if self.update_freq == 1:
            # Zero in place so eager backward writes into the captured gradient
            # buffers without reallocating them.
            _zero_grads_inplace(solver)
            saved_grads = []
        else:
            saved_grads = [
                (parameter, parameter.grad)
                for parameter in _iter_solver_parameters(solver)
                if parameter.grad is not None
            ]

        _move_batches_to_device(solver, input_dicts, label_dicts, weight_dicts)
        losses = self.forward_backward(
            solver,
            expr_dicts,
            input_dicts,
            label_dicts,
            weight_dicts,
            timer,
            retain_graph=False,
        )

        # Under `to_static`, compiling a new tail shape once runs `_set_grad_type`,
        # which replaces `parameter.grad` storage before backward. Restore any
        # accumulated gradients for `update_freq > 1`, and invalidate the captured
        # graph if gradient buffer addresses changed.
        for parameter, saved_grad in saved_grads:
            if parameter.grad is None:
                parameter.grad = saved_grad.detach()
            elif not parameter.grad._is_shared_underline_tensor_with(saved_grad):
                parameter.grad.detach().add_(saved_grad.detach())

        if self.graph is not None and not self.gradient_handles_valid():
            self.invalidate()

        return losses

    def _copy_handles(
        self,
        input_dicts: Sequence[Optional[Dict[str, Any]]],
        label_dicts: Sequence[Optional[Dict[str, Any]]],
        weight_dicts: Sequence[Optional[Dict[str, Any]]],
    ) -> None:
        """Update every Constraint's static handles from a newly fetched batch.

        Args:
            input_dicts: Input mappings for all Constraints.
            label_dicts: Label mappings for all Constraints.
            weight_dicts: Weight mappings for all Constraints.
        """
        # static handles are initialized by the first warmup call
        assert self.static_inputs is not None
        assert self.static_labels is not None
        assert self.static_weights is not None

        # update values without replacing the captured tensor objects
        for i, name in enumerate(self.static_inputs):
            _copy_cuda_mapping(self.static_inputs[name], input_dicts[i])
            _copy_cuda_mapping(self.static_labels[name], label_dicts[i])
            _copy_cuda_mapping(self.static_weights[name], weight_dicts[i])

    def gradient_handles_valid(self) -> bool:
        """Check whether parameters retain the gradient storage used at capture."""
        for parameter, gradient, data_ptr in self._gradient_handles:
            current = parameter.grad

            # Python wrappers may differ, so compare storage identity and address
            if (
                current is None
                or current.data_ptr() != data_ptr
                or not current._is_shared_underline_tensor_with(gradient)
            ):
                return False

        return True

    @staticmethod
    def _active_scale(solver: "solver.Solver") -> Optional[paddle.Tensor]:
        """Return the active GradScaler scale tensor when AMP scaling is enabled."""
        if not getattr(solver, "use_amp", False):
            return None
        scaler = getattr(solver, "scaler", None)
        if scaler is None or not scaler.is_enable():
            return None
        return getattr(scaler, "_scale", None)

    def _sync_scale_handle(self, solver: "solver.Solver") -> None:
        """Keep the captured AMP scale buffer synced across out-of-place updates.

        Paddle's `GradScaler._update()` replaces `scaler._scale` with a new GPU
        tensor on every dynamic scale growth or overflow backoff. Copying the
        new value back into the captured scale tensor and rebinding
        `scaler._scale` keeps captured forward/backward aligned with outside
        `scaler.minimize()` without recapturing the graph.
        """
        current_scale = self._active_scale(solver)
        if self._scale_handle is None and current_scale is None:
            return
        if self._scale_handle is None or current_scale is None:
            self.invalidate()
            return
        if (
            current_scale is self._scale_handle
            or current_scale._is_shared_underline_tensor_with(self._scale_handle)
        ):
            return

        self._scale_handle.copy_(current_scale, blocking=False)
        solver.scaler._scale = self._scale_handle

    def invalidate(self) -> None:
        """Discard captured outputs and graph while retaining static batch buffers."""
        # release graph-owned outputs, static input grads, and gradient refs first
        _clear_mapping_grads(self.static_inputs)
        self.losses = None
        self._gradient_handles = ()
        self._scale_handle = None
        self.graph = None

    def run(
        self,
        solver: "solver.Solver",
        expr_dicts: Sequence[Dict[str, Callable]],
        input_dicts: Sequence[Optional[Dict[str, Any]]],
        label_dicts: Sequence[Optional[Dict[str, Any]]],
        weight_dicts: Sequence[Optional[Dict[str, Any]]],
        timer: _StepTimer,
        copy_inputs: bool = True,
        force_eager: bool = False,
    ) -> Tuple[paddle.Tensor, Dict[str, paddle.Tensor], Optional[paddle.Tensor]]:
        """Warm up, capture, or replay the Solver's forward-backward graph.

        The first call performs an eager warmup and initializes static handles.
        The first subsequent matching-shape call with `force_eager=False`
        captures the graph and immediately replays it so its outputs and
        gradients are valid for the subsequent optimizer step. Later matching
        calls copy new batch values into static handles (when `copy_inputs` is
        True) and replay.

        Args:
            solver: Solver owning the model, Constraints, and loss aggregator.
            expr_dicts: Output expression mappings for all Constraints.
            input_dicts: Input mappings for all Constraints.
            label_dicts: Label mappings for all Constraints.
            weight_dicts: Weight mappings for all Constraints.
            timer: Timer used to instrument the captured computation stages.
            copy_inputs: Whether to copy `input_dicts`, `label_dicts`, and
                `weight_dicts` into static buffers before capture or replay.
                Pass False on repeated inner calls over the same batch (e.g.
                L-BFGS line search) after the batch has been staged once.
            force_eager: Whether to run this step eagerly without capturing or
                replaying the graph (e.g. NTK/GradNorm weight-update steps).

        Returns:
            Aggregated total loss, detached losses keyed by Constraint name, and
            the optional AMP-scaled total loss tensor (None when AMP is disabled).
        """
        # warmup eagerly and allocate static batch storage on the first call
        if self.static_inputs is None:
            _move_batches_to_device(solver, input_dicts, label_dicts, weight_dicts)
            (
                self.static_inputs,
                self.static_labels,
                self.static_weights,
            ) = self._clone_handles(solver, input_dicts, label_dicts, weight_dicts)

            # Drop stale gradients (e.g. from a prior CUDA Graph stage on the
            # same model) so eager warmup backward does not accumulate onto them.
            solver.optimizer.clear_grad(set_to_zero=False)

            # Release warmup autograd buffers immediately so Step 2 capture does
            # not overlap with Step 1 activations in memory.
            total_loss, losses_constraint, total_loss_scaled = self.forward_backward(
                solver,
                expr_dicts,
                input_dicts,
                label_dicts,
                weight_dicts,
                timer,
                retain_graph=False,
            )
            return (
                total_loss.detach(),
                losses_constraint,
                total_loss_scaled.detach() if total_loss_scaled is not None else None,
            )

        # Fall back to eager for a single step when batch shapes change (e.g. a
        # shorter `drop_last=False` tail batch) or when the caller requests it
        # (e.g. NTK/GradNorm weight-update steps). Checked before `copy_inputs`
        # and capture so multi-call L-BFGS closures never replay stale buffers
        # and weight-update Python control flow is never baked into the graph.
        shape_mismatch = not self._matches_static_shapes(
            input_dicts, label_dicts, weight_dicts
        )
        if shape_mismatch and not self._logged_shape_fallback:
            self._logged_shape_fallback = True
            logger.warning(
                "Batch shape changed from the initial CUDA Graph batch shape; "
                "falling back to eager execution for mismatched steps."
            )
        if shape_mismatch or force_eager:
            return self._run_eager_fallback(
                solver,
                expr_dicts,
                input_dicts,
                label_dicts,
                weight_dicts,
                timer,
            )

        if self.graph is not None:
            self._sync_scale_handle(solver)

        # capture a new graph after warmup or invalidation
        if self.graph is None:
            # With gradient accumulation (update_freq>1), capture must see existing
            # `.grad` buffers so Paddle records `+=` instead of overwrite (`=`). If
            # invalidation released them, run one eager step to materialize them
            # before copying into static buffers.
            solver_params = list(_iter_solver_parameters(solver))
            if (
                self.update_freq > 1
                and any(not p.stop_gradient for p in solver_params)
                and all(p.grad is None for p in solver_params)
            ):
                _move_batches_to_device(solver, input_dicts, label_dicts, weight_dicts)
                (
                    total_loss,
                    losses_constraint,
                    total_loss_scaled,
                ) = self.forward_backward(
                    solver,
                    expr_dicts,
                    input_dicts,
                    label_dicts,
                    weight_dicts,
                    timer,
                    retain_graph=False,
                )
                return (
                    total_loss.detach(),
                    losses_constraint,
                    (
                        total_loss_scaled.detach()
                        if total_loss_scaled is not None
                        else None
                    ),
                )

            if copy_inputs:
                self._copy_handles(input_dicts, label_dicts, weight_dicts)

            from paddle.device.cuda import graphs

            _clear_mapping_grads(self.static_inputs)
            device = getattr(solver, "device", None)
            place = device if isinstance(device, paddle.CUDAPlace) else None
            # PIR `to_static` runs backward in multi-thread mode; `thread_local`
            # would skip the graph pool on worker threads and cause FastGC to
            # free captured intermediate addresses back to the main allocator.
            mode = "relaxed" if getattr(solver, "to_static", False) else "thread_local"
            self.graph = graphs.CUDAGraph(place=place, mode=mode, keep_graph=True)

            # Prepare gradient buffers before capture. With gradient accumulation
            # (update_freq>1) keep existing `.grad` buffers intact (they hold zero
            # from the last step or earlier micro-batch grads) so capture records
            # `+=`. Otherwise release them so capture records overwrite semantics.
            if self.update_freq == 1:
                solver.optimizer.clear_grad(set_to_zero=False)
            started = time.perf_counter()

            # Return warmup allocations to CUDA before CUDAGraphAllocator opens
            # its private pool, preventing a 2x peak memory spike at capture.
            gc.collect()
            paddle.device.cuda.empty_cache()

            # capture forward computation, loss aggregation, and backward
            self.graph.capture_begin()
            assert self.static_labels is not None
            assert self.static_weights is not None
            self.losses = self.forward_backward(
                solver,
                expr_dicts,
                list(self.static_inputs.values()),
                list(self.static_labels.values()),
                list(self.static_weights.values()),
                timer,
                retain_graph=True,
            )
            self.graph.capture_end()

            # replay once so current outputs and gradients are ready for the optimizer
            self.graph.replay()

            # retain gradient storage identities and addresses for invalidation checks
            self._gradient_handles = tuple(
                (parameter, parameter.grad, parameter.grad.data_ptr())
                for parameter in solver_params
                if parameter.grad is not None
            )
            self._scale_handle = self._active_scale(solver)
            os.environ["CUDA_GRAPH_CAPTURE_SECONDS"] = str(
                time.perf_counter() - started
            )
            return self.losses

        # replay with the values already staged in static buffers
        if copy_inputs:
            self._copy_handles(input_dicts, label_dicts, weight_dicts)
        self.graph.replay()
        assert self.losses is not None

        return self.losses
