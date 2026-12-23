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
import os
import time
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
from typing import Dict
from typing import Optional
from typing import Sequence
from typing import Tuple
from typing import Union

import numpy as np
import paddle

if TYPE_CHECKING:
    from paddle.device.cuda import graphs

    from ppsci import solver
    from ppsci.solver.train import _StepTimer


def _move_batch_to_device(data_dict: Optional[Dict[str, Any]], device: Any) -> None:
    """Move every tensor of a batch data_dict onto the given device in place.

    CUDA Graph capture cannot overlap with the asynchronous GPU prefetch that a
    GPU-placed DataLoader runs on its own stream and thread, so such a DataLoader
    should be built with a CPU `places` in its `dataloader_cfg`. Batches are then
    transferred here, outside of any capture region.

    Args:
        data_dict: Batch data_dict to transfer in place, or None when absent.
        device: Target device, e.g. the Solver's `self.device` place object.
    """
    # optional data_dicts carry no tensors
    if data_dict is None:
        return

    # only host-resident tensors need a transfer; already-placed ones are kept
    for key, value in data_dict.items():
        if paddle.is_tensor(value) and value.place.is_cpu_place():
            data_dict[key] = value.to(device=device)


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
            value.clone()
            if paddle.is_tensor(value)
            else value.copy()
            if isinstance(value, np.ndarray)
            else copy.deepcopy(value)
        )
        for key, value in mapping.items()
    }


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
            static_value.copy_(new_value, blocking=False)
        elif isinstance(static_value, np.ndarray):
            if static_value.shape != new_value.shape:
                raise ValueError("CUDA Graph requires a fixed batch shape")
            np.copyto(static_value, new_value)
        else:
            static[key] = copy.deepcopy(new_value)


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
    for parameter in solver.model.parameters():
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

    def __init__(
        self, forward_backward: Callable, update_freq: int = 1
    ) -> None:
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
                Dict[str, Union[paddle.Tensor, float]],
                Optional[paddle.Tensor],
            ]
        ] = None

        # retain capture-time gradient storage for invalidation checks
        self._gradient_handles: Tuple[
            Tuple[paddle.Tensor, paddle.Tensor, int], ...
        ] = ()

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

    def invalidate(self) -> None:
        """Discard captured outputs and graph while retaining static batch buffers."""
        # release graph-owned outputs and gradient references before the graph
        self.losses = None
        self._gradient_handles = ()
        self.graph = None

    def run(
        self,
        solver: "solver.Solver",
        expr_dicts: Sequence[Dict[str, Callable]],
        input_dicts: Sequence[Optional[Dict[str, Any]]],
        label_dicts: Sequence[Optional[Dict[str, Any]]],
        weight_dicts: Sequence[Optional[Dict[str, Any]]],
        timer: _StepTimer,
    ) -> Tuple[
        paddle.Tensor, Dict[str, Union[paddle.Tensor, float]], Optional[paddle.Tensor]
    ]:
        """Warm up, capture, or replay the Solver's forward-backward graph.

        The first call performs an eager warmup and initializes static handles.
        The second call captures the graph and immediately replays it so its
        outputs and gradients are valid for the subsequent optimizer step.
        Later calls copy new batch values into static handles and replay.

        Args:
            solver: Solver owning the model, Constraints, and loss aggregator.
            expr_dicts: Output expression mappings for all Constraints.
            input_dicts: Input mappings for all Constraints.
            label_dicts: Label mappings for all Constraints.
            weight_dicts: Weight mappings for all Constraints.
            timer: Timer used to instrument the captured computation stages.

        Returns:
            Aggregated total loss, detached losses keyed by Constraint name, and
            the optional AMP-scaled total loss. The last item is None because
            CUDA Graph capture currently requires AMP to be disabled.
        """
        # warmup eagerly and allocate static batch storage on the first call
        if self.static_inputs is None:
            (
                self.static_inputs,
                self.static_labels,
                self.static_weights,
            ) = self._clone_handles(solver, input_dicts, label_dicts, weight_dicts)

            # use the same retained-graph behavior required during capture
            return self.forward_backward(
                solver,
                expr_dicts,
                input_dicts,
                label_dicts,
                weight_dicts,
                timer,
                retain_graph=True,
            )

        # capture a new graph after warmup or invalidation
        if self.graph is None:
            from paddle.device.cuda import graphs

            # copy the current batch into stable input buffers
            self._copy_handles(input_dicts, label_dicts, weight_dicts)
            self.graph = graphs.CUDAGraph(keep_graph=True)

            # Prepare gradient buffers before capture. With gradient accumulation
            # (update_freq>1) the graph backward must accumulate into pre-existing
            # buffers (``+=`` semantics), so the warmup already created them; zero
            # them *in place* to keep the buffers alive. Otherwise (update_freq==1)
            # release them so the graph uses overwrite semantics.
            if self.update_freq > 1:
                _zero_grads_inplace(solver)
            else:
                solver.optimizer.clear_grad(set_to_zero=False)
            started = time.perf_counter()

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
                for parameter in solver.model.parameters()
                if parameter.grad is not None
            )
            os.environ["CUDA_GRAPH_CAPTURE_SECONDS"] = str(
                time.perf_counter() - started
            )
            return self.losses

        # replay with newly fetched values in the same static buffers
        self._copy_handles(input_dicts, label_dicts, weight_dicts)
        self.graph.replay()
        assert self.losses is not None

        return self.losses
