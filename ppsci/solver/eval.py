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

import time
from typing import TYPE_CHECKING
from typing import Dict
from typing import Optional
from typing import Tuple
from typing import Union

import numpy as np
import paddle
from paddle import io

from ppsci.data.dataset import IterableNamedArrayDataset
from ppsci.solver import printer
from ppsci.solver.train import _compute_batch_size
from ppsci.utils import misc

if TYPE_CHECKING:
    from pgl.utils import data as pgl_data

    from ppsci import solver


def _get_dataset_length(
    data_loader: Union["io.DataLoader", "pgl_data.Dataloader", "io.IterableDataset"]
) -> int:
    """Get full dataset length of given dataloader.

    Args:
        data_loader (Union[io.DataLoader, pgl_data.Dataloader, io.IterableDataset]):
            Given dataloader.

    Returns:
        int: Length of full dataset.
    """
    if isinstance(data_loader, io.DataLoader):
        num_samples = len(data_loader.dataset)
    elif isinstance(data_loader, io.IterableDataset):
        num_samples = data_loader.num_samples
    elif str(type(data_loader)) == "<class 'pgl.utils.data.dataloader.Dataloader'>":
        num_samples = len(data_loader.dataset)
    else:
        raise NotImplementedError(
            f"Can not fetch the length of given dataset({type(data_loader)})."
        )

    return num_samples


def _gather_eval_value(value, world_size: int):
    detached = value.detach() if hasattr(value, "detach") else value
    if world_size == 1:
        return detached
    return misc.all_gather(detached)


def _unpermute_interleaved_rank_order(
    tensor: paddle.Tensor, world_size: int
) -> paddle.Tensor:
    """Invert `[rank::world_size]` sharding used by `IterableNamedArrayDataset`."""
    total = len(tensor)
    indices = np.arange(total, dtype="int64")
    perm = np.concatenate(
        [indices[rank::world_size] for rank in range(world_size)],
        axis=0,
    )
    perm_inv = np.empty_like(perm)
    perm_inv[perm] = indices
    return tensor[paddle.to_tensor(perm_inv)]


def _eval_by_dataset(
    solver: "solver.Solver", epoch_id: Optional[int], log_freq: int
) -> Tuple[float, Dict[str, Dict[str, float]]]:
    """Evaluate with computing metric on total samples(default process).

    NOTE: This is the default evaluation method as general for most cases, but may not
    memory-efficiency for large dataset or large output.

    Args:
        solver (solver.Solver): Main Solver.
        epoch_id (Optional[int]): Epoch id.
        log_freq (int): Log evaluation information every `log_freq` steps.

    Returns:
        Tuple[float, Dict[str, Dict[str, float]]]: Target metric and all metric dicts
            computed during evaluation.
    """
    target_metric: Optional[float] = None
    metric_dict_group: Dict[str, Dict[str, float]] = {}
    for _, _validator in solver.validator.items():
        all_output = misc.Prettydefaultdict(list)
        all_label = misc.Prettydefaultdict(list)
        num_samples = _get_dataset_length(_validator.data_loader)

        loss_dict = misc.Prettydefaultdict(float)
        reader_tic = time.perf_counter()
        batch_tic = time.perf_counter()
        for iter_id, batch in enumerate(_validator.data_loader, start=1):
            input_dict, label_dict, weight_dict = batch
            reader_cost = time.perf_counter() - reader_tic

            for v in input_dict.values():
                if hasattr(v, "stop_gradient") and (
                    not paddle.is_tensor(v)
                    or paddle.is_floating_point(v)
                    or paddle.is_complex(v)
                ):
                    v.stop_gradient = False

            # forward
            with solver.autocast_context_manager(
                solver.use_amp, solver.amp_level
            ), solver.no_grad_context_manager(solver.eval_with_no_grad):
                output_dict, validator_loss = solver.forward_helper.eval_forward(
                    _validator.output_expr,
                    input_dict,
                    solver.model,
                    _validator,
                    label_dict,
                    weight_dict,
                )

            if len(validator_loss) > 0:
                loss_dict[f"{_validator.name}/loss"] = float(
                    sum(list(validator_loss.values()))
                )

            for key, output in output_dict.items():
                all_output[key].append(_gather_eval_value(output, solver.world_size))

            for key, label in label_dict.items():
                all_label[key].append(_gather_eval_value(label, solver.world_size))

            batch_cost = time.perf_counter() - batch_tic
            solver.eval_time_info["reader_cost"].update(reader_cost)
            solver.eval_time_info["batch_cost"].update(batch_cost)
            batch_size = _compute_batch_size(input_dict)
            printer.update_eval_loss(solver, loss_dict, batch_size)
            if (
                iter_id == 1
                or iter_id % log_freq == 0
                or iter_id == len(_validator.data_loader)
            ):
                printer.log_eval_info(
                    solver,
                    batch_size,
                    epoch_id,
                    len(_validator.data_loader),
                    iter_id,
                )

            reader_tic = time.perf_counter()
            batch_tic = time.perf_counter()

        # concatenate all data and discard padded sample(s)
        is_interleaved_iterable = solver.world_size > 1 and isinstance(
            _validator.data_loader, IterableNamedArrayDataset
        )
        for data_dict in (all_output, all_label):
            for key in data_dict:
                if paddle.is_tensor(data_dict[key][0]):
                    data_dict[key] = paddle.concat(data_dict[key])
                    if is_interleaved_iterable:
                        data_dict[key] = _unpermute_interleaved_rank_order(
                            data_dict[key], solver.world_size
                        )
                if len(data_dict[key]) > num_samples:
                    data_dict[key] = data_dict[key][:num_samples]

        if _validator.metric:
            for metric_name, metric_func in _validator.metric.items():
                # NOTE: compute metric with entire output and label
                metric_dict = metric_func(all_output, all_label)
                reduced_dict = {k: float(v) for k, v in metric_dict.items()}
                metric_dict_group[metric_name] = reduced_dict
                if target_metric is None and reduced_dict:
                    target_metric = next(iter(reduced_dict.values()))
                for var_name, metric_value in metric_dict.items():
                    metric_str = f"{_validator.name}/{metric_name}.{var_name}"
                    if metric_str not in solver.eval_output_info:
                        solver.eval_output_info[metric_str] = misc.AverageMeter(
                            metric_str, ".4e"
                        )
                    solver.eval_output_info[metric_str].update(
                        float(metric_value), num_samples
                    )

    return (
        float("inf") if target_metric is None else target_metric,
        metric_dict_group,
    )


def _eval_by_batch(
    solver: "solver.Solver", epoch_id: Optional[int], log_freq: int
) -> Tuple[float, Dict[str, Dict[str, float]]]:
    """Evaluate with computing metric by batch, which is memory-efficient.

    NOTE: This is a evaluation function for large dataset or large output, as is more
    memory-efficiency than evaluating by dataset, but less general because some metric
    is not independent among samples, e.g. L2 relative error.

    Args:
        solver (solver.Solver): Main Solver.
        epoch_id (Optional[int]): Epoch id.
        log_freq (int): Log evaluation information every `log_freq` steps.

    Returns:
        Tuple[float, Dict[str, Dict[str, float]]]: Target metric and all metric dicts
            computed during evaluation.
    """
    target_metric: Optional[float] = None
    metric_dict_group: Dict[str, Dict[str, float]] = {}
    for _, _validator in solver.validator.items():
        num_samples = _get_dataset_length(_validator.data_loader)

        loss_dict = misc.Prettydefaultdict(float)
        validator_metrics: Dict[str, Dict[str, list]] = {}
        reader_tic = time.perf_counter()
        batch_tic = time.perf_counter()
        for iter_id, batch in enumerate(_validator.data_loader, start=1):
            input_dict, label_dict, weight_dict = batch
            reader_cost = time.perf_counter() - reader_tic

            batch_size = _compute_batch_size(input_dict)
            for v in input_dict.values():
                if hasattr(v, "stop_gradient") and (
                    not paddle.is_tensor(v)
                    or paddle.is_floating_point(v)
                    or paddle.is_complex(v)
                ):
                    v.stop_gradient = False

            # forward
            with solver.autocast_context_manager(
                solver.use_amp, solver.amp_level
            ), solver.no_grad_context_manager(solver.eval_with_no_grad):
                output_dict, validator_loss = solver.forward_helper.eval_forward(
                    _validator.output_expr,
                    input_dict,
                    solver.model,
                    _validator,
                    label_dict,
                    weight_dict,
                )

            if len(validator_loss) > 0:
                loss_dict[f"{_validator.name}/loss"] = float(
                    sum(list(validator_loss.values()))
                )

            # collect batch metric
            if _validator.metric:
                for metric_name, metric_func in _validator.metric.items():
                    metric_bucket = validator_metrics.setdefault(metric_name, {})
                    metric_dict = metric_func(output_dict, label_dict)
                    for var_name, metric_value in metric_dict.items():
                        metric_bucket.setdefault(var_name, []).append(
                            _gather_eval_value(metric_value, solver.world_size)
                        )

            batch_cost = time.perf_counter() - batch_tic
            solver.eval_time_info["reader_cost"].update(reader_cost)
            solver.eval_time_info["batch_cost"].update(batch_cost)
            printer.update_eval_loss(solver, loss_dict, batch_size)
            if (
                iter_id == 1
                or iter_id % log_freq == 0
                or iter_id == len(_validator.data_loader)
            ):
                printer.log_eval_info(
                    solver,
                    batch_size,
                    epoch_id,
                    len(_validator.data_loader),
                    iter_id,
                )

            reader_tic = time.perf_counter()
            batch_tic = time.perf_counter()

        # concatenate all metric and discard metric of padded sample(s)
        for metric_name, metric_dict in validator_metrics.items():
            reduced_dict: Dict[str, float] = {}
            for var_name, metric_value in metric_dict.items():
                # NOTE: concat single metric(scalar) list into metric vector
                metric_value = paddle.concat(metric_value)[:num_samples]
                # NOTE: compute metric via averaging metric over all samples,
                # this might be not general for certain evaluation case
                metric_value = float(metric_value.mean())
                reduced_dict[var_name] = metric_value
                metric_str = f"{_validator.name}/{metric_name}.{var_name}"
                if metric_str not in solver.eval_output_info:
                    solver.eval_output_info[metric_str] = misc.AverageMeter(
                        metric_str, ".4e"
                    )
                solver.eval_output_info[metric_str].update(metric_value, num_samples)
            metric_dict_group[metric_name] = reduced_dict
            if target_metric is None and reduced_dict:
                target_metric = next(iter(reduced_dict.values()))

    return (
        float("inf") if target_metric is None else target_metric,
        metric_dict_group,
    )


def eval_func(
    solver: "solver.Solver", epoch_id: Optional[int], log_freq: int
) -> Tuple[float, Dict[str, Dict[str, float]]]:
    """Evaluation function.

    Args:
        solver (solver.Solver): Main Solver.
        epoch_id (Optional[int]): Epoch id.
        log_freq (int): Log evaluation information every `log_freq` steps.

    Returns:
        Tuple[float, Dict[str, Dict[str, float]]]: Target metric and all metric dicts
            computed during evaluation.
    """
    if solver.compute_metric_by_batch:
        return _eval_by_batch(solver, epoch_id, log_freq)
    return _eval_by_dataset(solver, epoch_id, log_freq)
