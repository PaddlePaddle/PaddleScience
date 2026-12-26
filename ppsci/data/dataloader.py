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
import os.path as osp
import random
from typing import TYPE_CHECKING
from typing import Any
from typing import Dict
from typing import Iterator
from typing import Optional
from typing import Union

import numpy as np
import paddle
import paddle.distributed as dist
from paddle import io

from ppsci.data import stateful
from ppsci.utils import logger
from ppsci.utils import misc

if TYPE_CHECKING:
    from ppsci import constraint

_STATE_VERSION = 2

# Global RNG state saved by `restore_data_state`. It is applied when the first
# training loader starts, after any setup draws between checkpoint load and
# the first batch.
_pending_rng_state: Optional[Dict[str, Any]] = None


def _capture_rng_state() -> Dict[str, Any]:
    """Capture global NumPy and Python RNG state as serializable values."""
    return {
        "numpy": stateful.capture_numpy_rng_state(np.random),
        "python": random.getstate(),
    }


def _restore_rng_state(saved: Dict[str, Any]) -> None:
    if "numpy" in saved:
        stateful.restore_numpy_rng_state(np.random, saved["numpy"])
    if "python" in saved:
        random.setstate(tuple(saved["python"]))


def _consume_pending_rng_state() -> None:
    global _pending_rng_state
    if _pending_rng_state is not None:
        saved, _pending_rng_state = _pending_rng_state, None
        _restore_rng_state(saved)


def _iter_samplers(loader) -> Iterator[Any]:
    """Yield the loader's batch sampler and its nested samplers."""
    sampler = getattr(loader, "batch_sampler", None)
    seen = set()
    while sampler is not None and id(sampler) not in seen:
        yield sampler
        seen.add(id(sampler))
        sampler = getattr(sampler, "sampler", None)


def _find_stateful_sampler(loader) -> Optional[Any]:
    for sampler in _iter_samplers(loader):
        if isinstance(sampler, stateful.Stateful):
            return sampler
    return None


def _is_shuffled_sampler(loader) -> bool:
    return any(getattr(sampler, "shuffle", False) for sampler in _iter_samplers(loader))


def _capture_sampler_state(loader) -> Optional[Dict[str, Any]]:
    sampler = _find_stateful_sampler(loader)
    return None if sampler is None else copy.deepcopy(sampler.state_dict())


def _capture_dataset_state(dataset) -> Optional[Dict[str, Any]]:
    if isinstance(dataset, stateful.Stateful):
        return copy.deepcopy(dataset.state_dict())
    return None


class _SkipBatches:
    """Batch sampler that hides the first `skip` batches of another sampler."""

    def __init__(self, batch_sampler, skip: int):
        self._batch_sampler = batch_sampler
        self._skip = skip

    def __getattr__(self, name: str):
        return getattr(self._batch_sampler, name)

    def __iter__(self):
        for index, batch in enumerate(self._batch_sampler):
            if index >= self._skip:
                yield batch

    def __len__(self):
        return max(0, len(self._batch_sampler) - self._skip)


class InfiniteLoaderWrapper:
    """Re-iterate a finite loader forever and track its resumable position.

    Restarting an exhausted Paddle ``DataLoader`` naively is not safe in a
    distributed run: every rank tears down and rebuilds its reader thread on
    its own schedule, and the resulting cross-rank skew in reader teardown can
    abort the process inside Paddle's allocator (see PaddleScience PR #1251).
    This wrapper releases the exhausted iterator and builds the next one
    inside a barrier, so no rank starts a fresh reader while another is still
    releasing the old one.

    On the distributed path an explicit ``gc.collect()`` runs between the two
    barriers. It is skipped in single-device training.

    ``state_dict`` saves the pass position and the stateful sampler state
    captured at the pass start. For iterable datasets it also saves the
    dataset and iterator state when they implement ``state_dict`` and
    ``load_state_dict``. ``load_state_dict`` restores these states and skips
    already read batches when the next iterator starts.

    NOTE: for map-style datasets, skipped batches are not fetched. Randomness
    inside skipped `Dataset.__getitem__` or a transform is therefore not
    replayed. An iterable dataset can implement ``state_dict`` and
    ``load_state_dict`` to restore its own state.

    NOTE: forked workers inherit glog's native SIGTERM handler, which can
    deadlock inside malloc if a SIGTERM arrives while the child is allocating.
    See `ppsci.utils.sigterm_guard` for the guard that resets it.

    Args:
        dataloader (Union[io.DataLoader, io.IterableDataset]): A finite and
            iterable loader or iterable dataset to be wrapped.

    Examples:
        >>> import ppsci
        >>> loader = ppsci.data.build_dataloader(dataset, dataloader_cfg)
        >>> loader = ppsci.data.dataloader.InfiniteLoaderWrapper(loader)
        >>> for input_dict, label_dict, weight_dict in loader:
        ...     ...
    """

    def __init__(self, dataloader: Union[io.DataLoader, io.IterableDataset]):
        self.dataloader = dataloader
        # Expose `.dataset` so wrapping does not hide the underlying dataset.
        if isinstance(dataloader, io.DataLoader):
            self.dataset = dataloader.dataset
        elif isinstance(dataloader, io.IterableDataset):
            self.dataset = dataloader
        elif hasattr(dataloader, "__iter__"):
            # e.g. the PGL dataloader, which is not a `paddle.io.DataLoader`
            self.dataset = getattr(dataloader, "dataset", dataloader)
        else:
            raise TypeError(
                f"dataloader should be io.DataLoader or io.IterableDataset, but got {type(dataloader)}"
            )

        self._pass_step = 0
        self._pass_sampler_state: Optional[Dict[str, Any]] = None
        self._pending_position: Optional[Dict[str, Any]] = None
        self._pending_iter_state: Optional[Dict[str, Any]] = None
        self._resumed_iter = None
        self._active_iter = None

    @property
    def _has_passes(self) -> bool:
        """Whether the loader reads finite passes of a map-style dataset."""
        return isinstance(self.dataloader, io.DataLoader) and not isinstance(
            self.dataset, io.IterableDataset
        )

    def _make_iter(self):
        """Create the next pass iterator, or reuse a restored one."""
        if self._resumed_iter is not None:
            data_iter, self._resumed_iter = self._resumed_iter, None
            return data_iter
        self._pass_step = 0
        # `state_dict` only reads `_pass_sampler_state` mid-pass (0 < pass_step < len);
        # single-batch passes always normalize to pass_step == 0 and query the live sampler.
        self._pass_sampler_state = (
            _capture_sampler_state(self.dataloader)
            if self._has_passes and len(self.dataloader) > 1
            else None
        )
        data_iter = iter(self.dataloader)
        if not self._has_passes:
            self._active_iter = data_iter
            if self._pending_iter_state is not None:
                if isinstance(data_iter, stateful.Stateful):
                    data_iter.load_state_dict(self._pending_iter_state)
                else:
                    logger.warning(
                        f"Ignore iterator state for {type(data_iter).__name__}: "
                        "the iterator is not stateful."
                    )
                self._pending_iter_state = None
        return data_iter

    def __iter__(self):
        _consume_pending_rng_state()
        position, self._pending_position = self._pending_position, None
        if position is not None:
            self._apply_position(position)
        _exhausted = object()
        data_iter = self._make_iter()
        while True:
            # Use a sentinel instead of restarting inside `except StopIteration`:
            # an active StopIteration traceback pins `data_iter.__next__`'s frame
            # (`self`) and blocks releasing `data_iter` inside `Synchronized`.
            batch = next(data_iter, _exhausted)
            if batch is _exhausted:
                # Evaluated here, not in __init__: constraints (and thus this
                # loader) are built before `Solver.__init__` calls `fleet.init`.
                distributed = dist.is_initialized() and dist.get_world_size() > 1
                with misc.Synchronized(distributed):
                    del data_iter
                    self._active_iter = None
                    if distributed:
                        gc.collect()
                    data_iter = self._make_iter()
                batch = next(data_iter, _exhausted)
                if batch is _exhausted:
                    raise RuntimeError(
                        "InfiniteLoaderWrapper: the wrapped loader yielded no batch, "
                        "is the dataset empty?"
                    )
            self._pass_step += 1
            yield batch

    def state_dict(self) -> Dict[str, Any]:
        """Return the position of the next batch to read."""
        if self._has_passes:
            pass_step = self._pass_step
            if pass_step >= len(self.dataloader):
                pass_step = 0
            sampler_state = (
                _capture_sampler_state(self.dataloader)
                if pass_step == 0
                else copy.deepcopy(self._pass_sampler_state)
            )
            return {"pass_step": pass_step, "sampler": sampler_state}

        state_dict: Dict[str, Any] = {}
        dataset_state = _capture_dataset_state(self.dataset)
        if dataset_state is not None:
            state_dict["dataset"] = dataset_state
        if self._active_iter is not None and isinstance(
            self._active_iter, stateful.Stateful
        ):
            state_dict["iterator"] = copy.deepcopy(self._active_iter.state_dict())
        return state_dict

    def load_state_dict(self, position: Dict[str, Any]) -> None:
        """Restore sampler/dataset state and resume at `position`."""
        if not isinstance(position, dict):
            logger.warning(
                f"Ignore invalid data state for {type(self.dataloader).__name__}."
            )
            return

        if not self._has_passes:
            dataset_state = position.get("dataset")
            if dataset_state is not None:
                if isinstance(self.dataset, stateful.Stateful):
                    self.dataset.load_state_dict(copy.deepcopy(dataset_state))
                else:
                    logger.warning(
                        f"Ignore dataset state for {type(self.dataset).__name__}: "
                        "the dataset is not stateful."
                    )
            self._pending_iter_state = copy.deepcopy(position.get("iterator"))
            return

        sampler_state = position.get("sampler")
        if sampler_state is not None:
            sampler = _find_stateful_sampler(self.dataloader)
            if sampler is None:
                logger.warning(
                    f"Ignore sampler state for {type(self.dataloader).__name__}: "
                    "no stateful sampler found."
                )
            else:
                sampler.load_state_dict(copy.deepcopy(sampler_state))

        self._pending_position = copy.deepcopy(position)

    def _apply_position(self, position: Dict[str, Any]) -> None:
        """Build an iterator that skips the batches already read."""
        sampler_state = position.get("sampler")
        pass_step = int(position.get("pass_step", 0))
        if pass_step <= 0 or pass_step >= len(self.dataloader):
            return

        batch_sampler = self.dataloader.batch_sampler
        if batch_sampler is None:
            logger.warning(
                "Cannot skip batches of a DataLoader without batch_sampler; "
                "the current pass starts from its first batch."
            )
            return
        if sampler_state is None and _is_shuffled_sampler(self.dataloader):
            logger.warning(
                f"Sampler of {type(self.dataloader).__name__} is not stateful; "
                "the resumed batch order may differ."
            )

        # Building the resumed iterator may consume global RNG values (e.g. a
        # worker base seed). Restore them so the data sequence is unchanged.
        rng_state = _capture_rng_state()
        self.dataloader.batch_sampler = _SkipBatches(batch_sampler, pass_step)
        try:
            data_iter = iter(self.dataloader)
        finally:
            self.dataloader.batch_sampler = batch_sampler
            _restore_rng_state(rng_state)
        self._resumed_iter = data_iter
        self._pass_step = pass_step
        self._pass_sampler_state = copy.deepcopy(sampler_state)

    def __len__(self):
        return len(self.dataloader)


def capture_data_state(
    constraints: Optional[Dict[str, "constraint.Constraint"]],
) -> Dict[str, Any]:
    """Capture data positions and global RNG state for a checkpoint.

    Args:
        constraints (Optional[Dict[str, constraint.Constraint]]): Named training
            constraints, or None when there are none.

    Returns:
        Dict[str, Any]: Serializable state for `save_checkpoint`. In distributed
        training only rank 0 writes checkpoints, so its state is saved.
    """
    constraints = constraints or {}
    return {
        "version": _STATE_VERSION,
        "rng": _capture_rng_state(),
        "loaders": {
            name: _constraint.data_loader.state_dict()
            for name, _constraint in constraints.items()
            if isinstance(_constraint.data_loader, InfiniteLoaderWrapper)
        },
    }


def restore_data_state(
    state: Dict[str, Any], constraints: Optional[Dict[str, "constraint.Constraint"]]
) -> None:
    """Restore a state produced by `capture_data_state`.

    Call it after the checkpoint is loaded and before training reads a batch.
    Loader states are stored and applied when the next loader iterator starts.
    The global RNG state is restored when the first loader starts.

    Args:
        state (Dict[str, Any]): State loaded from a checkpoint.
        constraints (Optional[Dict[str, constraint.Constraint]]): Named training
            constraints, or None when there are none.
    """
    global _pending_rng_state
    _pending_rng_state = None
    if not isinstance(state, dict) or state.get("version") != _STATE_VERSION:
        logger.warning(
            "Ignore data state with an unsupported version, "
            "the data sequence will restart."
        )
        return

    constraints = constraints or {}
    for name, position in state.get("loaders", {}).items():
        _constraint = constraints.get(name)
        if _constraint is None:
            logger.warning(f"Skip data state of unknown constraint '{name}'.")
            continue
        loader = _constraint.data_loader
        if not isinstance(loader, InfiniteLoaderWrapper):
            logger.warning(
                f"Skip data state of constraint '{name}': its loader is "
                f"{type(loader).__name__}, not an InfiniteLoaderWrapper."
            )
            continue
        loader.load_state_dict(position)

    if "rng" in state:
        _pending_rng_state = copy.deepcopy(state["rng"])


def load_data_state(
    path: str, constraints: Optional[Dict[str, "constraint.Constraint"]]
) -> bool:
    """Load the data state saved next to a checkpoint, if it exists.

    Args:
        path (str): Checkpoint path, without file suffix.
        constraints (Optional[Dict[str, constraint.Constraint]]): Named training
            constraints, or None when there are none.

    Returns:
        bool: Whether a data state was loaded.
    """
    if not osp.exists(f"{path}.pddata"):
        logger.message(
            f"{path}.pddata not found, the data sequence will restart "
            "from the beginning."
        )
        return False
    logger.message(f"* Loading dataloader checkpoint from {path}.pddata")
    restore_data_state(paddle.load(f"{path}.pddata"), constraints)
    return True
