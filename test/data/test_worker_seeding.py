# Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import random
from types import SimpleNamespace

import numpy as np
import paddle
import paddle.distributed as dist
import pytest

from ppsci.data import build_dataloader
from ppsci.data import worker_init_fn
from ppsci.utils import misc


@pytest.fixture(autouse=True)
def _pin_cpu(request):
    """Pin device-independent tests to CPU unless the `device` fixture is requested."""
    if "device" in request.fixturenames:
        yield
    else:
        with paddle.device.device_guard("cpu"):
            yield


class _RandomProbeDataset(paddle.io.Dataset):
    """Dataset that reports worker id and one draw from each RNG."""

    def __init__(self, num_samples: int = 8):
        super().__init__()
        self.num_samples = num_samples

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int):
        worker_info = paddle.io.get_worker_info()
        worker_id = worker_info.id if worker_info is not None else -1
        np_val = np.int64(np.random.randint(0, 1 << 30))
        py_val = np.int64(random.randrange(0, 1 << 30))
        pd_val = np.int64(paddle.randint(0, 1 << 30, shape=[1]).item())
        return np.int64(worker_id), np_val, py_val, pd_val


def _collect_epoch(loader):
    """Return lists of (worker_ids, np_vals, py_vals, pd_vals) for one epoch."""
    worker_ids, np_vals, py_vals, pd_vals = [], [], [], []
    for wid, np_v, py_v, pd_v in loader:
        worker_ids.extend(wid.numpy().tolist())
        np_vals.extend(np_v.numpy().tolist())
        py_vals.extend(py_v.numpy().tolist())
        pd_vals.extend(pd_v.numpy().tolist())
    return worker_ids, np_vals, py_vals, pd_vals


def _make_loader(seed=None):
    cfg = {
        "batch_size": 2,
        "num_workers": 2,
        "sampler": {
            "name": "BatchSampler",
            "shuffle": False,
            "drop_last": False,
        },
    }
    if seed is not None:
        cfg["seed"] = seed
    return build_dataloader(_RandomProbeDataset(8), cfg)


def _sample_all_rngs():
    return (
        int(np.random.randint(0, 1 << 30)),
        int(random.randrange(0, 1 << 30)),
        int(paddle.randint(0, 1 << 30, shape=[1]).item()),
    )


def test_dataloader_worker_seeds_advance_across_epochs_and_reproduce(device):
    misc.set_random_seed(42)
    loader = _make_loader()
    wids1, np1, py1, pd1 = _collect_epoch(loader)
    wids2, np2, py2, pd2 = _collect_epoch(loader)

    assert set(wids1) == {0, 1}
    assert set(wids2) == {0, 1}
    # Worker 0 and worker 1 receive independent streams within the same epoch.
    for vals in (np1, py1, pd1):
        w0 = [v for wid, v in zip(wids1, vals) if wid == 0]
        w1 = [v for wid, v in zip(wids1, vals) if wid == 1]
        assert w0 and w1
        n = min(len(w0), len(w1))
        assert w0[:n] != w1[:n]

    # Epoch 2 advances all three RNG streams rather than repeating Epoch 1.
    assert np1 != np2
    assert py1 != py2
    assert pd1 != pd2

    # Resetting the global seed reproduces both epochs identically.
    misc.set_random_seed(42)
    loader_repeat = _make_loader()
    assert _collect_epoch(loader_repeat) == (wids1, np1, py1, pd1)
    assert _collect_epoch(loader_repeat) == (wids2, np2, py2, pd2)


def test_dataloader_worker_seeds_follow_global_seed():
    misc.set_random_seed(42)
    _, np_a, py_a, pd_a = _collect_epoch(_make_loader())

    misc.set_random_seed(123)
    _, np_b, py_b, pd_b = _collect_epoch(_make_loader())

    assert np_a != np_b
    assert py_a != py_b
    assert pd_a != pd_b


def test_dataloader_cfg_seed_override_and_epoch_progression():
    misc.set_random_seed(42)
    _, np_none, py_none, pd_none = _collect_epoch(_make_loader(seed=None))

    misc.set_random_seed(42)
    _, np_zero, py_zero, pd_zero = _collect_epoch(_make_loader(seed=0))

    misc.set_random_seed(42)
    loader_99 = _make_loader(seed=99)
    ep1_99 = _collect_epoch(loader_99)
    ep2_99 = _collect_epoch(loader_99)
    _, np_99_e1, py_99_e1, pd_99_e1 = ep1_99
    _, np_99_e2, py_99_e2, pd_99_e2 = ep2_99

    # Explicit cfg["seed"] (including 0) differs from default None and from other seeds.
    assert len({tuple(np_none), tuple(np_zero), tuple(np_99_e1)}) == 3
    assert len({tuple(py_none), tuple(py_zero), tuple(py_99_e1)}) == 3
    assert len({tuple(pd_none), tuple(pd_zero), tuple(pd_99_e1)}) == 3

    # Explicit cfg["seed"] still advances across epochs and remains reproducible.
    assert np_99_e1 != np_99_e2
    assert py_99_e1 != py_99_e2
    assert pd_99_e1 != pd_99_e2

    misc.set_random_seed(42)
    loader_99_repeat = _make_loader(seed=99)
    assert _collect_epoch(loader_99_repeat) == ep1_99
    assert _collect_epoch(loader_99_repeat) == ep2_99


def test_build_dataloader_isolates_distributed_ranks(monkeypatch):
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    misc.set_random_seed(42)
    _, np_r0, py_r0, pd_r0 = _collect_epoch(_make_loader())

    monkeypatch.setattr(dist, "get_rank", lambda: 1)
    misc.set_random_seed(42)
    ep_r1 = _collect_epoch(_make_loader())
    _, np_r1, py_r1, pd_r1 = ep_r1

    assert np_r0 != np_r1
    assert py_r0 != py_r1
    assert pd_r0 != pd_r1

    # Repeating rank 1 with the same global seed reproduces identically.
    misc.set_random_seed(42)
    assert _collect_epoch(_make_loader()) == ep_r1


def test_worker_init_fn_isolates_rank_worker_and_large_epoch_seed(monkeypatch):
    large_epoch_seed = (1 << 62) + 123456789
    monkeypatch.setattr(
        paddle.io, "get_worker_info", lambda: SimpleNamespace(seed=large_epoch_seed)
    )

    samples = {}
    for rank in (0, 1):
        for worker_id in (0, 1):
            worker_init_fn(worker_id=worker_id, num_workers=2, rank=rank)
            samples[(rank, worker_id)] = _sample_all_rngs()

    assert len({v[0] for v in samples.values()}) == 4
    assert len({v[1] for v in samples.values()}) == 4
    assert len({v[2] for v in samples.values()}) == 4

    # Repeating the same (epoch_seed, rank, worker_id) reproduces bit-identically.
    worker_init_fn(worker_id=0, num_workers=2, rank=1)
    assert _sample_all_rngs() == samples[(1, 0)]

    # Distinct (epoch_seed, rank) inputs do not collide across 32-bit word boundaries.
    monkeypatch.setattr(paddle.io, "get_worker_info", lambda: SimpleNamespace(seed=1))
    worker_init_fn(worker_id=0, num_workers=2, rank=2)
    sample_a = _sample_all_rngs()

    monkeypatch.setattr(
        paddle.io,
        "get_worker_info",
        lambda: SimpleNamespace(seed=1 + (2 << 32)),
    )
    worker_init_fn(worker_id=0, num_workers=2, rank=0)
    sample_b = _sample_all_rngs()
    assert sample_a != sample_b


def test_worker_init_fn_direct_call_fallback_and_positional_compat():
    assert paddle.io.get_worker_info() is None

    worker_init_fn(0, 2, 0, 42)
    sample_42 = _sample_all_rngs()

    worker_init_fn(0, 2, 0, 42)
    assert _sample_all_rngs() == sample_42

    worker_init_fn(0, 2, 0, 0)
    sample_0 = _sample_all_rngs()

    worker_init_fn(0, 2, 0)
    sample_none = _sample_all_rngs()

    assert len({sample_42, sample_0, sample_none}) == 3


if __name__ == "__main__":
    pytest.main()
