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

import gc
import weakref

import numpy as np
import paddle
import pytest

from ppsci.data import build_dataloader
from ppsci.data import dataloader as dataloader_module
from ppsci.data import stateful
from ppsci.data.dataset import ContinuousNamedArrayDataset
from ppsci.data.dataset import NamedArrayDataset


@pytest.fixture(autouse=True)
def _pin_cpu(request):
    """Pin device-independent tests to CPU; tests requesting `device` choose."""
    if "device" in request.fixturenames:
        yield
    else:
        with paddle.device.device_guard("cpu"):
            yield


def _make_loader():
    rng = np.random.default_rng(0)
    dataset = paddle.io.TensorDataset(
        [paddle.to_tensor(rng.random((6, 1), dtype="float32"))]
    )
    return paddle.io.DataLoader(dataset, batch_size=2)


def test_wrapper_exposes_dataset_and_length():
    loader = _make_loader()
    wrapped = dataloader_module.InfiniteLoaderWrapper(loader)

    assert wrapped.dataset is loader.dataset
    assert len(wrapped) == len(loader)


def test_wrapper_accepts_iterable_dataset_as_loader():
    """An `IterableDataset` is its own loader, so `.dataset` is the object."""

    class Iterable(paddle.io.IterableDataset):
        def __iter__(self):
            for i in range(4):
                yield (paddle.full([1], float(i)),)

        def __len__(self):
            return 4

    dataset = Iterable()
    wrapped = dataloader_module.InfiniteLoaderWrapper(dataset)
    assert wrapped.dataset is dataset
    assert len(wrapped) == 4


def test_wrapper_accepts_duck_typed_loader():
    """PGL-style loaders are not `io.DataLoader` but are iterable."""

    class DuckLoader:
        dataset = "inner-dataset"

        def __iter__(self):
            return iter([(paddle.zeros([1]),)])

        def __len__(self):
            return 1

    duck = DuckLoader()
    assert dataloader_module.InfiniteLoaderWrapper(duck).dataset == "inner-dataset"

    class DuckLoaderWithoutDataset(DuckLoader):
        dataset = None

    # falls back to the loader itself when `.dataset` is missing
    no_ds = type("NoDs", (), {"__iter__": lambda self: iter([])})
    assert dataloader_module.InfiniteLoaderWrapper(no_ds()).dataset.__class__ is no_ds


def test_wrapper_rejects_non_iterable():
    with pytest.raises(TypeError, match="dataloader should be"):
        dataloader_module.InfiniteLoaderWrapper(123)


def test_wrapper_repeats_batches_forever():
    wrapped = dataloader_module.InfiniteLoaderWrapper(_make_loader())
    it = iter(wrapped)
    shapes = [tuple(next(it)[0].shape) for _ in range(7)]
    assert shapes == [(2, 1)] * 7


class _Constraint:
    def __init__(self, data_loader):
        self.data_loader = data_loader


def _make_index_loader(shuffle=False, sampler="BatchSampler", extra_cfg=None):
    """A loader over `range(12)`, so each batch reveals its sample indices."""
    input_ = {"x": np.arange(12, dtype="float32").reshape([-1, 1])}
    dataset = NamedArrayDataset(input_, {})
    cfg = {
        "batch_size": 4,
        "num_workers": 0,
        "sampler": {
            "name": sampler,
            "shuffle": shuffle,
            "drop_last": False,
            **({"seed": 0} if sampler == "DistributedBatchSampler" else {}),
        },
    }
    if extra_cfg:
        cfg.update(extra_cfg)
    return dataloader_module.InfiniteLoaderWrapper(build_dataloader(dataset, cfg))


def _take(loader, count):
    it = iter(loader)
    return [next(it)[0]["x"].numpy().ravel().astype(int).tolist() for _ in range(count)]


def _roundtrip(state, tmp_path):
    """Save and load through Paddle, as the checkpoint does."""
    path = tmp_path / "data_state.pdstate"
    paddle.save(state, str(path))
    return paddle.load(str(path))


def test_state_dict_roundtrip_resumes_unshuffled_pass(tmp_path, device):
    np.random.seed(0)
    constraint = _Constraint(_make_index_loader())
    loader = constraint.data_loader

    it = iter(loader)
    for _ in range(2):
        next(it)
    state = _roundtrip(
        dataloader_module.capture_data_state({"c": constraint}), tmp_path
    )
    expected = [next(it)[0]["x"].numpy().ravel().astype(int).tolist() for _ in range(3)]

    # Unrelated draws, like the model initialization of a fresh process.
    np.random.seed(7)
    resumed = _Constraint(_make_index_loader())
    dataloader_module.restore_data_state(state, {"c": resumed})

    assert _take(resumed.data_loader, 3) == expected


def test_state_dict_roundtrip_resumes_shuffled_pass(tmp_path, device):
    np.random.seed(0)
    constraint = _Constraint(_make_index_loader(shuffle=True))
    loader = constraint.data_loader

    it = iter(loader)
    first = next(it)
    assert ("gpu" in str(first[0]["x"].place)) == (device == "gpu")
    next(it)
    state = _roundtrip(
        dataloader_module.capture_data_state({"c": constraint}), tmp_path
    )
    expected = [next(it)[0]["x"].numpy().ravel().astype(int).tolist() for _ in range(3)]

    np.random.seed(7)
    resumed = _Constraint(_make_index_loader(shuffle=True))
    dataloader_module.restore_data_state(state, {"c": resumed})

    assert _take(resumed.data_loader, 3) == expected


def test_state_dict_at_pass_boundary_starts_next_pass(tmp_path, device):
    np.random.seed(0)
    constraint = _Constraint(_make_index_loader())
    loader = constraint.data_loader

    _take(loader, len(loader))
    state = _roundtrip(
        dataloader_module.capture_data_state({"c": constraint}), tmp_path
    )

    np.random.seed(7)
    resumed = _Constraint(_make_index_loader())
    dataloader_module.restore_data_state(state, {"c": resumed})

    assert _take(resumed.data_loader, 3) == _take(_make_index_loader(), 3)


def test_restore_ignores_unsupported_version(tmp_path, device):
    constraint = _Constraint(_make_index_loader())
    state = _roundtrip(
        dataloader_module.capture_data_state({"c": constraint}), tmp_path
    )
    stale = {**state, "version": state["version"] - 1}

    # An unsupported version is skipped and the loader keeps its position.
    dataloader_module.restore_data_state(stale, {"c": constraint})

    assert _take(constraint.data_loader, 2) == [[0, 1, 2, 3], [4, 5, 6, 7]]


def test_restore_ignores_unknown_constraint(tmp_path, device):
    constraint = _Constraint(_make_index_loader())
    state = _roundtrip(
        dataloader_module.capture_data_state({"c": constraint}), tmp_path
    )

    dataloader_module.restore_data_state(state, {"other": constraint})

    assert _take(constraint.data_loader, 1) == [[0, 1, 2, 3]]


def test_load_data_state_missing_file_keeps_position(tmp_path, device):
    constraint = _Constraint(_make_index_loader())

    loaded = dataloader_module.load_data_state(
        str(tmp_path / "no_state"), {"c": constraint}
    )

    assert loaded is False
    assert _take(constraint.data_loader, 1) == [[0, 1, 2, 3]]


def test_shuffled_resume_does_not_depend_on_global_rng(tmp_path, device):
    """The shuffle sampler owns its RNG, so unrelated draws do not change order."""
    np.random.seed(0)
    constraint = _Constraint(_make_index_loader(shuffle=True))
    it = iter(constraint.data_loader)
    for _ in range(2):
        next(it)
    state = _roundtrip(
        dataloader_module.capture_data_state({"c": constraint}), tmp_path
    )
    expected = [next(it)[0]["x"].numpy().ravel().astype(int).tolist() for _ in range(3)]

    resumed = _Constraint(_make_index_loader(shuffle=True))
    dataloader_module.restore_data_state(state, {"c": resumed})
    np.random.rand(5)
    assert _take(resumed.data_loader, 3) == expected


def test_distributed_batch_sampler_records_epoch_without_shuffle(tmp_path, device):
    constraint = _Constraint(
        _make_index_loader(shuffle=False, sampler="DistributedBatchSampler")
    )
    it = iter(constraint.data_loader)
    for _ in range(2):
        next(it)
    state = _roundtrip(
        dataloader_module.capture_data_state({"c": constraint}), tmp_path
    )
    assert state["loaders"]["c"]["sampler"]["epoch"] == 0


def test_shared_global_rng_across_constraints_resumes(tmp_path, device):
    """Restoring one loader must not rewind RNG used by another constraint."""
    np.random.seed(0)

    def build_constraints():
        map_constraint = _Constraint(_make_index_loader(shuffle=True))
        pinn = dataloader_module.InfiniteLoaderWrapper(
            ContinuousNamedArrayDataset(
                lambda: {"x": np.random.rand(4, 1).astype("float32")},
                lambda inp: {"u": np.zeros((4, 1), dtype="float32")},
            )
        )
        return {"map": map_constraint, "pinn": _Constraint(pinn)}

    constraints = build_constraints()
    map_it = iter(constraints["map"].data_loader)
    pinn_it = iter(constraints["pinn"].data_loader)
    for _ in range(2):
        next(map_it)
        next(pinn_it)
    state = _roundtrip(dataloader_module.capture_data_state(constraints), tmp_path)
    expected_map = [
        next(map_it)[0]["x"].numpy().ravel().astype(int).tolist() for _ in range(2)
    ]
    expected_pinn = [next(pinn_it)[0]["x"].numpy().ravel().tolist() for _ in range(2)]

    np.random.seed(123)
    resumed = build_constraints()
    dataloader_module.restore_data_state(state, resumed)
    resumed_map = iter(resumed["map"].data_loader)
    resumed_pinn = iter(resumed["pinn"].data_loader)
    got_map = [
        next(resumed_map)[0]["x"].numpy().ravel().astype(int).tolist() for _ in range(2)
    ]
    got_pinn = [next(resumed_pinn)[0]["x"].numpy().ravel().tolist() for _ in range(2)]
    assert got_map == expected_map
    np.testing.assert_allclose(got_pinn, expected_pinn)


def test_stateful_iterable_dataset_resumes_from_its_state(tmp_path, device):
    class StatefulIterable(paddle.io.IterableDataset):
        def __init__(self):
            self.pos = 0
            self.rng = np.random.RandomState(0)

        def state_dict(self):
            return {
                "pos": self.pos,
                "rng": stateful.capture_numpy_rng_state(self.rng),
            }

        def load_state_dict(self, state_dict):
            self.pos = state_dict["pos"]
            stateful.restore_numpy_rng_state(self.rng, state_dict["rng"])

        def __iter__(self):
            while True:
                value = float(self.pos) + self.rng.rand(1, 1).astype("float32")
                self.pos += 1
                yield ({"x": paddle.to_tensor(value)}, {}, {})

    constraint = _Constraint(
        dataloader_module.InfiniteLoaderWrapper(StatefulIterable())
    )
    it = iter(constraint.data_loader)
    for _ in range(2):
        next(it)
    state = _roundtrip(
        dataloader_module.capture_data_state({"c": constraint}), tmp_path
    )
    expected = [next(it)[0]["x"].numpy().ravel().tolist() for _ in range(2)]

    resumed = _Constraint(dataloader_module.InfiniteLoaderWrapper(StatefulIterable()))
    dataloader_module.restore_data_state(state, {"c": resumed})
    resumed_it = iter(resumed.data_loader)
    got = [next(resumed_it)[0]["x"].numpy().ravel().tolist() for _ in range(2)]
    np.testing.assert_allclose(got, expected)


class _SingleBatchIterableDataset(paddle.io.IterableDataset):
    def __iter__(self):
        yield (paddle.to_tensor([1.0], dtype="float32"),)


def test_restart_releases_cyclic_non_pass_iterator_before_next_iter(monkeypatch):
    events = []
    refs = []

    class CyclicIter:
        def __init__(self, idx):
            self.idx = idx
            self.done = False
            self.self_ref = self  # intentional reference cycle

        def __iter__(self):
            return self

        def __next__(self):
            if self.done:
                raise StopIteration
            self.done = True
            return ({"x": self.idx}, {}, {})

        def __del__(self):
            events.append(f"del-{self.idx}")

    class CyclicLoader:
        def __init__(self):
            self.count = 0

        def __iter__(self):
            self.count += 1
            events.append(
                f"iter-{self.count}(prev_alive={[r() is not None for r in refs]})"
            )
            it = CyclicIter(self.count)
            refs.append(weakref.ref(it))
            return it

    class RecordingSync:
        def __init__(self, enabled=True):
            self.enabled = enabled

        def __enter__(self):
            events.append(f"sync_enter(enabled={self.enabled})")
            return self

        def __exit__(self, exc_type, exc, tb):
            events.append(
                f"sync_exit(prev_alive={[r() is not None for r in refs[:-1]]})"
            )

    monkeypatch.setattr(dataloader_module.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dataloader_module.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dataloader_module.misc, "Synchronized", RecordingSync)

    wrapped = dataloader_module.InfiniteLoaderWrapper(CyclicLoader())
    assert wrapped._has_passes is False
    it = iter(wrapped)
    assert next(it)[0]["x"] == 1
    assert next(it)[0]["x"] == 2

    assert events == [
        "iter-1(prev_alive=[])",
        "sync_enter(enabled=True)",
        "del-1",
        "iter-2(prev_alive=[False])",
        "sync_exit(prev_alive=[False])",
    ]
    assert refs[0]() is None


def test_restart_releases_iterable_dataloader_iterator_before_next_iter():
    iter_refs = []
    prev_alive_on_restart = []

    class TrackedDataLoader(paddle.io.DataLoader):
        def __iter__(self):
            if iter_refs:
                prev_alive_on_restart.append(iter_refs[-1]() is not None)
            res = super().__iter__()
            iter_refs.append(weakref.ref(res))
            return res

    loader = TrackedDataLoader(
        _SingleBatchIterableDataset(), batch_size=None, num_workers=2
    )
    wrapped = dataloader_module.InfiniteLoaderWrapper(loader)
    assert wrapped._has_passes is False

    it = iter(wrapped)
    while len(iter_refs) < 2:
        next(it)

    assert prev_alive_on_restart == [False]

    del it, wrapped, loader
    gc.collect()


def test_single_batch_pass_skips_sampler_snapshot_and_resumes_exact(
    tmp_path, monkeypatch
):
    """Single-batch passes skip unused `_pass_sampler_state` capture yet resume identically."""
    np.random.seed(0)
    loader = _make_index_loader(shuffle=True, extra_cfg={"batch_size": 12})
    assert len(loader) == 1
    constraint = _Constraint(loader)

    sampler = loader.dataloader.batch_sampler.sampler
    state_dict_calls = 0
    orig_state_dict = sampler.state_dict

    def _counting_state_dict():
        nonlocal state_dict_calls
        state_dict_calls += 1
        return orig_state_dict()

    monkeypatch.setattr(sampler, "state_dict", _counting_state_dict)

    it = iter(loader)
    for _ in range(4):
        next(it)
    assert state_dict_calls == 0

    state = _roundtrip(
        dataloader_module.capture_data_state({"c": constraint}), tmp_path
    )
    assert state_dict_calls == 1
    expected = [next(it)[0]["x"].numpy().ravel().astype(int).tolist() for _ in range(3)]

    np.random.seed(7)
    resumed = _Constraint(
        _make_index_loader(shuffle=True, extra_cfg={"batch_size": 12})
    )
    dataloader_module.restore_data_state(state, {"c": resumed})
    assert _take(resumed.data_loader, 3) == expected


if __name__ == "__main__":
    pytest.main()
