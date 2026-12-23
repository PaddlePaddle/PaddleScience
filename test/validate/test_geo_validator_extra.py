# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Coverage for `GeometryValidator` sampling and label construction."""

import copy

import numpy as np
import pytest
import sympy

from ppsci import geometry
from ppsci import loss
from ppsci import validate


def _cfg(total_size=8):
    return {
        "dataset": "IterableNamedArrayDataset",
        "total_size": total_size,
        "batch_size": 4,
        "iters_per_epoch": 1,
    }


def test_geo_validator_numeric_and_sympy_and_callable_labels():
    rect = geometry.Rectangle((0.0, 0.0), (1.0, 1.0))

    # numeric label broadcasts
    v = validate.GeometryValidator(
        {"u": lambda out: out["u"]}, {"u": 0}, rect, _cfg(), loss.MSELoss("mean")
    )
    assert v.num_timestamps == 1

    # sympy expression over the geometry keys
    expr = sympy.Symbol("x") + 2 * sympy.Symbol("y")
    v2 = validate.GeometryValidator(
        {"u": lambda out: out["u"]}, {"u": expr}, rect, _cfg(), loss.MSELoss("mean")
    )
    assert v2.num_timestamps == 1

    # callable returning an array and a scalar
    v3 = validate.GeometryValidator(
        {"u": lambda out: out["u"]},
        {"u": lambda d: d["x"] * 3},
        rect,
        _cfg(),
        loss.MSELoss("mean"),
    )
    v4 = validate.GeometryValidator(
        {"u": lambda out: out["u"]},
        {"u": lambda d: 7},
        rect,
        _cfg(),
        loss.MSELoss("mean"),
    )
    assert v3.num_timestamps == v4.num_timestamps == 1


def test_geo_validator_rejects_invalid_label_type():
    rect = geometry.Rectangle((0.0, 0.0), (1.0, 1.0))
    with pytest.raises(NotImplementedError, match="type of <class 'str'>"):
        validate.GeometryValidator(
            {"u": lambda out: out["u"]},
            {"u": "bad"},
            rect,
            _cfg(),
            loss.MSELoss("mean"),
        )


def test_geo_validator_timex_with_initial():
    td = geometry.TimeDomain(0.0, 1.0, time_step=0.25)
    tx = geometry.TimeXGeometry(td, geometry.Rectangle((0.0, 0.0), (1.0, 1.0)))

    v = validate.GeometryValidator(
        {"u": lambda out: out["u"]},
        {"u": 0},
        tx,
        # total_size divisible by num_timestamps (4)
        _cfg(total_size=8),
        loss.MSELoss("mean"),
        with_initial=True,
    )
    assert v.num_timestamps == td.num_timestamps


def test_geo_validator_timex_without_initial():
    td = geometry.TimeDomain(0.0, 1.0, time_step=0.25)
    tx = geometry.TimeXGeometry(td, geometry.Rectangle((0.0, 0.0), (1.0, 1.0)))

    v = validate.GeometryValidator(
        {"u": lambda out: out["u"]},
        {"u": 0},
        tx,
        _cfg(total_size=6),
        loss.MSELoss("mean"),
        with_initial=False,
    )
    # excludes t0 -> num_timestamps - 1
    assert v.num_timestamps == td.num_timestamps - 1


def test_geo_validator_timex_with_random_timestamps_raises():
    td = geometry.TimeDomain(0.0, 1.0)  # no time_step / timestamps
    tx = geometry.TimeXGeometry(td, geometry.Rectangle((0.0, 0.0), (1.0, 1.0)))
    with pytest.raises(NotImplementedError, match="random timestamp"):
        validate.GeometryValidator(
            {"u": lambda out: out["u"]},
            {"u": 0},
            tx,
            _cfg(total_size=4),
            loss.MSELoss("mean"),
        )


def test_geo_validator_str():
    rect = geometry.Rectangle((0.0, 0.0), (1.0, 1.0))
    v = validate.GeometryValidator(
        {"u": lambda out: out["u"]}, {"u": 0}, rect, _cfg(), loss.MSELoss("mean")
    )
    text = str(v)
    assert "GeometryValidator" in text


def test_geo_validator_timex_evenly_excludes_or_includes_t0_once():
    td = geometry.TimeDomain(0.0, 1.0, time_step=0.25)  # [0.0, 0.25, 0.5, 0.75]
    tx = geometry.TimeXGeometry(td, geometry.Rectangle((0.0, 0.0), (1.0, 1.0)))

    v_no_init = validate.GeometryValidator(
        {"u": lambda out: out["u"]},
        {"u": 0},
        tx,
        _cfg(total_size=12),
        loss.MSELoss("mean"),
        evenly=True,
        with_initial=False,
    )
    t_no_init = v_no_init.data_loader.input["t"].numpy().ravel()
    assert not np.any(np.isclose(t_no_init, 0.0))
    np.testing.assert_allclose(np.unique(t_no_init), [0.25, 0.5, 0.75])

    v_with_init = validate.GeometryValidator(
        {"u": lambda out: out["u"]},
        {"u": 0},
        tx,
        _cfg(total_size=16),
        loss.MSELoss("mean"),
        evenly=True,
        with_initial=True,
    )
    t_with_init = v_with_init.data_loader.input["t"].numpy().ravel()
    uniq, counts = np.unique(t_with_init, return_counts=True)
    np.testing.assert_allclose(uniq, [0.0, 0.25, 0.5, 0.75])
    np.testing.assert_array_equal(counts, [4, 4, 4, 4])


def test_sup_validator_str_with_none_or_empty_metric():
    cfg = {
        "dataset": {
            "name": "NamedArrayDataset",
            "input": {"x": np.zeros((4, 1), dtype="float32")},
            "label": {"u": np.zeros((4, 1), dtype="float32")},
        },
        "batch_size": 2,
    }
    v_none = validate.SupervisedValidator(cfg, loss.MSELoss("mean"), metric=None)
    v_empty = validate.SupervisedValidator(cfg, loss.MSELoss("mean"), metric={})
    assert "metric = []" in str(v_none)
    assert "metric = []" in str(v_empty)


@pytest.mark.parametrize(
    "dataset_spec",
    [
        "IterableNamedArrayDataset",
        "NamedArrayDataset",
        {"name": "IterableNamedArrayDataset"},
        {"name": "NamedArrayDataset"},
    ],
)
def test_geo_validator_dataset_cfg_str_and_dict_without_mutation(dataset_spec):
    rect = geometry.Rectangle((0.0, 0.0), (1.0, 1.0))
    cfg = {
        "dataset": copy.deepcopy(dataset_spec),
        "total_size": 8,
        "batch_size": 4,
        "num_workers": 0,
    }
    expected_cfg = copy.deepcopy(cfg)

    validator = validate.GeometryValidator(
        {"u": lambda out: out["u"]},
        {"u": 0.0},
        rect,
        cfg,
        loss.MSELoss("mean"),
        evenly=True,
    )

    assert cfg == expected_cfg
    batches = list(validator.data_loader)
    total_rows = sum(int(batch[0]["x"].shape[0]) for batch in batches)
    assert total_rows == 8


@pytest.mark.parametrize(
    "dataset_name", ["IterableNamedArrayDataset", "NamedArrayDataset"]
)
def test_geo_validator_dict_dataset_with_transforms(dataset_name):
    rect = geometry.Rectangle((0.0, 0.0), (1.0, 1.0))
    raw_cfg = {
        "dataset": {"name": dataset_name},
        "total_size": 8,
        "batch_size": 8,
        "num_workers": 0,
    }
    scaled_cfg = {
        "dataset": {
            "name": dataset_name,
            "transforms": ({"Scale": {"scale": {"x": 2.0}}},),
        },
        "total_size": 8,
        "batch_size": 8,
        "num_workers": 0,
    }
    expected_scaled_cfg = copy.deepcopy(scaled_cfg)

    raw_validator = validate.GeometryValidator(
        {"u": lambda out: out["u"]},
        {"u": 0.0},
        rect,
        raw_cfg,
        loss.MSELoss("mean"),
        evenly=True,
    )
    scaled_validator = validate.GeometryValidator(
        {"u": lambda out: out["u"]},
        {"u": 0.0},
        rect,
        scaled_cfg,
        loss.MSELoss("mean"),
        evenly=True,
    )

    assert scaled_cfg == expected_scaled_cfg
    raw_batch = next(iter(raw_validator.data_loader))
    scaled_batch = next(iter(scaled_validator.data_loader))
    np.testing.assert_allclose(
        np.asarray(scaled_batch[0]["x"]),
        np.asarray(raw_batch[0]["x"]) * 2.0,
        rtol=0.0,
        atol=0.0,
    )
    np.testing.assert_allclose(
        np.asarray(scaled_batch[0]["y"]),
        np.asarray(raw_batch[0]["y"]),
        rtol=0.0,
        atol=0.0,
    )


def test_geo_validator_invalid_dataset_type_raises():
    rect = geometry.Rectangle((0.0, 0.0), (1.0, 1.0))
    with pytest.raises(TypeError):
        validate.GeometryValidator(
            {"u": lambda out: out["u"]},
            {"u": 0.0},
            rect,
            {"dataset": 123, "total_size": 4, "batch_size": 4},
            loss.MSELoss("mean"),
        )


def test_geo_validator_timex_without_initial_only_t0_raises_value_error():
    td = geometry.TimeDomain(0.0, 1.0, timestamps=(0.0,))
    tx = geometry.TimeXGeometry(td, geometry.Rectangle((0.0, 0.0), (1.0, 1.0)))

    with pytest.raises(
        ValueError, match="at least one timestamp after initial time t0"
    ):
        validate.GeometryValidator(
            {"u": lambda out: out["u"]},
            {"u": 0.0},
            tx,
            _cfg(total_size=4),
            loss.MSELoss("mean"),
            with_initial=False,
        )


@pytest.mark.parametrize("evenly", [False, True])
def test_geo_validator_timex_without_initial_single_non_t0_timestamp(evenly):
    np.random.seed(0)
    td = geometry.TimeDomain(0.0, 1.0, timestamps=(0.5,))
    tx = geometry.TimeXGeometry(td, geometry.Rectangle((0.0, 0.0), (1.0, 1.0)))

    validator = validate.GeometryValidator(
        {"u": lambda out: out["u"]},
        {"u": 0.0},
        tx,
        _cfg(total_size=4),
        loss.MSELoss("mean"),
        evenly=evenly,
        with_initial=False,
    )

    assert validator.num_timestamps == 1
    batch = next(iter(validator.data_loader))
    t_vals = np.asarray(batch[0]["t"])
    assert t_vals.shape == (4, 1)
    np.testing.assert_allclose(t_vals, 0.5, rtol=0.0, atol=0.0)


def test_geo_validator_timex_without_initial_multiple_non_t0_timestamps():
    td = geometry.TimeDomain(0.0, 1.0, timestamps=(0.25, 0.75))
    tx = geometry.TimeXGeometry(td, geometry.Rectangle((0.0, 0.0), (1.0, 1.0)))

    validator = validate.GeometryValidator(
        {"u": lambda out: out["u"]},
        {"u": 0.0},
        tx,
        _cfg(total_size=8),
        loss.MSELoss("mean"),
        evenly=True,
        with_initial=False,
    )

    assert validator.num_timestamps == 2
    batch = next(iter(validator.data_loader))
    uniq, counts = np.unique(np.asarray(batch[0]["t"]).ravel(), return_counts=True)
    np.testing.assert_allclose(uniq, [0.25, 0.75], rtol=0.0, atol=0.0)
    np.testing.assert_array_equal(counts, [4, 4])


if __name__ == "__main__":
    pytest.main()
