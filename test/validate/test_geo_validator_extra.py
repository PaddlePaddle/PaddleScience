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

import numpy as np
import pytest
import sympy

from ppsci import geometry
from ppsci import loss
from ppsci import metric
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


if __name__ == "__main__":
    pytest.main()
