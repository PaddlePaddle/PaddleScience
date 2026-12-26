# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import copy

import numpy as np
import pytest

from ppsci import constraint
from ppsci import geometry
from ppsci import loss


def _build_constraint(kind, dataloader_cfg, label_dict=None):
    rect = geometry.Rectangle((0, 0), (1, 1))
    if label_dict is None:
        label_dict = {"u": 0.0}
    output_expr = {k: (lambda out, key=k: out[key]) for k in label_dict}
    loss_fn = loss.MSELoss("mean")

    if kind == "interior":
        return constraint.InteriorConstraint(
            output_expr, label_dict, rect, dataloader_cfg, loss_fn
        )
    if kind == "boundary":
        return constraint.BoundaryConstraint(
            output_expr, label_dict, rect, dataloader_cfg, loss_fn
        )
    if kind == "initial":
        time_geom = geometry.TimeXGeometry(geometry.TimeDomain(0, 1), rect)
        return constraint.InitialConstraint(
            output_expr, label_dict, time_geom, dataloader_cfg, loss_fn
        )
    if kind == "integral":
        return constraint.IntegralConstraint(
            output_expr, label_dict, rect, dataloader_cfg, loss_fn
        )
    if kind == "periodic":
        return constraint.PeriodicConstraint(
            output_expr, label_dict, rect, "x", dataloader_cfg, loss_fn
        )
    raise ValueError(f"Unknown constraint kind: {kind}")


@pytest.mark.parametrize(
    "kind", ["interior", "boundary", "initial", "integral", "periodic"]
)
@pytest.mark.parametrize(
    "dataset_spec",
    [
        "IterableNamedArrayDataset",
        "NamedArrayDataset",
        {"name": "IterableNamedArrayDataset"},
        {"name": "NamedArrayDataset"},
        {
            "name": "IterableNamedArrayDataset",
            "transforms": ({"Translate": {"offset": {"x": 10.0}}},),
        },
        {
            "name": "NamedArrayDataset",
            "transforms": ({"Translate": {"offset": {"x": 10.0}}},),
        },
    ],
)
def test_geometry_constraints_do_not_mutate_dataloader_cfg(kind, dataset_spec):
    np.random.seed(0)
    cfg = {
        "dataset": copy.deepcopy(dataset_spec),
        "iters_per_epoch": 1,
        "batch_size": 4,
        "num_workers": 0,
    }
    if kind == "integral":
        cfg["integral_batch_size"] = 2
    expected_cfg = copy.deepcopy(cfg)

    con = _build_constraint(kind, cfg)

    assert cfg == expected_cfg
    input_dict, label_dict, _ = next(con.data_iter)
    assert "x" in input_dict
    assert "u" in label_dict
    if isinstance(dataset_spec, dict) and "transforms" in dataset_spec:
        assert np.all(np.asarray(input_dict["x"]) >= 10.0)


def test_geometry_constraints_shared_dataloader_cfg_no_cross_contamination():
    np.random.seed(0)
    shared_cfg = {
        "dataset": {"name": "NamedArrayDataset"},
        "iters_per_epoch": 1,
        "batch_size": 4,
        "num_workers": 0,
    }
    expected_cfg = copy.deepcopy(shared_cfg)

    eq = _build_constraint("interior", shared_cfg, label_dict={"u": 1.0})
    bc = _build_constraint("boundary", shared_cfg, label_dict={"v": 2.0})

    assert shared_cfg == expected_cfg
    eq_input, eq_label, _ = next(eq.data_iter)
    bc_input, bc_label, _ = next(bc.data_iter)

    assert "sdf" in eq_input
    assert "normal_x" in bc_input
    assert set(eq_label.keys()) == {"u"}
    assert set(bc_label.keys()) == {"v"}
    np.testing.assert_allclose(np.asarray(eq_label["u"]), 1.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(np.asarray(bc_label["v"]), 2.0, rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    "kind", ["interior", "boundary", "initial", "integral", "periodic"]
)
def test_geometry_constraints_invalid_dataset_type_raises(kind):
    cfg = {
        "dataset": 123,
        "iters_per_epoch": 1,
        "batch_size": 4,
    }
    if kind == "integral":
        cfg["integral_batch_size"] = 2

    with pytest.raises(TypeError):
        _build_constraint(kind, cfg)


if __name__ == "__main__":
    pytest.main()
