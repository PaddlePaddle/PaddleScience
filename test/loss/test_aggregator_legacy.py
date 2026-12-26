# Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.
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

import numpy as np
import paddle
import pytest

import ppsci
from ppsci import arch
from ppsci.loss import mtl

__all__ = []


@pytest.fixture
def model():
    return arch.MLP(("x", "y"), ("u", "v"), 3, 16)


def _check_agg_state_dict(agg, model):
    model_state = model.state_dict()
    agg_state = agg.state_dict()
    for key in agg_state:
        assert key not in model_state


def test_AGDA(model):
    aggregator = mtl.AGDA(model)
    assert aggregator.should_persist is False


def test_GradNorm(model):
    aggregator = mtl.GradNorm(model)
    assert aggregator.should_persist is True
    _check_agg_state_dict(aggregator, model)


def test_PCGrad(model):
    aggregator = mtl.PCGrad(model)
    assert aggregator.should_persist is False


def test_Relobralo():
    aggregator = mtl.Relobralo(num_losses=2)
    assert aggregator.should_persist is True
    assert dict(aggregator.state_dict()) != {}


def test_Sum():
    aggregator = mtl.Sum()
    assert aggregator.should_persist is False
    assert dict(aggregator.state_dict()) == {}


def test_NTK(model):
    aggregator = mtl.NTK(model)
    assert aggregator.should_persist is True
    _check_agg_state_dict(aggregator, model)


def test_restore_aggregator(tmp_path):
    paddle.seed(42)
    equation = ppsci.equation.Laplace(2)
    geom = ppsci.geometry.Rectangle([0, 0], [1, 1])

    def _build_constraints():
        interior = ppsci.constraint.InteriorConstraint(
            equation.equations,
            {"laplace": 0.0},
            geom,
            {
                "dataset": "IterableNamedArrayDataset",
                "iters_per_epoch": 2,
                "batch_size": 16,
            },
            loss=ppsci.loss.MSELoss(),
            name="interior",
        )
        bound = ppsci.constraint.BoundaryConstraint(
            {"u": lambda out: out["u"]},
            {"u": 1.0},
            geom,
            {
                "dataset": "IterableNamedArrayDataset",
                "iters_per_epoch": 2,
                "batch_size": 16,
            },
            loss=ppsci.loss.MSELoss(),
            name="bound",
        )
        return {"interior": interior, "bound": bound}

    model = arch.MLP(["x", "y"], ["u"], 2, 16)
    optimizer = ppsci.optimizer.Adam(1e-3)(model)
    aggregator = mtl.GradNorm(model, num_losses=2, update_freq=1)
    assert aggregator.should_persist is True
    init_state = {k: v.numpy().copy() for k, v in aggregator.state_dict().items()}

    solver = ppsci.solver.Solver(
        model,
        _build_constraints(),
        output_dir=str(tmp_path),
        optimizer=optimizer,
        iters_per_epoch=2,
        epochs=1,
        log_freq=1,
        loss_aggregator=aggregator,
    )
    solver.train()

    ckpt_prefix = tmp_path / "checkpoints" / "latest"
    assert (tmp_path / "checkpoints" / "latest.pdagg").is_file()
    trained_state = {k: v.numpy().copy() for k, v in aggregator.state_dict().items()}
    assert len(trained_state) > 0
    for key in trained_state:
        assert not np.allclose(
            trained_state[key], init_state[key], rtol=0.0, atol=0.0
        ), f"Aggregator buffer '{key}' did not update during training"

    # Resume into a fresh model and fresh aggregator instance.
    resumed_model = arch.MLP(["x", "y"], ["u"], 2, 16)
    resumed_optimizer = ppsci.optimizer.Adam(1e-3)(resumed_model)
    resumed_aggregator = mtl.GradNorm(resumed_model, num_losses=2, update_freq=1)
    for key in trained_state:
        np.testing.assert_allclose(
            resumed_aggregator.state_dict()[key].numpy(),
            init_state[key],
            rtol=0.0,
            atol=0.0,
        )

    ppsci.solver.Solver(
        resumed_model,
        _build_constraints(),
        output_dir=str(tmp_path),
        optimizer=resumed_optimizer,
        iters_per_epoch=2,
        epochs=1,
        loss_aggregator=resumed_aggregator,
        checkpoint_path=str(ckpt_prefix),
    )

    assert resumed_aggregator.state_dict().keys() == trained_state.keys()
    for key, expected in trained_state.items():
        np.testing.assert_allclose(
            resumed_aggregator.state_dict()[key].numpy(),
            expected,
            rtol=0.0,
            atol=0.0,
        )


if __name__ == "__main__":
    pytest.main()
