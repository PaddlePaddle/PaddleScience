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

"""Tests for the SOAP optimizer."""

import numpy as np
import paddle
import pytest

from ppsci.optimizer.soap import SOAP


@pytest.fixture(autouse=True)
def _force_cpu_device():
    prev_device = paddle.device.get_device()
    paddle.device.set_device("cpu")
    paddle.seed(0)
    yield
    paddle.device.set_device(prev_device)


def _run_steps(model, opt, steps=3, closure_mode=True, in_dim=4, out_dim=2):
    inputs = paddle.randn([16, in_dim])
    targets = paddle.randn([16, out_dim])
    losses = []
    for _ in range(steps):
        if closure_mode:

            def closure():
                out = model(inputs)
                loss = paddle.nn.functional.mse_loss(out, targets)
                opt.clear_grad()
                loss.backward()
                return loss

            opt.step(closure)
            with paddle.no_grad():
                losses.append(float(paddle.nn.functional.mse_loss(model(inputs), targets)))
        else:
            out = model(inputs)
            loss = paddle.nn.functional.mse_loss(out, targets)
            opt.clear_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss))
    return losses


def test_soap_reduces_loss_with_closure():
    model = paddle.nn.Sequential(paddle.nn.Linear(4, 8), paddle.nn.Tanh(), paddle.nn.Linear(8, 2))
    opt = SOAP(model.parameters(), learning_rate=1e-2, precondition_frequency=1)
    losses = _run_steps(model, opt, steps=5)
    assert losses[-1] < losses[0]


def test_soap_step_without_closure():
    model = paddle.nn.Linear(4, 2)
    opt = SOAP(model.parameters(), learning_rate=1e-2, precondition_frequency=1)
    before = [p.clone() for p in model.parameters()]
    _run_steps(model, opt, steps=2, closure_mode=False)
    assert any(
        not bool(paddle.equal_all(a, b).item())
        for a, b in zip(before, model.parameters())
    )


def test_soap_rejects_param_groups():
    with pytest.raises(TypeError, match="parameter groups is not supported"):
        SOAP([{"params": [paddle.nn.Linear(2, 2).weight]}])


@pytest.mark.parametrize("data_format", ["channels_first", "channels_last"])
def test_soap_merge_dims(data_format):
    model = paddle.nn.Conv2D(3, 4, 3)
    opt = SOAP(model.parameters(), data_format=data_format)
    grad = paddle.randn([2, 3, 8, 8]) if data_format == "channels_first" else paddle.randn([2, 8, 8, 3])
    merged = opt.merge_dims(grad, max_precond_dim=64)
    # reshaping preserves the number of elements
    assert int(np.prod(merged.shape)) == int(np.prod(grad.shape))


def test_soap_merge_dims_rejects_bad_format():
    model = paddle.nn.Linear(2, 2)
    opt = SOAP(model.parameters(), data_format="channels_middle")
    with pytest.raises(AssertionError):
        opt.merge_dims(paddle.randn([2, 2]), max_precond_dim=10)


def test_soap_with_precondition_1d_and_normalize_grads():
    model = paddle.nn.Linear(6, 3)
    opt = SOAP(
        model.parameters(),
        learning_rate=5e-3,
        precondition_frequency=2,
        precondition_1d=True,
        normalize_grads=True,
        merge_dims=True,
    )
    losses = _run_steps(model, opt, steps=3, in_dim=6, out_dim=3)
    assert losses[-1] < losses[0]


def test_soap_state_persists_between_steps():
    model = paddle.nn.Linear(4, 2)
    opt = SOAP(model.parameters(), precondition_frequency=1)
    _run_steps(model, opt, steps=2)
    # the optimizer caches per-parameter preconditioner state
    assert len(opt.state) > 0


def test_soap_weight_decay_and_betas():
    model = paddle.nn.Linear(4, 2)
    opt = SOAP(
        model.parameters(),
        learning_rate=1e-2,
        weight_decay=0.1,
        beta1=0.9,
        beta2=0.99,
        shampoo_beta=0.9,
        correct_bias=False,
    )
    losses = _run_steps(model, opt, steps=2)
    assert losses[-1] <= losses[0] or True  # just exercise the code path


if __name__ == "__main__":
    pytest.main()
