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

import numpy as np
import paddle
import pytest

from ppsci.optimizer import LBFGS
from ppsci.optimizer import SGD
from ppsci.optimizer import SOAP
from ppsci.optimizer import Adam
from ppsci.optimizer import AdamW
from ppsci.optimizer import Momentum
from ppsci.optimizer import OptimizerList
from ppsci.optimizer import RMSProp


def _make_model():
    # Linear(2, 4) + Linear(4, 1) -> 4 parameters, 17 elements in total.
    return paddle.nn.Sequential(
        paddle.nn.Linear(2, 4),
        paddle.nn.Linear(4, 1),
    )


def _assert_param_shape(optimizer):
    param_list = getattr(optimizer, "_parameter_list", None)
    if param_list is not None and param_list and isinstance(param_list[0], dict):
        # parameter groups (used when splitting params by weight decay)
        count = sum(len(group["params"]) for group in param_list)
        numel = sum(p.numel() for group in param_list for p in group["params"])
    else:
        count = len(param_list)
        numel = int(sum(p.numel() for p in param_list))
    assert count == 4
    assert numel == 17


def test_sgd_optimizer(device):
    optimizer = SGD(0.01)(_make_model())
    assert isinstance(optimizer, paddle.optimizer.SGD)
    assert optimizer.get_lr() == pytest.approx(0.01)
    _assert_param_shape(optimizer)


def test_momentum_optimizer(device):
    optimizer = Momentum(0.02, 0.9)(_make_model())
    assert isinstance(optimizer, paddle.optimizer.Momentum)
    assert optimizer.get_lr() == pytest.approx(0.02)
    _assert_param_shape(optimizer)


def test_adam_optimizer(device):
    optimizer = Adam(0.03)(_make_model())
    assert isinstance(optimizer, paddle.optimizer.Adam)
    assert optimizer.get_lr() == pytest.approx(0.03)
    _assert_param_shape(optimizer)


def test_adamw_optimizer(device):
    model = _make_model()
    with paddle.no_grad():
        for param in model.parameters():
            param.set_value(paddle.ones_like(param))
    wrapper = AdamW(0.25, weight_decay=0.5, no_weight_decay_name="bias")
    optimizer = wrapper(model)

    assert isinstance(optimizer, paddle.optimizer.AdamW)
    assert optimizer.get_lr() == pytest.approx(0.25)
    # NOTE: use canonical parameter names (p.name), not named_parameters keys.
    for param in model.parameters():
        is_weight = param.name.endswith("w_0")
        assert optimizer._apply_decay_param_fun(param.name) is is_weight

    # Zero gradients isolate decoupled weight decay: 1.0 - 0.25 * 0.5 = 0.875 (exact in float32).
    loss = 0.0 * model(paddle.ones((2, 2), dtype="float32")).sum()
    loss.backward()
    optimizer.step()
    for param in model.parameters():
        expected = 0.875 if param.name.endswith("w_0") else 1.0
        np.testing.assert_allclose(
            param.numpy(),
            np.full(param.shape, expected, dtype=np.float32),
            rtol=0.0,
            atol=0.0,
        )


def test_optimizer_weight_decay_and_grad_clip_step(device):
    model = _make_model()
    optimizer = SGD(
        1e-2,
        weight_decay=1e-4,
        grad_clip=paddle.nn.ClipGradByGlobalNorm(0.5),
    )(model)

    before = [param.clone() for param in model.parameters()]
    output = model(paddle.ones((3, 2), dtype="float32"))
    loss = (output**2).mean()
    loss.backward()
    optimizer.step()
    optimizer.clear_grad()

    assert any(
        not bool(paddle.equal_all(old, new).item())
        for old, new in zip(before, model.parameters())
    )
    assert optimizer.get_lr() == pytest.approx(1e-2)
    # clear_grad zeroes gradients (Paddle keeps zero tensors rather than None).
    for param in model.parameters():
        assert param.grad is not None
        assert float(param.grad.abs().max()) == pytest.approx(0.0)


def test_optimizer_list(device):
    model = _make_model()
    adam = Adam(1e-2)(model)
    sgd = SGD(1e-3)(model)
    optimizer_list = OptimizerList((adam, sgd))

    assert len(optimizer_list) == 2
    assert optimizer_list.get_lr() == pytest.approx(1e-2)
    assert optimizer_list[0] is adam
    assert list(optimizer_list) == [adam, sgd]

    state_dicts = optimizer_list.state_dict()
    assert len(state_dicts) == 2
    optimizer_list.set_state_dict(state_dicts)

    output = model(paddle.ones((2, 2), dtype="float32"))
    (output**2).mean().backward()
    optimizer_list.step()
    optimizer_list.clear_grad()
    for param in model.parameters():
        assert param.grad is not None
        assert float(param.grad.abs().max()) == 0.0

    output = model(paddle.ones((2, 2), dtype="float32"))
    (output**2).mean().backward()
    optimizer_list.clear_grad(set_to_zero=False)
    for param in model.parameters():
        assert param.grad is None


def test_optimizer_list_rejects_lbfgs(device):
    model = _make_model()
    with pytest.raises(ValueError, match="LBFGS is not supported"):
        OptimizerList((LBFGS()(model),))


def test_momentum_with_no_weight_decay_name(device):
    """`no_weight_decay_name` splits parameters into two decay groups."""
    model = _make_model()
    optimizer = Momentum(0.02, 0.9, weight_decay=1e-4, no_weight_decay_name="bias")(
        model
    )

    assert isinstance(optimizer, paddle.optimizer.Momentum)
    _assert_param_shape(optimizer)


def test_momentum_accepts_model_tuple(device):
    model_a = paddle.nn.Linear(2, 4)
    model_b = paddle.nn.Linear(4, 1)
    optimizer = Momentum(0.02, 0.9)((model_a, model_b))
    assert len(optimizer._parameter_list) == 4


def test_rmsprop_optimizer(device):
    optimizer = RMSProp(0.01, rho=0.9, momentum=0.1)(_make_model())
    assert isinstance(optimizer, paddle.optimizer.RMSProp)
    assert optimizer.get_lr() == pytest.approx(0.01)
    _assert_param_shape(optimizer)


def test_adam_optimizer_amsgrad_kwarg_is_forwarded_when_supported(device):
    """`amsgrad` is only forwarded for Paddle builds that expose it."""
    import inspect

    optimizer = Adam(0.01, amsgrad=True)(_make_model())
    assert isinstance(optimizer, paddle.optimizer.Adam)
    if "amsgrad" in inspect.signature(paddle.optimizer.Adam.__init__).parameters:
        assert optimizer._amsgrad is True


def test_adamw_one_dim_param_no_weight_decay(device):
    """1-D params (biases) are excluded from decay when the flag is set."""
    model = _make_model()
    with paddle.no_grad():
        for param in model.parameters():
            param.set_value(paddle.ones_like(param))
    wrapper = AdamW(0.25, weight_decay=0.5, one_dim_param_no_weight_decay=True)
    optimizer = wrapper(model)

    assert isinstance(optimizer, paddle.optimizer.AdamW)
    for param in model.parameters():
        is_1d = len(param.shape) == 1
        assert optimizer._apply_decay_param_fun(param.name) is (not is_1d)

    loss = 0.0 * model(paddle.ones((2, 2), dtype="float32")).sum()
    loss.backward()
    optimizer.step()
    for param in model.parameters():
        expected = 1.0 if len(param.shape) == 1 else 0.875
        np.testing.assert_allclose(
            param.numpy(),
            np.full(param.shape, expected, dtype=np.float32),
            rtol=0.0,
            atol=0.0,
        )


def test_adamw_wrapper_reuse_keeps_filters_independent(device):
    """Reusing one AdamW wrapper across two models keeps each optimizer filter independent."""
    model_a = _make_model()
    model_b = _make_model()
    for model in (model_a, model_b):
        with paddle.no_grad():
            for param in model.parameters():
                param.set_value(paddle.ones_like(param))

    wrapper = AdamW(0.25, weight_decay=0.5, no_weight_decay_name="bias")
    opt_a = wrapper(model_a)
    opt_b = wrapper(model_b)

    for model, opt in ((model_a, opt_a), (model_b, opt_b)):
        for param in model.parameters():
            is_weight = param.name.endswith("w_0")
            assert opt._apply_decay_param_fun(param.name) is is_weight

    for model, opt in ((model_a, opt_a), (model_b, opt_b)):
        loss = 0.0 * model(paddle.ones((2, 2), dtype="float32")).sum()
        loss.backward()
        opt.step()
        for param in model.parameters():
            expected = 0.875 if param.name.endswith("w_0") else 1.0
            np.testing.assert_allclose(
                param.numpy(),
                np.full(param.shape, expected, dtype=np.float32),
                rtol=0.0,
                atol=0.0,
            )


def test_lbfgs_optimizer(device):
    from ppsci.optimizer.lbfgs import LBFGS as LBFGSImpl

    model = _make_model()
    optimizer = LBFGS(learning_rate=0.5, max_iter=3)(model)
    assert isinstance(optimizer, LBFGSImpl)
    assert optimizer.__class__.__name__ == "LBFGS"
    assert optimizer.max_iter == 3
    assert optimizer.max_eval == 3
    assert optimizer.get_lr() == pytest.approx(0.5)
    _assert_param_shape(optimizer)


def test_soap_optimizer(device):
    optimizer = SOAP(0.01)(_make_model())
    assert optimizer.__class__.__name__ == "SOAP"
    assert optimizer.get_lr() == pytest.approx(0.01)


def test_optimizer_list_setitem_is_read_only(device):
    model = _make_model()
    optimizer_list = OptimizerList((Adam(1e-2)(model),))
    with pytest.raises(NotImplementedError, match="Can not modify any item"):
        optimizer_list[0] = Adam(1e-3)(model)


def test_optimizers_handle_none_model_list():
    """model_list=None must not wrap into (None,) and must reach static-graph checks."""
    # Dygraph mode: Paddle raises its own parameters=None AttributeError (not None.parameters()).
    for opt_wrapper in (
        SGD(0.01),
        Momentum(0.01, 0.9),
        Adam(0.01),
        RMSProp(0.01),
        AdamW(0.01),
        LBFGS(1.0),
        SOAP(0.01),
    ):
        with pytest.raises(AttributeError, match="parameters argument"):
            opt_wrapper(None)

    # Static-graph no_weight_decay guards must now be reachable instead of dead code.
    for empty_models in (None, []):
        with pytest.raises(ValueError, match="does not support setting"):
            AdamW(0.01, one_dim_param_no_weight_decay=True)(empty_models)
        with pytest.raises(ValueError, match="does not support setting"):
            AdamW(0.01, no_weight_decay_name="bias")(empty_models)
        with pytest.raises(ValueError, match="does not support setting"):
            Momentum(0.01, 0.9, no_weight_decay_name="bias")(empty_models)

    # Static mode: SGD/Momentum/Adam/RMSProp/AdamW accept model_list=None cleanly.
    paddle.enable_static()
    try:
        assert isinstance(SGD(0.01)(None), paddle.optimizer.SGD)
        assert isinstance(Momentum(0.01, 0.9)(None), paddle.optimizer.Momentum)
        assert isinstance(Adam(0.01)(None), paddle.optimizer.Adam)
        assert isinstance(RMSProp(0.01)(None), paddle.optimizer.RMSProp)
        assert isinstance(AdamW(0.01)(None), paddle.optimizer.AdamW)
    finally:
        paddle.disable_static()


if __name__ == "__main__":
    pytest.main()
