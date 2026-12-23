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

"""Tests for MTL loss aggregators."""

import numpy as np
import paddle
import pytest

from ppsci.loss import mtl


def test_sum_returns_exact_sum(device):
    aggregator = mtl.Sum()
    losses = {
        "a": paddle.to_tensor(1.0),
        "b": paddle.to_tensor(2.0),
        "c": paddle.to_tensor(3.0),
    }
    np.testing.assert_allclose(float(aggregator(losses)), 6.0, atol=1e-6)


def test_sum_single_loss(device):
    aggregator = mtl.Sum()
    loss = paddle.to_tensor(2.5)
    result = aggregator({"a": loss}, step=3)
    np.testing.assert_allclose(float(result), 2.5, atol=1e-6)
    assert aggregator.step == 3


def test_sum_step_stored(device):
    aggregator = mtl.Sum()
    aggregator({"a": paddle.to_tensor(1.0)}, step=7)
    assert aggregator.step == 7


def test_sum_empty_losses_raises(device):
    aggregator = mtl.Sum()
    with pytest.raises(AssertionError, match="can not be empty"):
        aggregator({})


def test_sum_gradient_flows(device):
    aggregator = mtl.Sum()
    a = paddle.to_tensor(1.0, stop_gradient=False)
    b = paddle.to_tensor(2.0, stop_gradient=False)
    result = aggregator({"a": a, "b": b})
    result.backward()

    np.testing.assert_allclose(a.grad.numpy(), 1.0)
    np.testing.assert_allclose(b.grad.numpy(), 1.0)


def test_sum_should_persist(device):
    assert mtl.Sum.should_persist is False


def test_sum_is_proper_nn_layer(device):
    aggregator = mtl.Sum()

    # Sum should still be a valid nn.Layer even though it does not need a model.
    assert aggregator.model is None
    assert "Sum" in repr(aggregator)
    assert list(aggregator.parameters()) == []
    assert dict(aggregator.state_dict()) == {}


def test_grad_norm_does_not_touch_param_grads(device):
    """GradNorm must compute per-loss grad norms without polluting `.grad`."""
    model = paddle.nn.Sequential(
        paddle.nn.Linear(2, 8), paddle.nn.Tanh(), paddle.nn.Linear(8, 2)
    )
    aggregator = mtl.GradNorm(model, num_losses=2, update_freq=1, momentum=0.5)
    x = paddle.randn([16, 2])
    out = model(x)
    losses = {
        "a": paddle.mean(out[:, :1] ** 2),
        "b": paddle.mean((out[:, 1:] - 1) ** 2),
    }

    aggregator(losses, step=0)

    # paddle.grad never accumulates into .grad, unlike the old backward()-based path.
    assert all(param.grad is None for param in model.parameters())
    # Weights are finite, non-negative and move away from the initial ones.
    weight = aggregator.weight.numpy()
    assert np.all(np.isfinite(weight)) and np.all(weight > 0)
    assert not np.allclose(weight, np.ones_like(weight))


def test_grad_norm_handles_unused_parameters(device):
    """A parameter that never contributes to one loss must not break the norms."""
    model = paddle.nn.Sequential(
        paddle.nn.Linear(2, 8), paddle.nn.Tanh(), paddle.nn.Linear(8, 2)
    )
    aggregator = mtl.GradNorm(model, num_losses=2, update_freq=1, momentum=0.5)
    x = paddle.randn([16, 2])
    out = model(x)
    # Loss "b" only depends on the first head column, so the 2nd column's last
    # layer parameters receive no gradient from it.
    losses = {"a": paddle.mean(out**2), "b": paddle.mean(out[:, :1] ** 2)}

    # total_loss is weighted by the weights BEFORE this step's update (both start at 1).
    total = aggregator(losses, step=0)

    assert np.all(np.isfinite(aggregator.weight.numpy()))
    np.testing.assert_allclose(
        float(total), float(losses["a"]) + float(losses["b"]), rtol=1e-6
    )


# --------------------------------------------------------------------------- #
# Other MTL aggregators
# --------------------------------------------------------------------------- #
def _agg_model():
    return paddle.nn.Sequential(
        paddle.nn.Linear(2, 8), paddle.nn.Tanh(), paddle.nn.Linear(8, 2)
    )


def _agg_losses(model):
    out = model(paddle.randn([16, 2]))
    return {
        "a": paddle.mean(out[:, :1] ** 2),
        "b": paddle.mean((out[:, 1:] - 1) ** 2),
    }


def test_pcgrad_aggregator(device):
    paddle.seed(0)
    model = _agg_model()
    aggregator = mtl.PCGrad(model)
    losses = _agg_losses(model)
    result = aggregator(losses, step=0)
    # PCGrad drives its own backward and returns itself for Solver; float() sums
    assert float(result) == pytest.approx(
        float(losses["a"]) + float(losses["b"]), rel=1e-5
    )


def test_agda_aggregator(device):
    paddle.seed(0)
    model = _agg_model()
    aggregator = mtl.AGDA(model, M=2, gamma=0.99)
    # AGDA expects two named losses; run past the first period to update weights
    for step in range(3):
        total = aggregator(_agg_losses(model), step=step)
        assert float(total) >= 0.0


def test_ntk_aggregator(device):
    paddle.seed(0)
    model = _agg_model()
    aggregator = mtl.NTK(model, num_losses=2, update_freq=1)
    for step in range(2):
        total = aggregator(_agg_losses(model), step=step)
    assert aggregator.weight.shape == [2]
    assert np.all(np.isfinite(aggregator.weight.numpy()))
    assert float(total) >= 0.0


def test_relobralo_aggregator(device):
    paddle.seed(0)
    model = _agg_model()
    aggregator = mtl.Relobralo(num_losses=2)
    for step in range(2):
        total = aggregator(_agg_losses(model), step=step)
    assert float(total) >= 0.0


def test_mtl_base_abstract_helpers(device):
    """The MTL base class exposes shared parameter helpers."""
    model = _agg_model()
    agg = mtl.Sum()
    assert agg.should_persist is False
    # Model-backed aggregators must exclude "model." keys from state_dict().
    gn = mtl.GradNorm(model, num_losses=2)
    sd = gn.state_dict()
    assert list(sd.keys()) == ["weight"]
    assert not any(k.startswith("model.") for k in sd)


@pytest.mark.parametrize("agg_cls", [mtl.GradNorm, mtl.NTK])
def test_grad_norm_and_ntk_backward_uses_pre_update_weights(agg_cls, device):
    """Forward and backward must both use the pre-update weights on update steps."""
    paddle.seed(0)
    model = _agg_model()
    x = paddle.randn([16, 2])
    out = model(x)
    losses = {
        "a": paddle.mean(out[:, :1] ** 2),
        "b": paddle.mean((out[:, 1:] - 1.0) ** 2),
    }

    # Reference gradients with initial weights [1.0, 1.0]
    ref_total = losses["a"] + losses["b"]
    ref_grads = paddle.grad(ref_total, model.parameters(), retain_graph=True)

    agg = agg_cls(model, num_losses=2, update_freq=1)
    total = agg(losses, step=0)
    # Weights must have updated away from [1.0, 1.0],
    # yet total.backward() must still match the pre-update weighted loss.
    assert not np.allclose(agg.weight.numpy(), np.ones([2]))
    total.backward()
    for p, ref_g in zip(model.parameters(), ref_grads):
        np.testing.assert_allclose(p.grad.numpy(), ref_g.numpy(), rtol=1e-5, atol=1e-5)


def test_agda_resume_at_nonzero_step_mod_m(device):
    """Starting or resuming AGDA when step % M != 0 must not divide by zero."""
    paddle.seed(0)
    model = _agg_model()
    agg = mtl.AGDA(model, M=10, gamma=0.99)
    losses = _agg_losses(model)
    agg(losses, step=3).backward()
    for p in model.parameters():
        assert p.grad is not None
        assert np.all(np.isfinite(p.grad.numpy()))


@pytest.mark.parametrize("agg_cls", [mtl.NTK, mtl.GradNorm])
def test_ntk_and_grad_norm_should_update_weight_and_update_freq_validation(
    agg_cls, device
):
    """NTK and GradNorm update weights on step % update_freq == 0 and reject <= 0."""
    model = _agg_model()
    agg = agg_cls(model, num_losses=2, update_freq=3)
    assert [agg.should_update_weight(s) for s in range(7)] == [
        True,
        False,
        False,
        True,
        False,
        False,
        True,
    ]

    for bad_freq in (0, -2):
        with pytest.raises(ValueError, match="update_freq must be a positive integer"):
            agg_cls(model, num_losses=2, update_freq=bad_freq)


@pytest.mark.parametrize("agg_cls", [mtl.PCGrad, mtl.AGDA])
def test_pcgrad_and_agda_reject_none_gradients_and_allow_frozen(agg_cls, device):
    """PCGrad/AGDA raise NotImplementedError on None trainable grads, but allow frozen params."""
    paddle.seed(7)
    x = paddle.randn([8, 2])

    # 1) Parameter unused by one of the losses (partial branch) raises NotImplementedError.
    class _PartialModel(paddle.nn.Layer):
        def __init__(self):
            super().__init__()
            self.shared = paddle.nn.Linear(2, 4)
            self.branch_b = paddle.nn.Linear(4, 1)

        def forward(self, inp):
            h = paddle.nn.functional.tanh(self.shared(inp))
            return h.sum(axis=-1), self.branch_b(h)

    partial_model = _PartialModel()
    out_a, out_b = partial_model(x)
    with pytest.raises(NotImplementedError, match="does not currently support"):
        agg_cls(partial_model)(
            {
                "a": paddle.mean((out_a - 1.0) ** 2),
                "b": paddle.mean((out_b + 0.5) ** 2),
            },
            step=0,
        ).backward()

    # 2) Trainable parameter unused by all losses also raises NotImplementedError.
    class _UnusedParamModel(paddle.nn.Layer):
        def __init__(self):
            super().__init__()
            self.net = paddle.nn.Linear(2, 2)
            self.unused = paddle.nn.Linear(2, 2)

        def forward(self, inp):
            return self.net(inp)

    unused_model = _UnusedParamModel()
    out = unused_model(x)
    with pytest.raises(NotImplementedError, match="does not currently support"):
        agg_cls(unused_model)(
            {
                "a": paddle.mean((out[:, :1] - 1.0) ** 2),
                "b": paddle.mean((out[:, 1:] + 0.5) ** 2),
            },
            step=0,
        ).backward()

    # 3) Frozen unused parameters (stop_gradient=True) are ignored and still succeed.
    for p in unused_model.unused.parameters():
        p.stop_gradient = True
    out = unused_model(x)
    agg_cls(unused_model)(
        {
            "a": paddle.mean((out[:, :1] - 1.0) ** 2),
            "b": paddle.mean((out[:, 1:] + 0.5) ** 2),
        },
        step=0,
    ).backward()
    for p in unused_model.net.parameters():
        assert p.grad is not None
        assert np.all(np.isfinite(p.grad.numpy()))
    for p in unused_model.unused.parameters():
        assert p.grad is None


@pytest.mark.parametrize("agg_cls", [mtl.GradNorm, mtl.NTK])
def test_grad_norm_and_ntk_float64_default_dtype(agg_cls, device):
    """GradNorm (including init_weights) and NTK must work under default float64."""
    prev_dtype = paddle.get_default_dtype()
    try:
        paddle.set_default_dtype("float64")
        paddle.seed(0)
        configs = (
            [{"init_weights": None}, {"init_weights": [1.0, 2.0]}]
            if agg_cls is mtl.GradNorm
            else [{}]
        )
        for kwargs in configs:
            model = _agg_model()
            agg = agg_cls(model, num_losses=2, update_freq=1, **kwargs)
            assert agg.weight.dtype == paddle.float64

            losses = _agg_losses(model)
            total = agg(losses, step=0)
            assert total.dtype == paddle.float64
            assert agg.weight.dtype == paddle.float64
            assert np.all(np.isfinite(agg.weight.numpy()))

            total.backward()
            for p in model.parameters():
                assert p.grad is not None
                assert p.grad.dtype == paddle.float64
                assert np.all(np.isfinite(p.grad.numpy()))
    finally:
        paddle.set_default_dtype(prev_dtype)


@pytest.mark.parametrize("agg_cls", [mtl.GradNorm, mtl.NTK])
def test_grad_norm_and_ntk_model_cast_to_float64_after_init(agg_cls, device):
    """Casting model to float64 after aggregator init must not fail on set_value."""
    paddle.seed(0)
    model = _agg_model()
    kwargs = {"init_weights": [1.0, 2.0]} if agg_cls is mtl.GradNorm else {}
    agg = agg_cls(model, num_losses=2, update_freq=1, **kwargs)
    assert agg.weight.dtype == paddle.float32
    init_weight = agg.weight.numpy().copy()

    model.to(dtype="float64")
    x = paddle.randn([16, 2], dtype="float64")
    out = model(x)
    losses = {
        "a": paddle.mean(out[:, :1] ** 2),
        "b": paddle.mean((out[:, 1:] - 1.0) ** 2),
    }

    total = agg(losses, step=0)
    assert agg.weight.dtype == paddle.float32
    assert np.all(np.isfinite(agg.weight.numpy()))
    assert not np.allclose(agg.weight.numpy(), init_weight)

    total.backward()
    for p in model.parameters():
        assert p.grad is not None
        assert np.all(np.isfinite(p.grad.numpy()))


@pytest.mark.parametrize("agg_cls", [mtl.GradNorm, mtl.NTK])
def test_grad_norm_and_ntk_zero_gradient_tasks(agg_cls, device):
    """Zero-gradient tasks produce finite weights, while disconnected tasks raise ValueError."""
    paddle.seed(0)
    model = _agg_model()
    x = paddle.randn([16, 2])
    out = model(x)

    # 1) One task has zero gradient tensors (0.0 * loss).
    agg_zero_grad = agg_cls(model, num_losses=2, update_freq=1)
    total_zero = agg_zero_grad(
        {
            "a": paddle.mean(out[:, :1] ** 2),
            "b": 0.0 * paddle.mean(out[:, 1:] ** 2),
        },
        step=0,
    )
    assert np.all(np.isfinite(agg_zero_grad.weight.numpy()))
    total_zero.backward()
    for p in model.parameters():
        assert p.grad is not None
        assert np.all(np.isfinite(p.grad.numpy()))

    # 2) One task has no gradient at all (all grads None -> fail fast).
    model.clear_gradients()
    out = model(x)
    agg_disconnected = agg_cls(model, num_losses=2, update_freq=1)
    with pytest.raises(
        ValueError, match="has no gradient with respect to any model parameter"
    ):
        agg_disconnected(
            {
                "a": paddle.mean(out[:, :1] ** 2),
                "b": paddle.zeros([], dtype=out.dtype),
            },
            step=0,
        )

    # 3) All tasks disconnected -> fail fast.
    agg_all_zero = agg_cls(model, num_losses=2, update_freq=1)
    with pytest.raises(
        ValueError, match="has no gradient with respect to any model parameter"
    ):
        agg_all_zero(
            {
                "a": paddle.zeros([], dtype=out.dtype),
                "b": paddle.zeros([], dtype=out.dtype),
            },
            step=0,
        )


@pytest.mark.parametrize("agg_cls", [mtl.PCGrad, mtl.AGDA])
def test_pcgrad_and_agda_retain_graph_and_detach(agg_cls, device):
    """backward(retain_graph=False) detaches self.losses while keeping float(agg); retain_graph=True allows repeat backward."""
    paddle.seed(0)

    # 1) Default retain_graph=False detaches stored losses while keeping float(agg) exact.
    model = _agg_model()
    agg = agg_cls(model)
    losses = _agg_losses(model)
    result = agg(losses, step=0)
    pre_total = float(result)
    result.backward()

    for p in model.parameters():
        assert p.grad is not None
        assert np.all(np.isfinite(p.grad.numpy()))
    np.testing.assert_allclose(float(result), pre_total, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(
        float(result), float(losses["a"] + losses["b"]), rtol=0.0, atol=0.0
    )
    for v in agg.losses.values():
        assert v.stop_gradient is True
        assert v.grad_fn is None
    # Caller's dict is not mutated in-place.
    for v in losses.values():
        assert v.stop_gradient is False
    # Calling backward() again fails because agg.losses was detached.
    with pytest.raises((NotImplementedError, ValueError, RuntimeError)):
        result.backward()

    # 2) retain_graph=True keeps self.losses attached so a second backward() succeeds.
    model_retain = _agg_model()
    agg_retain = agg_cls(model_retain)
    losses_retain = _agg_losses(model_retain)
    result_retain = agg_retain(losses_retain, step=0)
    expected_retain = float(result_retain)
    result_retain.backward(retain_graph=True)

    for v in agg_retain.losses.values():
        assert v.stop_gradient is False
        assert v.grad_fn is not None

    model_retain.clear_gradients()
    result_retain.backward(retain_graph=False)
    for p in model_retain.parameters():
        assert p.grad is not None
        assert np.all(np.isfinite(p.grad.numpy()))
    np.testing.assert_allclose(
        float(result_retain), expected_retain, rtol=0.0, atol=0.0
    )
    for v in agg_retain.losses.values():
        assert v.stop_gradient is True
        assert v.grad_fn is None
