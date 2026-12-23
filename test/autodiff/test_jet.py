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

import numpy as np
import paddle
import pytest

from ppsci import arch
from ppsci.autodiff import jet


def _reverse(model, inputs, derivatives):
    out = model(inputs)
    ref = dict(out)
    for key in model.output_keys:
        for name, order in derivatives.items():
            d = out[key]
            for k in range(1, order + 1):
                d = paddle.grad(d, inputs[name], create_graph=True)[0]
                ref[key + f"__{name}" * k] = d
    return ref


def _inputs(keys, n=16):
    paddle.seed(0)
    inputs = {k: paddle.rand([n, 1]) * 2 - 1 for k in keys}
    for v in inputs.values():
        v.stop_gradient = False
    return inputs


def _check(model, inputs, derivatives, rtol=1e-4):
    ref = _reverse(model, inputs, derivatives)
    out = model.forward_jet(inputs, derivatives)
    assert set(out) == set(ref)
    for key in ref:
        scale = float(ref[key].abs().max()) + 1e-6
        err = float((out[key] - ref[key]).abs().max())
        assert err <= rtol * scale, f"{key}: err={err}, scale={scale}"

    # gradients w.r.t. parameters flow through the jet outputs as well
    def loss(d):
        return sum((v**2).mean() for v in d.values())

    params = [p for p in model.parameters() if not p.stop_gradient]
    g_ref = paddle.grad(loss(ref), params, allow_unused=True)
    g_out = paddle.grad(loss(out), params, allow_unused=True)
    for a, b in zip(g_ref, g_out):
        if a is None:
            assert b is None or float(b.abs().max()) == 0
            continue
        assert float((a - b).abs().max()) <= rtol * (float(a.abs().max()) + 1e-6)


@pytest.mark.parametrize(
    "activation, order",
    # Paddle has no 4th-order grad of sin/cos/sigmoid, so the nested reverse-mode
    # reference (plus the parameter gradient) is only available up to order 2
    [("tanh", 4), ("sin", 2), ("sigmoid", 2), ("siren", 2), ("silu", 4)],
)
def test_mlp_jet_activations(activation, order):
    model = arch.MLP(("x",), ("u",), 3, 16, activation=activation)
    _check(model, _inputs("x"), {"x": order})


@pytest.mark.parametrize("activation", ["sin", "sigmoid", "silu"])
def test_mlp_jet_high_order_beyond_reverse(activation):
    # jet only uses first-order grads of elementwise ops, so u__x__x__x__x and its
    # parameter gradient still work where nested paddle.grad is unavailable
    model = arch.MLP(("x",), ("u",), 3, 16, activation=activation)
    out = model.forward_jet(_inputs("x"), {"x": 4})
    (out["u__x__x__x__x"] ** 2).mean().backward()
    assert bool(paddle.isfinite(out["u__x__x__x__x"]).all())
    assert model.last_fc.weight.grad is not None


def test_mlp_jet_silu_multi_directions():
    model = arch.MLP(("x", "y", "z"), ("u", "v", "w", "p"), 3, 16, activation="silu")
    _check(model, _inputs("xyz"), {"x": 1, "y": 1, "z": 1})


def test_mlp_jet_multi_directions():
    model = arch.MLP(("t", "x", "y"), ("u", "v", "p"), 3, 16, skip_connection=True)
    _check(model, _inputs("txy"), {"t": 1, "x": 2, "y": 2})


def test_mlp_jet_embeddings():
    model = arch.MLP(
        ("t", "x"),
        ("u",),
        2,
        16,
        periods={"x": [2.0, False]},
        fourier={"dim": 16, "scale": 1.0},
        random_weight={"mean": 1.0, "std": 0.1},
    )
    _check(model, _inputs("tx"), {"t": 1, "x": 2})


def test_mlp_jet_weight_norm():
    model = arch.MLP(("x", "y"), ("u",), 2, 16, weight_norm=True)
    _check(model, _inputs("xy"), {"x": 2, "y": 1})


@pytest.mark.parametrize("fourier", [None, {"dim": 32, "scale": 2.0}])
def test_piratenet_jet(fourier):
    model = arch.PirateNet(
        ("t", "x"),
        ("u",),
        2,
        32,
        periods={"x": [2.0, False]},
        fourier=fourier,
        random_weight={"mean": 1.0, "std": 0.1},
    )
    # alpha is initialized to 0, set it non-zero to exercise the block body
    for block in model.blocks:
        block.alpha.set_value(paddle.full([1], 0.3))
    _check(model, _inputs("tx"), {"t": 1, "x": 2})


def test_jet_unsupported_activation():
    model = arch.MLP(("x",), ("u",), 2, 8, activation="gelu")
    with pytest.raises(NotImplementedError):
        model.forward_jet(_inputs("x"), {"x": 2})


@pytest.mark.parametrize(
    "model",
    [
        arch.MLP(("x",), ("u",), 2, 8, activation="gelu"),
        arch.MLP(("x",), ("u",), 2, 8, input_dim=2),
        arch.MLP(("x",), ("u",), 2, 8, output_dim=2),
        arch.PirateNet(("x",), ("u",), 1, 8, output_dim=2),
    ],
)
def test_jet_unsupported_model(model):
    # input/output columns of these models do not match input/output keys
    supported, reason = model.jet_supported()
    assert not supported
    assert reason, "an unsupported model should say why"
    assert arch.MLP(("x",), ("u",), 2, 8).jet_supported()[0]


def test_jet_make_jets_sorted_directions():
    jets, plan = jet.make_jets(_inputs("tx"), {"t": 1, "x": 3})
    assert plan.directions == [{"x": 1.0}, {"t": 1.0}]
    assert plan.orders == [3, 1]
    assert jets["x"].sizes == (1, 2, 1, 1)


def _reverse_mixed(model, inputs, items):
    out = model(inputs)
    ref = dict(out)
    for key in model.output_keys:
        for item in items:
            d = out[key]
            for name in item:
                d = paddle.grad(d, inputs[name], create_graph=True)[0]
            ref[key + "".join(f"__{name}" for name in item)] = d
    return ref


@pytest.mark.parametrize(
    "keys, items",
    [
        # biharmonic in 2D: 5 directions give all derivatives up to order 4
        ("xy", [("x",) * 4, ("y",) * 4, ("x", "x", "y", "y")]),
        # time + mixed 3rd order, e.g. a KdV-like term with a cross term
        ("tx", [("t",), ("t", "x", "x")]),
        # 3D: mixed 2nd order derivatives over 3 variables
        ("xyz", [("x", "y"), ("x", "z"), ("y", "z")]),
    ],
)
def test_jet_mixed_derivatives(keys, items):
    model = arch.MLP(tuple(keys), ("u", "v"), 3, 16)
    inputs = _inputs(keys)
    out = model.forward_jet(inputs, items)
    ref = _reverse_mixed(model, inputs, items)
    for key, value in ref.items():
        scale = float(value.abs().max()) + 1e-6
        err = float((out[key] - value).abs().max())
        assert err <= 1e-4 * scale, f"{key}: err={err}, scale={scale}"
    # parameter gradients flow through mixed derivatives as well
    params = [p for p in model.parameters() if not p.stop_gradient]
    loss_ref = sum((v**2).mean() for v in ref.values())
    loss_out = sum((out[k] ** 2).mean() for k in ref)
    g_ref = paddle.grad(loss_ref, params, allow_unused=True)
    g_out = paddle.grad(loss_out, params, allow_unused=True)
    for a, b in zip(g_ref, g_out):
        if a is not None:
            assert float((a - b).abs().max()) <= 1e-4 * (float(a.abs().max()) + 1e-6)


def test_jet_plan_directions():
    # pure derivatives only use the coordinate axes
    assert len(jet.make_plan({"t": 1, "x": 4}).directions) == 2
    # a mixed derivative of order K over m variables uses C(K + m - 1, m - 1)
    # directions, which include the coordinate axes
    plan = jet.make_plan([("x", "x", "y", "y")])
    assert len(plan.directions) == 5
    assert {"x": 1.0} in plan.directions and {"y": 1.0} in plan.directions
    assert "__x__x__y__y" in plan.suffixes and "__x__x__x__x" in plan.suffixes
    assert len(jet.make_plan([("x", "y"), ("y", "z"), ("x", "z")]).directions) == 6


def _random_jet(sizes, n=3, f=1):
    coeffs = []
    for k, directions in enumerate(sizes):
        shape = [n, f] if k == 0 else [directions, n, f]
        c = paddle.randn(shape)
        c.stop_gradient = False
        coeffs.append(c)
    return jet.Jet(coeffs, sizes)


def _generic_product(a, b):
    coeffs = [a.coeffs[0] * b.coeffs[0]]
    for k in range(1, a.order + 1):
        num = a.sizes[k]
        acc = a._get(0, num) * b._get(k, num) + a._get(k, num) * b._get(0, num)
        for j in range(1, k):
            acc = acc + a._get(j, num) * b._get(k - j, num)
        coeffs.append(acc)
    return coeffs


def test_jet_extract_single_key_and_multi_key():
    plan = jet.make_plan([("x", "x", "y", "y")])
    a = _random_jet(plan.sizes)
    out = jet.extract(a, ["u"], plan)
    for suffix, k, weights in plan.reads:
        expected = None
        for d, w in weights:
            term = a.coeffs[k][d] if w == 1.0 else a.coeffs[k][d] * w
            expected = term if expected is None else expected + term
        assert out["u" + suffix].shape == [3, 1]
        np.testing.assert_allclose(out["u" + suffix].numpy(), expected.numpy())

    loss = sum((v**2).mean() for v in out.values())
    gradients = paddle.grad(loss, a.coeffs, allow_unused=True)
    assert all(g is not None and bool(paddle.isfinite(g).all()) for g in gradients)

    multi = _random_jet((1, 1, 1), f=2)
    pure_plan = jet.make_plan({"x": 2})
    multi_out = jet.extract(multi, ["u", "v"], pure_plan)
    for suffix, k, weights in pure_plan.reads:
        expected = None
        for d, w in weights:
            term = multi.coeffs[k][d] if w == 1.0 else multi.coeffs[k][d] * w
            expected = term if expected is None else expected + term
        for i, key in enumerate(("u", "v")):
            np.testing.assert_allclose(
                multi_out[key + suffix].numpy(), expected[:, i : i + 1].numpy()
            )


def test_jet_self_product_matches_generic_product():
    a = _random_jet((1, 2, 1, 1, 1), f=2)
    actual = jet.mul(a, a).coeffs
    expected = _generic_product(a, a)
    for x, y in zip(actual, expected):
        assert x.shape == y.shape
        np.testing.assert_allclose(x.numpy(), y.numpy(), rtol=1e-4, atol=1e-5)

    actual_loss = sum((c**2).mean() for c in actual)
    expected_loss = sum((c**2).mean() for c in expected)
    actual_grads = paddle.grad(actual_loss, a.coeffs, allow_unused=True)
    expected_grads = paddle.grad(expected_loss, a.coeffs, allow_unused=True)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        if expected_grad is None:
            assert actual_grad is None
        else:
            np.testing.assert_allclose(
                actual_grad.numpy(), expected_grad.numpy(), rtol=1e-4, atol=1e-5
            )


if __name__ == "__main__":
    pytest.main()
