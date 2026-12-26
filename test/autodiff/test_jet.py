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


@pytest.mark.parametrize("skip_connection", [False, True])
@pytest.mark.parametrize("fourier", [None, {"dim": 16, "scale": 1.0}])
def test_modified_mlp_jet(skip_connection, fourier):
    model = arch.ModifiedMLP(
        ("t", "x"),
        ("u", "v"),
        num_layers=3,
        hidden_size=16,
        skip_connection=skip_connection,
        periods={"x": [2.0, False]},
        fourier=fourier,
        random_weight={"mean": 1.0, "std": 0.1},
    )
    _check(model, _inputs("tx"), {"t": 1, "x": 2})


def test_modified_mlp_jet_weight_norm():
    model = arch.ModifiedMLP(("x", "y"), ("u",), 2, 16, weight_norm=True)
    _check(model, _inputs("xy"), {"x": 2, "y": 1})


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
        arch.ModifiedMLP(("x",), ("u",), 2, 8, activation="gelu"),
        arch.ModifiedMLP(("x",), ("u",), 2, 8, input_dim=2),
        arch.ModifiedMLP(("x",), ("u",), 2, 8, output_dim=2),
        arch.PirateNet(("x",), ("u",), 1, 8, output_dim=2),
        arch.SPINN(("t", "x"), ("u",), r=8, num_layers=2, hidden_size=8, activation="gelu"),
    ],
)
def test_jet_unsupported_model(model):
    # input/output columns of these models do not match input/output keys
    supported, reason = model.jet_supported()
    assert not supported
    assert reason, "an unsupported model should say why"


def test_jet_supported_models():
    assert arch.MLP(("x",), ("u",), 2, 8).jet_supported()[0]
    assert arch.ModifiedMLP(("x",), ("u",), 2, 8).jet_supported()[0]
    assert arch.SPINN(
        ("t", "x"), ("u",), r=8, num_layers=2, hidden_size=8
    ).jet_supported()[0]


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


def _spinn_ref_by_branch_grad(model, inputs, items):
    """Reference separable derivatives via 1D paddle.grad and explicit outer product."""
    d = len(model.input_keys)
    max_orders = [max(item.count(k) for item in items) for k in model.input_keys]
    branch_derivs = []
    for j, k in enumerate(model.input_keys):
        x_j = inputs[k]
        derivs_j = [model.branch_nets[j]({k: x_j})["f"]]
        for _ in range(max_orders[j]):
            prev = derivs_j[-1]
            derivs_j.append(
                paddle.concat(
                    [
                        paddle.grad(prev[:, c : c + 1], x_j, create_graph=True)[0]
                        for c in range(prev.shape[-1])
                    ],
                    axis=-1,
                )
            )
        branch_derivs.append(derivs_j)

    ref = {}
    for item in ((), *items):
        suffix = "".join(f"__{k}" for k in item)
        orders = tuple(item.count(k) for k in model.input_keys)
        for i, ok in enumerate(model.output_keys):
            st, ed = i * model.r, (i + 1) * model.r
            acc = branch_derivs[0][orders[0]][:, st:ed]
            for j in range(1, d):
                feat = branch_derivs[j][orders[j]][:, st:ed]
                acc = acc.unsqueeze(-2) * feat.reshape([1] * j + [-1, model.r])
            ref[ok + suffix] = acc.sum(-1, keepdim=True)
    return ref


def _assert_dict_close(actual, expected, rtol, atol):
    assert set(actual) == set(expected)
    for key, exp in expected.items():
        assert list(actual[key].shape) == list(exp.shape)
        np.testing.assert_allclose(
            actual[key].numpy(), exp.numpy(), rtol=rtol, atol=atol
        )


def test_spinn_jet_4d_unequal_axes_and_mixed_derivatives():
    prev_dtype = paddle.get_default_dtype()
    paddle.set_default_dtype("float64")
    try:
        paddle.seed(7)
        # num_layers=3 exercises skip_connection addition at i=2; periods on x and y
        # exercises period_embedding on both differentiated (x) and order-0 (y) axes.
        model = arch.SPINN(
            ("t", "x", "y", "z"),
            ("u", "v"),
            r=6,
            num_layers=3,
            hidden_size=10,
            skip_connection=True,
            periods={"x": (2.0, False), "y": (2.0, False)},
            fourier={"dim": 8, "scale": 1.0},
            random_weight={"mean": 1.0, "std": 0.1},
        )
        sizes = {"t": 3, "x": 4, "y": 5, "z": 2}
        inputs = {k: paddle.rand([n, 1]) * 2 - 1 for k, n in sizes.items()}
        for v in inputs.values():
            v.stop_gradient = False

        # Cover 1st-order time, 2nd-order pure, and 3rd-order mixed derivatives.
        items = [
            ("t",),
            ("t", "t"),
            ("x", "x"),
            ("y", "y"),
            ("z", "z"),
            ("y", "x", "x"),
            ("t", "x", "y"),
        ]
        out = model.forward_jet(inputs, items)
        ref = _spinn_ref_by_branch_grad(model, inputs, items)
        # Relaxed from 0.0 to 1e-12 in float64 because forward-mode Taylor jet with
        # matmul contraction uses a different op/reduction order than reverse paddle.grad.
        _assert_dict_close(out, ref, rtol=1e-12, atol=1e-12)

        # Verify parameter gradients flow identically through all mixed derivatives.
        params = [p for p in model.parameters() if not p.stop_gradient]
        g_out = paddle.grad(sum((out[k] ** 2).mean() for k in ref), params, allow_unused=True)
        g_ref = paddle.grad(sum((ref[k] ** 2).mean() for k in ref), params, allow_unused=True)
        for a, b in zip(g_out, g_ref):
            assert (a is None) == (b is None)
            if a is not None:
                # Same forward-vs-reverse float64 op-order rounding as outputs above.
                np.testing.assert_allclose(
                    a.numpy(), b.numpy(), rtol=1e-12, atol=1e-12
                )

        # Dict input with untouched axes (order == 0 on y with periods, z) and Plan input.
        out_dict = model.forward_jet(inputs, {"t": 1, "x": 2, "z": 0})
        ref_dict = _spinn_ref_by_branch_grad(model, inputs, [("t",), ("x",), ("x", "x")])
        _assert_dict_close(out_dict, ref_dict, rtol=1e-12, atol=1e-12)

        plan = jet.make_plan({"t": 1, "x": 2})
        out_plan = model.forward_jet(inputs, plan)
        _assert_dict_close(out_plan, out_dict, rtol=0.0, atol=0.0)
    finally:
        paddle.set_default_dtype(prev_dtype)


def test_spinn_jet_weight_norm_and_to_static():
    paddle.seed(13)
    spinn = arch.SPINN(
        ("t", "x", "y"), ("u",), r=6, num_layers=2, hidden_size=8, weight_norm=True
    )
    inputs = {"t": paddle.rand([3, 1]), "x": paddle.rand([4, 1]), "y": paddle.rand([2, 1])}
    derivs = (("t", "t"), ("x", "x"), ("y", "y"))
    eager_spinn = spinn.forward_jet(inputs, derivs)

    @paddle.jit.to_static(full_graph=True, backend=None)
    def static_spinn(t, x, y):
        return spinn.forward_jet({"t": t, "x": x, "y": y}, derivs)

    _assert_dict_close(
        static_spinn(inputs["t"], inputs["x"], inputs["y"]),
        eager_spinn,
        rtol=0.0,
        atol=0.0,
    )

    mod_mlp = arch.ModifiedMLP(("t", "x"), ("u",), num_layers=2, hidden_size=8)
    mlp_inputs = {"t": paddle.rand([4, 1]), "x": paddle.rand([4, 1])}
    mlp_plan = jet.make_plan({"t": 1, "x": 2})
    eager_mlp = mod_mlp.forward_jet(mlp_inputs, mlp_plan)

    @paddle.jit.to_static(full_graph=True, backend=None)
    def static_mlp(t, x):
        return mod_mlp.forward_jet({"t": t, "x": x}, mlp_plan)

    _assert_dict_close(
        static_mlp(mlp_inputs["t"], mlp_inputs["x"]), eager_mlp, rtol=0.0, atol=0.0
    )


def test_spinn_jet_1d_and_errors():
    prev_dtype = paddle.get_default_dtype()
    paddle.set_default_dtype("float64")
    try:
        paddle.seed(11)
        model_1d = arch.SPINN(("t",), ("u",), r=6, num_layers=2, hidden_size=8)
        t = paddle.rand([5, 1])
        t.stop_gradient = False
        out = model_1d.forward_jet({"t": t}, [("t", "t")])
        u = model_1d({"t": t})["u"]
        ut = paddle.grad(u, t, create_graph=True)[0]
        utt = paddle.grad(ut, t, create_graph=True)[0]
        assert list(out["u__t__t"].shape) == [5, 1]
        # Relaxed from 0.0 to 1e-12 in float64 due to forward-jet vs nested paddle.grad op order.
        np.testing.assert_allclose(
            out["u__t__t"].numpy(), utt.numpy(), rtol=1e-12, atol=1e-12
        )

        with pytest.raises(KeyError, match="Direction 'x' is not in inputs"):
            model_1d.forward_jet({"t": t}, [("x",)])
        with pytest.raises(ValueError, match="No derivative is given"):
            model_1d.forward_jet({"t": t}, [])
        with pytest.raises(ValueError, match="No derivative is given"):
            model_1d.forward_jet({"t": t}, {"t": 0})
        with pytest.raises(ValueError, match="must be non-negative"):
            model_1d.forward_jet({"t": t}, {"t": -1})

        model_1d.register_output_transform(lambda x, y: y)
        supported, reason = model_1d.jet_supported()
        assert not supported and "output transform" in reason
        with pytest.raises(NotImplementedError):
            model_1d.forward_jet({"t": t}, {"t": 1})
    finally:
        paddle.set_default_dtype(prev_dtype)


if __name__ == "__main__":
    pytest.main()
