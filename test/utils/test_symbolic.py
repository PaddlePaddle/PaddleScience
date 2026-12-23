# Copyright (c) 2023 PaddlePaddle Authors. All Rights Reserved.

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
import sympy as sp

import ppsci
from ppsci.utils.symbolic import JetNode


def test_multi_model_and_sdf():
    """Test for Vibration equation."""
    paddle.seed(2023)
    # construct symbolic equation
    x, y, z = sp.symbols("x y z")
    invars = (x, y, z)

    u = sp.Function("u")(*invars)
    v = sp.Function("v")(*invars)
    w = sp.Function("w")(*invars)
    p = sp.Function("p")(*invars)

    k = sp.Function("k")(u, v, w)
    ep = sp.Function("ep")(u, v, p)

    sdf = sp.Function("sdf")(*invars)
    sdf__x = sdf.diff(x)
    sdf__y = sdf.diff(y)
    sdf__z = sdf.diff(z)

    tmp1 = u * sdf + sdf__x * sdf__y - sdf__z
    tmp2 = ep * tmp1 * k
    out_var = tmp1 + tmp2

    model1 = ppsci.arch.MLP(
        (x.name, y.name, z.name), (u.name, v.name, w.name, p.name), 2, 8
    )
    model2 = ppsci.arch.MLP((u.name, v.name, w.name), (k.name,), 2, 6)
    model3 = ppsci.arch.MLP((u.name, v.name, p.name), (ep.name,), 2, 6)

    # translate symbolic equation to paddle function
    translated_func = ppsci.lambdify(
        out_var,
        (model1, model2, model3),
    )
    # prepare input dict
    geom = ppsci.geometry.Sphere([0, 0, 0], 2)
    input_dict = geom.sample_interior(
        100,
        compute_sdf_derivatives=True,
    )
    input_dict = {k: paddle.to_tensor(v) for k, v in input_dict.items()}
    input_dict_copy = {k: v for k, v in input_dict.items()}
    # compute out_var using translated function
    out_var_tensor = translated_func(input_dict)

    # compute out_var manually below
    uvwp = model1(input_dict_copy)
    u_eval, v_eval, w_eval, p_eval = (
        uvwp["u"],
        uvwp["v"],
        uvwp["w"],
        uvwp["p"],
    )
    k_eval = model2({**input_dict_copy, "u": u_eval, "v": v_eval, "w": w_eval})["k"]
    ep_eval = model3({**input_dict_copy, "u": u_eval, "v": v_eval, "p": p_eval})["ep"]
    sdf_eval = input_dict_copy["sdf"]
    sdf__x_eval = input_dict_copy["sdf__x"]
    sdf__y_eval = input_dict_copy["sdf__y"]
    sdf__z_eval = input_dict_copy["sdf__z"]

    tmp1_eval = u_eval * sdf_eval + sdf__x_eval * sdf__y_eval - sdf__z_eval
    tmp2_eval = ep_eval * tmp1_eval * k_eval
    out_var_reference = tmp1_eval + tmp2_eval

    np.testing.assert_allclose(
        out_var_tensor.numpy(), out_var_reference.numpy(), 1e-5, 1e-5
    )


def test_complicated_symbolic():
    paddle.seed(2023)
    x_ten = paddle.randn([32, 1])
    x_ten.stop_gradient = False
    y_ten = paddle.randn([32, 1])
    y_ten.stop_gradient = False
    z_ten = paddle.randn([32, 1])
    z_ten.stop_gradient = False

    input_data = {
        "x": x_ten,
        "y": y_ten,
        "z": z_ten,
    }
    x_sp, y_sp, z_sp = ppsci.equation.PDE.create_symbols("x y z")
    f = sp.Function("f")(x_sp, y_sp, z_sp)
    # g = sp.Function("g")(x_sp, y_sp, z_sp)
    model_f = ppsci.arch.MLP((x_sp.name, y_sp.name, z_sp.name), (f.name,), 3, 6)
    # model_g = ppsci.arch.MLP((x_sp.name, y_sp.name, z_sp.name), (f.name,), 3, 6)

    for test_id in range(100):

        def random_derivative(state):
            ret = f
            for k in range(4):
                if state & (1 << k):
                    ret = ret.diff(x_sp)
                else:
                    ret = ret.diff(y_sp)
            return ret

        state1 = np.random.randint(0, 1 << 4)
        state2 = np.random.randint(0, 1 << 4)
        state3 = np.random.randint(0, 1 << 4)
        state4 = np.random.randint(0, 1 << 4)
        targets = [
            random_derivative(state1),
            random_derivative(state2),
            random_derivative(state3),
            random_derivative(state4),
        ]
        eqs_fuse = ppsci.lambdify(
            targets,
            model_f,
            fuse_derivative=True,
        )
        eqs_expected = ppsci.lambdify(
            targets,
            model_f,
            fuse_derivative=False,
        )

        for i in range(len(targets)):
            output_fuse = eqs_fuse[i](input_data)
            output_expected = eqs_expected[i](input_data)
            np.testing.assert_allclose(output_fuse.numpy(), output_expected.numpy())
        ppsci.autodiff.clear()


@pytest.mark.parametrize("order", [2, 4])
def test_lambdify_jet_from_third_order(order, monkeypatch):
    paddle.seed(2023)
    t, x = sp.symbols("t x")
    u = sp.Function("u")(t, x)
    expr = u.diff(t) + u.diff(x, order) + u
    model = ppsci.arch.MLP(("t", "x"), ("u",), 2, 16)
    data = {"t": paddle.rand([16, 1]), "x": paddle.rand([16, 1])}
    for v in data.values():
        v.stop_gradient = False

    ref = ppsci.lambdify(expr, model, fuse_derivative=True)({**data})
    ppsci.autodiff.clear()

    # jet is only used when the highest derivative order is at least 3
    jet = order >= 3
    func = ppsci.lambdify(expr, model, fuse_derivative=True, jet=True)
    assert any(isinstance(n, JetNode) for n in func.callable_nodes) == jet

    num_grads = []
    grad = paddle.grad
    monkeypatch.setattr(
        paddle,
        "grad",
        lambda *args, **kwargs: num_grads.append(1) or grad(*args, **kwargs),
    )
    out = func({**data})
    monkeypatch.undo()
    ppsci.autodiff.clear()

    # jet computes all derivatives in the forward pass without paddle.grad
    assert (len(num_grads) == 0) == jet
    err = float((out - ref).abs().max())
    assert err <= 1e-4 * (float(ref.abs().max()) + 1e-6)


@pytest.mark.parametrize("jet", [None, True])
def test_lambdify_jet_opt_in_and_fallback(jet):
    """jet is off by default, and unsupported models fall back to reverse mode."""
    paddle.seed(2023)
    x = sp.Symbol("x")
    expr = sp.Function("u")(x).diff(x, 4)
    kwargs = {} if jet is None else {"jet": jet}
    models = [
        ppsci.arch.MLP(("x",), ("u",), 2, 16),
        ppsci.arch.ModifiedMLP(("x",), ("u",), 2, 16),
        ppsci.arch.MLP(("x",), ("u",), 2, 16, activation="stan"),
    ]
    data = {"x": paddle.rand([16, 1])}
    data["x"].stop_gradient = False
    for i, model in enumerate(models):
        func = ppsci.lambdify(expr, model, **kwargs)
        has_jet = any(isinstance(n, JetNode) for n in func.callable_nodes)
        # only the first model(MLP with tanh) supports jet
        assert has_jet == (jet is True and i == 0)
        out = func({**data})
        ppsci.autodiff.clear()
        ref = ppsci.lambdify(expr, model)({**data})
        ppsci.autodiff.clear()
        assert float((out - ref).abs().max()) <= 1e-4 * (float(ref.abs().max()) + 1e-6)


def test_lambdify_jet_to_static():
    paddle.seed(2023)
    x = sp.Symbol("x")
    model = ppsci.arch.MLP(("x",), ("u",), 2, 16)
    func = ppsci.lambdify(sp.Function("u")(x).diff(x, 4), model, jet=True)
    data = {"x": paddle.rand([16, 1])}
    data["x"].stop_gradient = False
    ref = func({**data})
    ppsci.autodiff.clear()

    @paddle.jit.to_static(full_graph=True)
    def static_func(x):
        return func({"x": x})

    out = static_func(data["x"])
    assert float((out - ref).abs().max()) <= 1e-4 * (float(ref.abs().max()) + 1e-6)


def test_lambdify_jet_with_mixed_derivative(monkeypatch):
    """With jet, pure derivatives and the mixed one u__x__x__y__y are all computed
    in the forward pass without paddle.grad, and parameter gradients still match."""
    paddle.seed(2023)
    model = ppsci.arch.MLP(("x", "y"), ("u",), 3, 16)
    expr = ppsci.equation.Biharmonic(dim=2, q=1.0, D=1.0).equations["biharmonic"]
    data = {"x": paddle.rand([32, 1]), "y": paddle.rand([32, 1])}
    for v in data.values():
        v.stop_gradient = False
    params = list(model.parameters())

    outs, grads = [], []
    for jet in (False, True):
        func = ppsci.lambdify(expr, model, fuse_derivative=True, jet=jet)
        assert any(isinstance(n, JetNode) for n in func.callable_nodes) == jet
        num_grads = []
        grad = paddle.grad
        monkeypatch.setattr(
            paddle,
            "grad",
            lambda *args, **kwargs: num_grads.append(1) or grad(*args, **kwargs),
        )
        out = func({**data})
        monkeypatch.undo()
        ppsci.autodiff.clear()
        assert (len(num_grads) == 0) == jet
        outs.append(out)
        grads.append(paddle.grad((out**2).mean(), params, allow_unused=True))
    assert float((outs[1] - outs[0]).abs().max()) <= 1e-4 * float(outs[0].abs().max())
    for a, b in zip(grads[0], grads[1]):
        if a is not None:
            assert float((b - a).abs().max()) <= 1e-4 * (float(a.abs().max()) + 1e-6)


def test_lambdify_unwraps_dataparallel_for_jet_and_to_static(monkeypatch):
    paddle.seed(2023)
    x = sp.Symbol("x")
    u_expr = sp.Function("u")(x).diff(x, 3)
    data = {"x": paddle.rand([16, 1])}
    data["x"].stop_gradient = False

    m1 = ppsci.arch.MLP(("x",), ("u",), 2, 16)
    dp1 = paddle.DataParallel(m1)
    func = ppsci.lambdify(u_expr, dp1, jet=True)
    assert any(isinstance(n, JetNode) for n in func.callable_nodes)

    num_grads = []
    orig_grad = paddle.grad
    monkeypatch.setattr(
        paddle,
        "grad",
        lambda *args, **kwargs: num_grads.append(1) or orig_grad(*args, **kwargs),
    )
    out = func({**data})
    monkeypatch.undo()
    ppsci.autodiff.clear()
    assert len(num_grads) == 0

    ref = ppsci.lambdify(u_expr, m1, jet=False)({**data})
    ppsci.autodiff.clear()
    assert float((out - ref).abs().max()) <= 1e-4 * (float(ref.abs().max()) + 1e-6)

    # Verify both ModelList<DataParallel> and DataParallel<ModelList> trace cleanly
    # under full_graph to_static without hitting DataParallel.forward.
    m2 = ppsci.arch.MLP(("x",), ("v",), 2, 16)
    dp1.input_keys, dp1.output_keys = m1.input_keys, m1.output_keys
    dp2 = paddle.DataParallel(m2)
    dp2.input_keys, dp2.output_keys = m2.input_keys, m2.output_keys
    coupled_expr = sp.Function("u")(x).diff(x, 3) + sp.Function("v")(x)
    ref_coupled = ppsci.lambdify(
        coupled_expr, ppsci.arch.ModelList((m1, m2)), jet=False
    )({**data})
    ppsci.autodiff.clear()

    for wrapped in (
        ppsci.arch.ModelList((dp1, dp2)),
        paddle.DataParallel(ppsci.arch.ModelList((m1, m2))),
    ):
        coupled_func = ppsci.lambdify(coupled_expr, wrapped, jet=True)
        assert any(isinstance(n, JetNode) for n in coupled_func.callable_nodes)

        @paddle.jit.to_static(full_graph=True)
        def static_coupled(x_in):
            return coupled_func({"x": x_in})

        static_out = static_coupled(data["x"])
        assert float((static_out - ref_coupled).abs().max()) <= 1e-4 * (
            float(ref_coupled.abs().max()) + 1e-6
        )


if __name__ == "__main__":
    pytest.main()
