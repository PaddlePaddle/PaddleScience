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

import sys

import numpy as np
import paddle
import pytest
import sympy as sp

import ppsci
from ppsci.utils import symbolic
from ppsci.utils.symbolic import JetNode


def test_multi_model_and_sdf():
    """Test lambdify with multiple models and precomputed SDF derivatives."""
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

    base_input = {
        "x": x_ten,
        "y": y_ten,
        "z": z_ten,
    }
    x_sp, y_sp, z_sp = ppsci.equation.PDE.create_symbols("x y z")
    f = sp.Function("f")(x_sp, y_sp, z_sp)
    model_f = ppsci.arch.MLP((x_sp.name, y_sp.name, z_sp.name), (f.name,), 3, 6)

    def random_derivative(state):
        ret = f
        for k in range(4):
            if state & (1 << k):
                ret = ret.diff(x_sp)
            else:
                ret = ret.diff(y_sp)
        return ret

    rng = np.random.default_rng(2023)
    try:
        for _ in range(100):
            targets = [
                random_derivative(int(rng.integers(0, 1 << 4))) for _ in range(4)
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

            data_fuse = dict(base_input)
            outputs_fuse = [eq(data_fuse) for eq in eqs_fuse]
            ppsci.autodiff.clear()

            data_expected = dict(base_input)
            outputs_expected = [eq(data_expected) for eq in eqs_expected]

            for out_fuse, out_expected in zip(outputs_fuse, outputs_expected):
                assert out_fuse is not out_expected
                np.testing.assert_allclose(
                    out_fuse.numpy(), out_expected.numpy(), rtol=0.0, atol=0.0
                )
            ppsci.autodiff.clear()
    finally:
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
        ppsci.arch.ModifiedMLP(("x",), ("u",), 2, 16, activation="stan"),
    ]
    data = {"x": paddle.rand([16, 1])}
    data["x"].stop_gradient = False
    for i, model in enumerate(models):
        func = ppsci.lambdify(expr, model, **kwargs)
        has_jet = any(isinstance(n, JetNode) for n in func.callable_nodes)
        # MLP and ModifiedMLP with tanh support jet; stan activations fall back
        assert has_jet == (jet is True and i in (0, 1))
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


def test_lambdify_jet_min_deriv_order(monkeypatch):
    """Models may declare `jet_min_deriv_order` (e.g. SPINN sets 1) to enable jet
    for lower-order derivatives when jet=True, while default models still use 3."""
    paddle.seed(2023)
    t, x, y = sp.symbols("t x y")
    u = sp.Function("u")(t, x, y)
    pde_expr = u.diff(t, 2) - u.diff(x, 2) - u.diff(y, 2) + u**2
    ic_expr = u.diff(t)

    spinn = ppsci.arch.SPINN(("t", "x", "y"), ("u",), r=8, num_layers=2, hidden_size=12)
    assert spinn.jet_min_deriv_order == 1

    # jet=False keeps jet off even when jet_min_deriv_order == 1
    assert not any(
        isinstance(n, JetNode)
        for n in ppsci.lambdify(ic_expr, spinn, jet=False).callable_nodes
    )

    pde_func = ppsci.lambdify(pde_expr, spinn, fuse_derivative=True, jet=True)
    ic_func = ppsci.lambdify(ic_expr, spinn, fuse_derivative=True, jet=True)
    assert any(isinstance(n, JetNode) for n in pde_func.callable_nodes)
    assert any(isinstance(n, JetNode) for n in ic_func.callable_nodes)

    data = {"t": paddle.rand([3, 1]), "x": paddle.rand([4, 1]), "y": paddle.rand([2, 1])}
    num_grads = []
    orig_grad = paddle.grad
    monkeypatch.setattr(
        paddle,
        "grad",
        lambda *args, **kwargs: num_grads.append(1) or orig_grad(*args, **kwargs),
    )
    pde_out = pde_func({**data})
    ic_out = ic_func({**data})
    monkeypatch.undo()
    ppsci.autodiff.clear()
    assert len(num_grads) == 0

    ref_pde_jet = spinn.forward_jet(data, {"t": 2, "x": 2, "y": 2})
    ref_pde = (
        ref_pde_jet["u__t__t"]
        - ref_pde_jet["u__x__x"]
        - ref_pde_jet["u__y__y"]
        + ref_pde_jet["u"] * ref_pde_jet["u"]
    )
    ref_ic = spinn.forward_jet(data, {"t": 1})["u__t"]
    # SymPy canonicalizes Add summand order relative to left-to-right Python
    # arithmetic, introducing ~1 ULP float32 rounding difference (~1e-9).
    np.testing.assert_allclose(pde_out.numpy(), ref_pde.numpy(), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(ic_out.numpy(), ref_ic.numpy(), rtol=0.0, atol=0.0)


def test_lambdify_models_none_with_sdf():
    x = sp.Symbol("x")
    sdf = sp.Function("sdf")(x)
    func = ppsci.lambdify(sdf * 2 + x, models=None)
    x_t = paddle.to_tensor([[1.0], [2.0]])
    sdf_t = paddle.to_tensor([[3.0], [4.0]])
    out = func({"x": x_t, "sdf": sdf_t})
    np.testing.assert_allclose(out.numpy(), np.array([[7.0], [10.0]]))


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize(
    ("second_arg", "zero_val"),
    [
        (None, 0.5),
        (1, 1.0),
        (0, 0.0),
    ],
)
def test_lambdify_heaviside(dtype, second_arg, zero_val):
    x = sp.Symbol("x")
    expr = sp.Heaviside(x) if second_arg is None else sp.Heaviside(x, second_arg)
    func = ppsci.lambdify(expr, models=None)
    x_t = paddle.to_tensor([[-2.0], [0.0], [3.0]], dtype=dtype)
    out = func({"x": x_t})
    assert out.dtype == x_t.dtype
    expected = np.array([[0.0], [zero_val], [1.0]], dtype=dtype)
    np.testing.assert_allclose(out.numpy(), expected, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("fuse_derivative", [False, True])
def test_lambdify_create_graph_false_higher_order_and_mixed(fuse_derivative):
    class _PolyModel(ppsci.arch.Arch):
        def __init__(self):
            super().__init__()
            self.input_keys = ("x", "y")
            self.output_keys = ("u",)

        def forward(self, data_dict):
            x_in = data_dict["x"]
            y_in = data_dict["y"]
            return {"u": (x_in * x_in * x_in * x_in) * (y_in * y_in)}

    model = _PolyModel()
    x, y = sp.symbols("x y")
    u = sp.Function("u")(x, y)

    x_np = np.array([[1.0], [2.0], [-1.0], [3.0]], dtype=np.float64)
    y_np = np.array([[2.0], [-1.0], [3.0], [2.0]], dtype=np.float64)

    def _make_inputs():
        x_t = paddle.to_tensor(x_np)
        y_t = paddle.to_tensor(y_np)
        x_t.stop_gradient = False
        y_t.stop_gradient = False
        return {"x": x_t, "y": y_t}

    analytic = {
        "u__x": 4.0 * (x_np**3) * (y_np**2),
        "u__x__x": 12.0 * (x_np**2) * (y_np**2),
        "u__x__x__x": 24.0 * x_np * (y_np**2),
        "u__x__x__x__x": 24.0 * (y_np**2),
        "u__x__y": 8.0 * (x_np**3) * y_np,
        "u__x__x__y": 24.0 * (x_np**2) * y_np,
        "u__y": 2.0 * (x_np**4) * y_np,
        "u__y__y": 2.0 * (x_np**4),
    }

    try:
        # 1. [u_x, u_xx]: exercises ad.py cache upgrade (fuse=False) and trie parent (fuse=True)
        eqs = ppsci.lambdify(
            [u.diff(x), u.diff(x, 2)],
            model,
            create_graph=False,
            fuse_derivative=fuse_derivative,
        )
        data = _make_inputs()
        out_ux = eqs[0](data)
        out_uxx = eqs[1](data)
        np.testing.assert_allclose(out_ux.numpy(), analytic["u__x"], rtol=0.0, atol=0.0)
        np.testing.assert_allclose(
            out_uxx.numpy(), analytic["u__x__x"], rtol=0.0, atol=0.0
        )
        assert out_uxx.stop_gradient is True
        if not fuse_derivative:
            assert out_ux.stop_gradient is True
        ppsci.autodiff.clear()

        # 2. Single-expression 3rd-order, 4th-order, and mixed derivatives
        for expr, key in (
            (u.diff(x, 3), "u__x__x__x"),
            (u.diff(x, 4), "u__x__x__x__x"),
            (u.diff(x).diff(y), "u__x__y"),
            (u.diff(x, 2).diff(y), "u__x__x__y"),
        ):
            fn = ppsci.lambdify(
                expr, model, create_graph=False, fuse_derivative=fuse_derivative
            )
            out = fn(_make_inputs())
            np.testing.assert_allclose(out.numpy(), analytic[key], rtol=0.0, atol=0.0)
            assert out.stop_gradient is True
            ppsci.autodiff.clear()

        # 3. Multi-expression cases that trigger derivative fusion when fuse_derivative=True
        for exprs, keys, leaf_indices in (
            ([u.diff(x, 3), u.diff(y)], ("u__x__x__x", "u__y"), (0,)),
            ([u.diff(x, 4), u.diff(y)], ("u__x__x__x__x", "u__y"), (0,)),
            ([u.diff(x).diff(y), u.diff(y, 2)], ("u__x__y", "u__y__y"), (0, 1)),
            ([u.diff(x, 2).diff(y), u.diff(y, 2)], ("u__x__x__y", "u__y__y"), (0, 1)),
        ):
            fns = ppsci.lambdify(
                exprs, model, create_graph=False, fuse_derivative=fuse_derivative
            )
            data = _make_inputs()
            outs = [fn(data) for fn in fns]
            for out, key in zip(outs, keys):
                np.testing.assert_allclose(
                    out.numpy(), analytic[key], rtol=0.0, atol=0.0
                )
            for idx in leaf_indices:
                assert outs[idx].stop_gradient is True
            ppsci.autodiff.clear()

        # 4. Sequential [u_x, u_y] (create_graph=False) then [u_xx, u_yy] (create_graph=False)
        # on the same data_dict exercises Jacobians list-input cache upgrade in ad.py
        fns_first = ppsci.lambdify(
            [u.diff(x), u.diff(y)],
            model,
            create_graph=False,
            fuse_derivative=fuse_derivative,
        )
        fns_second = ppsci.lambdify(
            [u.diff(x, 2), u.diff(y, 2)],
            model,
            create_graph=False,
            fuse_derivative=fuse_derivative,
        )
        data = _make_inputs()
        for fn, key in zip(fns_first, ("u__x", "u__y")):
            out = fn(data)
            np.testing.assert_allclose(out.numpy(), analytic[key], rtol=0.0, atol=0.0)
            assert out.stop_gradient is True
        for fn, key in zip(fns_second, ("u__x__x", "u__y__y")):
            out = fn(data)
            np.testing.assert_allclose(out.numpy(), analytic[key], rtol=0.0, atol=0.0)
            assert out.stop_gradient is True
        ppsci.autodiff.clear()

        # 5. Shared data_dict upgraded from create_graph=False to create_graph=True on
        # DerivativeNode populates model parameter grads instead of returning stale detached u__x
        mlp = ppsci.arch.MLP(("x",), ("u",), 2, 8)
        fn_eval = ppsci.lambdify(
            u.diff(x), mlp, create_graph=False, fuse_derivative=fuse_derivative
        )
        fn_train = ppsci.lambdify(
            u.diff(x), mlp, create_graph=True, fuse_derivative=False
        )
        shared_data = {"x": paddle.to_tensor([[0.5], [1.0]], dtype="float32")}
        shared_data["x"].stop_gradient = False
        out_eval = fn_eval(shared_data)
        assert out_eval.stop_gradient is True

        out_train = fn_train(shared_data)
        assert out_train.stop_gradient is False
        (out_train**2).mean().backward()
        # Final additive output bias drops out of du/dx; all other parameters get grads.
        grads_present = [p.grad is not None for p in mlp.parameters()]
        assert grads_present[:-1] == [True] * (len(grads_present) - 1)
        for param in mlp.parameters()[:-1]:
            assert bool(paddle.all(paddle.isfinite(param.grad)))
        ppsci.autodiff.clear()

        # 6. Precomputed non-differentiable sdf__x is preserved when create_graph=True
        sdf = sp.Function("sdf")(x)
        fn_sdf = ppsci.lambdify(sdf.diff(x), create_graph=True, fuse_derivative=False)
        precomputed_sdf_x = paddle.to_tensor([[1.0], [-1.0]], dtype="float32")
        sdf_data = {
            "x": paddle.to_tensor([[0.5], [1.0]], dtype="float32"),
            "sdf": paddle.to_tensor([[0.2], [0.4]], dtype="float32"),
            "sdf__x": precomputed_sdf_x,
        }
        assert fn_sdf(sdf_data) is precomputed_sdf_x
    finally:
        ppsci.autodiff.clear()


def test_visualize_graph_missing_pygraphviz_chains_cause(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "pygraphviz", None)
    with pytest.raises(ModuleNotFoundError, match="pygraphviz") as exc_info:
        symbolic._visualize_graph([], str(tmp_path / "graph"))
    assert isinstance(exc_info.value.__cause__, ModuleNotFoundError)


if __name__ == "__main__":
    pytest.main()
