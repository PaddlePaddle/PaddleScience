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

"""Tests for the less-exercised PDE subclasses."""

import numpy as np
import paddle
import pytest

import ppsci
from ppsci import arch
from ppsci import equation


def test_allen_cahn_equations():
    eps = 0.5
    pde = equation.AllenCahn(eps=eps)
    assert set(pde.equations) == {"allen_cahn"}

    # Exact traveling-wave solution: u(t, x) = 0.5 * (1 + tanh(alpha * x + beta * t))
    # satisfies u_t - eps^2 * u_xx + 5 * u^3 - 5 * u = 0 with alpha = sqrt(5 / 8) / eps,
    # beta = 15 / 4 (every PDE term is non-zero).
    alpha = float(np.sqrt(5.0 / 8.0) / eps)
    beta = 15.0 / 4.0

    class _AllenCahnWave(arch.Arch):
        def __init__(self):
            super().__init__()
            self.input_keys = ("t", "x")
            self.output_keys = ("u",)

        def forward(self, data):
            theta = alpha * data["x"] + beta * data["t"]
            return {"u": 0.5 * (1.0 + paddle.tanh(theta))}

    try:
        fn = ppsci.lambdify(pde.equations["allen_cahn"], _AllenCahnWave())
        t = paddle.to_tensor([[-0.3], [0.0], [0.4], [0.8]], dtype="float64")
        x = paddle.to_tensor([[-0.5], [0.2], [0.7], [-0.1]], dtype="float64")
        t.stop_gradient = False
        x.stop_gradient = False
        res = fn({"t": t, "x": x})
        assert list(res.shape) == [4, 1]
        # Float64 transcendental (tanh) derivative rounding is ~1e-15.
        np.testing.assert_allclose(res.numpy(), 0.0, rtol=0.0, atol=1e-14)
    finally:
        ppsci.autodiff.clear()


def test_allen_cahn_with_detach_keys():
    pde = equation.AllenCahn(eps=0.01, detach_keys=("u",))
    assert pde.detach_keys == ("u",)
    assert equation.DETACH_FUNC_NAME in str(pde.equations["allen_cahn"])


def test_heat_exchanger_equations():
    pde = equation.HeatExchanger(
        alpha_h=1.25, alpha_c=0.5, v_h=1.5, v_c=2.0, w_h=0.5, w_c=2.0
    )
    assert set(pde.equations) == {"heat_boundary", "cold_boundary", "wall"}

    # Exact coupled mode: (T_h, T_c, T_w) = (2, 0.5, 1) * exp(-0.5 * (x + t))
    # at qm_h = 0.75 (beta_h = 2.5) and qm_c = 2.0 (beta_c = 0.5).
    class _HeatExchangerMode(arch.Arch):
        def __init__(self):
            super().__init__()
            self.input_keys = ("x", "t", "qm_h", "qm_c")
            self.output_keys = ("T_h", "T_c", "T_w")

        def forward(self, data):
            mode = paddle.exp(-0.5 * data["x"] - 0.5 * data["t"])
            return {"T_h": 2.0 * mode, "T_c": 0.5 * mode, "T_w": mode}

    try:
        fns = ppsci.lambdify(list(pde.equations.values()), _HeatExchangerMode())
        x = paddle.to_tensor([[-0.5], [0.2], [0.7], [-0.1]], dtype="float64")
        t = paddle.to_tensor([[-0.3], [0.0], [0.4], [0.8]], dtype="float64")
        x.stop_gradient = False
        t.stop_gradient = False
        data = {
            "x": x,
            "t": t,
            "qm_h": paddle.full_like(x, 0.75),
            "qm_c": paddle.full_like(x, 2.0),
        }
        for fn in fns:
            res = fn(data)
            assert list(res.shape) == [4, 1]
            # Float64 exponential derivative rounding is ~1e-16.
            np.testing.assert_allclose(res.numpy(), 0.0, rtol=0.0, atol=1e-14)
    finally:
        ppsci.autodiff.clear()


def test_biharmonic_equations():
    pde = equation.Biharmonic(dim=2, q=1, D=1.0)
    assert "biharmonic" in pde.equations


def test_linear_elasticity_equations():
    pde = equation.LinearElasticity(E=1.0, nu=0.3, dim=2)
    assert len(pde.equations) > 0


def test_navier_stokes_equations():
    pde = equation.NavierStokes(nu=0.01, rho=1.0, dim=2, time=False)
    assert "continuity" in pde.equations


def test_nls_m_b_equations():
    alpha_1, alpha_2, omega_0 = 0.5, -1.0, 0.75
    expected_keys = {
        "Schrodinger_1",
        "Schrodinger_2",
        "Maxwell_1",
        "Maxwell_2",
        "Bloch",
    }

    # 1) Time-dependent 1-soliton solution with non-zero Eu_tt, Ev_tt, Eu_x, Ev_x,
    # pu_t, pv_t, and eta_t.
    kappa, eta_0 = 1.0, 1.0
    omega = 2.0 * omega_0
    c = 4.0 * eta_0 / kappa - 2.0 * alpha_1 * kappa * omega
    k = alpha_1 * (kappa**2 - omega**2)

    class _NLSMBSoliton(arch.Arch):
        def __init__(self):
            super().__init__()
            self.input_keys = ("t", "x")
            self.output_keys = ("Eu", "Ev", "pu", "pv", "eta")

        def forward(self, data):
            xi = kappa * data["t"] + c * data["x"]
            phi = omega * data["t"] + k * data["x"]
            sech = 2.0 / (paddle.exp(xi) + paddle.exp(-xi))
            tanh = paddle.tanh(xi)
            cos_p = paddle.cos(phi)
            sin_p = paddle.sin(phi)
            e_env = kappa * sech
            p_env = -2.0 * eta_0 * sech * tanh
            return {
                "Eu": e_env * cos_p,
                "Ev": e_env * sin_p,
                "pu": p_env * cos_p,
                "pv": p_env * sin_p,
                "eta": eta_0 * (1.0 - 2.0 * sech * sech),
            }

    # 2) Stationary (time=False) continuous-wave solution.
    amp, eta_const = 1.5, 0.5
    k_static = -alpha_2 * amp**2 + 2.0 * eta_const / omega_0

    class _NLSMBStaticWave(arch.Arch):
        def __init__(self):
            super().__init__()
            self.input_keys = ("x",)
            self.output_keys = ("Eu", "Ev", "pu", "pv", "eta")

        def forward(self, data):
            phi = k_static * data["x"]
            eu = amp * paddle.cos(phi)
            ev = amp * paddle.sin(phi)
            eta = paddle.full_like(data["x"], eta_const)
            return {
                "Eu": eu,
                "Ev": ev,
                "pu": -ev * eta / omega_0,
                "pv": eu * eta / omega_0,
                "eta": eta,
            }

    try:
        pde_time = equation.NLSMB(
            alpha_1=alpha_1, alpha_2=alpha_2, omega_0=omega_0, time=True
        )
        assert set(pde_time.equations) == expected_keys
        # create_graph=False avoids requesting a 3rd-order grad on divide_double_grad
        # during residual-only evaluation of Eu_tt and Ev_tt.
        fns_time = ppsci.lambdify(
            list(pde_time.equations.values()), _NLSMBSoliton(), create_graph=False
        )
        t = paddle.to_tensor([[-0.3], [0.0], [0.4], [0.8]], dtype="float64")
        x = paddle.to_tensor([[-0.5], [0.2], [0.7], [-0.1]], dtype="float64")
        t.stop_gradient = False
        x.stop_gradient = False
        data_time = {"t": t, "x": x}
        for fn in fns_time:
            res = fn(data_time)
            assert list(res.shape) == [4, 1]
            # Float64 exp/trig derivative rounding is ~1e-15.
            np.testing.assert_allclose(res.numpy(), 0.0, rtol=0.0, atol=1e-14)
        ppsci.autodiff.clear()

        pde_static = equation.NLSMB(
            alpha_1=alpha_1, alpha_2=alpha_2, omega_0=omega_0, time=False
        )
        assert set(pde_static.equations) == expected_keys
        fns_static = ppsci.lambdify(
            list(pde_static.equations.values()), _NLSMBStaticWave()
        )
        x_static = paddle.to_tensor([[-0.5], [0.2], [0.7], [-0.1]], dtype="float64")
        x_static.stop_gradient = False
        data_static = {"x": x_static}
        for fn in fns_static:
            res = fn(data_static)
            assert list(res.shape) == [4, 1]
            np.testing.assert_allclose(res.numpy(), 0.0, rtol=0.0, atol=1e-14)
    finally:
        ppsci.autodiff.clear()


def test_volterra_equation():
    import numpy as np

    def kernel_func(x, s):
        return np.exp(s - x)

    def func(out):
        x, u = out["x"], out["u"]
        from ppsci.autodiff import jacobian

        return jacobian(u, x) + u

    eq = equation.Volterra(0, 12, 20, kernel_func, func)
    assert eq.quad_deg == 20
    points = eq.get_quad_points(paddle.to_tensor([[0.5], [1.0]]))
    # one quadrature point per (sample, degree) -> [N, Q]
    assert points.shape == [2, 20]


def test_equation_str():
    pde = equation.AllenCahn(eps=0.01)
    text = str(pde)
    assert "AllenCahn" in text or "allen_cahn" in text


def test_fractional_poisson_3d_quadrature_and_dim_keys():
    import numpy as np

    geom = ppsci.geometry.Sphere((0.0, 0.0, 0.0), 1.0)
    fpde = equation.FractionalPoisson(alpha=1.5, geom=geom, resolution=(3, 5, 4))
    x0 = np.array([[0.0, 0.0, 0.0], [0.1, -0.2, 0.3]], dtype="float32")
    train_x = fpde.get_x(x0)

    assert tuple(train_x.keys()) == ("x", "y", "z")
    # Independent leggauss(3) for theta spans both hemispheres (old sliced leggauss(5)[:3]
    # only covered theta <= pi/2, missing all z < 0 rays from the origin).
    assert np.any(train_x["z"] > 0.1)
    assert np.any(train_x["z"] < -0.1)

    if paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0:
        prev_device = paddle.device.get_device()
        try:
            paddle.device.set_device("gpu:0")
            out = {k: paddle.to_tensor(v) for k, v in train_x.items()}
            out["u"] = paddle.ones([len(fpde.x), 1], dtype="float32")
            res = fpde.equations["fpde"](out)
            assert list(res.shape) == [2]
            assert bool(paddle.all(paddle.isfinite(res)))
        finally:
            paddle.device.set_device(prev_device)


def test_volterra_runtime_default_dtype_and_input_alignment():
    import numpy as np

    from ppsci.autodiff import jacobian

    def kernel_func(x, s):
        return np.exp(s - x)

    def func(out):
        x, u = out["x"], out["u"]
        return jacobian(u, x) + u

    prev_dtype = paddle.get_default_dtype()
    try:
        # 1) Switching default dtype to float64 after module import uses float64 natively.
        paddle.set_default_dtype("float64")
        eq64 = equation.Volterra(0, 3, 10, kernel_func, func)
        assert eq64.dtype == "float64"
        assert eq64.quad_x.dtype == paddle.float64
        assert eq64.quad_w.dtype == np.float64

        x64 = paddle.to_tensor([[0.25], [0.5], [1.0]], dtype="float64")
        quad64 = eq64.get_quad_points(x64)
        assert quad64.dtype == paddle.float64
        assert list(quad64.shape) == [3, 10]

        x_all64 = paddle.concat((x64, quad64.reshape([-1, 1])), axis=0)
        x_all64.stop_gradient = False
        u64 = 0.5 * (1.0 + paddle.exp(-2.0 * x_all64))
        res64 = eq64.equations["volterra"]({"x": x_all64, "u": u64})
        assert res64.dtype == paddle.float64
        assert list(res64.shape) == [3, 1]
        # 10-point Gauss-Legendre on [0, 1] integrates cosh(s) to float64 precision (~1e-16).
        np.testing.assert_allclose(res64.numpy(), 0.0, rtol=0.0, atol=1e-14)

        # 2) Instantiating in float32 then evaluating on float64 inputs aligns dtypes.
        paddle.set_default_dtype("float32")
        eq32 = equation.Volterra(0, 3, 10, kernel_func, func)
        assert eq32.dtype == "float32"
        assert eq32.quad_x.dtype == paddle.float32

        quad_mixed = eq32.get_quad_points(x64)
        assert quad_mixed.dtype == paddle.float64
        assert list(quad_mixed.shape) == [3, 10]

        x_all_mixed = paddle.concat((x64, quad_mixed.reshape([-1, 1])), axis=0)
        x_all_mixed.stop_gradient = False
        u_mixed = 0.5 * (1.0 + paddle.exp(-2.0 * x_all_mixed))
        res_mixed = eq32.equations["volterra"]({"x": x_all_mixed, "u": u_mixed})
        assert res_mixed.dtype == paddle.float64
        assert list(res_mixed.shape) == [3, 1]
        # Quadrature nodes and weights were stored in float32 (rounding ~1e-8).
        np.testing.assert_allclose(res_mixed.numpy(), 0.0, rtol=0.0, atol=1e-7)
    finally:
        paddle.set_default_dtype(prev_dtype)


def test_fractional_poisson_runtime_default_dtype_and_input_alignment():
    import numpy as np

    prev_dtype = paddle.get_default_dtype()
    try:
        # 1) Switching default dtype to float64 after module import uses float64 natively.
        paddle.set_default_dtype("float64")
        geom64 = ppsci.geometry.Disk((0.0, 0.0), 1.0)
        fpde64 = equation.FractionalPoisson(alpha=0.5, geom=geom64, resolution=(4, 10))
        assert fpde64.dtype == "float64"

        x0_64 = np.array([[0.0, 0.0], [0.2, -0.1]], dtype="float64")
        train_x64 = fpde64.get_x(x0_64)
        assert train_x64["x"].dtype == np.float64
        assert fpde64.int_mat[1].dtype == np.float64

        # 2) Instantiating in float32 then evaluating on float64 inputs aligns dtypes.
        paddle.set_default_dtype("float32")
        geom32 = ppsci.geometry.Disk((0.0, 0.0), 1.0)
        fpde32 = equation.FractionalPoisson(alpha=0.5, geom=geom32, resolution=(4, 10))
        assert fpde32.dtype == "float32"

        x0_32 = np.array([[0.0, 0.0], [0.2, -0.1]], dtype="float32")
        train_x32 = fpde32.get_x(x0_32)
        assert fpde32.int_mat[1].dtype == np.float32

        if paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0:
            prev_device = paddle.device.get_device()
            try:
                paddle.device.set_device("gpu:0")
                out64 = {
                    k: paddle.to_tensor(v, dtype="float64")
                    for k, v in train_x64.items()
                }
                out64["u"] = paddle.ones([len(fpde64.x), 1], dtype="float64")
                res64 = fpde64.equations["fpde"](out64)
                assert res64.dtype == paddle.float64
                assert list(res64.shape) == [2]
                assert bool(paddle.all(paddle.isfinite(res64)))

                out_mixed = {
                    k: paddle.to_tensor(v, dtype="float64")
                    for k, v in train_x32.items()
                }
                out_mixed["u"] = paddle.ones([len(fpde32.x), 1], dtype="float64")
                res_mixed = fpde32.equations["fpde"](out_mixed)
                assert res_mixed.dtype == paddle.float64
                assert list(res_mixed.shape) == [2]
                assert bool(paddle.all(paddle.isfinite(res_mixed)))
            finally:
                paddle.device.set_device(prev_device)
    finally:
        paddle.set_default_dtype(prev_dtype)


def test_fractional_poisson_int_matrix_cache_and_to_static(monkeypatch):
    import numpy as np
    from paddle import sparse
    from scipy import special

    geom = ppsci.geometry.Disk((0.0, 0.0), 1.0)
    fpde = equation.FractionalPoisson(alpha=0.5, geom=geom, resolution=(4, 10))
    x0 = np.array([[0.0, 0.0], [0.2, -0.1]], dtype="float32")
    train_x = fpde.get_x(x0)

    # Reference scalar construction for _get_int_matrix
    ref_indices, ref_values = [], []
    beg = x0.shape[0]
    for i in range(x0.shape[0]):
        for _ in range(fpde.w[i].shape[0]):
            ref_indices.append([i, beg])
            beg += 1
        ref_values = np.hstack((ref_values, fpde.w[i]))
    ref_indices = np.array(ref_indices, dtype=np.int64)
    ref_values = ref_values.astype(fpde.dtype)

    indices, values, shape = fpde.int_mat
    assert indices.dtype == np.int64
    assert shape == (x0.shape[0], fpde.x.shape[0])
    np.testing.assert_allclose(indices, ref_indices, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(values, ref_values, rtol=0.0, atol=0.0)

    if paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0:
        prev_device = paddle.device.get_device()
        try:
            paddle.device.set_device("gpu:0")
            rng = np.random.RandomState(7)
            u_np32 = rng.randn(len(fpde.x), 1).astype("float32")

            def ref_forward_backward(u_np, dtype):
                out_ref = {
                    k: paddle.to_tensor(v, dtype=dtype) for k, v in train_x.items()
                }
                u_ref = paddle.to_tensor(u_np, dtype=dtype)
                u_ref.stop_gradient = False
                sp_ref = sparse.sparse_coo_tensor(
                    ref_indices.T,
                    paddle.to_tensor(ref_values, dtype=dtype),
                    shape,
                    stop_gradient=True,
                )
                lhs = sparse.matmul(sp_ref, u_ref)[:, 0] * (
                    special.gamma((1 - fpde.alpha) / 2)
                    * special.gamma((2 + fpde.alpha) / 2)
                    / (2 * np.pi**1.5)
                )
                x_cat = paddle.concat([out_ref[k] for k in geom.dim_keys], axis=1)[
                    : paddle.numel(lhs)
                ]
                rhs = (
                    2**fpde.alpha
                    * special.gamma(2 + fpde.alpha / 2)
                    * special.gamma(1 + fpde.alpha / 2)
                    * (1 - (1 + fpde.alpha / 2) * paddle.sum(x_cat**2, axis=1))
                )
                res_ref = lhs - rhs
                (res_ref**2).sum().backward()
                return res_ref.numpy(), u_ref.grad.numpy().copy()

            res_ref32, grad_ref32 = ref_forward_backward(u_np32, "float32")
            u_np64 = u_np32.astype("float64")
            res_ref64, grad_ref64 = ref_forward_backward(u_np64, "float64")

            # Repeated dynamic forward+backward reuses cached sparse tensor cleanly
            orig_sparse_coo = sparse.sparse_coo_tensor
            coo_builds = 0

            def counting_sparse_coo(*args, **kwargs):
                nonlocal coo_builds
                coo_builds += 1
                return orig_sparse_coo(*args, **kwargs)

            monkeypatch.setattr(sparse, "sparse_coo_tensor", counting_sparse_coo)
            for _ in range(2):
                out = {
                    k: paddle.to_tensor(v, dtype="float32") for k, v in train_x.items()
                }
                u = paddle.to_tensor(u_np32, dtype="float32")
                u.stop_gradient = False
                out["u"] = u
                res = fpde.equations["fpde"](out)
                (res**2).sum().backward()
                assert coo_builds == 1
                assert bool(paddle.all(paddle.isfinite(u.grad)))
                np.testing.assert_allclose(res.numpy(), res_ref32, rtol=0.0, atol=0.0)
                np.testing.assert_allclose(
                    u.grad.numpy(), grad_ref32, rtol=0.0, atol=0.0
                )

            # Switching input dtype from float32 to float64 rebuilds cached sparse tensor
            out64 = {
                k: paddle.to_tensor(v, dtype="float64") for k, v in train_x.items()
            }
            u64 = paddle.to_tensor(u_np64, dtype="float64")
            u64.stop_gradient = False
            out64["u"] = u64
            res64 = fpde.equations["fpde"](out64)
            (res64**2).sum().backward()
            assert coo_builds == 2
            np.testing.assert_allclose(res64.numpy(), res_ref64, rtol=0.0, atol=0.0)
            np.testing.assert_allclose(u64.grad.numpy(), grad_ref64, rtol=0.0, atol=0.0)
            monkeypatch.setattr(sparse, "sparse_coo_tensor", orig_sparse_coo)

            # to_static forward+backward matches dynamic reference bit-exact
            fpde_static = equation.FractionalPoisson(
                alpha=0.5, geom=geom, resolution=(4, 10)
            )
            train_xs = fpde_static.get_x(x0)
            static_fn = paddle.jit.to_static(fpde_static.equations["fpde"])
            for _ in range(2):
                out_s = {
                    k: paddle.to_tensor(v, dtype="float32") for k, v in train_xs.items()
                }
                u_s = paddle.to_tensor(u_np32, dtype="float32")
                u_s.stop_gradient = False
                out_s["u"] = u_s
                res_s = static_fn(out_s)
                (res_s**2).sum().backward()
                np.testing.assert_allclose(res_s.numpy(), res_ref32, rtol=0.0, atol=0.0)
                np.testing.assert_allclose(
                    u_s.grad.numpy(), grad_ref32, rtol=0.0, atol=0.0
                )
        finally:
            paddle.device.set_device(prev_device)


def test_volterra_vectorized_int_matrix_and_cache():
    import numpy as np

    from ppsci.autodiff import jacobian

    def func(out):
        return jacobian(out["u"], out["x"]) + out["u"]

    prev_dtype = paddle.get_default_dtype()
    try:
        # 1) _get_int_matrix accepts raw np.ndarray and matches scalar reference bit-exact
        for dt in ("float32", "float64"):
            paddle.set_default_dtype(dt)
            for bound in (0.0, 0.3):
                eq_ref = equation.Volterra(
                    bound, 4, 8, lambda t, s: np.exp(s - t), func
                )
                x0 = np.array([[0.4], [0.6], [0.8], [1.1]], dtype=dt)
                quad = (
                    eq_ref.get_quad_points(paddle.to_tensor(x0)).numpy().reshape(-1, 1)
                )
                x_np = np.concatenate((x0, quad), axis=0)

                mat_vec = eq_ref._get_int_matrix(x_np)
                mat_ref = np.zeros((4, 4 + 4 * 8), dtype=dt)
                for i in range(4):
                    xi = float(x_np[i, 0])
                    beg = 4 + 8 * i
                    end = beg + 8
                    K = np.ravel(np.exp(x_np[beg:end] - np.full((8, 1), xi)))
                    mat_ref[i, beg:end] = eq_ref._get_quad_weights(xi) * K
                if dt == "float64":
                    np.testing.assert_allclose(mat_vec, mat_ref, rtol=0.0, atol=0.0)
                else:
                    # Native float32 vectorized path vs legacy float(xi) float64-promoted loop (~1 ULP).
                    np.testing.assert_allclose(mat_vec, mat_ref, rtol=1e-6, atol=1e-7)

        # 1b) Constant/scalar kernel_func (float or size-1 ndarray) works identically
        paddle.set_default_dtype("float64")
        x0_const = np.array([[0.2], [0.5], [0.8], [1.1]], dtype="float64")
        for kernel_val, const_kernel in (
            (1.0, lambda t, s: 1.0),
            (2.5, lambda t, s: np.array([2.5])),
        ):
            eq_const = equation.Volterra(0.0, 4, 8, const_kernel, func)
            quad_c = (
                eq_const.get_quad_points(paddle.to_tensor(x0_const))
                .numpy()
                .reshape(-1, 1)
            )
            x_c_np = np.concatenate((x0_const, quad_c), axis=0)
            mat_const = eq_const._get_int_matrix(x_c_np)
            # Row sum of integral matrix for constant kernel c on [0, t] equals c * t
            # (up to float64 Gauss-Legendre weight sum rounding ~1e-15).
            np.testing.assert_allclose(
                mat_const.sum(axis=1),
                kernel_val * x0_const[:, 0],
                rtol=1e-14,
                atol=1e-14,
            )

        # 2) Cache hit on identical x, invalidation on changed x and in-place set_value
        paddle.set_default_dtype("float32")
        kernel_calls = 0

        def counting_kernel(t, s):
            nonlocal kernel_calls
            kernel_calls += 1
            assert t.ndim == 2 and t.shape[1] == 1
            assert s.ndim == 2 and s.shape[1] == 1
            return np.exp(s - t)

        eq = equation.Volterra(0.0, 4, 8, counting_kernel, func)
        x0_a = paddle.to_tensor([[0.2], [0.5], [0.8], [1.1]], dtype="float32")
        x_a = paddle.concat((x0_a, eq.get_quad_points(x0_a).reshape([-1, 1])), axis=0)
        x_a.stop_gradient = False

        res1 = eq.equations["volterra"]({"x": x_a, "u": paddle.sin(x_a)})
        (res1**2).sum().backward()
        grad1 = x_a.grad.numpy().copy()
        assert kernel_calls == 1

        # Identical x hits cache without re-invoking kernel_func
        x_a.clear_grad()
        res2 = eq.equations["volterra"]({"x": x_a, "u": paddle.sin(x_a)})
        (res2**2).sum().backward()
        assert kernel_calls == 1
        np.testing.assert_allclose(res2.numpy(), res1.numpy(), rtol=0.0, atol=0.0)
        np.testing.assert_allclose(x_a.grad.numpy(), grad1, rtol=0.0, atol=0.0)

        # Changed x invalidates cache and matches a fresh equation instance
        x0_b = paddle.to_tensor([[0.3], [0.6], [0.9], [1.2]], dtype="float32")
        x_b = paddle.concat((x0_b, eq.get_quad_points(x0_b).reshape([-1, 1])), axis=0)
        x_b.stop_gradient = False
        res3 = eq.equations["volterra"]({"x": x_b, "u": paddle.sin(x_b)})
        (res3**2).sum().backward()
        grad3 = x_b.grad.numpy().copy()
        assert kernel_calls == 2

        eq_fresh_b = equation.Volterra(0.0, 4, 8, lambda t, s: np.exp(s - t), func)
        x_b_ref = x_b.clone().detach()
        x_b_ref.stop_gradient = False
        res3_ref = eq_fresh_b.equations["volterra"](
            {"x": x_b_ref, "u": paddle.sin(x_b_ref)}
        )
        (res3_ref**2).sum().backward()
        np.testing.assert_allclose(res3.numpy(), res3_ref.numpy(), rtol=0.0, atol=0.0)
        np.testing.assert_allclose(grad3, x_b_ref.grad.numpy(), rtol=0.0, atol=0.0)

        # In-place mutation via set_value invalidates cache and produces exact residual/grad
        x0_c = paddle.to_tensor([[0.15], [0.45], [0.75], [1.05]], dtype="float32")
        x_c_val = paddle.concat(
            (x0_c, eq.get_quad_points(x0_c).reshape([-1, 1])), axis=0
        )
        x_b.set_value(x_c_val)
        x_b.clear_grad()
        res4 = eq.equations["volterra"]({"x": x_b, "u": paddle.sin(x_b)})
        (res4**2).sum().backward()
        grad4 = x_b.grad.numpy().copy()
        assert kernel_calls == 3

        eq_fresh_c = equation.Volterra(0.0, 4, 8, lambda t, s: np.exp(s - t), func)
        x_c_ref = x_c_val.clone().detach()
        x_c_ref.stop_gradient = False
        res4_ref = eq_fresh_c.equations["volterra"](
            {"x": x_c_ref, "u": paddle.sin(x_c_ref)}
        )
        (res4_ref**2).sum().backward()
        np.testing.assert_allclose(res4.numpy(), res4_ref.numpy(), rtol=0.0, atol=0.0)
        np.testing.assert_allclose(grad4, x_c_ref.grad.numpy(), rtol=0.0, atol=0.0)
    finally:
        paddle.set_default_dtype(prev_dtype)


def test_volterra_tensor_kernel_static_and_cuda_graph():
    import os

    from ppsci.autodiff import jacobian

    def func(out):
        return jacobian(out["u"], out["x"]) + out["u"]

    prev_dtype = paddle.get_default_dtype()
    try:
        paddle.set_default_dtype("float32")
        eq_np = equation.Volterra(0.0, 4, 8, lambda t, s: np.exp(s - t), func)
        eq_pd = equation.Volterra(0.0, 4, 8, lambda t, s: paddle.exp(s - t), func)

        x0 = paddle.to_tensor([[0.2], [0.5], [0.8], [1.1]], dtype="float32")
        x_base = paddle.concat(
            (x0, eq_pd.get_quad_points(x0).reshape([-1, 1])), axis=0
        )

        # 1) Eager parity vs NumPy reference (residual and backward gradient)
        x_np_t = x_base.clone().detach()
        x_pd_t = x_base.clone().detach()
        x_np_t.stop_gradient = False
        x_pd_t.stop_gradient = False
        res_np = eq_np.equations["volterra"]({"x": x_np_t, "u": paddle.sin(x_np_t)})
        res_pd = eq_pd.equations["volterra"]({"x": x_pd_t, "u": paddle.sin(x_pd_t)})
        (res_np**2).sum().backward()
        (res_pd**2).sum().backward()
        # FP32 matmul vs elementwise sum-reduce accumulation differs by ~1 ULP.
        np.testing.assert_allclose(res_pd.numpy(), res_np.numpy(), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(
            x_pd_t.grad.numpy(), x_np_t.grad.numpy(), rtol=1e-6, atol=1e-6
        )

        # 1b) Tensor method-style kernel works in eager, while eager typos propagate natively
        eq_method = equation.Volterra(0.0, 4, 8, lambda t, s: (s - t).exp(), func)
        res_method = eq_method.equations["volterra"](
            {"x": x_pd_t, "u": paddle.sin(x_pd_t)}
        )
        np.testing.assert_allclose(
            res_method.numpy(), res_pd.numpy(), rtol=0.0, atol=0.0
        )

        eq_buggy = equation.Volterra(
            0.0, 4, 8, lambda t, s: np.reshape(s - t, (999,)), func
        )
        with pytest.raises(ValueError):
            eq_buggy.equations["volterra"]({"x": x_pd_t, "u": paddle.sin(x_pd_t)})
        assert eq_buggy._use_tensor_kernel is False

        eq_typo = equation.Volterra(0.0, 4, 8, lambda t, s: s.nonexistent(), func)
        with pytest.raises(AttributeError):
            eq_typo.equations["volterra"]({"x": x_pd_t, "u": paddle.sin(x_pd_t)})
        assert eq_typo._use_tensor_kernel is False

        # 2) Static PIR execution matches eager forward/backward and rejects NumPy-only kernels
        paddle.seed(0)
        model = arch.MLP(("x",), ("u",), 2, 8, "tanh")

        @paddle.jit.to_static(full_graph=True)
        def static_step(x_in):
            out = model({"x": x_in})
            out["x"] = x_in
            res = eq_pd.equations["volterra"](out)
            ppsci.autodiff.clear()
            return (res**2).mean()

        x_ref = x_base.clone().detach()
        x_ref.stop_gradient = False
        out_eager = model({"x": x_ref})
        out_eager["x"] = x_ref
        loss_eager = (eq_pd.equations["volterra"](out_eager) ** 2).mean()
        ppsci.autodiff.clear()
        loss_eager.backward()
        grad_ref = x_ref.grad.numpy().copy()
        model.clear_gradients()

        x_st = x_base.clone().detach()
        x_st.stop_gradient = False
        loss_static = static_step(x_st)
        loss_static.backward()
        np.testing.assert_allclose(
            loss_static.numpy(), loss_eager.numpy(), rtol=0.0, atol=0.0
        )
        # FP32 fused CINN backward reduction differs by ~7e-7 rel / ~4e-8 abs vs eager.
        np.testing.assert_allclose(
            x_st.grad.numpy(), grad_ref, rtol=1e-6, atol=1e-7
        )
        model.clear_gradients()

        for bad_kernel in (
            lambda t, s: np.heaviside(s - t, 0.0),
            lambda t, s: np.ones_like(s),
        ):
            eq_bad = equation.Volterra(0.0, 4, 8, bad_kernel, func)

            @paddle.jit.to_static(full_graph=True)
            def bad_static_step(x_in):
                out = model({"x": x_in})
                out["x"] = x_in
                return eq_bad.equations["volterra"](out)

            with pytest.raises(TypeError, match="Volterra.kernel_func"):
                bad_static_step(x_st)

        # 3) CUDA Graph capture + replay (forward + backward across mutated input)
        if (
            paddle.is_compiled_with_cuda()
            and paddle.device.cuda.device_count() > 0
            and os.environ.get("PPSSCI_TEST_GPU_SHARED") != "1"
        ):
            with paddle.device.device_guard("gpu:0"):
                eq_gpu = equation.Volterra(
                    0.0, 4, 8, lambda t, s: paddle.exp(s - t), func
                )
                model_gpu = arch.MLP(("x",), ("u",), 2, 8, "tanh")
                x0_gpu = paddle.to_tensor(
                    [[0.2], [0.5], [0.8], [1.1]], dtype="float32"
                )
                x_cg = paddle.concat(
                    (x0_gpu, eq_gpu.get_quad_points(x0_gpu).reshape([-1, 1])), axis=0
                ).detach()
                x_cg.stop_gradient = False

                def cg_step():
                    out = model_gpu({"x": x_cg})
                    out["x"] = x_cg
                    res = eq_gpu.equations["volterra"](out)
                    ppsci.autodiff.clear()
                    loss = (res**2).mean()
                    loss.backward()
                    return loss

                # Warmup before capture
                ref_loss_1 = cg_step().numpy().copy()
                ref_grad_1 = x_cg.grad.numpy().copy()
                x_cg.clear_grad()
                model_gpu.clear_gradients()

                g = paddle.device.cuda.graphs.CUDAGraph()
                g.capture_begin()
                cg_out = cg_step()
                g.capture_end()
                x_cg.clear_grad()
                model_gpu.clear_gradients()

                g.replay()
                paddle.device.synchronize()
                np.testing.assert_allclose(
                    cg_out.numpy(), ref_loss_1, rtol=0.0, atol=0.0
                )
                np.testing.assert_allclose(
                    x_cg.grad.numpy(), ref_grad_1, rtol=0.0, atol=0.0
                )

                # Mutate input in place and verify replay recomputes updated values
                x0_mut = paddle.to_tensor(
                    [[0.3], [0.6], [0.9], [1.2]], dtype="float32"
                )
                x_mut = paddle.concat(
                    (x0_mut, eq_gpu.get_quad_points(x0_mut).reshape([-1, 1])), axis=0
                )
                x_cg.set_value(x_mut)
                x_cg.clear_grad()
                model_gpu.clear_gradients()
                g.replay()
                paddle.device.synchronize()
                cg_loss_2 = cg_out.numpy().copy()
                cg_grad_2 = x_cg.grad.numpy().copy()

                x_cg.clear_grad()
                model_gpu.clear_gradients()
                ref_loss_2 = cg_step().numpy().copy()
                ref_grad_2 = x_cg.grad.numpy().copy()
                np.testing.assert_allclose(cg_loss_2, ref_loss_2, rtol=0.0, atol=0.0)
                np.testing.assert_allclose(cg_grad_2, ref_grad_2, rtol=0.0, atol=0.0)
    finally:
        ppsci.autodiff.clear()
        paddle.set_default_dtype(prev_dtype)


if __name__ == "__main__":
    pytest.main()
