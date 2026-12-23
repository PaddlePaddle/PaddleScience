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

"""Tests for `build_equation` and the less-exercised PDE subclasses."""

import paddle
import pytest
from omegaconf import OmegaConf

import ppsci
from ppsci import arch
from ppsci import equation


def _forward(equation_obj, inputs, keys):
    model = arch.MLP(tuple(inputs), tuple(keys), 2, 8)
    model.eval()
    out = model(paddle.concat([paddle.randn([4, 1]) for _ in inputs], axis=1))
    data = dict(zip(inputs, paddle.split(
        paddle.concat([paddle.randn([4, 1]) for _ in inputs], axis=1),
        len(inputs), axis=1)))
    data.update(out)
    return equation_obj.equations


def test_build_equation_from_cfg():
    cfg = OmegaConf.create(
        [
            {"Laplace": {"name": "laplace", "dim": 2}},
            {"Poisson": {"name": "poisson", "dim": 2}},
        ]
    )
    eq_dict = equation.build_equation(cfg)
    assert set(eq_dict) == {"laplace", "poisson"}
    assert isinstance(eq_dict["laplace"], equation.Laplace)


def test_build_equation_none():
    assert equation.build_equation(None) is None


def test_build_equation_invalid_class_raises():
    cfg = OmegaConf.create([{"NotAnEquation": {}}])
    with pytest.raises(NameError):
        equation.build_equation(cfg)


def test_allen_cahn_equations():
    pde = equation.AllenCahn(eps=0.01)
    assert set(pde.equations) == {"allen_cahn"}


def test_allen_cahn_with_detach_keys():
    pde = equation.AllenCahn(eps=0.01, detach_keys=("u",))
    assert pde.detach_keys == ("u",)
    assert equation.DETACH_FUNC_NAME in str(pde.equations["allen_cahn"])


def test_heat_exchanger_equations():
    pde = equation.HeatExchanger(
        alpha_h=1.0, alpha_c=1.0, v_h=1.0, v_c=1.0, w_h=1.0, w_c=1.0
    )
    assert set(pde.equations) == {"heat_boundary", "cold_boundary", "wall"}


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
    pde = equation.NLSMB(alpha_1=1.0, alpha_2=1.0, omega_0=1.0, time=False)
    assert len(pde.equations) > 0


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


if __name__ == "__main__":
    pytest.main()
