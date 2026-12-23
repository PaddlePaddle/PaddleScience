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

from typing import Callable
from typing import List

import numpy as np
import paddle
import pytest

from ppsci.experimental import gaussian_integrate


@pytest.mark.parametrize(
    "fn,dim,integration_domains,antideriv_func",
    [
        (lambda x: paddle.exp(x), 1, [[-np.pi, np.pi * 2]], lambda x: np.exp(x)),
        (
            lambda x: paddle.sin(x[:, 0]) + paddle.cos(x[:, 1]),
            2,
            [[-np.pi, np.pi * 2], [-10, -np.pi * 3]],
            lambda x, y: -y * np.cos(x) + x * np.sin(y),
        ),
    ],
)
@pytest.mark.parametrize(
    "N",
    [
        int(1e2 + 1),
        # `leggauss(10001)` alone takes tens of seconds; the result is already
        # exact to float32 precision at N=1001, so stop there.
        int(1e3 + 1),
    ],
)
def test_gaussian_integrate(
    fn: Callable,
    dim: int,
    N: int,
    integration_domains: List[List[float]],
    antideriv_func: Callable,
):
    integrate_result = gaussian_integrate(fn, dim, N, integration_domains)
    if dim == 1:
        a, b = integration_domains[0][0], integration_domains[0][1]
        reference_result = antideriv_func(b) - antideriv_func(a)
    elif dim == 2:
        a, b, c, d = (
            integration_domains[0][0],
            integration_domains[0][1],
            integration_domains[1][0],
            integration_domains[1][1],
        )
        reference_result = (
            antideriv_func(b, d)
            - antideriv_func(a, d)
            - antideriv_func(b, c)
            + antideriv_func(a, c)
        )
    else:
        raise NotImplementedError
    assert np.allclose(integrate_result.numpy(), reference_result)


def test_gaussian_integrate_and_fractional_diff_float64_precision():
    from ppsci.experimental import fractional_diff

    res = gaussian_integrate(
        lambda x: paddle.sin(x), 1, 64, [[0.0, np.pi]], dtype="float64"
    )
    assert res.dtype == paddle.float64
    assert abs(float(res) - 2.0) < 1e-12

    fdiff = fractional_diff(
        lambda x: x * x, alpha=0.5, a=0.0, t=1.0, h=1e-6, dtype="float64"
    )
    assert fdiff.dtype == paddle.float64
    np.testing.assert_allclose(float(fdiff), 1.503547, rtol=1e-5)


def test_gaussian_integrate_reversed_domains_preserve_input_and_support_tuples():
    # 1D reversed list domain: repeated calls keep input unchanged and sign consistent.
    fn_1d = lambda x: x**2
    forward_1d = gaussian_integrate(fn_1d, 1, 32, [[0.0, 1.0]])
    domains_1d = [[1.0, 0.0]]
    res1 = gaussian_integrate(fn_1d, 1, 32, domains_1d)
    res2 = gaussian_integrate(fn_1d, 1, 32, domains_1d)

    assert domains_1d == [[1.0, 0.0]]
    assert float(res1) < 0.0
    np.testing.assert_allclose(res1.numpy(), res2.numpy(), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(res1.numpy(), -forward_1d.numpy(), rtol=0.0, atol=0.0)

    # 1D reversed tuple domain must succeed and match list result identically.
    res_tuple_1d = gaussian_integrate(fn_1d, 1, 32, ((1.0, 0.0),))
    np.testing.assert_allclose(res_tuple_1d.numpy(), res1.numpy(), rtol=0.0, atol=0.0)

    # 2D reversed list & tuple domains: one reversed axis negates, two preserve sign.
    fn_2d = lambda x: x[:, 0] + 2.0 * x[:, 1]
    forward_2d = gaussian_integrate(fn_2d, 2, 64, [[0.0, 1.0], [0.0, 2.0]])

    domains_2d_one = [[1.0, 0.0], [0.0, 2.0]]
    res_2d_one_a = gaussian_integrate(fn_2d, 2, 64, domains_2d_one)
    res_2d_one_b = gaussian_integrate(fn_2d, 2, 64, domains_2d_one)
    assert domains_2d_one == [[1.0, 0.0], [0.0, 2.0]]
    np.testing.assert_allclose(
        res_2d_one_a.numpy(), res_2d_one_b.numpy(), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        res_2d_one_a.numpy(), -forward_2d.numpy(), rtol=0.0, atol=0.0
    )

    res_2d_tuple = gaussian_integrate(fn_2d, 2, 64, ((1.0, 0.0), (0.0, 2.0)))
    np.testing.assert_allclose(
        res_2d_tuple.numpy(), res_2d_one_a.numpy(), rtol=0.0, atol=0.0
    )

    domains_2d_both = [[1.0, 0.0], [2.0, 0.0]]
    res_2d_both_a = gaussian_integrate(fn_2d, 2, 64, domains_2d_both)
    res_2d_both_b = gaussian_integrate(fn_2d, 2, 64, domains_2d_both)
    assert domains_2d_both == [[1.0, 0.0], [2.0, 0.0]]
    np.testing.assert_allclose(
        res_2d_both_a.numpy(), res_2d_both_b.numpy(), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        res_2d_both_a.numpy(), forward_2d.numpy(), rtol=0.0, atol=0.0
    )


@pytest.mark.parametrize(
    "fn,dim,N,integration_domains,expected",
    [
        # 1-point Gauss-Legendre midpoint rule integrates constants and linear polynomials exactly.
        (lambda x: paddle.full_like(x, 3.5), 1, 1, [[1.0, 5.0]], 14.0),
        (lambda x: 2.0 * x + 5.0, 1, 1, [[1.0, 5.0]], 44.0),
        (
            lambda x: paddle.full([x.shape[0]], 2.0),
            2,
            1,
            [[0.0, 2.0], [1.0, 5.0]],
            16.0,
        ),
        (
            lambda x: 2.0 * x[:, 0] + 3.0 * x[:, 1] + 5.0,
            2,
            1,
            [[0.0, 2.0], [1.0, 5.0]],
            128.0,
        ),
        (
            lambda x: 2.0 * x[:, 0] + 3.0 * x[:, 1] + 5.0,
            2,
            3,
            [[0.0, 2.0], [1.0, 5.0]],
            128.0,
        ),
    ],
)
def test_gaussian_integrate_single_node_per_dim(
    fn, dim, N, integration_domains, expected
):
    result = gaussian_integrate(fn, dim, N, integration_domains, dtype="float64")
    assert result.dtype == paddle.float64
    np.testing.assert_allclose(result.numpy(), expected, rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    "fn,dim,N,integration_domains",
    [
        (lambda x: x**2, 1, 16, [[0.0, 2.0]]),
        (lambda x: x[:, 0] + x[:, 1], 2, 16, [[0.0, 2.0], [1.0, 3.0]]),
        (
            lambda x: x[:, 0] + x[:, 1] + x[:, 2],
            3,
            27,
            [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]],
        ),
    ],
)
def test_gaussian_integrate_calls_leggauss_once(
    monkeypatch, fn, dim, N, integration_domains
):
    orig_leggauss = np.polynomial.legendre.leggauss
    call_count = 0

    def counting_leggauss(deg):
        nonlocal call_count
        call_count += 1
        return orig_leggauss(deg)

    monkeypatch.setattr(np.polynomial.legendre, "leggauss", counting_leggauss)
    gaussian_integrate(fn, dim, N, integration_domains, dtype="float64")
    assert call_count == 1


if __name__ == "__main__":
    pytest.main()
