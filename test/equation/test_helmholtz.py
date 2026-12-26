import numpy as np
import paddle
import pytest

from ppsci import arch
from ppsci import equation

__all__ = []


@pytest.mark.parametrize("dim", (1, 2, 3))
def test_helmholtz(dim):
    """Test Helmholtz equation output shape with SPINN for 1D, 2D, and 3D."""
    nrs = [3, 4, 5][:dim]
    input_keys = ("x", "y", "z")[:dim]
    output_keys = ("u",)

    # generate input data
    input_dict = {
        input_keys[i]: paddle.to_tensor(
            np.random.randn(nrs[i], 1).astype(np.float32), stop_gradient=False
        )
        for i in range(dim)
    }
    model = arch.SPINN(input_keys, output_keys, r=16, num_layers=2, hidden_size=8)
    y = model(input_dict)["u"]
    assert y.shape == [*nrs, 1]
    data_dict = {
        **input_dict,
        "u": y,
    }
    helmholtz_obj = equation.Helmholtz(dim, 1.0, model)

    helmholtz_out = helmholtz_obj.equations["helmholtz"](data_dict)

    # check result whether is equal
    assert helmholtz_out.shape == [*nrs, 1]


@pytest.mark.parametrize("dim", (1, 2, 3))
def test_helmholtz_analytical_residual(dim):
    """Test Helmholtz residual against exact float64 analytical derivatives."""
    k = 2.5
    coeffs_c = (0.5, -0.75, 1.25)
    coeffs_d = (-1.5, 0.25, -0.5)
    coords = (
        np.array([[-0.5], [0.25], [1.5]], dtype=np.float64),
        np.array([[-1.0], [0.5], [0.75], [1.25]], dtype=np.float64),
        np.array([[-0.75], [-0.25], [0.5], [1.0], [1.5]], dtype=np.float64),
    )
    input_keys = ("x", "y", "z")[:dim]
    nrs = [coords[i].shape[0] for i in range(dim)]

    class _SeparablePolyModel(paddle.nn.Layer):
        def forward_tensor(self, *xs):
            factors = []
            for i, x_i in enumerate(xs):
                f_i = coeffs_c[i] * (x_i * x_i * x_i) + coeffs_d[i] * (x_i * x_i) + 1.0
                shape = [1] * (dim + 1)
                shape[i] = x_i.shape[0]
                factors.append(f_i.reshape(shape))
            u_val = factors[0]
            for factor in factors[1:]:
                u_val = u_val * factor
            return [u_val]

    input_dict = {
        input_keys[i]: paddle.to_tensor(coords[i], dtype="float64", stop_gradient=False)
        for i in range(dim)
    }
    model = _SeparablePolyModel()
    u = model.forward_tensor(*(input_dict[key] for key in input_keys))[0]
    data_dict = {
        **input_dict,
        "u": u,
    }
    helmholtz_obj = equation.Helmholtz(dim, k, model)
    helmholtz_out = helmholtz_obj.equations["helmholtz"](data_dict)

    f_vals = []
    f_d2_vals = []
    for i in range(dim):
        x_np = coords[i]
        shape = [1] * (dim + 1)
        shape[i] = x_np.shape[0]
        f_vals.append(
            (coeffs_c[i] * (x_np**3) + coeffs_d[i] * (x_np**2) + 1.0).reshape(shape)
        )
        f_d2_vals.append((6.0 * coeffs_c[i] * x_np + 2.0 * coeffs_d[i]).reshape(shape))

    u_np = np.ones((*nrs, 1), dtype=np.float64)
    for f_val in f_vals:
        u_np = u_np * f_val

    k2_u_np = (k**2) * u_np
    assert np.all(np.abs(k2_u_np) > 0.0)

    expected = k2_u_np.copy()
    for axis in range(dim):
        d2_term = np.ones((*nrs, 1), dtype=np.float64)
        for j in range(dim):
            d2_term = d2_term * (f_d2_vals[j] if j == axis else f_vals[j])
        assert np.all(np.abs(d2_term) > 0.0)
        expected = expected + d2_term

    assert helmholtz_out.shape == [*nrs, 1]
    assert helmholtz_out.dtype == paddle.float64
    np.testing.assert_allclose(helmholtz_out.numpy(), expected, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("dim", (0, -1, 4))
def test_helmholtz_invalid_dim(dim):
    with pytest.raises(ValueError, match="dim should be 1, 2, or 3"):
        equation.Helmholtz(dim, 1.0, model=None)


def test_helmholtz_detach_keys_not_supported():
    with pytest.raises(NotImplementedError, match="detach_keys is not supported"):
        equation.Helmholtz(2, 1.0, model=None, detach_keys=("u",))

    helmholtz_obj = equation.Helmholtz(1, 1.0, model=None, detach_keys=())
    assert "helmholtz" in helmholtz_obj.equations


if __name__ == "__main__":
    pytest.main()
