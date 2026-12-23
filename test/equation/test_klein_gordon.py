import numpy as np
import paddle
import pytest

from ppsci import arch
from ppsci import equation

__all__ = []


@pytest.mark.parametrize("dim", (1, 2, 3))
def test_klein_gordon_analytical_residual(dim):
    """Test KleinGordon residual and u_t against exact float64 analytical derivatives."""
    coeffs_c = (0.5, -0.75, 1.25, -0.25)
    coeffs_d = (-1.5, 0.25, -0.5, 0.75)
    coords = (
        np.array([[-0.5], [0.25], [1.5]], dtype=np.float64),
        np.array([[-1.0], [0.5], [0.75], [1.25]], dtype=np.float64),
        np.array([[-0.75], [-0.25], [0.5], [1.0], [1.5]], dtype=np.float64),
        np.array([[-0.25], [0.75]], dtype=np.float64),
    )
    total_dim = dim + 1
    input_keys = ("t", "x", "y", "z")[:total_dim]
    nrs = [coords[i].shape[0] for i in range(total_dim)]

    class _SeparablePolyModel(paddle.nn.Layer):
        def forward_tensor(self, *xs):
            factors = []
            for i, x_i in enumerate(xs):
                f_i = coeffs_c[i] * (x_i * x_i * x_i) + coeffs_d[i] * (x_i * x_i) + 1.0
                shape = [1] * (total_dim + 1)
                shape[i] = x_i.shape[0]
                factors.append(f_i.reshape(shape))
            u_val = factors[0]
            for factor in factors[1:]:
                u_val = u_val * factor
            return [u_val]

    input_dict = {
        input_keys[i]: paddle.to_tensor(coords[i], dtype="float64", stop_gradient=False)
        for i in range(total_dim)
    }
    model = _SeparablePolyModel()
    u = model.forward_tensor(*(input_dict[key] for key in input_keys))[0]
    data_dict = {**input_dict, "u": u}
    pde = equation.KleinGordon(dim, model)

    res = pde.equations["klein_gordon"](data_dict)
    ut = pde.u_t(data_dict)

    f_vals, f_d1_vals, f_d2_vals = [], [], []
    for i in range(total_dim):
        x_np = coords[i]
        shape = [1] * (total_dim + 1)
        shape[i] = x_np.shape[0]
        f_vals.append(
            (coeffs_c[i] * (x_np**3) + coeffs_d[i] * (x_np**2) + 1.0).reshape(shape)
        )
        f_d1_vals.append((3.0 * coeffs_c[i] * (x_np**2) + 2.0 * coeffs_d[i] * x_np).reshape(shape))
        f_d2_vals.append((6.0 * coeffs_c[i] * x_np + 2.0 * coeffs_d[i]).reshape(shape))

    def _prod(factors):
        out = np.ones((*nrs, 1), dtype=np.float64)
        for factor in factors:
            out = out * factor
        return out

    u_np = _prod(f_vals)
    ut_expected = _prod([f_d1_vals[0], *f_vals[1:]])
    utt_expected = _prod([f_d2_vals[0], *f_vals[1:]])
    lap_expected = sum(
        _prod([f_d2_vals[j] if j == axis else f_vals[j] for j in range(total_dim)])
        for axis in range(1, total_dim)
    )
    res_expected = utt_expected - lap_expected + u_np * u_np

    assert list(ut.shape) == [*nrs, 1]
    assert list(res.shape) == [*nrs, 1]
    assert res.dtype == paddle.float64
    np.testing.assert_allclose(ut.numpy(), ut_expected, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(res.numpy(), res_expected, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("dim", (1, 2, 3))
def test_klein_gordon_spinn_matches_forward_jet(dim):
    """Test KleinGordon with SPINN (and DataParallel) matches SPINN.forward_jet."""
    prev_dtype = paddle.get_default_dtype()
    paddle.set_default_dtype("float64")
    try:
        paddle.seed(42)
        nrs = [3, 4, 5, 2][: dim + 1]
        input_keys = ("t", "x", "y", "z")[: dim + 1]
        input_dict = {k: paddle.randn([n, 1]) for k, n in zip(input_keys, nrs)}
        for v in input_dict.values():
            v.stop_gradient = False
        model = arch.SPINN(input_keys, ("u",), r=8, num_layers=2, hidden_size=10)
        wrapped = paddle.DataParallel(model) if dim == 3 else model
        pde = equation.KleinGordon(dim, wrapped)

        data_dict = {**input_dict, **model(input_dict)}
        res = pde.equations["klein_gordon"](data_dict)
        ut = pde.u_t(data_dict)

        derivs = (("t",), ("t", "t")) + tuple((k, k) for k in input_keys[1:])
        jet_out = model.forward_jet(input_dict, derivs)
        lap_jet = sum(jet_out[f"u__{k}__{k}"] for k in input_keys[1:])
        res_jet = jet_out["u__t__t"] - lap_jet + jet_out["u"] * jet_out["u"]

        # Relaxed from 0.0 to 1e-12 in float64 because jvp/hvp_revrev uses a
        # different floating-point op order than forward-mode Taylor jet.
        np.testing.assert_allclose(
            ut.numpy(), jet_out["u__t"].numpy(), rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(res.numpy(), res_jet.numpy(), rtol=1e-12, atol=1e-12)
    finally:
        paddle.set_default_dtype(prev_dtype)


@pytest.mark.parametrize("dim", (0, -1, 4))
def test_klein_gordon_invalid_dim(dim):
    with pytest.raises(ValueError, match="dim should be 1, 2, or 3"):
        equation.KleinGordon(dim, model=None)


if __name__ == "__main__":
    pytest.main()
