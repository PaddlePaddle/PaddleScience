import numpy as np
import paddle
import pytest

import ppsci


def test_equation_detach():
    # Keep initialization deterministic regardless of which test modules were
    # imported (and seeded) during collection.
    paddle.seed(42)
    # use N-S equation for test
    all_items = [
        "u",
        "u__x",
        "u__y",
        "u__x__x",
        "v",
        "v__x",
        "v__y",
        "v__x__x",
        "p",
        "p__x",
        "p__y",
    ]
    model1 = ppsci.arch.MLP(("x", "y"), ("u", "v", "p"), 3, 16)
    model2 = ppsci.arch.MLP(("x", "y"), ("u", "v", "p"), 3, 16)
    x = paddle.randn([16, 1])
    y = paddle.randn([16, 1])
    x.stop_gradient = False
    y.stop_gradient = False
    # Cover the empty and full key sets, every single key, and every pair of
    # keys. Stepping through all 2048 combinations covered the same cases many
    # times over and made this test take half a minute.
    masks = [0, (1 << len(all_items)) - 1]
    masks += [1 << i for i in range(len(all_items))]
    masks += [
        (1 << i) | (1 << j)
        for i in range(len(all_items))
        for j in range(i + 1, len(all_items))
    ]
    nu = 1.314
    rho = 0.156
    base_grads = None
    try:
        for in_state in masks:
            detach_keys = [
                item for i, item in enumerate(all_items) if ((1 << i) & in_state)
            ]
            ns = ppsci.equation.NavierStokes(nu, rho, 2, False, detach_keys=detach_keys)
            model2.set_state_dict(model1.state_dict())

            exprs = ppsci.lambdify(
                list(ns.equations.values()),
                model1,
                fuse_derivative=True,
            )
            data1 = {"x": x, "y": y}
            for name, f in zip(ns.equations, exprs):
                data1[name] = f(data1)

            loss1 = (
                (data1["continuity"] ** 2).sum()
                + (data1["momentum_x"] ** 2).sum()
                + (data1["momentum_y"] ** 2).sum()
            )
            loss1.backward()
            ppsci.autodiff.clear()

            t = model2({"x": x, "y": y})
            u, v, p = t["u"], t["v"], t["p"]

            u__x = ppsci.autodiff.jacobian(u, x)
            u__y = ppsci.autodiff.jacobian(u, y)
            u__x__x = ppsci.autodiff.hessian(u, x)
            u__y__y = ppsci.autodiff.hessian(u, y)

            v__x = ppsci.autodiff.jacobian(v, x)
            v__y = ppsci.autodiff.jacobian(v, y)
            v__x__x = ppsci.autodiff.hessian(v, x)
            v__y__y = ppsci.autodiff.hessian(v, y)

            p__x = ppsci.autodiff.jacobian(p, x)
            p__y = ppsci.autodiff.jacobian(p, y)

            if "u" in detach_keys:
                u = u.detach()
            if "v" in detach_keys:
                v = v.detach()
            if "u__x" in detach_keys:
                u__x = u__x.detach()
            if "u__y" in detach_keys:
                u__y = u__y.detach()
            if "u__x__x" in detach_keys:
                u__x__x = u__x__x.detach()
            if "u__y__y" in detach_keys:
                u__y__y = u__y__y.detach()
            if "v__x" in detach_keys:
                v__x = v__x.detach()
            if "v__y" in detach_keys:
                v__y = v__y.detach()
            if "v__x__x" in detach_keys:
                v__x__x = v__x__x.detach()
            if "v__y__y" in detach_keys:
                v__y__y = v__y__y.detach()
            if "p__x" in detach_keys:
                p__x = p__x.detach()
            if "p__y" in detach_keys:
                p__y = p__y.detach()

            continuity = u__x + v__y
            momentum_x = (
                u * u__x + v * u__y - nu * (u__x__x + u__y__y) + (1 / rho) * p__x
            )
            momentum_y = (
                u * v__x + v * v__y - nu * (v__x__x + v__y__y) + (1 / rho) * p__y
            )
            loss2 = (
                (continuity**2).sum()
                + (momentum_x**2).sum()
                + (momentum_y**2).sum()
            )
            loss2.backward()

            # SymPy reorders Add terms and distributes nu over u_xx + u_yy,
            # introducing ~1 ULP float32 summation-order differences vs manual loss.
            np.testing.assert_allclose(
                loss1.numpy(), loss2.numpy(), rtol=1e-6, atol=1e-6
            )

            grads1 = []
            for p1, p2 in zip(model1.parameters(), model2.parameters()):
                if (p1.grad is None) ^ (p2.grad is None):
                    raise AssertionError()
                if p1.grad is not None and p2.grad is not None:
                    g1 = p1.grad.numpy()
                    np.testing.assert_allclose(g1, p2.grad.numpy(), 1e-5, 1e-5)
                    grads1.append(g1.copy())
                else:
                    grads1.append(None)

            if in_state == 0:
                base_grads = grads1
            elif any(k != "p" for k in detach_keys):
                # Every key except undifferentiated `p` enters the 2D N-S equations,
                # so detaching any of them must change parameter gradients.
                assert any(
                    (g1 is None) != (g0 is None)
                    or (
                        g1 is not None and not np.allclose(g1, g0, rtol=1e-5, atol=1e-5)
                    )
                    for g1, g0 in zip(grads1, base_grads)
                ), f"detach_keys={detach_keys} did not alter parameter gradients"

            ppsci.autodiff.clear()
            model1.clear_gradients()
            model2.clear_gradients()
    finally:
        ppsci.autodiff.clear()


if __name__ == "__main__":
    pytest.main()
