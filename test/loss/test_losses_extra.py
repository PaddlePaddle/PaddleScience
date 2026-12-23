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

"""Coverage for L1/L2/BCE/Focal/KL/Integral/Periodic losses."""

import numpy as np
import paddle
import pytest

from ppsci import loss


def _data():
    out = {
        "u": paddle.to_tensor([[0.5, 0.9], [1.1, -1.3]]),
        "v": paddle.to_tensor([[0.5, 0.9], [1.1, -1.3]]),
    }
    lab = {
        "u": paddle.to_tensor([[-1.8, 1.0], [-0.2, 2.5]]),
        "v": paddle.to_tensor([[0.1, 0.1], [0.1, 0.1]]),
    }
    return out, lab


_W = {"u": 0.8, "v": 0.2}


@pytest.mark.parametrize(
    "cls,mean_u,sum_u,weighted_u",
    [
        (loss.L1Loss, 3.75, 7.5, 3.0),
        (loss.L2Loss, 3.159195, 6.31839, 2.527356),
    ],
)
def test_l1_l2_losses(cls, mean_u, sum_u, weighted_u, device):
    out, lab = _data()
    assert float(cls()(out, lab)["u"]) == pytest.approx(mean_u, rel=1e-4)
    assert float(cls(reduction="sum")(out, lab)["u"]) == pytest.approx(sum_u, rel=1e-4)
    assert float(cls(weight=_W)(out, lab)["u"]) == pytest.approx(weighted_u, rel=1e-4)
    # scalar weight branch
    assert float(cls(weight=2.0)(out, lab)["u"]) == pytest.approx(
        mean_u * 2.0, rel=1e-4
    )
    with pytest.raises(ValueError, match="reduction should be"):
        cls(reduction="median")


def test_l2_loss_with_area_and_weight_dict(device):
    out, lab = _data()
    out = {k: v.clone() for k, v in out.items()}
    out["area"] = paddle.to_tensor([[2.0, 2.0], [3.0, 3.0]])
    # per-element weight_dict and per-sample `area` both multiply the loss
    weighted = loss.L2Loss()(
        out,
        lab,
        weight_dict={
            "u": paddle.to_tensor([[1.0, 2.0], [1.0, 1.0]]),
            "v": paddle.to_tensor([[1.0, 1.0], [1.0, 1.0]]),
        },
    )
    plain = loss.L2Loss()(out, lab)
    assert float(weighted["u"]) > float(plain["u"])


def test_l2_rel_loss_and_weighting(device):
    out, lab = _data()
    base = float(loss.L2RelLoss()(out, lab)["u"])
    assert base == pytest.approx(1.3597, rel=1e-3)
    assert float(loss.L2RelLoss(reduction="sum")(out, lab)["u"]) > 0
    # int weight should be applied just like float weight
    assert float(loss.L2RelLoss(weight=2)(out, lab)["u"]) == pytest.approx(
        2.0 * base, rel=1e-5
    )
    # [B, 1] weight_dict must not broadcast with [B] into [B, B]
    w_col = paddle.to_tensor([[1.0], [3.0]])
    weighted = loss.L2RelLoss(reduction="sum")(out, lab, weight_dict={"u": w_col})
    per_sample = loss.L2RelLoss().rel_loss(out["u"], lab["u"])
    expected_u = float(per_sample[0] * 1.0 + per_sample[1] * 3.0)
    assert float(weighted["u"]) == pytest.approx(expected_u, rel=1e-5)
    # key absent from weight_dict should not raise KeyError
    assert float(weighted["v"]) == pytest.approx(
        float(loss.L2RelLoss(reduction="sum")(out, lab)["v"]), rel=1e-5
    )
    with pytest.raises(ValueError, match="reduction should be"):
        loss.L2RelLoss(reduction="bad")


def test_periodic_losses(device):
    out = {"u": paddle.to_tensor([[0.0], [1.0], [0.0], [1.0]])}
    lab = {"u": paddle.to_tensor([[0.0], [0.0], [0.0], [0.0]])}
    assert float(loss.PeriodicL1Loss()(out, lab)["u"]) == pytest.approx(0.0)
    assert float(loss.PeriodicL2Loss()(out, lab)["u"]) == pytest.approx(0.0)

    # Full-length (2*n_output) weight_dict and area tensors must be sliced to n_output,
    # and missing keys in weight_dict must be ignored cleanly.
    out_nz = {
        "u": paddle.to_tensor([[1.0], [3.0], [0.0], [1.0]]),
        "v": paddle.to_tensor([[2.0], [4.0], [0.0], [2.0]]),
        "area": paddle.to_tensor([[2.0], [3.0], [2.0], [3.0]]),
    }
    lab_nz = {
        "u": paddle.zeros([4, 1]),
        "v": paddle.zeros([4, 1]),
    }
    w_full = {"u": paddle.to_tensor([[4.0], [5.0], [4.0], [5.0]])}
    w_half = {"u": paddle.to_tensor([[4.0], [5.0]])}
    out_half_area = {**out_nz, "area": paddle.to_tensor([[2.0], [3.0]])}

    for cls in (loss.PeriodicMSELoss, loss.PeriodicL1Loss, loss.PeriodicL2Loss):
        fn = cls()
        res_full = fn(out_nz, lab_nz, weight_dict=w_full)
        res_half = fn(out_half_area, lab_nz, weight_dict=w_half)
        assert float(res_full["u"]) == pytest.approx(float(res_half["u"]), rel=1e-5)
        assert float(res_full["v"]) == pytest.approx(float(res_half["v"]), rel=1e-5)
        # 0-D scalar tensor weight should also work without len() error
        res_scalar = fn(out_nz, lab_nz, weight_dict={"u": paddle.to_tensor(2.0)})
        assert float(res_scalar["u"]) > 0

    odd = {"u": paddle.to_tensor([[0.0], [1.0], [2.0]])}
    with pytest.raises(ValueError, match="should be even"):
        loss.PeriodicL1Loss()(odd, {"u": paddle.zeros([3, 1])})
    with pytest.raises(ValueError, match="should be even"):
        loss.PeriodicL2Loss()(odd, {"u": paddle.zeros([3, 1])})


def test_bce_and_focal_loss(device):
    logits = {"u": paddle.to_tensor([[0.5, -0.5], [2.0, -2.0]])}
    targets = {"u": paddle.to_tensor([[1.0, 0.0], [1.0, 0.0]])}

    base_bce = float(loss.BCELoss()(logits, targets)["u"])
    assert base_bce > 0
    assert float(loss.BCELoss(reduction="sum")(logits, targets)["u"]) > base_bce

    # area, weight_dict, and self.weight (scalar and dict) all apply in BCELoss
    logits_area = {**logits, "area": paddle.full([2, 2], 2.0)}
    assert float(loss.BCELoss()(logits_area, targets)["u"]) == pytest.approx(
        2.0 * base_bce, rel=1e-5
    )
    assert float(
        loss.BCELoss()(logits, targets, weight_dict={"u": 3.0})["u"]
    ) == pytest.approx(3.0 * base_bce, rel=1e-5)
    assert float(loss.BCELoss(weight=4.0)(logits, targets)["u"]) == pytest.approx(
        4.0 * base_bce, rel=1e-5
    )
    assert float(
        loss.BCELoss(weight={"u": 0.5})(logits, targets)["u"]
    ) == pytest.approx(0.5 * base_bce, rel=1e-5)

    if hasattr(loss, "FocalLoss"):
        focal = loss.FocalLoss(alpha=0.25, gamma=2.0)
        assert float(focal(logits, targets)["u"]) > 0
    with pytest.raises(ValueError, match="reduction should be"):
        loss.BCELoss(reduction="median")


def test_kl_loss(device):
    out_zero = {"mu": paddle.zeros([4, 2]), "log_sigma": paddle.zeros([4, 2])}
    res_zero = loss.KLLoss()(out_zero)
    assert isinstance(res_zero, dict)
    assert set(res_zero.keys()) == {"kl_loss"}
    # KL to a standard normal is 0 when mu=0, sigma=1
    assert float(res_zero["kl_loss"]) == pytest.approx(0.0, abs=1e-6)

    # Non-zero KL: mu=1, log_sigma=0 -> 0.5 * (exp(0) + 1^2 - 1 - 0) = 0.5 per element
    # Shape [4, 2] -> sum = 4.0, mean (sum / batch_size) = 1.0
    out = {"mu": paddle.ones([4, 2]), "log_sigma": paddle.zeros([4, 2])}
    mean_res = loss.KLLoss(reduction="mean")(out)
    sum_res = loss.KLLoss(reduction="sum")(out)
    assert isinstance(mean_res, dict) and "kl_loss" in mean_res
    assert float(mean_res["kl_loss"]) == pytest.approx(1.0, rel=1e-5)
    assert float(sum_res["kl_loss"]) == pytest.approx(4.0, rel=1e-5)

    # weight_dict["kl_loss"] (scalar and per-sample tensor) and absent key
    assert float(
        loss.KLLoss(reduction="mean")(out, weight_dict={"kl_loss": 3.0})["kl_loss"]
    ) == pytest.approx(3.0, rel=1e-5)
    sample_w = paddle.to_tensor([[1.0], [2.0], [3.0], [4.0]])
    # per-sample KL is 1.0 (two elements of 0.5), weighted sum = 1+2+3+4 = 10, mean = 2.5
    assert float(
        loss.KLLoss(reduction="mean")(out, weight_dict={"kl_loss": sample_w})["kl_loss"]
    ) == pytest.approx(2.5, rel=1e-5)
    assert float(
        loss.KLLoss(reduction="sum")(out, weight_dict={"kl_loss": sample_w})["kl_loss"]
    ) == pytest.approx(10.0, rel=1e-5)
    assert float(
        loss.KLLoss(reduction="mean")(out, weight_dict={"other": 99.0})["kl_loss"]
    ) == pytest.approx(1.0, rel=1e-5)

    # scalar weight (int and float) and dict weight
    assert float(loss.KLLoss(weight=2)(out)["kl_loss"]) == pytest.approx(2.0, rel=1e-5)
    assert float(loss.KLLoss(weight=0.5)(out)["kl_loss"]) == pytest.approx(
        0.5, rel=1e-5
    )
    assert float(loss.KLLoss(weight={"kl_loss": 2.5})(out)["kl_loss"]) == pytest.approx(
        2.5, rel=1e-5
    )
    assert float(loss.KLLoss(weight={"other": 99.0})(out)["kl_loss"]) == pytest.approx(
        1.0, rel=1e-5
    )

    with pytest.raises(ValueError, match="reduction should be"):
        loss.KLLoss(reduction="median")


def test_integral_loss(device):
    # IntegralLoss integrates along axis 1 using output_dict["area"]
    out = {
        "u": paddle.to_tensor([[1.0, 2.0], [3.0, 4.0]]),
        "area": paddle.to_tensor([[0.5, 0.5], [0.5, 0.5]]),
    }
    lab = {"u": paddle.to_tensor([[1.5], [3.5]])}
    weighted = paddle.to_tensor([[1.0], [1.0]])
    value = loss.IntegralLoss()(out, lab, weight_dict={"u": weighted})
    assert "u" in value
    # each row integrates to 1.5 and 3.5 respectively -> zero MSE -> sqrt(=0)
    assert float(value["u"]) == pytest.approx(2.0, abs=1e-6)

    scaled = loss.IntegralLoss(weight=2.0)(out, lab)
    assert float(scaled["u"]) == pytest.approx(4.0, abs=1e-6)


def test_l2_loss_zero_residual_grad_and_exact_nonzero(device):
    # 1) Non-zero residuals match sq_sum.sqrt() bit-for-bit in forward and backward.
    pred = paddle.to_tensor([[0.5, 0.9], [1.1, -1.3]], stop_gradient=False)
    pred_ref = paddle.to_tensor([[0.5, 0.9], [1.1, -1.3]], stop_gradient=False)
    target = paddle.to_tensor([[-1.8, 1.0], [-0.2, 2.5]])

    res = loss.L2Loss()({"u": pred}, {"u": target})["u"]
    ref = (
        paddle.nn.functional.mse_loss(pred_ref, target, "none")
        .sum(axis=1)
        .sqrt()
        .mean()
    )
    res.backward()
    ref.backward()
    np.testing.assert_allclose(res.numpy(), ref.numpy(), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(
        pred.grad.numpy(), pred_ref.grad.numpy(), rtol=0.0, atol=0.0
    )

    # 2) All-zero residuals produce exact 0.0 loss and finite 0.0 gradients.
    pred_zero = paddle.to_tensor([[1.0, -2.0], [3.0, 4.0]], stop_gradient=False)
    target_zero = pred_zero.detach().clone()
    res_zero = loss.L2Loss()({"u": pred_zero}, {"u": target_zero})["u"]
    res_zero.backward()
    np.testing.assert_allclose(res_zero.numpy(), 0.0, rtol=0.0, atol=0.0)
    assert np.all(np.isfinite(pred_zero.grad.numpy()))
    np.testing.assert_allclose(
        pred_zero.grad.numpy(), np.zeros_like(pred_zero.numpy()), rtol=0.0, atol=0.0
    )

    # 3) Mixed batch: zero-residual row gets 0.0 grad while non-zero row matches ref.
    pred_mix = paddle.to_tensor([[1.0, -2.0], [1.1, -1.3]], stop_gradient=False)
    target_mix = paddle.to_tensor([[1.0, -2.0], [-0.2, 2.5]])
    res_mix = loss.L2Loss(reduction="sum")({"u": pred_mix}, {"u": target_mix})["u"]
    res_mix.backward()

    pred_nz = paddle.to_tensor([[1.1, -1.3]], stop_gradient=False)
    target_nz = paddle.to_tensor([[-0.2, 2.5]])
    ref_nz = (
        paddle.nn.functional.mse_loss(pred_nz, target_nz, "none")
        .sum(axis=1)
        .sqrt()
        .sum()
    )
    ref_nz.backward()

    assert np.all(np.isfinite(pred_mix.grad.numpy()))
    np.testing.assert_allclose(
        pred_mix.grad.numpy()[0], np.zeros([2], dtype=np.float32), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        pred_mix.grad.numpy()[1], pred_nz.grad.numpy()[0], rtol=0.0, atol=0.0
    )


def test_periodic_l2_loss_zero_residual_grad_and_exact_nonzero(device):
    # 1) Non-zero periodic pairs match sq_sum.sqrt() bit-for-bit.
    pred = paddle.to_tensor(
        [[0.5, 0.9], [1.1, -1.3], [-1.8, 1.0], [-0.2, 2.5]], stop_gradient=False
    )
    pred_ref = paddle.to_tensor(
        [[0.5, 0.9], [1.1, -1.3], [-1.8, 1.0], [-0.2, 2.5]], stop_gradient=False
    )
    lab = {"u": paddle.zeros([4, 2])}

    res = loss.PeriodicL2Loss()({"u": pred}, lab)["u"]
    ref = (
        paddle.nn.functional.mse_loss(pred_ref[:2], pred_ref[2:], "none")
        .sum(axis=1)
        .sqrt()
        .mean()
    )
    res.backward()
    ref.backward()
    np.testing.assert_allclose(res.numpy(), ref.numpy(), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(
        pred.grad.numpy(), pred_ref.grad.numpy(), rtol=0.0, atol=0.0
    )

    # 2) All-zero periodic residuals produce exact 0.0 loss and finite 0.0 gradients.
    pred_zero = paddle.to_tensor(
        [[1.0, -2.0], [3.0, 4.0], [1.0, -2.0], [3.0, 4.0]], stop_gradient=False
    )
    res_zero = loss.PeriodicL2Loss()({"u": pred_zero}, lab)["u"]
    res_zero.backward()
    np.testing.assert_allclose(res_zero.numpy(), 0.0, rtol=0.0, atol=0.0)
    assert np.all(np.isfinite(pred_zero.grad.numpy()))
    np.testing.assert_allclose(
        pred_zero.grad.numpy(), np.zeros_like(pred_zero.numpy()), rtol=0.0, atol=0.0
    )

    # 3) Mixed batch: pair 0 is zero residual, pair 1 is non-zero residual.
    pred_mix = paddle.to_tensor(
        [[1.0, -2.0], [1.1, -1.3], [1.0, -2.0], [-0.2, 2.5]], stop_gradient=False
    )
    res_mix = loss.PeriodicL2Loss(reduction="sum")({"u": pred_mix}, lab)["u"]
    res_mix.backward()

    pred_pair = paddle.to_tensor([[1.1, -1.3], [-0.2, 2.5]], stop_gradient=False)
    ref_pair = (
        paddle.nn.functional.mse_loss(pred_pair[:1], pred_pair[1:], "none")
        .sum(axis=1)
        .sqrt()
        .sum()
    )
    ref_pair.backward()

    assert np.all(np.isfinite(pred_mix.grad.numpy()))
    np.testing.assert_allclose(
        pred_mix.grad.numpy()[0], np.zeros([2], dtype=np.float32), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        pred_mix.grad.numpy()[2], np.zeros([2], dtype=np.float32), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        pred_mix.grad.numpy()[1], pred_pair.grad.numpy()[0], rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(
        pred_mix.grad.numpy()[3], pred_pair.grad.numpy()[1], rtol=0.0, atol=0.0
    )


def test_l2_and_periodic_l2_loss_propagate_nan(device):
    """Zero-masking in L2Loss and PeriodicL2Loss must propagate NaN instead of returning 0."""
    nan_all = paddle.to_tensor([[float("nan"), float("nan")]], dtype="float32")
    zero_one = paddle.zeros([1, 2], dtype="float32")
    assert np.isnan(loss.L2Loss()({"u": nan_all}, {"u": zero_one})["u"].numpy())

    nan_mix = paddle.to_tensor([[float("nan"), 1.0], [2.0, 3.0]], dtype="float32")
    target_mix = paddle.to_tensor([[0.0, 0.0], [1.0, 1.0]], dtype="float32")
    assert np.isnan(loss.L2Loss()({"u": nan_mix}, {"u": target_mix})["u"].numpy())

    periodic_nan = paddle.to_tensor([[float("nan"), 1.0], [0.0, 0.0]], dtype="float32")
    assert np.isnan(
        loss.PeriodicL2Loss()({"u": periodic_nan}, {"u": paddle.zeros([2, 2])})[
            "u"
        ].numpy()
    )


def test_l1_l2_and_periodic_1d_and_4d_inputs(device):
    """L1/L2/PeriodicL1/PeriodicL2 accept 1D inputs cleanly and preserve 4D axis=1 behavior."""
    # 1) 1D inputs [N] must match 2D [N, 1] bit-for-bit in forward and backward.
    pred_vals = [0.5, -1.25, 2.0, -0.75]
    target_vals = [-0.5, 0.75, 1.5, 0.25]
    for cls in (loss.L1Loss, loss.PeriodicL1Loss, loss.L2Loss, loss.PeriodicL2Loss):
        for reduction in ("mean", "sum"):
            fn = cls(reduction=reduction)
            p1d = paddle.to_tensor(pred_vals, stop_gradient=False)
            t1d = paddle.to_tensor(target_vals)
            p2d = paddle.to_tensor([[v] for v in pred_vals], stop_gradient=False)
            t2d = paddle.to_tensor([[v] for v in target_vals])

            r1d = fn({"u": p1d}, {"u": t1d})["u"]
            r2d = fn({"u": p2d}, {"u": t2d})["u"]
            r1d.backward()
            r2d.backward()

            np.testing.assert_allclose(r1d.numpy(), r2d.numpy(), rtol=0.0, atol=0.0)
            np.testing.assert_allclose(
                p1d.grad.numpy(), p2d.grad.numpy().reshape([-1]), rtol=0.0, atol=0.0
            )

    # 2) 1D L2Loss and PeriodicL2Loss retain zero-residual gradient safety.
    p1d_zero = paddle.to_tensor([1.0, -2.0, 3.0, 4.0], stop_gradient=False)
    r_l2_zero = loss.L2Loss()({"u": p1d_zero}, {"u": p1d_zero.detach().clone()})["u"]
    r_l2_zero.backward()
    np.testing.assert_allclose(r_l2_zero.numpy(), 0.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(
        p1d_zero.grad.numpy(), np.zeros([4], dtype=np.float32), rtol=0.0, atol=0.0
    )

    p1d_mix = paddle.to_tensor([1.0, 3.0], stop_gradient=False)
    t1d_mix = paddle.to_tensor([1.0, 1.0])
    r_l2_mix = loss.L2Loss(reduction="sum")({"u": p1d_mix}, {"u": t1d_mix})["u"]
    r_l2_mix.backward()
    np.testing.assert_allclose(r_l2_mix.numpy(), 2.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(
        p1d_mix.grad.numpy(), np.array([0.0, 1.0], dtype=np.float32), rtol=0.0, atol=0.0
    )

    p1d_per_mix = paddle.to_tensor([1.0, 3.0, 1.0, 1.0], stop_gradient=False)
    r_per_mix = loss.PeriodicL2Loss(reduction="sum")(
        {"u": p1d_per_mix}, {"u": paddle.zeros([4])}
    )["u"]
    r_per_mix.backward()
    np.testing.assert_allclose(r_per_mix.numpy(), 2.0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(
        p1d_per_mix.grad.numpy(),
        np.array([0.0, 1.0, 0.0, -1.0], dtype=np.float32),
        rtol=0.0,
        atol=0.0,
    )

    # 3) 4D inputs [B, C, H, W] (e.g. examples/tgcn) keep exact axis=1 aggregation.
    paddle.seed(0)
    p4d = paddle.randn([4, 3, 2, 2])
    t4d = paddle.randn([4, 3, 2, 2])
    for reduction in ("mean", "sum"):
        reduce_fn = (lambda x: x.mean()) if reduction == "mean" else (lambda x: x.sum())

        ref_l1 = reduce_fn(paddle.nn.functional.l1_loss(p4d, t4d, "none").sum(axis=1))
        np.testing.assert_allclose(
            loss.L1Loss(reduction=reduction)({"u": p4d}, {"u": t4d})["u"].numpy(),
            ref_l1.numpy(),
            rtol=0.0,
            atol=0.0,
        )

        ref_pl1 = reduce_fn(
            paddle.nn.functional.l1_loss(p4d[:2], p4d[2:], "none").sum(axis=1)
        )
        np.testing.assert_allclose(
            loss.PeriodicL1Loss(reduction=reduction)({"u": p4d}, {"u": t4d})[
                "u"
            ].numpy(),
            ref_pl1.numpy(),
            rtol=0.0,
            atol=0.0,
        )

        ref_l2 = reduce_fn(
            paddle.nn.functional.mse_loss(p4d, t4d, "none").sum(axis=1).sqrt()
        )
        np.testing.assert_allclose(
            loss.L2Loss(reduction=reduction)({"u": p4d}, {"u": t4d})["u"].numpy(),
            ref_l2.numpy(),
            rtol=0.0,
            atol=0.0,
        )

        ref_pl2 = reduce_fn(
            paddle.nn.functional.mse_loss(p4d[:2], p4d[2:], "none").sum(axis=1).sqrt()
        )
        np.testing.assert_allclose(
            loss.PeriodicL2Loss(reduction=reduction)({"u": p4d}, {"u": t4d})[
                "u"
            ].numpy(),
            ref_pl2.numpy(),
            rtol=0.0,
            atol=0.0,
        )


def test_focal_loss_numerical_stability_and_values(device):
    """FocalLoss matches analytical values and avoids NaN grads for 0 < gamma < 1 at extreme logits."""
    # 1) Moderate logits match float64 analytical reference for gamma=2.0 and gamma=0.5.
    z_np = np.array([[0.5, -0.5], [2.0, -2.0]], dtype=np.float64)
    y_np = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float64)
    alpha = 0.25
    bce_ref = np.maximum(z_np, 0.0) - z_np * y_np + np.log1p(np.exp(-np.abs(z_np)))
    one_minus_pt_ref = 1.0 / (1.0 + np.exp(z_np * (2.0 * y_np - 1.0)))
    alpha_t_ref = alpha * y_np + (1.0 - alpha) * (1.0 - y_np)

    for gamma in (2.0, 0.5):
        expected = float(
            (alpha_t_ref * (one_minus_pt_ref**gamma) * bce_ref).sum(axis=1).mean()
        )
        logits = paddle.to_tensor(z_np.astype(np.float32), stop_gradient=False)
        targets = paddle.to_tensor(y_np.astype(np.float32))
        res = loss.FocalLoss(alpha=alpha, gamma=gamma)({"u": logits}, {"u": targets})[
            "u"
        ]
        res.backward()
        # float32 sigmoid/exp rounding vs float64 analytical formula.
        np.testing.assert_allclose(float(res), expected, rtol=1e-6, atol=1e-7)
        assert np.all(np.isfinite(logits.grad.numpy()))

    # 2) 0 < gamma < 1 at +/-30.0 and extreme +/-200.0 (both confident-correct and confident-wrong).
    for gamma in (0.5, 0.0):
        logits_ext = paddle.to_tensor(
            [
                [30.0, -30.0],
                [200.0, -200.0],
                [-30.0, 30.0],
                [-200.0, 200.0],
            ],
            dtype="float32",
            stop_gradient=False,
        )
        targets_ext = paddle.to_tensor(
            [
                [1.0, 0.0],
                [1.0, 0.0],
                [1.0, 0.0],
                [1.0, 0.0],
            ],
            dtype="float32",
        )
        res_ext = loss.FocalLoss(alpha=0.25, gamma=gamma)(
            {"u": logits_ext}, {"u": targets_ext}
        )["u"]
        res_ext.backward()

        assert np.isfinite(float(res_ext))
        assert float(res_ext) >= 0.0
        grad_np = logits_ext.grad.numpy()
        assert np.all(np.isfinite(grad_np))
        # Confident-wrong rows have one_minus_pt == 1.0 and d(bce)/dz == -(2y - 1),
        # so d(mean_over_4)/dz = [-0.25 / 4, +0.75 / 4] = [-0.0625, +0.1875] exactly.
        expected_wrong_grad = np.array([-0.0625, 0.1875], dtype=np.float32)
        np.testing.assert_allclose(grad_np[2], expected_wrong_grad, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(grad_np[3], expected_wrong_grad, rtol=0.0, atol=0.0)


if __name__ == "__main__":
    pytest.main()
