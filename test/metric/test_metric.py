# Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math

import numpy as np
import paddle
import pytest

from ppsci.metric import MAE
from ppsci.metric import MSE
from ppsci.metric import RMSE
from ppsci.metric import FunctionalMetric
from ppsci.metric import L2Rel
from ppsci.metric import LatitudeWeightedACC
from ppsci.metric import LatitudeWeightedRMSE
from ppsci.metric import MaxAE
from ppsci.metric import MeanL2Rel
from ppsci.metric import R2Score


@pytest.fixture
def output_label():
    output = {"u": paddle.to_tensor([[1.0, 2.0], [3.0, 5.0]], dtype="float32")}
    label = {"u": paddle.to_tensor([[2.0, 2.0], [3.0, 3.0]], dtype="float32")}
    return output, label


def test_mse(output_label):
    output, label = output_label

    result = MSE()(output, label)
    assert result["u"].item() == pytest.approx(1.25, rel=1e-6)

    result = MSE(keep_batch=True)(output, label)
    assert result["u"].shape == (2,)
    assert result["u"][0].item() == pytest.approx(0.5, rel=1e-6)
    assert result["u"][1].item() == pytest.approx(2.0, rel=1e-6)


def test_mae(output_label):
    output, label = output_label

    result = MAE()(output, label)
    assert result["u"].item() == pytest.approx(0.75, rel=1e-6)

    result = MAE(keep_batch=True)(output, label)
    assert result["u"].shape == (2,)
    assert result["u"][0].item() == pytest.approx(0.5, rel=1e-6)
    assert result["u"][1].item() == pytest.approx(1.0, rel=1e-6)


def test_rmse(output_label):
    output, label = output_label

    result = RMSE()(output, label)
    assert result["u"].item() == pytest.approx(math.sqrt(1.25), rel=1e-6)

    with pytest.raises(ValueError, match="keep_batch should be False"):
        RMSE(keep_batch=True)


def test_l2_rel(output_label):
    output, label = output_label

    result = L2Rel()(output, label)
    expected = math.sqrt(5) / math.sqrt(26)
    assert result["u"].item() == pytest.approx(expected, rel=1e-5)

    with pytest.raises(ValueError, match="keep_batch should be False"):
        L2Rel(keep_batch=True)


def test_mean_l2_rel(output_label):
    output, label = output_label

    result = MeanL2Rel()(output, label)
    assert result["u"].item() == pytest.approx(0.412479, rel=1e-5)

    result = MeanL2Rel(keep_batch=True)(output, label)
    assert result["u"].shape == (2,)
    assert result["u"][0].item() == pytest.approx(0.353553, rel=1e-5)
    assert result["u"][1].item() == pytest.approx(0.471405, rel=1e-5)


def test_r2_score(output_label):
    output, label = output_label

    result = R2Score()(output, label)
    assert result["u"].item() == pytest.approx(-4.0, rel=1e-6)

    perfect = R2Score()(output, output)
    assert perfect["u"].item() == pytest.approx(1.0, abs=1e-6)


def test_r2_score_keep_batch_shape(output_label):
    output, label = output_label

    result = R2Score(keep_batch=True)(output, label)
    # Constant targets still use the original denominator stabilization.
    assert result["u"].shape == (2,)
    np.testing.assert_allclose(result["u"].numpy(), [-1e8, -4e8], rtol=1e-6)


def test_r2_score_keep_batch_values():
    output = {"u": paddle.to_tensor([[1.0, 2.0], [3.0, 5.0]])}
    label = {"u": paddle.to_tensor([[1.0, 3.0], [2.0, 4.0]])}

    result = R2Score(keep_batch=True)(output, label)
    # row 0: 1 - 1/2 = 0.5; row 1: 1 - 2/2 = 0.0
    np.testing.assert_allclose(result["u"].numpy(), [0.5, 0.0], atol=1e-6)


@pytest.mark.parametrize("shape", [(2,), (2, 1)])
def test_r2_score_keep_batch_scalar_samples(shape):
    output = {"u": paddle.to_tensor([1.0, 2.0]).reshape(shape)}
    label = {"u": paddle.to_tensor([1.0, 3.0]).reshape(shape)}

    result = R2Score(keep_batch=True)(output, label)
    assert result["u"].shape == (2,)
    np.testing.assert_allclose(result["u"].numpy(), [1.0, -1e8], rtol=1e-6)


def test_r2_score_keep_batch_multiple_feature_axes():
    output = {
        "u": paddle.to_tensor([[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]])
    }
    label = {
        "u": paddle.to_tensor([[[1.0, 3.0], [2.0, 4.0]], [[5.0, 7.0], [6.0, 8.0]]])
    }

    result = R2Score(keep_batch=True)(output, label)

    assert result["u"].shape == (2,)
    np.testing.assert_allclose(result["u"].numpy(), [0.6, 0.6], rtol=1e-6)


@pytest.mark.parametrize(
    "target,prediction,expected",
    [
        ([2.0] * 4, [3.0] * 4, -399999999.0),
        ([2.0, 2.0], [2.0, 2.0], 1.0),
        ([2.0], [3.0], -99999999.0),
        ([0.0, 1e-7], [0.0, 1.0], -99999929.000036),
        ([2.0, 2.0], [2.0 + 1e-7, 2.0], 0.9999990000000033),
    ],
)
def test_r2_score_preserves_original_numerical_behavior(target, prediction, expected):
    output = {"u": paddle.to_tensor(prediction, dtype="float64").reshape([-1, 1])}
    label = {"u": paddle.to_tensor(target, dtype="float64").reshape([-1, 1])}

    result = R2Score()(output, label)

    assert result["u"].shape == ()
    assert result["u"].item() == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_max_ae(output_label):
    output, label = output_label

    result = MaxAE()(output, label)
    assert result["u"].item() == pytest.approx(2.0, rel=1e-6)

    result = MaxAE(keep_batch=True)(output, label)
    assert result["u"].shape == (2,)
    assert result["u"][0].item() == pytest.approx(1.0, rel=1e-6)
    assert result["u"][1].item() == pytest.approx(2.0, rel=1e-6)


def test_functional_metric(output_label):
    output, label = output_label

    metric = FunctionalMetric(
        lambda output_dict, label_dict: {
            "mae": (output_dict["u"] - label_dict["u"]).abs().mean()
        }
    )
    result = metric(output, label)
    assert result["mae"].item() == pytest.approx(0.75, rel=1e-6)

    # A 0-dim metric value is rejected when keep_batch is True.
    scalar_metric = FunctionalMetric(
        lambda output_dict, label_dict: {
            "mae": (output_dict["u"] - label_dict["u"]).abs().mean()
        },
        keep_batch=True,
    )
    with pytest.raises(AssertionError):
        scalar_metric(output, label)

    # A per-sample metric value is accepted and kept as-is.
    per_sample_metric = FunctionalMetric(
        lambda output_dict, label_dict: {
            "mse_per_sample": ((output_dict["u"] - label_dict["u"]) ** 2).mean(axis=1)
        },
        keep_batch=True,
    )
    result = per_sample_metric(output, label)
    assert result["mse_per_sample"].shape == (2,)
    assert result["mse_per_sample"][0].item() == pytest.approx(0.5, rel=1e-6)
    assert result["mse_per_sample"][1].item() == pytest.approx(2.0, rel=1e-6)


def test_mean_l2_rel_3d_and_4d():
    paddle.seed(0)
    for shape in ([3, 4, 5], [2, 3, 4, 5]):
        out = paddle.randn(shape, dtype="float32")
        lab = paddle.randn(shape, dtype="float32") + 1.0
        out_flat = out.reshape([shape[0], -1])
        lab_flat = lab.reshape([shape[0], -1])

        res_batch = MeanL2Rel(keep_batch=True)({"u": out}, {"u": lab})["u"]
        exp_batch = MeanL2Rel(keep_batch=True)({"u": out_flat}, {"u": lab_flat})["u"]
        assert list(res_batch.shape) == [shape[0]]
        np.testing.assert_allclose(res_batch.numpy(), exp_batch.numpy(), rtol=1e-5)

        res_mean = MeanL2Rel(keep_batch=False)({"u": out}, {"u": lab})["u"]
        exp_mean = MeanL2Rel(keep_batch=False)({"u": out_flat}, {"u": lab_flat})["u"]
        assert float(res_mean) == pytest.approx(float(exp_mean), rel=1e-5)


def test_mae_mse_max_ae_1d_inputs():
    output = {"u": paddle.to_tensor([1.0, 2.5, -1.0, 4.0], dtype="float32")}
    label = {"u": paddle.to_tensor([1.5, 0.5, 1.0, 4.0], dtype="float32")}

    # keep_batch=True on 1D [B] preserves per-sample values without collapsing to scalar.
    mae_batch = MAE(keep_batch=True)(output, label)["u"]
    assert mae_batch.shape == (4,)
    np.testing.assert_allclose(
        mae_batch.numpy(),
        np.array([0.5, 2.0, 2.0, 0.0], dtype=np.float32),
        rtol=0.0,
        atol=0.0,
    )

    mse_batch = MSE(keep_batch=True)(output, label)["u"]
    assert mse_batch.shape == (4,)
    np.testing.assert_allclose(
        mse_batch.numpy(),
        np.array([0.25, 4.0, 4.0, 0.0], dtype=np.float32),
        rtol=0.0,
        atol=0.0,
    )

    max_ae_batch = MaxAE(keep_batch=True)(output, label)["u"]
    assert max_ae_batch.shape == (4,)
    np.testing.assert_allclose(
        max_ae_batch.numpy(),
        np.array([0.5, 2.0, 2.0, 0.0], dtype=np.float32),
        rtol=0.0,
        atol=0.0,
    )

    # keep_batch=False on 1D [B] still reduces to 0D scalar.
    mae_scalar = MAE(keep_batch=False)(output, label)["u"]
    assert mae_scalar.shape == ()
    np.testing.assert_allclose(
        mae_scalar.numpy(), np.array(1.125, dtype=np.float32), rtol=0.0, atol=0.0
    )

    mse_scalar = MSE(keep_batch=False)(output, label)["u"]
    assert mse_scalar.shape == ()
    np.testing.assert_allclose(
        mse_scalar.numpy(), np.array(2.0625, dtype=np.float32), rtol=0.0, atol=0.0
    )

    max_ae_scalar = MaxAE(keep_batch=False)(output, label)["u"]
    assert max_ae_scalar.shape == ()
    np.testing.assert_allclose(
        max_ae_scalar.numpy(), np.array(2.0, dtype=np.float32), rtol=0.0, atol=0.0
    )


def test_mae_mse_max_ae_keep_batch_2d_and_3d():
    out_2d = {"u": paddle.to_tensor([[1.0, 2.0], [3.0, 5.0]], dtype="float32")}
    lab_2d = {"u": paddle.to_tensor([[2.0, 2.0], [3.0, 3.0]], dtype="float32")}

    for metric_cls, expected in (
        (MAE, [0.5, 1.0]),
        (MSE, [0.5, 2.0]),
        (MaxAE, [1.0, 2.0]),
    ):
        res = metric_cls(keep_batch=True)(out_2d, lab_2d)["u"]
        assert res.shape == (2,)
        np.testing.assert_allclose(
            res.numpy(), np.array(expected, dtype=np.float32), rtol=0.0, atol=0.0
        )

    out_3d = {
        "u": paddle.to_tensor(
            [[[1.0, 2.0], [3.0, 4.0]], [[0.5, 1.5], [2.0, 6.0]]], dtype="float32"
        )
    }
    lab_3d = {
        "u": paddle.to_tensor(
            [[[0.0, 2.0], [2.0, 2.0]], [[0.5, 1.5], [4.0, 2.0]]], dtype="float32"
        )
    }

    for metric_cls, expected in (
        (MAE, [1.0, 1.5]),
        (MSE, [1.5, 5.0]),
        (MaxAE, [2.0, 4.0]),
    ):
        res = metric_cls(keep_batch=True)(out_3d, lab_3d)["u"]
        assert res.shape == (2,)
        np.testing.assert_allclose(
            res.numpy(), np.array(expected, dtype=np.float32), rtol=0.0, atol=0.0
        )


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_latitude_weighted_acc_default_mean_and_zero_anomaly(dtype):
    prev_dtype = paddle.get_default_dtype()
    paddle.set_default_dtype(dtype)
    try:
        metric_mean = LatitudeWeightedACC(num_lat=4)
        metric_batch = LatitudeWeightedACC(num_lat=4, keep_batch=True)
        assert metric_mean.mean is None
        assert metric_batch.mean is None

        zeros = paddle.zeros([2, 2, 4, 3], dtype=dtype)
        nonzero = paddle.ones([2, 2, 4, 3], dtype=dtype)

        # All-zero and single-side zero anomalies return exact finite 0.0 instead of NaN.
        for out_tensor, lab_tensor in (
            (zeros, zeros),
            (zeros, nonzero),
            (nonzero, zeros),
        ):
            res_scalar = metric_mean({"u": out_tensor}, {"u": lab_tensor})["u"]
            assert res_scalar.shape == ()
            assert np.isfinite(res_scalar.numpy())
            np.testing.assert_allclose(
                res_scalar.numpy(), np.array(0.0, dtype=dtype), rtol=0.0, atol=0.0
            )

            res_batch = metric_batch({"u": out_tensor}, {"u": lab_tensor})["u"]
            assert res_batch.shape == (2,)
            assert np.all(np.isfinite(res_batch.numpy()))
            np.testing.assert_allclose(
                res_batch.numpy(), np.zeros((2,), dtype=dtype), rtol=0.0, atol=0.0
            )

        # Constant climatology field equal to mean gives zero anomaly and finite 0.0.
        clim_mean = np.full((1, 1, 4, 3), 2.5, dtype=dtype)
        const_field = paddle.full([2, 2, 4, 3], 2.5, dtype=dtype)
        metric_with_mean = LatitudeWeightedACC(num_lat=4, mean=clim_mean)
        res_const = metric_with_mean({"u": const_field}, {"u": const_field})["u"]
        assert res_const.shape == ()
        assert np.isfinite(res_const.numpy())
        np.testing.assert_allclose(
            res_const.numpy(), np.array(0.0, dtype=dtype), rtol=0.0, atol=0.0
        )

        # Mixed batch: sample 0 has zero anomaly (0.0), sample 1 has identical non-zero anomaly (1.0).
        mixed_out = np.zeros((2, 2, 4, 2), dtype=dtype)
        mixed_out[1] = 1.0
        mixed_tensor = paddle.to_tensor(mixed_out, dtype=dtype)
        res_mixed = metric_batch({"u": mixed_tensor}, {"u": mixed_tensor})["u"]
        assert res_mixed.shape == (2,)
        assert np.all(np.isfinite(res_mixed.numpy()))
        np.testing.assert_allclose(
            res_mixed.numpy(),
            np.array([0.0, 1.0], dtype=dtype),
            rtol=0.0,
            atol=0.0,
        )
    finally:
        paddle.set_default_dtype(prev_dtype)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_latitude_weighted_acc_nonzero_values(dtype):
    prev_dtype = paddle.get_default_dtype()
    paddle.set_default_dtype(dtype)
    try:
        # 1) Exact hand-computed ACC values:
        #    sample 0, ch 0: identical -> 1.0; sample 0, ch 1: orthogonal -> 0.0 (mean = 0.5)
        #    sample 1, ch 0: [1, 0] vs [3, 4] on interior lat -> 0.6; ch 1: opposite -> -1.0 (mean = -0.2)
        #    overall mean = (0.5 - 0.2) / 2 = 0.15
        out_np = np.zeros((2, 2, 4, 2), dtype=dtype)
        lab_np = np.zeros((2, 2, 4, 2), dtype=dtype)
        out_np[0, 0] = [[1.0, 2.0], [3.0, 4.0], [3.0, 4.0], [1.0, 2.0]]
        lab_np[0, 0] = [[1.0, 2.0], [3.0, 4.0], [3.0, 4.0], [1.0, 2.0]]
        out_np[0, 1] = [[3.0, 4.0]] * 4
        lab_np[0, 1] = [[4.0, -3.0]] * 4
        out_np[1, 0, 1] = [1.0, 0.0]
        lab_np[1, 0, 1] = [3.0, 4.0]
        out_np[1, 1] = [[0.0, 0.0], [3.0, 4.0], [1.0, -2.0], [0.0, 0.0]]
        lab_np[1, 1] = [[0.0, 0.0], [-3.0, -4.0], [-1.0, 2.0], [0.0, 0.0]]

        out = {"u": paddle.to_tensor(out_np, dtype=dtype)}
        lab = {"u": paddle.to_tensor(lab_np, dtype=dtype)}

        # Non-dyadic 0.6 and weighted sqrt/division introduce ~1-2 ULP rounding.
        tol = 1e-6 if dtype == "float32" else 1e-14

        res_scalar = LatitudeWeightedACC(num_lat=4)(out, lab)["u"]
        assert res_scalar.shape == ()
        np.testing.assert_allclose(
            res_scalar.numpy(), np.array(0.15, dtype=dtype), rtol=tol, atol=tol
        )

        res_batch = LatitudeWeightedACC(num_lat=4, keep_batch=True)(out, lab)["u"]
        assert res_batch.shape == (2,)
        np.testing.assert_allclose(
            res_batch.numpy(), np.array([0.5, -0.2], dtype=dtype), rtol=tol, atol=tol
        )

        var_batch = LatitudeWeightedACC(
            num_lat=4, keep_batch=True, variable_dict={"a": 0, "b": 1}
        )(out, lab)
        assert var_batch["u.a"].shape == (2,)
        assert var_batch["u.b"].shape == (2,)
        np.testing.assert_allclose(
            var_batch["u.a"].numpy(),
            np.array([1.0, 0.6], dtype=dtype),
            rtol=tol,
            atol=tol,
        )
        np.testing.assert_allclose(
            var_batch["u.b"].numpy(),
            np.array([0.0, -1.0], dtype=dtype),
            rtol=0.0,
            atol=0.0,
        )

        var_scalar = LatitudeWeightedACC(
            num_lat=4, keep_batch=False, variable_dict={"a": 0, "b": 1}
        )(out, lab)
        assert var_scalar["u.a"].shape == ()
        assert var_scalar["u.b"].shape == ()
        np.testing.assert_allclose(
            var_scalar["u.a"].numpy(), np.array(0.8, dtype=dtype), rtol=tol, atol=tol
        )
        np.testing.assert_allclose(
            var_scalar["u.b"].numpy(), np.array(-0.5, dtype=dtype), rtol=0.0, atol=0.0
        )

        # 2) General latitude-varying field matches explicit weighted ACC reference.
        out_gen = np.array(
            [
                [
                    [[1.0, -2.0], [3.0, 1.0], [-1.0, 4.0], [2.0, -1.0]],
                    [[0.5, 1.5], [-2.0, 0.5], [1.0, -1.0], [0.5, 2.0]],
                ],
                [
                    [[2.0, 0.0], [-1.0, 3.0], [2.0, -2.0], [-1.0, 1.0]],
                    [[-1.0, 2.0], [2.0, 2.0], [-3.0, 1.0], [1.0, -2.0]],
                ],
            ],
            dtype=dtype,
        )
        lab_gen = np.array(
            [
                [
                    [[0.5, -1.0], [2.0, 2.0], [1.0, 3.0], [-1.0, 1.0]],
                    [[1.0, 0.5], [-1.0, 1.5], [2.0, -0.5], [1.5, 1.0]],
                ],
                [
                    [[1.0, 1.0], [0.5, 2.0], [1.5, -1.0], [0.0, 2.0]],
                    [[1.0, -1.0], [-2.0, 1.0], [2.0, 0.5], [-1.0, 1.0]],
                ],
            ],
            dtype=dtype,
        )
        metric_gen = LatitudeWeightedACC(num_lat=4, keep_batch=True)
        w64 = metric_gen.weight.numpy().astype(np.float64)
        o64 = out_gen.astype(np.float64)
        l64 = lab_gen.astype(np.float64)
        ref_acc = np.sum(w64 * o64 * l64, axis=(-1, -2)) / np.sqrt(
            np.sum(w64 * o64**2, axis=(-1, -2))
            * np.sum(w64 * l64**2, axis=(-1, -2))
        )

        got_batch = metric_gen(
            {"u": paddle.to_tensor(out_gen, dtype=dtype)},
            {"u": paddle.to_tensor(lab_gen, dtype=dtype)},
        )["u"]
        # Weighted sum/sqrt/division in target dtype vs float64 NumPy reference (~1 ULP).
        np.testing.assert_allclose(
            got_batch.numpy(), ref_acc.mean(axis=1), rtol=tol, atol=tol
        )

        got_scalar = LatitudeWeightedACC(num_lat=4, keep_batch=False)(
            {"u": paddle.to_tensor(out_gen, dtype=dtype)},
            {"u": paddle.to_tensor(lab_gen, dtype=dtype)},
        )["u"]
        np.testing.assert_allclose(
            got_scalar.numpy(), ref_acc.mean(), rtol=tol, atol=tol
        )

        # 3) Non-zero climatology mean shifts anomalies and changes ACC accordingly.
        mean_np = np.array(
            [
                [[0.75, -0.5], [1.25, 0.5], [-0.25, 1.5], [0.5, -0.25]],
                [[-0.25, 1.0], [0.5, -0.5], [1.25, 0.25], [-0.5, 0.75]],
            ],
            dtype=dtype,
        )
        m64 = mean_np.astype(np.float64)
        o_anom = o64 - m64
        l_anom = l64 - m64
        ref_acc_mean = np.sum(w64 * o_anom * l_anom, axis=(-1, -2)) / np.sqrt(
            np.sum(w64 * o_anom**2, axis=(-1, -2))
            * np.sum(w64 * l_anom**2, axis=(-1, -2))
        )
        assert not np.allclose(ref_acc_mean, ref_acc)

        got_mean_batch = LatitudeWeightedACC(num_lat=4, mean=mean_np, keep_batch=True)(
            {"u": paddle.to_tensor(out_gen, dtype=dtype)},
            {"u": paddle.to_tensor(lab_gen, dtype=dtype)},
        )["u"]
        assert got_mean_batch.shape == (2,)
        np.testing.assert_allclose(
            got_mean_batch.numpy(), ref_acc_mean.mean(axis=1), rtol=tol, atol=tol
        )

        metric_mean_scalar = LatitudeWeightedACC(
            num_lat=4, mean=mean_np, keep_batch=False
        )
        got_mean_scalar = metric_mean_scalar(
            {"u": paddle.to_tensor(out_gen, dtype=dtype)},
            {"u": paddle.to_tensor(lab_gen, dtype=dtype)},
        )["u"]
        assert got_mean_scalar.shape == ()
        np.testing.assert_allclose(
            got_mean_scalar.numpy(), ref_acc_mean.mean(), rtol=tol, atol=tol
        )
    finally:
        paddle.set_default_dtype(prev_dtype)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_latitude_weighted_rmse(dtype):
    prev_dtype = paddle.get_default_dtype()
    paddle.set_default_dtype(dtype)
    try:
        num_lat = 4
        out_np = np.array(
            [
                [
                    [
                        [0.25, -0.5, 1.0],
                        [0.75, 0.25, -0.75],
                        [-1.0, 0.5, 0.25],
                        [0.5, -0.25, 0.75],
                    ],
                    [
                        [-0.5, 1.25, 0.0],
                        [0.25, -0.75, 0.5],
                        [1.0, -0.25, -0.5],
                        [-0.75, 0.5, 0.25],
                    ],
                ],
                [
                    [
                        [1.0, 0.25, -0.5],
                        [-0.25, 0.75, 0.5],
                        [0.5, -1.0, 0.25],
                        [-0.5, 0.75, -0.25],
                    ],
                    [
                        [0.75, -0.25, 0.5],
                        [-1.0, 0.5, 0.25],
                        [0.25, 0.75, -0.75],
                        [0.5, -0.5, 1.0],
                    ],
                ],
            ],
            dtype=dtype,
        )
        lab_np = np.array(
            [
                [
                    [
                        [0.0, -0.25, 0.5],
                        [0.25, 0.75, -0.25],
                        [-0.5, 0.0, 0.75],
                        [0.25, -0.75, 0.25],
                    ],
                    [
                        [-0.25, 0.75, 0.5],
                        [0.75, -0.25, 0.0],
                        [0.5, 0.25, -0.25],
                        [-0.25, 0.0, 0.75],
                    ],
                ],
                [
                    [
                        [0.5, 0.75, -0.25],
                        [0.25, 0.25, 0.0],
                        [0.0, -0.5, 0.75],
                        [-0.25, 0.25, 0.25],
                    ],
                    [
                        [0.25, 0.25, 0.0],
                        [-0.5, 0.0, 0.75],
                        [0.75, 0.25, -0.25],
                        [0.0, -0.25, 0.5],
                    ],
                ],
            ],
            dtype=dtype,
        )
        out = {"u": paddle.to_tensor(out_np, dtype=dtype)}
        lab = {"u": paddle.to_tensor(lab_np, dtype=dtype)}

        lat_ref = np.cos(
            3.1416 * (0.5 - np.linspace(0.0, 1.0, num_lat, dtype=np.float64))
        )
        weight_ref = (num_lat * lat_ref / np.sum(lat_ref)).reshape((1, 1, num_lat, 1))
        o64 = out_np.astype(np.float64)
        l64 = lab_np.astype(np.float64)
        rmse_base = np.sqrt(np.mean(((o64 - l64) ** 2) * weight_ref, axis=(-1, -2)))

        # Cos/linspace latitude weight and sqrt/expm1 rounding (~1-2 ULP vs float64 NumPy reference).
        tol = 5e-7 if dtype == "float32" else 1e-15

        # 1) Default num_lat with keep_batch=False and keep_batch=True.
        metric_scalar = LatitudeWeightedRMSE(num_lat=num_lat)
        np.testing.assert_allclose(
            metric_scalar.weight.numpy(), weight_ref, rtol=tol, atol=tol
        )
        res_scalar = metric_scalar(out, lab)["u"]
        assert res_scalar.shape == ()
        np.testing.assert_allclose(
            res_scalar.numpy(), rmse_base.mean(), rtol=tol, atol=tol
        )

        res_batch = LatitudeWeightedRMSE(num_lat=num_lat, keep_batch=True)(out, lab)[
            "u"
        ]
        assert res_batch.shape == (2,)
        np.testing.assert_allclose(
            res_batch.numpy(), rmse_base.mean(axis=1), rtol=tol, atol=tol
        )

        # 2) variable_dict indexing for keep_batch=False and keep_batch=True.
        var_scalar = LatitudeWeightedRMSE(
            num_lat=num_lat, keep_batch=False, variable_dict={"t2m": 0, "u10": 1}
        )(out, lab)
        assert set(var_scalar.keys()) == {"u.t2m", "u.u10"}
        assert var_scalar["u.t2m"].shape == ()
        assert var_scalar["u.u10"].shape == ()
        np.testing.assert_allclose(
            var_scalar["u.t2m"].numpy(), rmse_base[:, 0].mean(), rtol=tol, atol=tol
        )
        np.testing.assert_allclose(
            var_scalar["u.u10"].numpy(), rmse_base[:, 1].mean(), rtol=tol, atol=tol
        )

        var_batch = LatitudeWeightedRMSE(
            num_lat=num_lat, keep_batch=True, variable_dict={"t2m": 0, "u10": 1}
        )(out, lab)
        assert set(var_batch.keys()) == {"u.t2m", "u.u10"}
        assert var_batch["u.t2m"].shape == (2,)
        assert var_batch["u.u10"].shape == (2,)
        np.testing.assert_allclose(
            var_batch["u.t2m"].numpy(), rmse_base[:, 0], rtol=tol, atol=tol
        )
        np.testing.assert_allclose(
            var_batch["u.u10"].numpy(), rmse_base[:, 1], rtol=tol, atol=tol
        )

        # 3) std scaling (including [C, 1, 1] input reshaped to [1, C]).
        std_np = np.array([[[2.5]], [[0.4]]], dtype=dtype)
        rmse_std = rmse_base * std_np.astype(np.float64).reshape((1, -1))
        std_scalar = LatitudeWeightedRMSE(
            num_lat=num_lat, std=std_np, keep_batch=False
        )(out, lab)["u"]
        assert std_scalar.shape == ()
        np.testing.assert_allclose(
            std_scalar.numpy(), rmse_std.mean(), rtol=tol, atol=tol
        )

        std_var_batch = LatitudeWeightedRMSE(
            num_lat=num_lat,
            std=std_np,
            keep_batch=True,
            variable_dict={"t2m": 0, "u10": 1},
        )(out, lab)
        np.testing.assert_allclose(
            std_var_batch["u.t2m"].numpy(), rmse_std[:, 0], rtol=tol, atol=tol
        )
        np.testing.assert_allclose(
            std_var_batch["u.u10"].numpy(), rmse_std[:, 1], rtol=tol, atol=tol
        )

        # 4) unlog=True with non-default scale.
        scale = 0.25
        o_unlog = scale * np.expm1(o64)
        l_unlog = scale * np.expm1(l64)
        rmse_unlog = np.sqrt(
            np.mean(((o_unlog - l_unlog) ** 2) * weight_ref, axis=(-1, -2))
        )
        unlog_scalar = LatitudeWeightedRMSE(
            num_lat=num_lat, keep_batch=False, unlog=True, scale=scale
        )(out, lab)["u"]
        assert unlog_scalar.shape == ()
        np.testing.assert_allclose(
            unlog_scalar.numpy(), rmse_unlog.mean(), rtol=tol, atol=tol
        )

        unlog_batch = LatitudeWeightedRMSE(
            num_lat=num_lat, keep_batch=True, unlog=True, scale=scale
        )(out, lab)["u"]
        assert unlog_batch.shape == (2,)
        np.testing.assert_allclose(
            unlog_batch.numpy(), rmse_unlog.mean(axis=1), rtol=tol, atol=tol
        )
    finally:
        paddle.set_default_dtype(prev_dtype)


if __name__ == "__main__":
    pytest.main()
