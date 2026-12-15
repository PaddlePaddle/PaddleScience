"""Check probabilistic scores, global skill aggregation and FREUD gradients."""

import importlib.util
from pathlib import Path

import numpy as np
import paddle

from ppsci.arch.weather_rf import TokenSplit3D

SPEC = importlib.util.spec_from_file_location(
    "weather_rf_metrics",
    Path(__file__).resolve().parents[2] / "examples/weather_rf/metrics.py",
)
metrics = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(metrics)


def test_single_member_crps_is_absolute_error():
    truth = np.linspace(0, 1, 256, dtype=np.float32).reshape(1, 1, 1, 16, 16)
    prediction = truth * 0.8 + 0.1
    values, _ = metrics.score_batch(truth, prediction)
    np.testing.assert_allclose(
        values["CRPS"], np.abs(prediction - truth).mean(), atol=1e-7
    )
    np.testing.assert_allclose(
        values["RMSE"],
        np.sqrt(np.mean((prediction.astype(np.float64) - truth) ** 2)),
        atol=1e-7,
    )
    assert 0 < values["SSIM"] < 1
    assert np.isfinite(values["PSNR"])


def test_skill_aggregation_uses_global_counts():
    # One perfect positive batch and one batch with 99 missed positives.
    first = ({"RMSE": 0.0}, np.tile([1, 0, 0, 0], (6, 1)))
    second = ({"RMSE": 1.0}, np.tile([0, 99, 0, 0], (6, 1)))
    result = metrics.aggregate_batches([first, second])
    np.testing.assert_allclose(result["metrics"]["CSI"], 1 / (100 + 1e-4))
    assert result["metrics"]["RMSE"] == 0.5


def test_freud_skip_weight_has_gradient_and_updates():
    paddle.seed(42)
    layer = TokenSplit3D(4, 3, (1, 2, 2))
    x, skip = paddle.randn([1, 2, 2, 2, 4]), paddle.randn([1, 2, 4, 4, 3])
    layer(x, skip).square().mean().backward()
    gradient, initial = float(layer.fac.grad), float(layer.fac)
    assert np.isfinite(gradient) and abs(gradient) > 1e-6
    with paddle.no_grad():
        layer.fac.set_value(paddle.full([1], initial + 1e-3))
        plus = float(layer(x, skip).square().mean())
        layer.fac.set_value(paddle.full([1], initial - 1e-3))
        minus = float(layer(x, skip).square().mean())
        layer.fac.set_value(paddle.full([1], initial))
    np.testing.assert_allclose(gradient, (plus - minus) / 2e-3, rtol=5e-4, atol=2e-4)
    paddle.optimizer.SGD(0.01, parameters=layer.parameters()).step()
    assert float(layer.fac) != initial
