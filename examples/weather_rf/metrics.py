"""Paddle metrics for the Weather RF SEVIR evaluation protocol.

Forecasts are [N,E,C,T,H,W], targets [N,C,T,H,W], both in [-1,1].
Image metrics are averaged over batches; CSI/HSS use dataset-wide counts.
Definitions follow CompVis/weather-rf eval/eval_forecasting.py (CasCast metrics).
"""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import paddle
from paddle.nn import functional as F

import ppsci

THRESHOLDS = (16, 74, 133, 160, 181, 219)


def image_metrics(target, prediction):
    """Unclipped SSIM and frame-mean PSNR, as in the original evaluation."""
    target = target.transpose([0, 2, 1, 3, 4]).flatten(0, 1) * 255
    prediction = prediction.transpose([0, 2, 1, 3, 4]).flatten(0, 1) * 255
    value_range = target.max() - target.min()
    # The upstream SSIM explicitly truncates the batch range to an integer.
    c1, c2 = (0.01 * int(value_range)) ** 2, (0.03 * int(value_range)) ** 2
    coordinates = paddle.arange(-5, 6, dtype=target.dtype)
    gaussian = paddle.exp(-(coordinates**2) / (2 * 1.5**2))
    gaussian /= gaussian.sum()
    channels = target.shape[1]
    kernel = (gaussian[:, None] * gaussian[None, :]).reshape([1, 1, 11, 11])
    kernel = kernel.tile([channels, 1, 1, 1])
    ssim = []
    # Keep the five convolution intermediates bounded for full-resolution videos.
    for start in range(0, len(target), 8):
        truth, pred = target[start : start + 8], prediction[start : start + 8]
        truth = F.pad(truth, [5, 5, 5, 5], mode="reflect")
        pred = F.pad(pred, [5, 5, 5, 5], mode="reflect")
        moments = F.conv2d(
            paddle.concat([pred, truth, pred**2, truth**2, pred * truth]),
            kernel,
            groups=channels,
        )
        mu_p, mu_t, square_p, square_t, product = paddle.split(moments, 5)
        variance_p = (square_p - mu_p**2).clip(min=0)
        variance_t = (square_t - mu_t**2).clip(min=0)
        covariance = product - mu_p * mu_t
        similarity = ((2 * mu_p * mu_t + c1) * (2 * covariance + c2)) / (
            (mu_p**2 + mu_t**2 + c1) * (variance_p + variance_t + c2)
        )
        ssim.append(similarity.astype("float64").mean(axis=[1, 2, 3]))
    frame_mse = ((prediction - target) ** 2).astype("float64").mean(axis=[1, 2, 3])
    psnr = (10 * paddle.log10(value_range**2 / frame_mse)).mean()
    return {"SSIM": float(paddle.concat(ssim).mean()), "PSNR": float(psnr)}


@paddle.no_grad()
def score_batch(target, ensemble):
    """Score one batch in [0,1]; return metrics and int64 contingency counts."""
    target = paddle.to_tensor(target, dtype="float32")
    ensemble = paddle.to_tensor(ensemble, dtype="float32")
    if ensemble.ndim == 5:
        ensemble = ensemble.unsqueeze(1)
    if (
        target.ndim != 5
        or ensemble.ndim != 6
        or ensemble.shape[0] != target.shape[0]
        or ensemble.shape[2:] != target.shape[1:]
        or ensemble.shape[1] < 1
    ):
        raise ValueError("Expected targets [N,C,T,H,W] and forecasts [N,E,C,T,H,W].")
    if not bool(paddle.isfinite(target).all() & paddle.isfinite(ensemble).all()):
        raise ValueError("Targets and forecasts must contain only finite values.")
    mean = ensemble.mean(axis=1)
    rmse = ppsci.metric.RMSE()(
        {"video": mean.astype("float64")}, {"video": target.astype("float64")}
    )["video"]
    std = (
        paddle.std(ensemble, axis=1, unbiased=True)
        if ensemble.shape[1] > 1
        else paddle.zeros_like(mean)
    )
    z = (mean - target + 1e-10) / (std + 1e-10)
    cdf = (1 + paddle.erf(z / math.sqrt(2))) / 2
    pdf = paddle.exp(-0.5 * z**2) / math.sqrt(2 * math.pi)
    crps = (
        ((std + 1e-10) * (z * (2 * cdf - 1) + 2 * pdf - 1 / math.sqrt(math.pi)))
        .astype("float64")
        .mean()
    )
    values = {"RMSE": float(rmse), "CRPS": float(crps), **image_metrics(target, mean)}
    counts = []
    # Preserve the upstream division by a float32 1/255, including its boundary
    # rounding; multiplying by 255 changes counts at exact VIL thresholds.
    scale = paddle.full([], 1.0 / 255, dtype=target.dtype)
    scaled_target, scaled_mean = target / scale, mean / scale
    for threshold in THRESHOLDS:
        truth, pred = scaled_target >= threshold, scaled_mean >= threshold
        counts.append(
            [
                int((truth & pred).astype("int64").sum()),
                int((truth & ~pred).astype("int64").sum()),
                int((~truth & pred).astype("int64").sum()),
                int((~truth & ~pred).astype("int64").sum()),
            ]
        )
    return values, np.asarray(counts, dtype=np.int64)


def aggregate_batches(batches):
    """Match upstream batch averaging and aggregate skill counts before division."""
    if not batches:
        raise ValueError("At least one evaluation batch is required.")
    counts = np.sum([counts for _, counts in batches], axis=0, dtype=np.int64)
    hits, misses, false_alarms, correct = counts.astype(np.float64).T
    csi = hits / (hits + misses + false_alarms + 1e-4)
    hss = (
        2
        * (hits * correct - misses * false_alarms)
        / (
            (hits + misses) * (misses + correct)
            + (hits + false_alarms) * (false_alarms + correct)
            + 1e-4
        )
    )
    metrics, excluded = {}, {}
    for key in batches[0][0]:
        values = [values[key] for values, _ in batches if math.isfinite(values[key])]
        metrics[key] = float(np.mean(values)) if values else None
        excluded[key] = len(batches) - len(values)
    metrics.update(CSI=float(csi.mean()), HSS=float(hss.mean()))
    return {
        "metrics": metrics,
        "excluded_nonfinite_batches": excluded,
        "per_threshold": {
            str(threshold): {"CSI": float(csi[i]), "HSS": float(hss[i])}
            for i, threshold in enumerate(THRESHOLDS)
        },
        "counts": counts.tolist(),
    }


def evaluate_arrays(target, ensemble, batch_size=4, seed=42):
    if batch_size < 1 or len(target) != len(ensemble) or not len(target):
        raise ValueError("Supply matching nonempty arrays and a positive batch size.")
    if not np.isfinite(target).all() or not np.isfinite(ensemble).all():
        raise ValueError("Targets and forecasts must contain only finite values.")
    # Targets are uint8 SEVIR observations represented as floats. Recover the
    # exact VIL values before thresholding, avoiding [-1,1] round-trip errors.
    target = np.rint((target + 1) * 127.5).astype(np.float32) / 255
    ensemble = (np.clip(ensemble, -1, 1) + 1) / 2
    order = random.Random(seed).sample(range(len(target)), len(target))
    batches = [
        score_batch(target[indices], ensemble[indices])
        for start in range(0, len(order), batch_size)
        for indices in [order[start : start + batch_size]]
    ]
    return aggregate_batches(batches)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--prediction", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--context-frames", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=Path("metrics.json"))
    args = parser.parse_args()
    paddle.set_device(args.device)
    with np.load(args.prediction) as saved, np.load(args.target) as labels:
        prediction, target = saved["prediction"], labels["target"]
    if prediction.shape[-3] != target.shape[-3]:
        if prediction.shape[-3] != args.context_frames + target.shape[-3]:
            raise ValueError(
                "Forecast length must match the target or context + target."
            )
        prediction = prediction[..., args.context_frames :, :, :]
    result = evaluate_arrays(target, prediction, args.batch_size, args.seed)
    result.update(
        samples=len(target),
        ensemble_members=prediction.shape[1] if prediction.ndim == 6 else 1,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
