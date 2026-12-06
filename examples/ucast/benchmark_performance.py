# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
"""Compare U-Cast eager, Muon CINN and optional CUDA paths on cached windows.

Each window-*.npz contains input, dynamical_condition, static_condition and
 target arrays without a batch axis. latitude.npy supplies the latitude grid.
Timing excludes data I/O, compilation, logging and learning-rate scheduling.
"""
import argparse
import gc
import json
import statistics
import time
from pathlib import Path

import numpy as np
import paddle
from omegaconf import OmegaConf
from ucast_cuda import disable_fused_padding
from ucast_cuda import enable_fused_padding
from ucast_data import training_weights
from ucast_optimization import AdaptiveEMA
from ucast_optimization import HybridMuonAdamW
from ucast_optimization import weighted_loss
from ucast_training import load_weights

import ppsci


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["train", "infer", "replay"], required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--replay-steps", type=int, default=500)
    args = parser.parse_args()
    if args.steps < 1 or args.warmup < 0 or args.replay_steps < 1:
        parser.error("steps must be positive and warmup nonnegative")
    expected_root = Path(__file__).resolve().parents[2]
    if Path(ppsci.__file__).resolve().parents[1] != expected_root:
        raise RuntimeError(
            "Benchmark imported another PaddleScience checkout; install this checkout or set PYTHONPATH to its root"
        )
    paddle.set_device("gpu")
    paddle.seed(77)
    cfg = OmegaConf.load(Path(__file__).with_name("conf") / "ucast.yaml")
    net = ppsci.arch.UCast(**cfg.MODEL)
    inputs, targets = [], []
    for name in sorted(args.data_dir.glob("window-*.npz")):
        with np.load(name) as data:
            inputs.append(
                paddle.to_tensor(
                    np.concatenate([data[key] for key in cfg.MODEL.input_keys], axis=0)[
                        None
                    ]
                )
            )
            targets.append(paddle.to_tensor(data["target"][None]))
    if not inputs:
        raise ValueError("No window-*.npz found")
    weights = paddle.to_tensor(
        training_weights(np.load(args.data_dir / "latitude.npy"))
    )
    args.output.mkdir(parents=True, exist_ok=True)
    result = {
        "model_source": str(Path(ppsci.__file__).resolve()),
        "task": args.task,
        "scope": "Full released model, batch1, cached GPU windows; not held-out forecast skill",
        "windows": len(inputs),
        "paddle": paddle.__version__,
        "rounds": [],
    }
    optimizer = ema = scaler = None

    def reset(variant):
        nonlocal optimizer, ema, scaler
        net.clear_gradients()
        optimizer = ema = scaler = None
        gc.collect()
        load_weights(net, args.checkpoint)
        net.train()
        optimizer = HybridMuonAdamW(
            net,
            adam_lr=3e-5,
            muon_lr=3e-4,
            ns_dtype="bfloat16",
            gradient_clip_norm=1.0,
            ns_use_cinn=variant != "eager",
            use_fused_update=variant == "optimized",
        )
        ema = AdaptiveEMA(net, use_fused_update=variant == "optimized")
        scaler = paddle.amp.GradScaler(init_loss_scaling=65536.0)
        paddle.seed(12345)

    def step(index):
        optimizer.schedule(50, args.replay_steps, 1e-8, 1e-8)
        paddle.device.synchronize()
        start = time.perf_counter()
        with paddle.amp.auto_cast(level="O1", dtype="float16"):
            prediction = net.forward_tensor(inputs[index % len(inputs)])
            loss = weighted_loss(
                prediction.unsqueeze(0), targets[index % len(inputs)], weights, "wmae"
            )
        scaler.scale(loss).backward()
        before = optimizer.step_count
        scaler.step(optimizer)
        scaler.update()
        optimizer.clear_grad()
        ema.update(net)
        paddle.device.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        value = float(loss)
        if optimizer.step_count != before + 1 or not np.isfinite(value):
            raise RuntimeError("Nonfinite loss or skipped optimizer update")
        return {"step": index + 1, "loss": value, "time_ms": elapsed}

    if args.task == "train":
        for variant in ["eager", "cinn", "optimized", "optimized", "cinn", "eager"]:
            reset(variant)
            for i in range(args.warmup):
                step(i)
            rows = [step(i) for i in range(args.steps)]
            record = {
                "variant": variant,
                "mean_ms": statistics.mean(row["time_ms"] for row in rows),
                "rows": rows,
            }
            result["rounds"].append(record)
            print("ROUND", variant, record["mean_ms"], flush=True)
            (args.output / "train.json").write_text(json.dumps(result, indent=2))
        result["summary"] = {}
        for variant in ["eager", "cinn", "optimized"]:
            ms = statistics.mean(
                row["mean_ms"] for row in result["rounds"] if row["variant"] == variant
            )
            result["summary"][variant] = {
                "mean_ms": ms,
                "samples_per_second": 1000 / ms,
            }
        for variant in ["cinn", "optimized"]:
            result["summary"][variant]["throughput_improvement_percent"] = (
                result["summary"]["eager"]["mean_ms"]
                / result["summary"][variant]["mean_ms"]
                - 1
            ) * 100
    elif args.task == "replay":
        for variant in ["eager", "optimized"]:
            reset(variant)
            for i in range(args.warmup):
                step(i)
            reset(variant)
            rows = []
            with (args.output / f"replay-{variant}.jsonl").open("w") as log:
                for i in range(args.replay_steps):
                    row = step(i)
                    rows.append(row)
                    log.write(json.dumps(row) + "\n")
                    log.flush()
                    if i % 50 == 49:
                        print("REPLAY", variant, i + 1, row["loss"], flush=True)
            record = {
                "variant": variant,
                "successful_updates": optimizer.step_count,
                "stable_first_step": max(1, args.replay_steps - 99),
                "mean_loss_last_100": statistics.mean(
                    row["loss"] for row in rows[-100:]
                ),
                "rows": rows,
            }
            result["rounds"].append(record)
            net.eval()
            with paddle.no_grad(), ema.apply(net):
                output = net.forward_tensor(inputs[0]).numpy()
            np.save(args.output / f"replay-{variant}-ema.npy", output)
            (args.output / "replay.json").write_text(json.dumps(result, indent=2))
    else:
        load_weights(net, args.checkpoint)
        net.prepare_for_inference_amp()
        net.eval()
        with paddle.no_grad(), paddle.amp.auto_cast(level="O2", dtype="float16"):
            result["accuracy"] = []
            for index, x in enumerate(inputs):
                disable_fused_padding(net)
                reference = net.forward_tensor(x).astype("float32")
                enable_fused_padding(net)
                candidate = net.forward_tensor(x).astype("float32")
                unequal = int((reference != candidate).astype("int64").sum())
                result["accuracy"].append(
                    {
                        "window": index,
                        "unequal": unequal,
                        "max_abs": float((reference - candidate).abs().max()),
                    }
                )
                if unequal:
                    raise AssertionError(result["accuracy"][-1])
            for variant in ["eager", "optimized", "optimized", "eager"]:
                (
                    enable_fused_padding
                    if variant == "optimized"
                    else disable_fused_padding
                )(net)
                for i in range(args.warmup):
                    net.forward_tensor(inputs[i % len(inputs)])
                times = []
                for i in range(args.steps):
                    paddle.device.synchronize()
                    start = time.perf_counter()
                    net.forward_tensor(inputs[i % len(inputs)])
                    paddle.device.synchronize()
                    times.append((time.perf_counter() - start) * 1000)
                result["rounds"].append(
                    {
                        "variant": variant,
                        "mean_ms": statistics.mean(times),
                        "times_ms": times,
                    }
                )
            result["mc_accuracy"] = []
            net.enable_mc_dropout()
            for seed in [77, 123, 987]:
                disable_fused_padding(net)
                paddle.seed(seed)
                reference = [
                    net.forward_tensor(inputs[0]).astype("float32") for _ in range(2)
                ]
                enable_fused_padding(net)
                paddle.seed(seed)
                candidate = [
                    net.forward_tensor(inputs[0]).astype("float32") for _ in range(2)
                ]
                differences = [
                    int((a != b).astype("int64").sum())
                    for a, b in zip(reference, candidate)
                ]
                active = bool((reference[0] != reference[1]).any())
                result["mc_accuracy"].append(
                    {"seed": seed, "unequal": differences, "dropout_active": active}
                )
                if any(differences) or not active:
                    raise AssertionError(result["mc_accuracy"][-1])
            result["summary"] = {
                v: statistics.mean(
                    r["mean_ms"] for r in result["rounds"] if r["variant"] == v
                )
                for v in ["eager", "optimized"]
            }
            result["summary"]["latency_reduction_percent"] = (
                1 - result["summary"]["optimized"] / result["summary"]["eager"]
            ) * 100
    (args.output / f"{args.task}.json").write_text(json.dumps(result, indent=2))
    print(
        "DONE",
        args.task,
        json.dumps(
            result.get(
                "summary",
                [
                    {
                        "variant": r["variant"],
                        "mean_loss_last_100": r.get("mean_loss_last_100"),
                    }
                    for r in result["rounds"]
                ],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
