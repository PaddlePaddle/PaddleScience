# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Prepare extracted ERA5 arrays for PaddleScience's NamedArrayDataset."""

import json
from pathlib import Path

import numpy as np

from ppsci.utils import reader


def load_data(cfg, config):
    path = cfg.DATA[f"{cfg.mode}_path"]
    data = reader.load_npz_file(
        path, ("state", "time", "target", "longitude", "latitude")
    )
    static = reader.load_npz_file(cfg.DATA.static_path, ("longitude", "latitude"))
    stats = reader.load_npz_file(cfg.DATA.stats_path, ("state_mean", "state_std"))
    for key in ("longitude", "latitude"):
        np.testing.assert_allclose(data[key], static[key], rtol=0, atol=1e-5)
    manifest = Path(path).with_suffix(".json")
    if manifest.exists():
        variables = json.loads(manifest.read_text()).get("variables")
        if variables is not None and variables != config["variables"]:
            raise ValueError("Data manifest variable order differs from model config")
    mean, std = stats["state_mean"], stats["state_std"]
    channels = len(config["variables"])
    if mean.shape != (channels,) or std.shape != (channels,):
        raise ValueError("Normalization statistics must match the model variables")
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("Invalid normalization statistics")
    count = len(data["state"])
    grid = (len(data["longitude"]), len(data["latitude"]), channels)
    if (
        data["state"].shape != (count, config.get("num_history_steps", 1), *grid)
        or data["target"].shape != (count, *grid)
        or data["time"].shape != (count, 2)
    ):
        raise ValueError("ERA5 state, target or time shape does not match the model")
    for key in ("state", "target", "time", "longitude", "latitude"):
        if not np.isfinite(data[key]).all():
            raise ValueError(f"Non-finite ERA5 {key}")
    if np.any(np.abs(data["latitude"]) > 90):
        raise ValueError("Invalid latitude coordinates")
    start = cfg.DATA.start_index
    size = cfg.DATA.num_samples
    if start < 0 or start >= count or (size is not None and size < 1):
        raise ValueError("Invalid DATA.start_index or DATA.num_samples")
    end = count if size is None else start + size
    if end > count:
        raise ValueError("Requested samples exceed available data")
    inputs = {
        "state": ((data["state"][start:end] - mean) / std)[:, None].astype("float32"),
        "time": data["time"][start:end, None].astype("float32"),
    }
    if cfg.mode != "train":
        members = cfg.EVAL.members if cfg.mode == "eval" else 1
        inputs["noise"] = (
            np.random.default_rng(cfg.seed)
            .standard_normal((end - start, members, config["noise_dim"]))
            .astype("float32")
        )
    labels = {
        "forecast": ((data["target"][start:end] - mean) / std)[:, None].astype(
            "float32"
        )
    }
    return inputs, labels, data, mean, std


def flatten_noise(inputs):
    # Keep a sample axis for Dataset/Solver batching; Mosaic consumes [B*E,D].
    if "noise" in inputs:
        inputs = dict(inputs)
        inputs["noise"] = inputs["noise"].reshape([-1, inputs["noise"].shape[-1]])
    return inputs
