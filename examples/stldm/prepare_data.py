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

"""Convert normalized radar arrays to the existing NPZDataset format."""

import argparse
from pathlib import Path

import numpy as np
import paddle
from paddle.nn import functional as F


def prepare(source, output, input_length=5, output_length=20, height=128, width=128):
    sequence = np.load(source, allow_pickle=False)
    if sequence.ndim != 5 or sequence.shape[1] != input_length + output_length:
        raise ValueError(
            "Expected [N, input_length + output_length, C, H, W] radar array."
        )
    if not np.isfinite(sequence).all() or sequence.min() < 0 or sequence.max() > 1:
        raise ValueError("Radar data must be finite and normalized to [0, 1].")
    n, t, c, h, w = sequence.shape
    # Use the official bilinear resize convention; no additional normalization.
    frames = paddle.to_tensor(sequence.astype("float32")).reshape([n * t, c, h, w])
    frames = F.interpolate(
        frames, size=[height, width], mode="bilinear", align_corners=False
    )
    frames = frames.clip(0, 1).reshape([n, t, c, height, width]).numpy()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, input=frames[:, :input_length], target=frames[:, input_length:])
    print(
        f"Saved {n} sequences to {output}: input {frames[:, :input_length].shape}, "
        f"target {frames[:, input_length:].shape}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--input-length", type=int, default=5)
    parser.add_argument("--output-length", type=int, default=20)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    args = parser.parse_args()
    paddle.set_device("cpu")
    prepare(
        args.source,
        args.output,
        args.input_length,
        args.output_length,
        args.height,
        args.width,
    )
