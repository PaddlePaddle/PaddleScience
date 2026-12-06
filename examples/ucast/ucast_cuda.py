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

"""Opt-in CUDA kernels; importing this module never builds an extension."""
from __future__ import annotations

import functools
import sys
from pathlib import Path

import paddle


def _build(name, filename):
    from paddle.utils.cpp_extension import load

    # Wheels may ship cuDNN headers separately from CUDA_HOME.
    include = (
        Path(sys.prefix)
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages/nvidia/cudnn/include"
    )
    return load(
        name=name,
        sources=[str(Path(__file__).with_name(filename))],
        extra_include_paths=[str(include)] if include.is_dir() else [],
        extra_cuda_cflags=["-O3", "--fmad=false"],
        verbose=False,
    )


@functools.lru_cache(maxsize=1)
def load_updates():
    """Compile FP32 EMA/Muon updates, preserving each original rounding."""
    return _build("ucast_updates_v1", "ucast_updates.cu")


@functools.lru_cache(maxsize=1)
def load_padding():
    return _build("ucast_inference_padding_v2", "ucast_padding.cu").ucast_fused_padding


def supports_updates(tensors):
    """Unsupported dtypes/layouts retain Paddle's original update arithmetic."""
    return bool(tensors) and all(
        t.place.is_gpu_place()
        and t.place == tensors[0].place
        and t.dtype == paddle.float32
        and t.is_contiguous()
        for t in tensors
    )


def enable_fused_padding(model):
    """Enable O2 FP16 inference padding without changing parameters or backward.

    Training, gradient-enabled calls, other dtypes and noncontiguous inputs
    retain the original forward. The kernel is compiled only on explicit use.
    """
    from ppsci.arch.ucast import _UCastConv2D

    if not paddle.get_device().startswith("gpu"):
        raise ValueError("Fused inference padding requires GPU")
    layers = [
        layer
        for layer in model.sublayers()
        if isinstance(layer, _UCastConv2D)
        and layer.padding
        and layer.weight is not None
    ]
    if any(layer.weight.dtype != paddle.float16 for layer in layers):
        raise ValueError("Call prepare_for_inference_amp before fused padding")
    if any(not layer.weight.place.is_gpu_place() for layer in layers):
        raise ValueError("Fused inference padding requires GPU parameters")
    padding = load_padding()
    for layer in layers:
        layer._inference_padding = padding
    return len(layers)


def disable_fused_padding(model):
    from ppsci.arch.ucast import _UCastConv2D

    for layer in model.sublayers():
        if isinstance(layer, _UCastConv2D):
            layer._inference_padding = None
