# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0
"""Exercise opt-in updates through the native Solver checkpoint path."""
import shutil
import sys
from pathlib import Path

import numpy as np
import paddle
import pytest
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples/ucast"))
from ucast_training import UCastTrainer  # noqa: E402
from ucast_utils import VARIABLE_NAMES  # noqa: E402

import ppsci  # noqa: E402


class SyntheticWindows(paddle.io.Dataset):
    """Small synthetic windows test plumbing, not ERA5 forecast accuracy."""

    def __init__(self):
        super().__init__()
        self.latitude = np.linspace(-90, 90, 5)
        self.variable_names = VARIABLE_NAMES
        self.initial_conditions = np.arange(5)
        rng = np.random.default_rng(2026)
        self.samples = [
            {
                "input": rng.normal(size=(83, 8, 5)).astype("float32"),
                "dynamical_condition": rng.normal(size=(87, 8, 5)).astype("float32"),
                "static_condition": rng.normal(size=(2, 8, 5)).astype("float32"),
                "target": rng.normal(size=(83, 8, 5)).astype("float32"),
            }
            for _ in range(5)
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def test_solver_cuda_updates_save_and_resume(tmp_path):
    if (
        not paddle.is_compiled_with_cuda()
        or not paddle.device.cuda.device_count()
        or shutil.which("nvcc") is None
    ):
        pytest.skip("CUDA device and toolkit required")
    previous = paddle.get_device()
    paddle.set_device("gpu")
    try:
        cfg = OmegaConf.load(ROOT / "examples/ucast/conf/ucast.yaml")
        cfg.device = "gpu"
        cfg.MODEL.model_channels = 8
        cfg.MODEL.channel_mult = [1, 2]
        cfg.MODEL.num_blocks = 1
        cfg.MODEL.attn_levels = [1]
        cfg.MODEL.channels_per_head = 4
        cfg.MODEL.image_resolution = 8
        cfg.TRAIN.output_dir = str(tmp_path / "run")
        cfg.TRAIN.epochs = 2
        cfg.TRAIN.batch_size = 1
        cfg.TRAIN.accumulate_grad_batches = 2
        cfg.TRAIN.max_batches_per_epoch = 4
        cfg.TRAIN.max_steps = 2
        cfg.TRAIN.validate = False
        cfg.TRAIN.optimizer.muon_use_cinn = True
        cfg.TRAIN.optimizer.use_fused_update = True
        cfg.TRAIN.ema.use_fused_update = True
        data = SyntheticWindows()
        first = UCastTrainer(cfg, ppsci.arch.UCast(**cfg.MODEL), data, None, None)
        first.fit()
        assert isinstance(first.solver, ppsci.solver.Solver)
        assert first.optimizer.step_count == 2
        assert first.optimizer.ns_use_cinn and first.optimizer.use_fused_update
        assert first.ema.use_fused_update
        cfg.TRAIN.max_steps = 3
        cfg.TRAIN.resume_path = str(tmp_path / "run/checkpoints/last_raw")
        restored = UCastTrainer(cfg, ppsci.arch.UCast(**cfg.MODEL), data, None, None)
        restored.fit()
        assert restored.optimizer.step_count == 3
        assert restored.ema.num_updates == 6
        assert all(bool(paddle.isfinite(p).all()) for p in restored.model.parameters())
    finally:
        paddle.set_device(previous)
