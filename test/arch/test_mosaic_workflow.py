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

"""Exercise real Solver workflows with a small Mosaic and physical ERA5 arrays."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import paddle
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples/mosaic"))
from data_utils import load_data  # noqa: E402
from model_utils import initialize_model  # noqa: E402
from mosaic import build_model  # noqa: E402
from mosaic import main  # noqa: E402


class TestMosaicWorkflow(unittest.TestCase):
    def setUp(self):
        paddle.set_device("cpu")
        paddle.seed(17)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        stage = dict(
            dim=16,
            num_heads=2,
            block_attn_size=4,
            sparse_block_size=4,
            sparse_block_count=2,
            mlp_ratio=2,
            gqa_ratio=2,
        )
        self.config = dict(
            dim=16,
            num_heads=2,
            k_neighbors=2,
            qk_norm=False,
            rope=True,
            rope_theta=10000,
            sparse_every=1,
            variables=["2m_temperature"],
            static_variables=["s"],
            qkv_compress_ratio=1,
            noise_dim=4,
            num_history_steps=2,
            rmsnorm_elementwise_affine=False,
            cg_stage_cfgs=[dict(stage, nside=2, encoder_depth=1, decoder_depth=1)],
            bottleneck_cfg=dict(stage, nside=1, depth=1),
        )
        self.longitude = np.arange(4, dtype="float32") * 90
        self.latitude = np.array([-60, 0, 60], dtype="float32")
        np.savez(
            self.root / "static.npz",
            longitude=self.longitude,
            latitude=self.latitude,
            data=np.zeros((4, 3, 1), dtype="float32"),
        )
        np.savez(
            self.root / "stats.npz",
            state_mean=np.array([2.0]),
            state_std=np.array([3.0]),
        )
        sequence = np.random.default_rng(3).normal(size=(5, 4, 3, 1)).astype("float32")
        self.raw = np.stack([sequence[i : i + 2] for i in range(3)])
        np.savez(
            self.root / "samples.npz",
            state=self.raw,
            target=sequence[2:],
            time=np.array([[0, 0], [1, 4 / 365.25], [2, 8 / 365.25]], dtype="float32"),
            longitude=self.longitude,
            latitude=self.latitude,
        )
        (self.root / "config.json").write_text(json.dumps(self.config))
        model = initialize_model(self.config, self.root / "static.npz")
        paddle.save(model.state_dict(), str(self.root / "model.pdparams"))
        self.cfg = OmegaConf.load(
            Path(__file__).resolve().parents[2] / "examples/mosaic/conf/mosaic.yaml"
        )
        self.cfg.device = "cpu"
        self.cfg.MODEL.config_path = str(self.root / "config.json")
        self.cfg.MODEL.pretrained_model_path = str(self.root / "model.pdparams")
        self.cfg.DATA.file_path = str(self.root / "samples.npz")
        self.cfg.DATA.static_path = str(self.root / "static.npz")
        self.cfg.DATA.stats_path = str(self.root / "stats.npz")
        self.cfg.output_dir = str(self.root / "infer")

    def test_inference_batching_eval_and_rollout(self):
        cfg = self.cfg
        main.__wrapped__(cfg)
        with np.load(Path(cfg.output_dir) / "prediction.npz") as result:
            normalized = result["normalized"].copy()
            np.testing.assert_allclose(result["forecast"], normalized * 3 + 2)
        model, _ = build_model(cfg, self.config)
        model.eval()
        noise = (
            np.random.default_rng(cfg.seed).standard_normal((3, 4)).astype("float32")
        )
        with paddle.no_grad():
            expected = model(
                {
                    "state": paddle.to_tensor(((self.raw - 2) / 3)[:, None]),
                    "time": paddle.to_tensor(
                        np.load(cfg.DATA.file_path)["time"][:, None]
                    ),
                    "noise": paddle.to_tensor(noise),
                }
            )["forecast"].numpy()
        np.testing.assert_allclose(normalized, expected, atol=2e-6)
        cfg.INFER.batch_size = 2
        cfg.output_dir = str(self.root / "batch2")
        main.__wrapped__(cfg)
        np.testing.assert_allclose(
            np.load(Path(cfg.output_dir) / "prediction.npz")["normalized"],
            expected,
            atol=2e-6,
        )
        cfg.mode = "eval"
        cfg.output_dir = str(self.root / "eval")
        main.__wrapped__(cfg)
        report = json.loads((Path(cfg.output_dir) / "evaluation.json").read_text())
        truth = np.load(cfg.DATA.file_path)["target"][:, None]
        weights = np.array([0.75, 1.5, 0.75])[None, None, None, :, None]
        rmse = np.sqrt(np.mean((normalized * 3 + 2 - truth) ** 2 * weights))
        self.assertAlmostEqual(report["RMSE"]["2m_temperature"], rmse, places=5)
        cfg.mode = "infer"
        cfg.INFER.rollout_steps = 3
        cfg.DATA.num_samples = 1
        cfg.output_dir = str(self.root / "rollout")
        main.__wrapped__(cfg)
        result = np.load(Path(cfg.output_dir) / "prediction.npz")["normalized"]
        self.assertEqual(result.shape, (1, 3, 4, 3, 1))
        np.testing.assert_allclose(result[:, :1], normalized[:1], atol=2e-6)

    def test_lora_solver_training_and_reload(self):
        cfg = self.cfg
        cfg.mode = "train"
        cfg.TRAIN.lora_rank = 2
        cfg.TRAIN.lora_alpha = 4
        cfg.TRAIN.members = 2
        cfg.TRAIN.loss = "crps"
        cfg.TRAIN.iters_per_epoch = 2
        cfg.output_dir = str(self.root / "train")
        main.__wrapped__(cfg)
        trained = paddle.load(str(Path(cfg.output_dir) / "checkpoints/latest.pdparams"))
        base = paddle.load(cfg.MODEL.pretrained_model_path)
        adapter = paddle.load(str(Path(cfg.output_dir) / "adapter.pdparams"))
        self.assertTrue(
            any(
                np.any(value.numpy())
                for key, value in adapter.items()
                if key.endswith("lora_b")
            )
        )
        manifest = json.loads(
            (Path(cfg.output_dir) / "adapter_config.json").read_text()
        )
        for key, value in base.items():
            target, _, leaf = key.rpartition(".")
            trained_key = (
                f"{target}.base.{leaf}" if target in manifest["targets"] else key
            )
            np.testing.assert_array_equal(trained[trained_key].numpy(), value.numpy())
        cfg.MODEL.adapter_path = cfg.output_dir
        cfg.mode = "infer"
        cfg.output_dir = str(self.root / "adapted")
        main.__wrapped__(cfg)
        loaded, _ = build_model(cfg, self.config)
        for key, value in adapter.items():
            np.testing.assert_array_equal(
                loaded.state_dict()[key].numpy(), value.numpy()
            )

    def test_bad_data_rejected_before_forward(self):
        cfg = self.cfg
        np.savez(
            cfg.DATA.stats_path, state_mean=np.array([2.0]), state_std=np.array([0.0])
        )
        with self.assertRaisesRegex(ValueError, "normalization"):
            load_data(cfg, self.config)

    def test_hydra_cli_default_epoch_length(self):
        cfg = self.cfg
        output = self.root / "cli_train"
        result = subprocess.run(
            [
                sys.executable,
                "examples/mosaic/mosaic.py",
                "mode=train",
                "device=cpu",
                f"output_dir={output}",
                f"MODEL.config_path={cfg.MODEL.config_path}",
                f"MODEL.pretrained_model_path={cfg.MODEL.pretrained_model_path}",
                f"DATA.file_path={cfg.DATA.file_path}",
                f"DATA.static_path={cfg.DATA.static_path}",
                f"DATA.stats_path={cfg.DATA.stats_path}",
                "TRAIN.lora_rank=2",
                "TRAIN.lora_alpha=4",
            ],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((output / "adapter.pdparams").is_file())
        report = json.loads((output / "training.json").read_text())
        self.assertEqual(report["sample_indices"], [0, 1, 2])

    def test_full_training_export_and_reload(self):
        cfg = self.cfg
        cfg.mode = "train"
        cfg.TRAIN.lora_rank = 0
        cfg.TRAIN.iters_per_epoch = 1
        cfg.output_dir = str(self.root / "full_train")
        main.__wrapped__(cfg)
        original = paddle.load(cfg.MODEL.pretrained_model_path)
        exported = paddle.load(str(Path(cfg.output_dir) / "model.pdparams"))
        self.assertEqual(set(original), set(exported))
        self.assertTrue(
            any(
                not np.array_equal(original[k].numpy(), exported[k].numpy())
                for k in original
            )
        )
        cfg.MODEL.config_path = str(Path(cfg.output_dir) / "config.json")
        cfg.MODEL.pretrained_model_path = str(Path(cfg.output_dir) / "model.pdparams")
        cfg.mode = "infer"
        cfg.output_dir = str(self.root / "full_infer")
        main.__wrapped__(cfg)
        self.assertTrue(
            np.isfinite(
                np.load(Path(cfg.output_dir) / "prediction.npz")["forecast"]
            ).all()
        )


if __name__ == "__main__":
    unittest.main()
