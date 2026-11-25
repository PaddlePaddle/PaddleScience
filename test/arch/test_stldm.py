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

import os
import tempfile
import unittest

import numpy as np
import paddle

import ppsci
from ppsci.arch.stldm import ChannelNorm


def small_model(**kwargs):
    config = dict(
        shape_in=(2, 1, 16, 16),
        shape_out=(3, 1, 16, 16),
        hidden_spatial=4,
        hidden_temporal=8,
        spatial_depth=2,
        temporal_depth=2,
        channel_multipliers=(1, 2),
        base_channels=4,
        patch_size=4,
        groups=2,
        heads=1,
        dim_head=4,
        mlp_ratio=2.0,
        timesteps=10,
        sampling_timesteps=3,
    )
    config.update(kwargs)
    return ppsci.arch.STLDM(**config)


class TestSTLDM(unittest.TestCase):
    def setUp(self):
        paddle.seed(2026)

    @staticmethod
    def forecast_inputs():
        return {
            "input": paddle.rand([1, 2, 1, 16, 16]),
            "encoder_noise": paddle.randn([2, 4, 8, 8]),
            "translator_noise": paddle.randn([1, 3, 4, 8, 8]),
            "initial_noise": paddle.randn([1, 3, 4, 8, 8]),
            "sampling_noises": paddle.randn([3, 1, 3, 4, 8, 8]),
        }

    def test_native_checkpoint_and_explicit_noise(self):
        model = small_model(
            output_keys=("prediction", "baseline"), ddim_sampling_eta=0.5
        )
        model.eval()
        inputs = self.forecast_inputs()
        expected = model(inputs)
        paddle.seed(999)
        actual = model(inputs)
        self.assertEqual(list(actual["prediction"].shape), [1, 3, 1, 16, 16])
        for key in expected:
            np.testing.assert_allclose(
                actual[key].numpy(), expected[key].numpy(), atol=1e-6, rtol=1e-6
            )
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "model.pdparams")
            paddle.save(model.state_dict(), path)
            restored = small_model(
                output_keys=("prediction", "baseline"), ddim_sampling_eta=0.5
            )
            restored.set_state_dict(paddle.load(path))
            restored.eval()
            actual = restored(inputs)
        for key in expected:
            np.testing.assert_allclose(
                actual[key].numpy(), expected[key].numpy(), atol=1e-6, rtol=1e-6
            )

    def test_joint_objectives_update_each_network(self):
        for objective in ("pred_v", "pred_x0", "pred_noise"):
            with self.subTest(objective=objective):
                model = small_model(objective=objective)
                model.train()
                optimizer = paddle.optimizer.SGD(
                    learning_rate=0.01, parameters=model.parameters()
                )
                tracked = [
                    model.backbone.vae.decoder.readout.weight,
                    model.backbone.hid.enc[-1].reduction.weight,
                    model.diff_unet.ups[-1].block2.block2.proj.weight,
                ]
                before = [tensor.numpy().copy() for tensor in tracked]
                losses = model(
                    {
                        "input": paddle.rand([1, 2, 1, 16, 16]),
                        "target": paddle.rand([1, 3, 1, 16, 16]),
                    }
                )
                self.assertEqual(
                    set(losses), {"recon_loss", "mu_loss", "diff_loss", "prior_loss"}
                )
                total = sum(losses.values())
                self.assertTrue(bool(paddle.isfinite(total)))
                total.backward()
                for parameter in tracked:
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(bool(paddle.isfinite(parameter.grad).all()))
                optimizer.step()
                for old, parameter in zip(before, tracked):
                    self.assertGreater(
                        float(np.max(np.abs(old - parameter.numpy()))), 0
                    )

    def test_cfg_dropout_masks_every_resolution(self):
        model = small_model()
        model.eval()
        x = paddle.randn([1, 3, 4, 8, 8])
        cond = paddle.randn([3, 4, 8, 8])
        time = paddle.to_tensor([5], dtype="int64")
        with paddle.no_grad():
            unconditional = model.diff_unet(x, time)
            masked = model.diff_unet(x, time, cond, paddle.zeros([1]))
            conditional = model.diff_unet(x, time, cond)
            retained = model.diff_unet(x, time, cond, paddle.ones([1]))
        np.testing.assert_allclose(
            masked.numpy(), unconditional.numpy(), atol=2e-6, rtol=2e-6
        )
        np.testing.assert_array_equal(retained.numpy(), conditional.numpy())

    def test_official_temporal_normalization_axis(self):
        array = np.arange(2 * 3 * 4 * 5 * 5, dtype="float32").reshape(2, 3, 4, 5, 5)
        expected = (array - array.mean(axis=1, keepdims=True)) / np.sqrt(
            array.var(axis=1, keepdims=True) + 1e-5
        )
        actual = ChannelNorm(4)(paddle.to_tensor(array))
        np.testing.assert_allclose(actual.numpy(), expected, atol=1e-6)

    def test_arch_factory_and_transforms(self):
        model = small_model()
        config = {
            "name": "STLDM",
            "shape_in": (2, 1, 16, 16),
            "shape_out": (3, 1, 16, 16),
            "hidden_spatial": 4,
            "hidden_temporal": 8,
            "spatial_depth": 2,
            "temporal_depth": 2,
            "channel_multipliers": (1, 2),
            "base_channels": 4,
            "patch_size": 4,
            "groups": 2,
            "heads": 1,
            "dim_head": 4,
            "mlp_ratio": 2.0,
            "timesteps": 10,
            "sampling_timesteps": 3,
        }
        from omegaconf import OmegaConf

        self.assertIsInstance(
            ppsci.arch.build_model(OmegaConf.create(config)), type(model)
        )
        model.eval()
        model.register_input_transform(lambda x: {**x, "input": x["frames"]})
        model.register_output_transform(lambda x, out: {"forecast": out["prediction"]})
        inputs = self.forecast_inputs()
        inputs["frames"] = inputs.pop("input")
        self.assertEqual(set(model(inputs)), {"forecast"})

    def test_reject_invalid_configuration(self):
        for config in (
            {"sampling_timesteps": 0},
            {"sampling_timesteps": 11},
            {"spatial_depth": 3},
            {"objective": "unknown"},
            {"shape_in": (2, 1, 15, 16), "shape_out": (3, 1, 15, 16)},
            {"patch_size": 3},
        ):
            with self.subTest(config=config), self.assertRaises(ValueError):
                small_model(**config)


if __name__ == "__main__":
    unittest.main()
