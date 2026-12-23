# Copyright (c) 2024 PaddlePaddle Authors. All Rights Reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import copy
import itertools

import numpy as np
import paddle
import pytest

import ppsci
from ppsci.utils import ema


def test_ema_accumulation():
    model = ppsci.arch.MLP(
        ("x", "y", "z"),
        ("u", "v", "w"),
        4,
        25,
    )
    decay = 0.9
    avg_model = ema.ExponentialMovingAverage(model, decay)

    opt = ppsci.optimizer.Adam()(model)

    model_params_hist = {
        k: [
            p.clone().detach(),
        ]
        for k, p in model.named_parameters()
    }
    N = 32
    T = 5
    for i in range(T):
        input_data = {
            "x": paddle.randn([N, 1]),
            "y": paddle.randn([N, 1]),
            "z": paddle.randn([N, 1]),
        }
        label_data = {
            "u": paddle.randn([N, 1]),
            "v": paddle.randn([N, 1]),
            "w": paddle.randn([N, 1]),
        }
        output_data = model(input_data)
        loss = sum(
            [
                paddle.nn.functional.mse_loss(output, label)
                for output, label in zip(output_data.values(), label_data.values())
            ]
        )
        loss.backward()
        opt.step()
        opt.clear_grad()
        avg_model.update()

        for k, p in model.named_parameters():
            model_params_hist[k].append(p.clone().detach())

    for k, plist in model_params_hist.items():
        ema_p = model_params_hist[k][0]
        for p in plist[1:]:
            ema_p = ema_p * decay + p * (1 - decay)

        np.testing.assert_allclose(ema_p, avg_model.params_shadow[k], 1e-7, 1e-7)


def test_ema_apply_restore():
    model = ppsci.arch.MLP(
        ("x", "y", "z"),
        ("u", "v", "w"),
        4,
        25,
    )
    model.linears[-1].weight.stop_gradient = True
    model.linears[-2].bias.stop_gradient = True
    decay = 0.9
    avg_model = ema.ExponentialMovingAverage(model, decay)

    opt = ppsci.optimizer.Adam()(model)

    N = 32
    T = 5
    for i in range(T):
        input_data = {
            "x": paddle.randn([N, 1]),
            "y": paddle.randn([N, 1]),
            "z": paddle.randn([N, 1]),
        }
        label_data = {
            "u": paddle.randn([N, 1]),
            "v": paddle.randn([N, 1]),
            "w": paddle.randn([N, 1]),
        }
        output_data = model(input_data)
        loss = sum(
            [
                paddle.nn.functional.mse_loss(output, label)
                for output, label in zip(output_data.values(), label_data.values())
            ]
        )
        loss.backward()
        opt.step()
        opt.clear_grad()
        avg_model.update()

    original_param = {k: v.clone() for k, v in model.named_parameters()}

    # test if stop_gradient are excluded
    assert model.linears[-1].weight.name not in avg_model.params_shadow
    assert model.linears[-2].bias.name not in avg_model.params_shadow

    # test if model parameter == backup
    avg_model.apply_shadow()
    for k in original_param:
        if not original_param[k].stop_gradient:
            np.testing.assert_allclose(
                avg_model.params_backup[k], original_param[k], 1e-7, 1e-7
            )
        assert model.state_dict()[k].stop_gradient == original_param[k].stop_gradient

    # test if restored successfully
    avg_model.restore()
    for k in original_param:
        np.testing.assert_allclose(model.state_dict()[k], original_param[k], 1e-7, 1e-7)
        assert model.state_dict()[k].stop_gradient == original_param[k].stop_gradient
    assert len(avg_model.params_backup) == 0


def test_ema_buffer():
    model = ppsci.arch.MLP(
        ("x", "y", "z"),
        ("u", "v", "w"),
        4,
        25,
        periods={"x": [1.0, True], "y": [2.0, False]},
    )
    model.linears[-1].weight.stop_gradient = True
    model.linears[-2].bias.stop_gradient = True
    model.register_buffer("buffer_1", paddle.randn([2, 3]))
    model.register_buffer("buffer_2", paddle.randn([3, 3]))
    model.register_buffer("buffer_3", paddle.randn([4, 3]))

    decay = 0.5
    avg_model = ema.ExponentialMovingAverage(model, decay)

    N = 32
    # update parames of model
    opt = ppsci.optimizer.Adam()(model)
    input_data = {
        "x": paddle.randn([N, 1]),
        "y": paddle.randn([N, 1]),
        "z": paddle.randn([N, 1]),
    }
    label_data = {
        "u": paddle.randn([N, 1]),
        "v": paddle.randn([N, 1]),
        "w": paddle.randn([N, 1]),
    }
    output_data = model(input_data)
    loss = sum(
        [
            paddle.nn.functional.mse_loss(output, label)
            for output, label in zip(output_data.values(), label_data.values())
        ]
    )
    loss.backward()
    opt.step()
    opt.clear_grad()

    model2 = copy.deepcopy(model)
    avg_model.apply_shadow()

    opt = ppsci.optimizer.Adam()(model)
    output_data = model(input_data)
    loss = sum(
        [
            paddle.nn.functional.mse_loss(output, label)
            for output, label in zip(output_data.values(), label_data.values())
        ]
    )
    loss.backward()
    opt.step()
    opt.clear_grad()

    for (n1, p1), (n2, p2) in zip(
        itertools.chain(model.named_parameters(), model.named_buffers()),
        itertools.chain(model2.named_parameters(), model2.named_buffers()),
    ):
        assert n1 == n2, f"{n1} {n2} do not equal."
        assert p1.stop_gradient == p2.stop_gradient, f"{n1} {n2} do not equal."
        np.testing.assert_array_equal(p1, p2)


def test_ema_state_dict():
    model = ppsci.arch.MLP(
        ("x", "y", "z"),
        ("u", "v", "w"),
        4,
        25,
        periods={"x": [1.0, True], "y": [2.0, False]},
    )
    model.linears[-1].weight.stop_gradient = True
    model.linears[-2].bias.stop_gradient = True
    model.register_buffer("buffer_1", paddle.randn([2, 3]))
    model.register_buffer("buffer_2", paddle.randn([3, 3]))
    model.register_buffer("buffer_3", paddle.randn([4, 3]))

    decay = 0.5
    avg_model = ema.ExponentialMovingAverage(model, decay)

    N = 32
    # update parames of model
    opt = ppsci.optimizer.Adam()(model)
    input_data = {
        "x": paddle.randn([N, 1]),
        "y": paddle.randn([N, 1]),
        "z": paddle.randn([N, 1]),
    }
    label_data = {
        "u": paddle.randn([N, 1]),
        "v": paddle.randn([N, 1]),
        "w": paddle.randn([N, 1]),
    }
    output_data = model(input_data)
    loss = sum(
        [
            paddle.nn.functional.mse_loss(output, label)
            for output, label in zip(output_data.values(), label_data.values())
        ]
    )
    loss.backward()
    opt.step()
    opt.clear_grad()
    avg_model.update()

    avg_model2 = ema.ExponentialMovingAverage(model, decay)
    avg_model2.set_state_dict(avg_model.state_dict())

    for (n1, p1), (n2, p2) in zip(
        avg_model.state_dict().items(),
        avg_model2.state_dict().items(),
    ):
        assert n1 == n2, f"{n1} {n2} do not equal."
        assert p1.stop_gradient == p2.stop_gradient, f"{n1} {n2} do not equal."
        np.testing.assert_array_equal(p1, p2)


def test_ema_excludes_batchnorm_running_stats():
    paddle.seed(42)
    model = paddle.nn.Sequential(
        paddle.nn.Linear(4, 4),
        paddle.nn.BatchNorm1D(4),
    )
    avg_model = ema.ExponentialMovingAverage(model, decay=0.9)

    # BatchNorm running mean/variance are stop_gradient buffers and must not be shadowed.
    for name, buf in model.named_buffers():
        assert buf.stop_gradient is True
        assert name not in avg_model.params_shadow

    opt = paddle.optimizer.Adam(learning_rate=1e-2, parameters=model.parameters())
    model.train()
    for _ in range(5):
        x = paddle.randn([16, 4]) * 2.0 + 3.0
        loss = (model(x) ** 2).mean()
        loss.backward()
        opt.step()
        opt.clear_grad()
        avg_model.update()

    bn = model[1]
    trained_mean = bn._mean.clone().detach().numpy()
    trained_var = bn._variance.clone().detach().numpy()
    assert not np.allclose(trained_mean, 0.0)
    assert not np.allclose(trained_var, 1.0)

    online_weight = model[0].weight.clone().detach().numpy()
    avg_model.apply_shadow()

    # Trainable weights switch to EMA shadow, while BN running stats stay intact.
    assert not np.allclose(model[0].weight.numpy(), online_weight)
    np.testing.assert_allclose(bn._mean.numpy(), trained_mean)
    np.testing.assert_allclose(bn._variance.numpy(), trained_var)

    avg_model.restore()
    np.testing.assert_allclose(model[0].weight.numpy(), online_weight)
    np.testing.assert_allclose(bn._mean.numpy(), trained_mean)
    np.testing.assert_allclose(bn._variance.numpy(), trained_var)


def test_ema_fp32_master_shadow_cpu_low_precision():
    class _MixedPrecisionLayer(paddle.nn.Layer):
        def __init__(self):
            super().__init__()
            self.w16 = self.create_parameter(
                shape=[4, 4],
                dtype="float16",
                default_initializer=paddle.nn.initializer.Constant(1.0),
            )
            self.wbf16 = self.create_parameter(
                shape=[4, 4],
                dtype="bfloat16",
                default_initializer=paddle.nn.initializer.Constant(1.0),
            )
            self.w64 = self.create_parameter(
                shape=[4, 4],
                dtype="float64",
                default_initializer=paddle.nn.initializer.Constant(1.0),
            )

    with paddle.device.device_guard("cpu"):
        model = _MixedPrecisionLayer()
        decay = 0.999
        avg_model = ema.ExponentialMovingAverage(model, decay=decay)

        assert avg_model.params_shadow["w16"].dtype == paddle.float32
        assert avg_model.params_shadow["wbf16"].dtype == paddle.float32
        assert avg_model.params_shadow["w64"].dtype == paddle.float64

        shadow_before = {
            k: v.numpy().copy() for k, v in avg_model.params_shadow.items()
        }

        # Shift weights by +0.1: FP16 lerp at decay=0.999 stalls to 0, while FP32 master updates.
        with paddle.no_grad():
            model.w16.set_value(paddle.full([4, 4], 1.1, dtype="float16"))
            model.wbf16.set_value(paddle.full([4, 4], 1.1, dtype="bfloat16"))
            model.w64.set_value(paddle.full([4, 4], 1.1, dtype="float64"))

        online_w16 = model.w16.numpy().copy()
        online_wbf16 = model.wbf16.astype("float32").numpy().copy()
        online_w64 = model.w64.numpy().copy()

        avg_model.update()

        assert avg_model.params_shadow["w16"].dtype == paddle.float32
        assert avg_model.params_shadow["wbf16"].dtype == paddle.float32
        assert avg_model.params_shadow["w64"].dtype == paddle.float64

        expected_w16 = shadow_before["w16"] * decay + model.w16.astype(
            "float32"
        ).numpy() * (1.0 - decay)
        expected_wbf16 = shadow_before["wbf16"] * decay + model.wbf16.astype(
            "float32"
        ).numpy() * (1.0 - decay)
        expected_w64 = shadow_before["w64"] * decay + online_w64 * (1.0 - decay)

        np.testing.assert_allclose(
            avg_model.params_shadow["w16"].numpy(), expected_w16, rtol=1e-6, atol=1e-7
        )
        assert np.max(np.abs(avg_model.params_shadow["w16"].numpy() - 1.0)) > 5e-5
        np.testing.assert_allclose(
            avg_model.params_shadow["wbf16"].numpy(),
            expected_wbf16,
            rtol=1e-6,
            atol=1e-7,
        )
        assert np.max(np.abs(avg_model.params_shadow["wbf16"].numpy() - 1.0)) > 5e-5
        np.testing.assert_allclose(
            avg_model.params_shadow["w64"].numpy(), expected_w64, rtol=1e-12, atol=1e-12
        )

        # state_dict preserves master precision
        sd = avg_model.state_dict()
        assert sd["w16"].dtype == paddle.float32
        assert sd["wbf16"].dtype == paddle.float32
        assert sd["w64"].dtype == paddle.float64

        # set_state_dict upcasts any low-precision shadow tensors to float32
        avg_model_loaded = ema.ExponentialMovingAverage(model, decay=decay)
        avg_model_loaded.set_state_dict(
            {
                "w16": paddle.full([4, 4], 1.5, dtype="float16"),
                "wbf16": paddle.full([4, 4], 1.5, dtype="bfloat16"),
                "w64": paddle.full([4, 4], 1.5, dtype="float64"),
                "n_avg": paddle.to_tensor(3, dtype="int64"),
            }
        )
        assert avg_model_loaded.params_shadow["w16"].dtype == paddle.float32
        assert avg_model_loaded.params_shadow["wbf16"].dtype == paddle.float32
        assert avg_model_loaded.params_shadow["w64"].dtype == paddle.float64

        # apply_shadow and restore preserve exact online parameter dtypes and values
        avg_model.apply_shadow()
        assert model.w16.dtype == paddle.float16
        assert model.wbf16.dtype == paddle.bfloat16
        assert model.w64.dtype == paddle.float64
        np.testing.assert_array_equal(
            model.w16.numpy(),
            avg_model.params_shadow["w16"].astype("float16").numpy(),
        )

        avg_model.restore()
        assert model.w16.dtype == paddle.float16
        assert model.wbf16.dtype == paddle.bfloat16
        assert model.w64.dtype == paddle.float64
        np.testing.assert_array_equal(model.w16.numpy(), online_w16)
        np.testing.assert_array_equal(
            model.wbf16.astype("float32").numpy(), online_wbf16
        )
        np.testing.assert_array_equal(model.w64.numpy(), online_w64)

        # StochasticWeightAverage also maintains FP32 master shadow for FP16 params
        swa_model = ema.StochasticWeightAverage(model)
        assert swa_model.params_shadow["w16"].dtype == paddle.float32
        with paddle.no_grad():
            model.w16.set_value(paddle.full([4, 4], 2.0, dtype="float16"))
        swa_model.update()
        assert swa_model.params_shadow["w16"].dtype == paddle.float32
        assert np.max(np.abs(swa_model.params_shadow["w16"].numpy() - 1.1)) > 0.1
        swa_model.apply_shadow()
        assert model.w16.dtype == paddle.float16
        swa_model.restore()
        assert model.w16.dtype == paddle.float16

        # set_state_dict must detach & clone FP32/FP64 tensors (no aliasing)
        model_a = paddle.nn.Linear(4, 4)
        model_b = paddle.nn.Linear(4, 4)
        ema_a = ema.ExponentialMovingAverage(model_a, decay=0.5)
        ema_b = ema.ExponentialMovingAverage(model_b, decay=0.5)
        ema_a_before = ema_a.params_shadow["weight"].numpy().copy()
        ema_b.set_state_dict(ema_a.state_dict())
        assert ema_b.params_shadow["weight"].stop_gradient is True
        with paddle.no_grad():
            model_b.weight.set_value(paddle.full([4, 4], 9.0, dtype="float32"))
        ema_b.update()
        np.testing.assert_array_equal(
            ema_a.params_shadow["weight"].numpy(), ema_a_before
        )

        # StochasticWeightAverage keeps float64 precision at large step counts
        m64 = paddle.nn.Layer()
        m64.w = m64.create_parameter(
            shape=[2],
            dtype="float64",
            default_initializer=paddle.nn.initializer.Constant(0.0),
        )
        swa64 = ema.StochasticWeightAverage(m64)
        swa64.n_avg.set_value(paddle.to_tensor(100_000, dtype="int64"))
        with paddle.no_grad():
            m64.w.set_value(paddle.ones([2], dtype="float64"))
        swa64.update()
        np.testing.assert_allclose(
            swa64.params_shadow["w"].numpy(),
            np.full([2], 1.0 / 100_001.0, dtype="float64"),
            rtol=1e-12,
        )


@pytest.mark.skipif(
    not (paddle.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0),
    reason="CUDA is required for AMP O2 EMA test",
)
def test_ema_amp_o2_gpu():
    with paddle.device.device_guard("gpu:0"):
        model = paddle.nn.Linear(4, 4)
        with paddle.no_grad():
            model.weight.set_value(paddle.ones([4, 4], dtype="float32"))
            model.bias.set_value(paddle.zeros([4], dtype="float32"))
        opt = paddle.optimizer.Adam(learning_rate=1e-2, parameters=model.parameters())
        model, opt = paddle.amp.decorate(model, opt, level="O2", save_dtype="float32")
        assert model.weight.dtype == paddle.float16

        avg_model = ema.ExponentialMovingAverage(model, decay=0.999)
        for shadow in avg_model.params_shadow.values():
            assert shadow.dtype == paddle.float32

        shadow_before = avg_model.params_shadow["weight"].numpy().copy()
        with paddle.no_grad():
            model.weight.set_value(paddle.full([4, 4], 1.1, dtype="float16"))
        online_weight = model.weight.numpy().copy()

        avg_model.update()
        shadow_after = avg_model.params_shadow["weight"].numpy()
        assert avg_model.params_shadow["weight"].dtype == paddle.float32
        assert np.max(np.abs(shadow_after - shadow_before)) > 5e-5

        avg_model.apply_shadow()
        assert model.weight.dtype == paddle.float16
        with paddle.amp.auto_cast(level="O2"):
            out = model(paddle.ones([2, 4], dtype="float32"))
            assert out.dtype == paddle.float16

        avg_model.restore()
        assert model.weight.dtype == paddle.float16
        np.testing.assert_array_equal(model.weight.numpy(), online_weight)

        sd = avg_model.state_dict()
        assert sd["weight"].dtype == paddle.float32
        assert sd["bias"].dtype == paddle.float32


def test_swa_first_update_has_no_epoch0_contamination():
    """SWA starts at n_avg=0 so the first update assigns online weights exactly."""
    with paddle.device.device_guard("cpu"):
        model = paddle.nn.Layer()
        model.w = model.create_parameter(
            shape=[2],
            dtype="float32",
            default_initializer=paddle.nn.initializer.Constant(100.0),
        )
        swa = ema.StochasticWeightAverage(model)
        assert int(swa.n_avg.item()) == 0

        # Small post-training value far from epoch-0 init verifies exact assignment
        # without epoch-0 contamination or lerp_(1.0) rounding error.
        with paddle.no_grad():
            model.w.set_value(paddle.full([2], 1e-7, dtype="float32"))
        swa.update()
        assert int(swa.n_avg.item()) == 1
        np.testing.assert_allclose(
            swa.params_shadow["w"].numpy(),
            np.full([2], 1e-7, dtype="float32"),
            rtol=0.0,
            atol=0.0,
        )

        # Exact multi-step mean on dyadic float32 values (2.0, 4.0 -> 3.0) with 0 ULP error.
        swa_mean = ema.StochasticWeightAverage(model)
        with paddle.no_grad():
            model.w.set_value(paddle.full([2], 2.0, dtype="float32"))
        swa_mean.update()
        with paddle.no_grad():
            model.w.set_value(paddle.full([2], 4.0, dtype="float32"))
        swa_mean.update()
        assert int(swa_mean.n_avg.item()) == 2
        np.testing.assert_allclose(
            swa_mean.params_shadow["w"].numpy(),
            np.full([2], 3.0, dtype="float32"),
            rtol=0.0,
            atol=0.0,
        )

        # 3rd snapshot (6.0) applies lerp_(6.0, float32(1/3)); float32(1/3) is
        # non-dyadic (+1e-8), causing at most 1 ULP (2.38e-7) vs exact mean 4.0.
        with paddle.no_grad():
            model.w.set_value(paddle.full([2], 6.0, dtype="float32"))
        swa_mean.update()
        assert int(swa_mean.n_avg.item()) == 3
        np.testing.assert_allclose(
            swa_mean.params_shadow["w"].numpy(),
            np.full([2], 4.0, dtype="float32"),
            rtol=0.0,
            atol=3e-7,
        )

        # Resuming a pre-range SWA checkpoint (n_avg=0) preserves zero contamination.
        swa_before = ema.StochasticWeightAverage(model)
        swa_resumed = ema.StochasticWeightAverage(model)
        swa_resumed.set_state_dict(swa_before.state_dict())
        assert int(swa_resumed.n_avg.item()) == 0
        with paddle.no_grad():
            model.w.set_value(paddle.full([2], 5.0, dtype="float32"))
        swa_resumed.update()
        assert int(swa_resumed.n_avg.item()) == 1
        np.testing.assert_allclose(
            swa_resumed.params_shadow["w"].numpy(),
            np.full([2], 5.0, dtype="float32"),
            rtol=0.0,
            atol=0.0,
        )


def test_ema_and_swa_with_model_list_dataparallel_inplace_wrapping():
    """AveragedModel keeps canonical names across DataParallel wrapping in ModelList."""
    with paddle.device.device_guard("cpu"):
        m1 = ppsci.arch.MLP(("x",), ("u",), 2, 4)
        m2 = ppsci.arch.MLP(("x",), ("v",), 2, 4)
        buf = paddle.full([2], 1.0, dtype="float32")
        buf.stop_gradient = False
        m1.register_buffer("trainable_buf", buf)
        with paddle.no_grad():
            for p in itertools.chain(m1.parameters(), m2.parameters()):
                p.set_value(paddle.full_like(p, 2.0))

        ml = ppsci.arch.ModelList((m1, m2))
        ema_avg = ema.ExponentialMovingAverage(ml, decay=0.5)
        swa_avg = ema.StochasticWeightAverage(ml)

        canonical_keys = set(ema_avg.params_shadow.keys())
        assert "model_list.0.trainable_buf" in canonical_keys
        assert all("_layers" not in k for k in canonical_keys)

        # Wrap each member in-place with DataParallel (same pattern as Solver.__init__).
        for i in range(len(ml.model_list)):
            inner = ml.model_list[i]
            dp = paddle.DataParallel(inner)
            dp.input_keys = inner.input_keys
            dp.output_keys = inner.output_keys
            ml.model_list[i] = dp

        # Mutate online weights and trainable buffer, then update both EMA and SWA.
        with paddle.no_grad():
            for p in ml.parameters():
                p.set_value(paddle.full_like(p, 4.0))
            m1.trainable_buf.set_value(paddle.full([2], 3.0, dtype="float32"))

        ema_avg.update()
        swa_avg.update()

        assert set(ema_avg.state_dict().keys()) == canonical_keys | {"n_avg"}
        assert set(swa_avg.state_dict().keys()) == canonical_keys | {"n_avg"}
        for k in canonical_keys:
            expected_ema = 2.0 if k == "model_list.0.trainable_buf" else 3.0
            expected_swa = 3.0 if k == "model_list.0.trainable_buf" else 4.0
            np.testing.assert_allclose(
                ema_avg.params_shadow[k].numpy(),
                np.full_like(ema_avg.params_shadow[k].numpy(), expected_ema),
                rtol=0.0,
                atol=0.0,
            )
            np.testing.assert_allclose(
                swa_avg.params_shadow[k].numpy(),
                np.full_like(swa_avg.params_shadow[k].numpy(), expected_swa),
                rtol=0.0,
                atol=0.0,
            )

        # apply_shadow / restore work cleanly on the DataParallel-wrapped ModelList.
        ema_avg.apply_shadow()
        for p in ml.parameters():
            np.testing.assert_allclose(
                p.numpy(), np.full_like(p.numpy(), 3.0), rtol=0.0, atol=0.0
            )
        np.testing.assert_allclose(
            m1.trainable_buf.numpy(), np.full([2], 2.0, "float32"), rtol=0.0, atol=0.0
        )

        ema_avg.restore()
        for p in ml.parameters():
            np.testing.assert_allclose(
                p.numpy(), np.full_like(p.numpy(), 4.0), rtol=0.0, atol=0.0
            )
        np.testing.assert_allclose(
            m1.trainable_buf.numpy(), np.full([2], 3.0, "float32"), rtol=0.0, atol=0.0
        )
        assert ema_avg.params_backup == {}

        # Checkpoint saved from wrapped ModelList loads into unwrapped ModelList and vice versa.
        u1 = ppsci.arch.MLP(("x",), ("u",), 2, 4)
        u2 = ppsci.arch.MLP(("x",), ("v",), 2, 4)
        u_buf = paddle.zeros([2], dtype="float32")
        u_buf.stop_gradient = False
        u1.register_buffer("trainable_buf", u_buf)
        unwrapped_ml = ppsci.arch.ModelList((u1, u2))
        unwrapped_ema = ema.ExponentialMovingAverage(unwrapped_ml, decay=0.5)
        unwrapped_ema.set_state_dict(ema_avg.state_dict())
        unwrapped_ema.apply_shadow()
        for p in unwrapped_ml.parameters():
            np.testing.assert_allclose(
                p.numpy(), np.full_like(p.numpy(), 3.0), rtol=0.0, atol=0.0
            )

        # Initializing AveragedModel directly on already-wrapped DataParallel also uses canonical keys.
        dp_direct = paddle.DataParallel(ppsci.arch.MLP(("x",), ("u",), 2, 4))
        direct_ema = ema.ExponentialMovingAverage(dp_direct, decay=0.5)
        assert all("_layers" not in k for k in direct_ema.params_shadow)

        # Non-DataParallel sublayers legitimately named `_layers` are preserved untouched.
        class _CustomSublayerName(paddle.nn.Layer):
            def __init__(self):
                super().__init__()
                self._layers = paddle.nn.Linear(2, 2)

        custom_ema = ema.ExponentialMovingAverage(_CustomSublayerName(), decay=0.5)
        assert "_layers.weight" in custom_ema.params_shadow
        assert "_layers.bias" in custom_ema.params_shadow


if __name__ == "__main__":
    pytest.main()
