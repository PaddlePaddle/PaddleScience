# Copyright (c) 2023 PaddlePaddle Authors. All Rights Reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import paddle
import pytest

from ppsci.probability.hmc import EnableGradient
from ppsci.probability.hmc import HamiltonianMonteCarlo


@pytest.mark.parametrize("true_mean", [5.0])
@pytest.mark.parametrize("true_std", [1.0])
def test_HamiltonianMonteCarlo(true_mean, true_std):
    initial_params = {"x": paddle.to_tensor(0.0)}

    def log_posterior(**kwargs):
        dist = paddle.distribution.Normal(true_mean, true_std)
        return dist.log_prob(kwargs["x"])

    HMC = HamiltonianMonteCarlo(log_posterior, path_len=1.5, step_size=0.25)
    # 500 draws keep mean/std well within 5% while taking a few seconds;
    # the chain seeds itself, so the result is deterministic.
    trial = HMC.run_chain(500, initial_params)

    assert paddle.allclose(trial["x"].mean(), paddle.to_tensor(true_mean), rtol=0.05)
    assert paddle.allclose(
        paddle.std(trial["x"]), paddle.to_tensor(true_std), rtol=0.05
    )


def test_hmc_sample_preserves_input_and_handles_1d_and_rejection(monkeypatch):
    def log_posterior(**kwargs):
        dist = paddle.distribution.Normal(5.0, 1.0)
        return paddle.sum(dist.log_prob(kwargs["x"]))

    for init_tensor in (paddle.to_tensor(0.0), paddle.to_tensor([0.0])):
        hmc = HamiltonianMonteCarlo(log_posterior, path_len=1.0, step_size=0.25)
        pos = {"x": init_tensor.clone()}
        orig_val = init_tensor.clone()

        # Force rejection to verify q0 is preserved and not mutated by leapfrog
        monkeypatch.setattr(hmc, "_check_acceptance", lambda *args: False)
        rejected = hmc.sample(pos)
        assert rejected["x"].shape == init_tensor.shape
        assert paddle.allclose(rejected["x"], orig_val)
        assert paddle.allclose(pos["x"], orig_val)

        # Allow acceptance and verify input dict is still untouched
        monkeypatch.setattr(hmc, "_check_acceptance", lambda *args: True)
        accepted = hmc.sample(pos)
        assert accepted["x"].shape == init_tensor.shape
        assert paddle.allclose(pos["x"], orig_val)
        assert not paddle.allclose(accepted["x"], orig_val)


def test_hmc_validates_step_size_path_len_and_enable_gradient_restores_state():
    def log_posterior(**kwargs):
        return -(kwargs["x"] ** 2).sum()

    for kwargs in (
        {"path_len": 1.0, "step_size": 0.0},
        {"path_len": 1.0, "step_size": -0.5},
        {"path_len": 0.0, "step_size": 0.5},
        {"path_len": -1.0, "step_size": 0.5},
        {"path_len": 0.2, "step_size": 0.5},
    ):
        with pytest.raises(ValueError):
            HamiltonianMonteCarlo(log_posterior, **kwargs)

    import numpy as np

    hmc_np = HamiltonianMonteCarlo(
        log_posterior, path_len=np.int64(1), step_size=np.float32(0.25)
    )
    assert hmc_np.steps == 4

    t_grad = paddle.to_tensor(1.0)
    t_grad.stop_gradient = False
    t_const = paddle.to_tensor(2.0)
    t_const.stop_gradient = True

    with EnableGradient({"a": t_grad, "b": t_const}):
        assert t_grad.stop_gradient is False
        assert t_const.stop_gradient is False
    assert t_grad.stop_gradient is False
    assert t_const.stop_gradient is True

    with pytest.raises(RuntimeError, match="boom"):
        with EnableGradient({"a": t_grad, "b": t_const}):
            assert t_const.stop_gradient is False
            raise RuntimeError("boom")
    assert t_grad.stop_gradient is False
    assert t_const.stop_gradient is True


if __name__ == "__main__":
    pytest.main()
