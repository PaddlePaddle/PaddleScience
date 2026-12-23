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


if __name__ == "__main__":
    pytest.main()
