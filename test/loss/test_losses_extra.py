# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Coverage for L1/L2/BCE/Focal/KL/Integral/Periodic losses and RMSE metrics."""

import numpy as np
import paddle
import pytest

from ppsci import loss
from ppsci import metric


def _data():
    out = {
        "u": paddle.to_tensor([[0.5, 0.9], [1.1, -1.3]]),
        "v": paddle.to_tensor([[0.5, 0.9], [1.1, -1.3]]),
    }
    lab = {
        "u": paddle.to_tensor([[-1.8, 1.0], [-0.2, 2.5]]),
        "v": paddle.to_tensor([[0.1, 0.1], [0.1, 0.1]]),
    }
    return out, lab


_W = {"u": 0.8, "v": 0.2}


@pytest.mark.parametrize(
    "cls,mean_u,sum_u,weighted_u",
    [
        (loss.L1Loss, 3.75, 7.5, 3.0),
        (loss.L2Loss, 3.159195, 6.31839, 2.527356),
    ],
)
def test_l1_l2_losses(cls, mean_u, sum_u, weighted_u, device):
    out, lab = _data()
    assert float(cls()(out, lab)["u"]) == pytest.approx(mean_u, rel=1e-4)
    assert float(cls(reduction="sum")(out, lab)["u"]) == pytest.approx(
        sum_u, rel=1e-4
    )
    assert float(cls(weight=_W)(out, lab)["u"]) == pytest.approx(
        weighted_u, rel=1e-4
    )
    # scalar weight branch
    assert float(cls(weight=2.0)(out, lab)["u"]) == pytest.approx(
        mean_u * 2.0, rel=1e-4
    )
    with pytest.raises(ValueError, match="reduction should be"):
        cls(reduction="median")


def test_l2_loss_with_area_and_weight_dict(device):
    out, lab = _data()
    out = {k: v.clone() for k, v in out.items()}
    out["area"] = paddle.to_tensor([[2.0, 2.0], [3.0, 3.0]])
    # per-element weight_dict and per-sample `area` both multiply the loss
    weighted = loss.L2Loss()(
        out,
        lab,
        weight_dict={
            "u": paddle.to_tensor([[1.0, 2.0], [1.0, 1.0]]),
            "v": paddle.to_tensor([[1.0, 1.0], [1.0, 1.0]]),
        },
    )
    plain = loss.L2Loss()(out, lab)
    assert float(weighted["u"]) > float(plain["u"])


def test_l2_rel_loss_and_weighting(device):
    out, lab = _data()
    assert float(loss.L2RelLoss()(out, lab)["u"]) == pytest.approx(
        1.3597, rel=1e-3
    )
    assert float(
        loss.L2RelLoss(reduction="sum")(out, lab)["u"]
    ) > 0
    with pytest.raises(ValueError, match="reduction should be"):
        loss.L2RelLoss(reduction="bad")


def test_periodic_losses(device):
    out = {"u": paddle.to_tensor([[0.0], [1.0], [0.0], [1.0]])}
    lab = {"u": paddle.to_tensor([[0.0], [0.0], [0.0], [0.0]])}
    assert float(loss.PeriodicL1Loss()(out, lab)["u"]) == pytest.approx(0.0)
    assert float(loss.PeriodicL2Loss()(out, lab)["u"]) == pytest.approx(0.0)

    odd = {"u": paddle.to_tensor([[0.0], [1.0], [2.0]])}
    with pytest.raises(ValueError, match="should be even"):
        loss.PeriodicL1Loss()(odd, {"u": paddle.zeros([3, 1])})
    with pytest.raises(ValueError, match="should be even"):
        loss.PeriodicL2Loss()(odd, {"u": paddle.zeros([3, 1])})


def test_bce_and_focal_loss(device):
    logits = {"u": paddle.to_tensor([[0.5, -0.5], [2.0, -2.0]])}
    targets = {"u": paddle.to_tensor([[1.0, 0.0], [1.0, 0.0]])}

    assert float(loss.BCELoss()(logits, targets)["u"]) > 0
    assert float(loss.BCELoss(reduction="sum")(logits, targets)["u"]) > float(
        loss.BCELoss()(logits, targets)["u"]
    )
    if hasattr(loss, "FocalLoss"):
        focal = loss.FocalLoss(alpha=0.25, gamma=2.0)
        assert float(focal(logits, targets)["u"]) > 0
    with pytest.raises(ValueError, match="reduction should be"):
        loss.BCELoss(reduction="median")


def test_kl_loss(device):
    out = {"mu": paddle.zeros([4, 1]), "log_sigma": paddle.zeros([4, 1])}
    value = loss.KLLoss()(out)
    # KL to a standard normal is 0 when mu=0, sigma=1
    assert float(value) == pytest.approx(0.0, abs=1e-6)


def test_integral_loss(device):
    # IntegralLoss integrates along axis 1 using output_dict["area"]
    out = {
        "u": paddle.to_tensor([[1.0, 2.0], [3.0, 4.0]]),
        "area": paddle.to_tensor([[0.5, 0.5], [0.5, 0.5]]),
    }
    lab = {"u": paddle.to_tensor([[1.5], [3.5]])}
    weighted = paddle.to_tensor([[1.0], [1.0]])
    value = loss.IntegralLoss()(out, lab, weight_dict={"u": weighted})
    assert "u" in value
    # each row integrates to 1.5 and 3.5 respectively -> zero MSE -> sqrt(=0)
    assert float(value["u"]) == pytest.approx(2.0, abs=1e-6)

    scaled = loss.IntegralLoss(weight=2.0)(out, lab)
    assert float(scaled["u"]) == pytest.approx(4.0, abs=1e-6)


def test_rmse_and_latitude_weighted_rmse(device):
    out = {"u": paddle.to_tensor([[1.0, 2.0], [3.0, 4.0]])}
    lab = {"u": paddle.to_tensor([[1.0, 1.0], [1.0, 1.0]])}
    assert float(metric.RMSE()(out, lab)["u"]) > 0
    # RMSE does not support keep_batch
    with pytest.raises(ValueError, match="keep_batch should be False"):
        metric.RMSE(keep_batch=True)

    # latitude-weighted metrics expect a 4-D [B, T, lat, lon] tensor
    out4 = {"u": paddle.rand([2, 1, 2, 3])}
    lab4 = {"u": paddle.rand([2, 1, 2, 3])}

    lw = metric.LatitudeWeightedRMSE(num_lat=2)
    assert "u" in lw(out4, lab4)

    lw_var = metric.LatitudeWeightedRMSE(
        num_lat=2, variable_dict={"u": 0}, keep_batch=True
    )
    assert "u.u" in lw_var(out4, lab4)

    # `mean` is a required positional argument for ACC
    acc = metric.LatitudeWeightedACC(2, None)
    assert "u" in acc(out4, lab4)

    acc_mean = metric.LatitudeWeightedACC(2, mean=paddle.full([2, 1, 2, 3], 0.5))
    assert "u" in acc_mean(out4, lab4)


if __name__ == "__main__":
    pytest.main()
