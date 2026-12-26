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

"""Coverage for the LR schedulers not exercised by test_lr_scheduler.py."""

import pytest

from ppsci.optimizer import lr_scheduler as L

# Each factory returns an already-instantiated paddle LRScheduler (trailing `()`).
_SCHEDULERS = [
    ("Constant", lambda: L.Constant(1e-2)),
    ("Linear-cycle", lambda: L.Linear(10, 2, 1e-2, cycle=True)()),
    ("Linear-power", lambda: L.Linear(10, 2, 1e-2, power=2.0)()),
    ("Step", lambda: L.Step(10, 2, 1e-2, step_size=2, gamma=0.5)()),
    (
        "Step-epoch",
        lambda: L.Step(10, 2, 1e-2, step_size=2, gamma=0.5, by_epoch=True)(),
    ),
    (
        "Piecewise",
        lambda: L.Piecewise(10, 2, decay_epochs=(2, 4), values=(1e-2, 5e-3, 1e-3))(),
    ),
    (
        "MultiStepDecay",
        lambda: L.MultiStepDecay(10, 2, 1e-2, milestones=(2, 4), gamma=0.5)(),
    ),
    ("CosineAnnealingWarmRestarts", lambda: L.CosineAnnealingWarmRestarts(1e-2, T_0=4)),
    (
        "CosineWarmRestarts",
        lambda: L.CosineWarmRestarts(10, 2, 1e-2, T_0=4, T_mult=1)(),
    ),
    ("LambdaDecay", lambda: L.LambdaDecay(10, 2, 1e-2, lr_lambda=lambda e: 0.5**e)()),
]


@pytest.mark.parametrize("name,factory", _SCHEDULERS, ids=[n for n, _ in _SCHEDULERS])
def test_scheduler_returns_valid_lr(name, factory):
    scheduler = factory()
    start = float(scheduler.get_lr())
    assert start > 0.0
    for _ in range(6):
        scheduler.step()
    final = float(scheduler.get_lr())
    assert final >= 0.0
    # none of these schedulers should increase the LR
    assert final <= start + 1e-9


def test_constant_scheduler_never_changes():
    scheduler = L.Constant(3e-2)
    assert float(scheduler.get_lr()) == pytest.approx(3e-2)
    scheduler.step()
    assert float(scheduler.get_lr()) == pytest.approx(3e-2)


def test_piecewise_hits_configured_values():
    scheduler = L.Piecewise(4, 1, decay_epochs=(1, 2), values=(1.0, 0.5, 0.1))()
    lrs = [float(scheduler.get_lr())]
    for _ in range(3):
        scheduler.step()
        lrs.append(float(scheduler.get_lr()))
    assert lrs[0] == pytest.approx(1.0)
    assert lrs[-1] <= 0.5 + 1e-6


def test_multistep_decay_reaches_gamma_power():
    scheduler = L.MultiStepDecay(
        10, 1, learning_rate=1.0, milestones=(1, 2), gamma=0.5
    )()
    for _ in range(2):
        scheduler.step()
    # after two milestones the LR is 1.0 * 0.5^2
    assert float(scheduler.get_lr()) == pytest.approx(0.25, rel=1e-4)


def test_lambda_decay_follows_lambda():
    scheduler = L.LambdaDecay(5, 1, 1.0, lr_lambda=lambda e: 0.1**e)()
    scheduler.step()
    scheduler.step()
    assert float(scheduler.get_lr()) == pytest.approx(0.01, rel=1e-4)


def test_onecycle_reaches_peak_and_decays():
    scheduler = L.OneCycleLR(10, 1, max_learning_rate=1e-2)()
    lrs = []
    for _ in range(10):
        lrs.append(float(scheduler.get_lr()))
        scheduler.step()
    assert max(lrs) <= 1e-2 + 1e-9
    assert lrs[-1] < max(lrs)


def test_linear_warmup_cosine_annealing_is_a_direct_scheduler():
    """This one is a plain LRScheduler instance, not a factory."""
    scheduler = L.LinearWarmupCosineAnnealingLR(1e-2, warmup_epochs=2, max_epochs=10)
    lrs = [float(scheduler.get_lr())]
    for _ in range(6):
        scheduler.step()
        lrs.append(float(scheduler.get_lr()))
    assert all(lr >= 0.0 for lr in lrs)
    # warmup rises from 0, peaks just above the base LR, then anneals
    assert max(lrs) > 0.0
    assert lrs[-1] < max(lrs)


def test_reduce_on_plateau_accepts_metric():
    scheduler = L.ReduceOnPlateau(
        10, 2, learning_rate=1e-2, patience=1, factor=0.5, verbose=False
    )()
    # ReduceOnPlateau decays when its metric plateaus; the LR lives on `.last_lr`
    for _ in range(12):
        scheduler.step(1.0)
    assert float(scheduler.last_lr) < 1e-2
    assert float(scheduler.last_lr) > 0.0


@pytest.mark.parametrize(
    "T_0,T_mult,resume_epochs",
    [
        (4, 2, [0, 3, 4, 11, 12, 15, 27]),
        (4, 1, [0, 3, 4, 7, 15]),
        (1, 3, [0, 3, 12, 39, 120, 121]),
    ],
)
def test_cosine_annealing_warm_restarts_resume_matches_sequential(
    T_0, T_mult, resume_epochs
):
    for last_epoch in resume_epochs:
        ref = L.CosineAnnealingWarmRestarts(
            1e-2, T_0=T_0, T_mult=T_mult, eta_min=1e-4, last_epoch=-1
        )
        for _ in range(last_epoch + 1):
            ref.step()

        resumed = L.CosineAnnealingWarmRestarts(
            1e-2, T_0=T_0, T_mult=T_mult, eta_min=1e-4, last_epoch=last_epoch
        )

        for _ in range(12):
            assert resumed.last_epoch == ref.last_epoch
            assert resumed.T_i == ref.T_i
            assert resumed.T_cur == ref.T_cur
            assert resumed.get_lr() == ref.get_lr()
            assert resumed.last_lr == ref.last_lr
            ref.step()
            resumed.step()


@pytest.mark.parametrize(
    "iters_per_epoch,T_0,T_mult,by_epoch,last_epoch",
    [
        (2, 2, 2, False, 15),
        (1, 4, 1, True, 15),
        (1, 4, 2, True, 15),
    ],
)
def test_cosine_warm_restarts_factory_resume_matches_sequential(
    iters_per_epoch, T_0, T_mult, by_epoch, last_epoch
):
    ref = L.CosineWarmRestarts(
        epochs=40,
        iters_per_epoch=iters_per_epoch,
        learning_rate=1e-2,
        T_0=T_0,
        T_mult=T_mult,
        eta_min=1e-4,
        last_epoch=-1,
        by_epoch=by_epoch,
    )()
    for _ in range(last_epoch + 1):
        ref.step()

    resumed = L.CosineWarmRestarts(
        epochs=40,
        iters_per_epoch=iters_per_epoch,
        learning_rate=1e-2,
        T_0=T_0,
        T_mult=T_mult,
        eta_min=1e-4,
        last_epoch=last_epoch,
        by_epoch=by_epoch,
    )()

    for _ in range(10):
        assert resumed.last_epoch == ref.last_epoch
        assert resumed.T_i == ref.T_i
        assert resumed.T_cur == ref.T_cur
        assert resumed.get_lr() == ref.get_lr()
        assert resumed.last_lr == ref.last_lr
        ref.step()
        resumed.step()


if __name__ == "__main__":
    pytest.main()
