# Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest
from paddle.optimizer.lr import CosineAnnealingDecay
from paddle.optimizer.lr import ExponentialDecay as PaddleExponentialDecay
from paddle.optimizer.lr import LinearWarmup
from paddle.optimizer.lr import PolynomialDecay

from ppsci.optimizer import lr_scheduler as lr_mod
from ppsci.optimizer.lr_scheduler import Cosine
from ppsci.optimizer.lr_scheduler import ExponentialDecay
from ppsci.optimizer.lr_scheduler import Linear
from ppsci.optimizer.lr_scheduler import SchedulerList


def test_exponential_decay_by_iter():
    scheduler = ExponentialDecay(10, 10, 1e-3, gamma=0.95, decay_steps=3)()

    assert isinstance(scheduler, PaddleExponentialDecay)
    assert scheduler.by_epoch is False
    assert scheduler.get_lr() == pytest.approx(1e-3)

    scheduler.step()
    assert scheduler.get_lr() == pytest.approx(1e-3 * 0.95 ** (1 / 3), rel=1e-6)

    scheduler.step()
    assert scheduler.get_lr() == pytest.approx(1e-3 * 0.95 ** (2 / 3), rel=1e-6)


def test_exponential_decay_by_epoch():
    scheduler = ExponentialDecay(
        10, 10, 1e-3, gamma=0.95, decay_steps=3, by_epoch=True
    )()

    assert scheduler.by_epoch is True
    assert scheduler.get_lr() == pytest.approx(1e-3)

    scheduler.step()
    # decay_steps is divided by iters_per_epoch in by_epoch mode.
    assert scheduler.get_lr() == pytest.approx(1e-3 * 0.95 ** (10 / 3), rel=1e-6)


def test_linear_decay():
    scheduler = Linear(10, 10, 1e-2)()

    assert isinstance(scheduler, PolynomialDecay)
    assert scheduler.by_epoch is False
    assert scheduler.get_lr() == pytest.approx(1e-2)

    scheduler.step()
    assert scheduler.get_lr() == pytest.approx(9.9e-3, rel=1e-6)

    scheduler.step()
    assert scheduler.get_lr() == pytest.approx(9.8e-3, rel=1e-6)


def test_cosine_decay():
    scheduler = Cosine(10, 10, 1e-3)()

    assert isinstance(scheduler, CosineAnnealingDecay)
    assert scheduler.get_lr() == pytest.approx(1e-3)

    lrs = []
    for _ in range(100):
        scheduler.step()
        lrs.append(scheduler.get_lr())

    assert all(lrs[i] >= lrs[i + 1] for i in range(len(lrs) - 1))
    assert lrs[-1] == pytest.approx(0.0, abs=1e-6)


def test_cosine_decay_by_epoch():
    scheduler = Cosine(10, 10, 1e-3, by_epoch=True)()

    assert scheduler.by_epoch is True
    initial_lr = scheduler.get_lr()
    scheduler.step()
    assert scheduler.get_lr() < initial_lr


def test_linear_warmup_start():
    scheduler = Linear(10, 10, 1e-2, warmup_epoch=2, warmup_start_lr=1e-4)()

    assert isinstance(scheduler, LinearWarmup)
    assert scheduler.by_epoch is False
    assert scheduler.warmup_steps == 20
    assert scheduler.get_lr() == pytest.approx(1e-4)

    scheduler.step()
    expected = 1e-4 + (1e-2 - 1e-4) / 20
    assert scheduler.get_lr() == pytest.approx(expected, rel=1e-6)


def test_scheduler_list():
    linear = Linear(10, 5, 1e-2)()
    exponential = ExponentialDecay(10, 5, 1e-3, 0.9, 2)()
    scheduler_list = SchedulerList((linear, exponential))

    assert len(scheduler_list) == 2
    assert scheduler_list.by_epoch is False
    assert list(scheduler_list) == [linear, exponential]
    assert scheduler_list.get_lr() == pytest.approx(1e-2)

    scheduler_list.step()
    assert scheduler_list.get_lr() == pytest.approx(9.8e-3, rel=1e-6)


def test_linear_and_exponential_warmup_by_epoch():
    lin = Linear(10, 5, 1e-2, warmup_epoch=2, warmup_start_lr=0.0, by_epoch=True)()
    exp = ExponentialDecay(
        10,
        5,
        1e-2,
        gamma=0.9,
        decay_steps=5,
        warmup_epoch=2,
        warmup_start_lr=0.0,
        by_epoch=True,
    )()
    assert lin.by_epoch is True
    assert exp.by_epoch is True
    assert lin.warmup_steps == 2
    assert exp.warmup_steps == 2


def test_scheduler_list_mixed_by_epoch():
    iter_sch = Linear(10, 5, 1e-2, by_epoch=False)()
    epoch_sch = Linear(10, 5, 1e-2, by_epoch=True)()
    mixed = SchedulerList((iter_sch, epoch_sch))
    all_epoch = SchedulerList((epoch_sch,))

    assert mixed.by_epoch is False
    assert all_epoch.by_epoch is True

    epoch_lr_before = epoch_sch.get_lr()
    iter_lr_before = iter_sch.get_lr()
    mixed.step(by_epoch=False)
    assert iter_sch.get_lr() < iter_lr_before
    assert epoch_sch.get_lr() == pytest.approx(epoch_lr_before)

    iter_lr_mid = iter_sch.get_lr()
    mixed.step(by_epoch=True)
    assert iter_sch.get_lr() == pytest.approx(iter_lr_mid)
    assert epoch_sch.get_lr() < epoch_lr_before


def test_constant_scheduler_passes_args_to_super():
    sch = lr_mod.Constant(3e-2, last_epoch=5)
    assert sch.base_lr == pytest.approx(3e-2)
    assert sch.last_lr == pytest.approx(3e-2)
    assert sch.last_epoch == 6
    assert sch.get_lr() == pytest.approx(3e-2)


def test_reduce_on_plateau_last_epoch_and_warmup_resume():
    # last_epoch propagation without warmup
    rop_default = lr_mod.ReduceOnPlateau(
        epochs=10, iters_per_epoch=2, learning_rate=1e-2, verbose=False
    )()
    assert rop_default.last_epoch == 0

    rop_resumed = lr_mod.ReduceOnPlateau(
        epochs=10,
        iters_per_epoch=2,
        learning_rate=1e-2,
        last_epoch=5,
        patience=1,
        factor=0.5,
        verbose=False,
    )()
    assert rop_resumed.last_epoch == 5
    assert rop_resumed.best is None
    rop_resumed.step(1.0)
    rop_resumed.step(1.0)
    rop_resumed.step(1.0)
    assert rop_resumed.last_epoch == 8
    assert rop_resumed() == pytest.approx(5e-3)

    # Resumed warmup scheduler with last_epoch >= warmup_steps - 1 does not corrupt best
    resumed_warmup = lr_mod.ReduceOnPlateau(
        epochs=10,
        iters_per_epoch=1,
        learning_rate=1e-2,
        warmup_epoch=2,
        warmup_start_lr=1e-3,
        last_epoch=5,
        patience=1,
        factor=0.5,
        verbose=False,
        by_epoch=True,
    )()
    assert isinstance(resumed_warmup, LinearWarmup)
    assert resumed_warmup.last_epoch == 6
    assert resumed_warmup() == pytest.approx(1e-2)
    assert resumed_warmup.learning_rate.best is None


if __name__ == "__main__":
    pytest.main()
