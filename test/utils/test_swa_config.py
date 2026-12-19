import pytest
from pydantic import ValidationError

from ppsci.utils.config import SolverConfig


def test_swa_without_avg_range_is_valid():
    cfg = SolverConfig(TRAIN={"epochs": 10, "swa": {"use_swa": True}})
    assert cfg.TRAIN.swa.use_swa is True
    assert cfg.TRAIN.swa.avg_range is None


def test_swa_avg_range_beyond_epochs_is_rejected():
    with pytest.raises(ValidationError):
        SolverConfig(
            TRAIN={"epochs": 10, "swa": {"use_swa": True, "avg_range": (0, 20)}}
        )


def test_swa_avg_range_within_epochs_is_valid():
    cfg = SolverConfig(
        TRAIN={"epochs": 10, "swa": {"use_swa": True, "avg_range": (0, 10)}}
    )
    assert cfg.TRAIN.swa.avg_range == (0, 10)
