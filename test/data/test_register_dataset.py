import logging

import paddle

from ppsci.data import dataset
from ppsci.data import register_to_dataset
from ppsci.utils import logger


def test_register_new_dataset(caplog, monkeypatch):
    test_log = logging.getLogger("test_register_dataset")
    test_log.propagate = True
    monkeypatch.setattr(logger, "_logger", test_log)

    cls_name = "NewDataset"
    assert not hasattr(dataset, cls_name)
    assert cls_name not in dataset.__all__
    try:
        with caplog.at_level(logging.DEBUG, logger=test_log.name):

            @register_to_dataset
            class NewDataset(paddle.io.Dataset):
                pass

        assert NewDataset is not None
        assert issubclass(NewDataset, paddle.io.Dataset)
        assert getattr(dataset, cls_name) is NewDataset
        assert cls_name in dataset.__all__

        records = [r for r in caplog.records if r.name == test_log.name]
        assert any(
            r.levelno == logging.DEBUG
            and f"Registered class {cls_name} to module {dataset}" in r.message
            for r in records
        )
        assert not any(r.levelno >= logging.WARNING for r in records)
    finally:
        if hasattr(dataset, cls_name):
            delattr(dataset, cls_name)
        if cls_name in dataset.__all__:
            dataset.__all__.remove(cls_name)

    assert not hasattr(dataset, cls_name)
    assert cls_name not in dataset.__all__


def test_register_new_dataset_but_not_inherit(caplog, monkeypatch):
    test_log = logging.getLogger("test_register_dataset")
    test_log.propagate = True
    monkeypatch.setattr(logger, "_logger", test_log)

    cls_name = "NotInheritDataset"
    assert not hasattr(dataset, cls_name)
    assert cls_name not in dataset.__all__
    try:
        with caplog.at_level(logging.DEBUG, logger=test_log.name):

            @register_to_dataset
            class NotInheritDataset:
                pass

        assert NotInheritDataset is not None
        assert getattr(dataset, cls_name) is NotInheritDataset
        assert cls_name in dataset.__all__

        records = [r for r in caplog.records if r.name == test_log.name]
        assert any(
            r.levelno == logging.WARNING
            and (
                "The registered class 'NotInheritDataset' should be inherited from "
                "`paddle.io.Dataset`"
            )
            in r.message
            for r in records
        )
        assert any(
            r.levelno == logging.DEBUG
            and f"Registered class {cls_name} to module {dataset}" in r.message
            for r in records
        )
    finally:
        if hasattr(dataset, cls_name):
            delattr(dataset, cls_name)
        if cls_name in dataset.__all__:
            dataset.__all__.remove(cls_name)

    assert not hasattr(dataset, cls_name)
    assert cls_name not in dataset.__all__
