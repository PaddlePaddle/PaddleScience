import numpy as np
import pytest

from ppsci.data.process.transform.preprocess import Scale
from ppsci.data.process.transform.preprocess import SqueezeData
from ppsci.data.process.transform.preprocess import Translate


def test_squeeze_data_4d():
    squeeze = SqueezeData()
    input_item = {"input": np.zeros((2, 3, 4, 5))}
    label_item = {"label": np.zeros((2, 3, 4, 5))}
    weight_item = {"weight": np.ones((2, 3, 4, 5))}
    input_item, label_item, _ = squeeze(input_item, label_item, weight_item)
    assert input_item["input"].shape == (6, 4, 5)
    assert label_item["label"].shape == (6, 4, 5)


def test_squeeze_data_rejects_2d():
    squeeze = SqueezeData()
    with pytest.raises(ValueError):
        squeeze({"input": np.zeros((4, 5))}, {"label": np.zeros((4, 5))}, {})


def test_translate_does_not_mutate_input():
    input_dict = {"x": np.array([5.0, 10.0])}
    translated, _, _ = Translate({"x": 1.0})(input_dict, {}, {})
    np.testing.assert_array_equal(translated["x"], np.array([6.0, 11.0]))
    np.testing.assert_array_equal(input_dict["x"], np.array([5.0, 10.0]))


def test_scale_does_not_mutate_input():
    input_dict = {"x": np.array([10.0, 20.0])}
    scaled, _, _ = Scale({"x": 1.5})(input_dict, {}, {})
    np.testing.assert_array_equal(scaled["x"], np.array([15.0, 30.0]))
    np.testing.assert_array_equal(input_dict["x"], np.array([10.0, 20.0]))
