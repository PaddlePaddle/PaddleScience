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

import numpy as np
import pytest

from ppsci.data.process import batch_transform
from ppsci.data.process import transform
from ppsci.data.process.transform import CropData
from ppsci.data.process.transform import FunctionalTransform
from ppsci.data.process.transform import Log1p
from ppsci.data.process.transform import Scale
from ppsci.data.process.transform import SqueezeData
from ppsci.data.process.transform import Translate


def test_scale_does_not_mutate_input():
    x = np.array([1.0, 2.0, 3.0])
    y = np.array([4.0, 5.0, 6.0])
    input_dict = {"x": x, "y": y}
    label_dict = {"u": np.array([1.0])}
    weight_dict = {"u": np.array([2.0])}

    scaled, out_label, out_weight = Scale({"x": 2.0, "missing": 3.0})(
        input_dict, label_dict, weight_dict
    )

    np.testing.assert_array_equal(x, np.array([1.0, 2.0, 3.0]))
    np.testing.assert_array_equal(y, np.array([4.0, 5.0, 6.0]))
    np.testing.assert_array_equal(scaled["x"], np.array([2.0, 4.0, 6.0]))
    np.testing.assert_array_equal(scaled["y"], y)
    assert out_label is label_dict
    assert out_weight is weight_dict


def test_translate_does_not_mutate_input():
    x = np.array([1.0, 2.0, 3.0])
    input_dict = {"x": x}
    translated, _, _ = Translate({"x": 10.0, "missing": 1.0})(input_dict, {}, {})

    np.testing.assert_array_equal(x, np.array([1.0, 2.0, 3.0]))
    np.testing.assert_array_equal(translated["x"], np.array([11.0, 12.0, 13.0]))


def test_scale_and_translate_scalar_inputs():
    input_dict = {"x": 10, "y": 20}

    scaled, _, _ = Scale({"x": 1.5})(input_dict, {}, {})
    assert scaled == {"x": 15.0, "y": 20}
    assert input_dict == {"x": 10, "y": 20}

    translated, _, _ = Translate({"x": -1.0})(input_dict, {}, {})
    assert translated == {"x": 9.0, "y": 20}
    assert input_dict == {"x": 10, "y": 20}


def test_squeeze_data_4d_3d_and_invalid_ndim():
    squeeze = SqueezeData()
    inp4 = {"a": np.zeros((2, 3, 4, 5), dtype="float32")}
    lbl4 = {"b": np.ones((2, 3, 4, 5), dtype="float32")}
    out_inp, out_lbl, _ = squeeze(inp4, lbl4, {})
    assert out_inp["a"].shape == (6, 4, 5)
    assert out_lbl["b"].shape == (6, 4, 5)

    inp3 = {"a": np.zeros((6, 4, 5), dtype="float32")}
    lbl3 = {"b": np.ones((6, 4, 5), dtype="float32")}
    out_inp3, out_lbl3, _ = squeeze(inp3, lbl3, {})
    assert out_inp3["a"].shape == (6, 4, 5)
    assert out_lbl3["b"].shape == (6, 4, 5)

    with pytest.raises(ValueError, match="ndim=3"):
        squeeze({"a": np.zeros((4, 5), dtype="float32")}, lbl3, {})


def test_build_batch_transforms_zero_one_and_two():
    def add_one(data_list):
        return [
            ({k: v + 1 for k, v in inp.items()}, lbl, w) for inp, lbl, w in data_list
        ]

    def times_two(data_list):
        return [
            ({k: v * 2 for k, v in inp.items()}, lbl, w) for inp, lbl, w in data_list
        ]

    raw_batch = [
        ({"x": np.array([1.0])}, {"y": np.array([2.0])}, {}),
        ({"x": np.array([3.0])}, {"y": np.array([4.0])}, {}),
    ]

    # 0 transforms
    fn0 = batch_transform.build_batch_transforms([], None)
    inp0, lbl0, _ = fn0(raw_batch)
    np.testing.assert_array_equal(inp0["x"], np.array([[1.0], [3.0]]))
    np.testing.assert_array_equal(lbl0["y"], np.array([[2.0], [4.0]]))

    # 1 transform
    fn1 = batch_transform.build_batch_transforms(
        [{"FunctionalBatchTransform": {"transform_func": add_one}}], None
    )
    inp1, _, _ = fn1(raw_batch)
    np.testing.assert_array_equal(inp1["x"], np.array([[2.0], [4.0]]))

    # 2 transforms
    fn2 = batch_transform.build_batch_transforms(
        [
            {"FunctionalBatchTransform": {"transform_func": add_one}},
            {"FunctionalBatchTransform": {"transform_func": times_two}},
        ],
        None,
    )
    inp2, _, _ = fn2(raw_batch)
    np.testing.assert_array_equal(inp2["x"], np.array([[4.0], [8.0]]))


def test_crop_data_slices_apply_keys_and_validates_args():
    raw_in = np.arange(2 * 5 * 6, dtype=np.float32).reshape(2, 5, 6)
    raw_lbl = raw_in + 100.0
    raw_w = np.ones((2, 5, 6), dtype=np.float32)

    crop_both = CropData(xmin=(1, 2), xmax=(4, 5))
    out_in, out_lbl, out_w = crop_both(
        {"x": raw_in.copy()}, {"y": raw_lbl.copy()}, {"y": raw_w.copy()}
    )
    assert out_in["x"].shape == (2, 3, 3)
    assert out_lbl["y"].shape == (2, 3, 3)
    assert out_w["y"].shape == (2, 5, 6)
    np.testing.assert_allclose(out_in["x"], raw_in[:, 1:4, 2:5], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(out_lbl["y"], raw_lbl[:, 1:4, 2:5], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(out_w["y"], raw_w, rtol=0.0, atol=0.0)

    crop_in_only = CropData(xmin=(0, 1), xmax=(2, 4), apply_keys=("input",))
    out_in2, out_lbl2, _ = crop_in_only({"x": raw_in.copy()}, {"y": raw_lbl.copy()}, {})
    np.testing.assert_allclose(out_in2["x"], raw_in[:, 0:2, 1:4], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(out_lbl2["y"], raw_lbl, rtol=0.0, atol=0.0)

    for bad_keys in ((), ("weight",), ("input", "weight")):
        with pytest.raises(ValueError, match="apply_keys"):
            CropData(xmin=(0, 0), xmax=(2, 2), apply_keys=bad_keys)


def test_log1p_scales_apply_keys_and_validates_args():
    raw_in = np.array([0.0, 2.0, 6.0], dtype=np.float64)
    raw_lbl = np.array([4.0, 8.0, 12.0], dtype=np.float64)
    raw_w = np.array([1.0, 2.0, 3.0], dtype=np.float64)

    log1p_both = Log1p(scale=2.0)
    out_in, out_lbl, out_w = log1p_both(
        {"x": raw_in.copy()}, {"y": raw_lbl.copy()}, {"y": raw_w.copy()}
    )
    np.testing.assert_allclose(out_in["x"], np.log1p(raw_in / 2.0), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(
        out_lbl["y"], np.log1p(raw_lbl / 2.0), rtol=0.0, atol=0.0
    )
    np.testing.assert_allclose(out_w["y"], raw_w, rtol=0.0, atol=0.0)

    log1p_lbl_only = Log1p(scale=2.0, apply_keys=("label",))
    out_in2, out_lbl2, _ = log1p_lbl_only(
        {"x": raw_in.copy()}, {"y": raw_lbl.copy()}, {}
    )
    np.testing.assert_allclose(out_in2["x"], raw_in, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(
        out_lbl2["y"], np.log1p(raw_lbl / 2.0), rtol=0.0, atol=0.0
    )

    for bad_keys in ((), ("weight",)):
        with pytest.raises(ValueError, match="apply_keys"):
            Log1p(scale=1.0, apply_keys=bad_keys)


def test_functional_transform_copies_dicts_and_handles_none_weight():
    def _transform_fn(data_dict, label_dict, weight_dict):
        assert isinstance(weight_dict, dict)
        data_dict["x"] = data_dict["x"] * 2.0
        label_dict["y"] = label_dict["y"] + 1.0
        weight_dict["added"] = np.array([0.5])
        return data_dict, label_dict, weight_dict

    ft = FunctionalTransform(_transform_fn)
    in_dict = {"x": np.array([1.0, 3.0])}
    lbl_dict = {"y": np.array([2.0, 4.0])}

    out_in, out_lbl, out_w = ft(in_dict, lbl_dict, None)
    np.testing.assert_allclose(out_in["x"], np.array([2.0, 6.0]), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(out_lbl["y"], np.array([3.0, 5.0]), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(out_w["added"], np.array([0.5]), rtol=0.0, atol=0.0)
    # Top-level caller dicts remain untouched.
    np.testing.assert_allclose(in_dict["x"], np.array([1.0, 3.0]), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(lbl_dict["y"], np.array([2.0, 4.0]), rtol=0.0, atol=0.0)


def test_build_transforms_empty_and_chained():
    raw_in = {"x": np.array([1.0, 2.0])}
    raw_lbl = {"y": np.array([3.0, 4.0])}
    raw_w = {"y": np.array([1.0, 1.0])}

    empty_tf = transform.build_transforms([])
    out0_in, out0_lbl, out0_w = empty_tf(raw_in, raw_lbl, raw_w)
    assert out0_in is raw_in
    assert out0_lbl is raw_lbl
    assert out0_w is raw_w

    cfg = [
        {"Translate": {"offset": {"x": 1.0}}},
        {"Scale": {"scale": {"x": 2.0}}},
    ]
    cfg_snapshot = [
        {"Translate": {"offset": {"x": 1.0}}},
        {"Scale": {"scale": {"x": 2.0}}},
    ]
    chained_tf = transform.build_transforms(cfg)
    assert cfg == cfg_snapshot
    out_in, out_lbl, out_w = chained_tf(raw_in, raw_lbl, raw_w)
    np.testing.assert_allclose(out_in["x"], np.array([4.0, 6.0]), rtol=0.0, atol=0.0)
    assert out_lbl is raw_lbl
    assert out_w is raw_w


if __name__ == "__main__":
    pytest.main()
