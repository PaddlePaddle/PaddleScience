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

"""Coverage for the file readers and weight initializers."""

from typing import Dict
from typing import Tuple
from typing import get_type_hints

import numpy as np
import paddle
import pytest

from ppsci.utils import initializer
from ppsci.utils import reader


@pytest.fixture(autouse=True)
def _cpu():
    with paddle.device.device_guard("cpu"):
        paddle.seed(0)
        yield


# --------------------------------------------------------------------------- #
# readers
# --------------------------------------------------------------------------- #
def test_load_csv_file(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("x,y,tag\n1.0,2,3\n4.0,5,6\n")
    data = reader.load_csv_file(str(path), ("x", "y", "tag"))
    assert set(data) == {"x", "y", "tag"}
    assert data["x"].shape == (2, 1)
    # every string column is parsed as float and cast to the default dtype
    assert data["x"].dtype == paddle.get_default_dtype()
    assert data["tag"].dtype == paddle.get_default_dtype()


def test_load_csv_file_with_alias_and_delimiter(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("a;b\n1.0;2.0\n")
    data = reader.load_csv_file(str(path), ("x",), alias_dict={"x": "a"}, delimiter=";")
    np.testing.assert_allclose(data["x"], [[1.0]])


def test_load_csv_file_missing_key(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("x\n1.0\n")
    with pytest.raises(KeyError, match="do not exist"):
        reader.load_csv_file(str(path), ("missing",))


def test_load_csv_file_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        reader.load_csv_file(str(tmp_path / "nope.csv"), ("x",))


def test_load_npz_file(tmp_path):
    path = tmp_path / "data.npz"
    np.savez(path, x=np.arange(4.0).reshape(-1, 1), tag=np.arange(4))
    data = reader.load_npz_file(str(path), ("x", "tag"))
    np.testing.assert_allclose(data["x"].ravel(), np.arange(4.0))
    assert data["x"].dtype == paddle.get_default_dtype()


def test_load_npz_file_with_alias(tmp_path):
    path = tmp_path / "data.npz"
    np.savez(path, original=np.arange(3.0))
    data = reader.load_npz_file(str(path), ("x",), alias_dict={"x": "original"})
    assert data["x"].shape[0] == 3


def test_load_npz_file_missing_key(tmp_path):
    path = tmp_path / "data.npz"
    np.savez(path, x=np.arange(3.0))
    with pytest.raises(KeyError, match="do not exist"):
        reader.load_npz_file(str(path), ("missing",))


def test_load_mat_file(tmp_path):
    scipy_io = pytest.importorskip("scipy.io")
    path = tmp_path / "data.mat"
    scipy_io.savemat(str(path), {"x": np.arange(5.0).reshape(-1, 1)})
    data = reader.load_mat_file(str(path), ("x",))
    np.testing.assert_allclose(data["x"].ravel(), np.arange(5.0))


def test_load_mat_file_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        reader.load_mat_file(str(tmp_path / "nope.mat"), ("x",))


def test_load_vtk_file_return_type_hint():
    hints = get_type_hints(reader.load_vtk_file)
    assert hints["return"] == Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]


def _write_pickle_dat(path):
    import pickle

    payload = {
        "x": np.arange(4.0).reshape(-1, 1),
        "y": np.arange(4).reshape(-1, 1),  # int stays int
    }
    with open(path, "wb") as f:
        pickle.dump(payload, f)


def test_load_dat_file(tmp_path):
    path = tmp_path / "data.dat"
    _write_pickle_dat(path)

    data = reader.load_dat_file(str(path), ("x", "y"))
    np.testing.assert_allclose(data["x"].ravel(), np.arange(4.0))
    # float columns are cast, int columns are left as-is
    assert data["x"].dtype == paddle.get_default_dtype()
    assert np.issubdtype(data["y"].dtype, np.integer)

    # keys=None reads every column
    all_data = reader.load_dat_file(str(path))
    assert set(all_data) == {"x", "y"}


def test_load_dat_file_missing_key(tmp_path):
    path = tmp_path / "data.dat"
    _write_pickle_dat(path)
    with pytest.raises(KeyError, match="do not exist"):
        reader.load_dat_file(str(path), ("missing",))


# --------------------------------------------------------------------------- #
# initializers
# --------------------------------------------------------------------------- #
def test_uniform_nested():
    t = paddle.zeros([8, 4])
    out = initializer.uniform_(t, -0.5, 0.5)
    assert out is t
    assert float(t.min()) >= -0.5 and float(t.max()) <= 0.5


def test_normal_nested():
    t = paddle.zeros([32, 8])
    initializer.normal_(t, mean=0.0, std=0.1)
    assert abs(float(t.mean())) < 0.05


def test_trunc_normal():
    t = paddle.zeros([32, 8])
    initializer.trunc_normal_(t, mean=0.0, std=1.0, a=-2.0, b=2.0)
    assert float(t.min()) >= -2.0 - 1e-6
    assert float(t.max()) <= 2.0 + 1e-6


def test_constant_ones_zeros():
    t = paddle.zeros([3, 3])
    assert float(initializer.constant_(t, 5.0).sum()) == pytest.approx(45.0)
    assert float(initializer.ones_(paddle.zeros([2, 2])).sum()) == pytest.approx(4.0)
    assert float(initializer.zeros_(paddle.ones([2, 2])).sum()) == pytest.approx(0.0)


@pytest.mark.parametrize("reverse", [False, True])
def test_xavier_uniform_and_normal(reverse):
    t = paddle.zeros([16, 8])
    initializer.xavier_uniform_(t, reverse=reverse)
    assert np.isfinite(t.numpy()).all()

    t2 = paddle.zeros([16, 8])
    initializer.xavier_normal_(t2, reverse=reverse)
    assert np.isfinite(t2.numpy()).all()


@pytest.mark.parametrize("mode", ["fan_in", "fan_out"])
def test_calculate_correct_fan(mode):
    t = paddle.zeros([10, 6])
    fan = initializer._calculate_correct_fan(t, mode)
    assert fan > 0


def test_calculate_correct_fan_invalid_mode():
    t = paddle.zeros([10, 6])
    with pytest.raises(ValueError, match="Mode bad not supported"):
        initializer._calculate_correct_fan(t, "bad")


@pytest.mark.parametrize("nonlinearity", ["relu", "tanh", "sigmoid", "linear"])
def test_calculate_gain(nonlinearity):
    gain = initializer._calculate_gain(nonlinearity)
    assert gain > 0


def test_calculate_gain_unknown_raises():
    with pytest.raises(ValueError, match="Unsupported nonlinearity"):
        initializer._calculate_gain("not_a_real_activation")


def test_calculate_fan_in_and_fan_out():
    t = paddle.zeros([10, 6])
    fan_in, fan_out = initializer._calculate_fan_in_and_fan_out(t)
    assert fan_in > 0 and fan_out > 0
    # reverse swaps them
    fan_in_r, fan_out_r = initializer._calculate_fan_in_and_fan_out(t, reverse=True)
    assert fan_in_r == fan_out and fan_out_r == fan_in


def test_glorot_normal_variance():
    fin, fout = 512, 512
    t = paddle.empty([fin, fout], dtype="float32")
    initializer.glorot_normal_(t)
    expected_var = 2.0 / (fin + fout)
    actual_var = float(paddle.var(t))
    assert actual_var == pytest.approx(expected_var, rel=0.05)


@pytest.mark.parametrize("dtype", ["float32", "float64", "float16", "bfloat16"])
def test_normal_initializers_preserve_dtype(dtype):
    with paddle.device.device_guard("cpu"):
        for fn in (
            lambda tensor: initializer.normal_(tensor, mean=0.5, std=0.2),
            initializer.xavier_normal_,
            initializer.kaiming_normal_,
        ):
            t = paddle.zeros([16, 8], dtype=dtype)
            expected_dtype = t.dtype
            out = fn(t)
            assert out is t
            assert t.dtype == expected_dtype
            assert bool(paddle.isfinite(t).all())
            assert bool((t.astype("float32") != 0.0).any())


@pytest.mark.skipif(
    not (
        paddle.device.is_compiled_with_cuda() and paddle.device.cuda.device_count() > 0
    ),
    reason="CUDA device required",
)
@pytest.mark.parametrize("dtype", ["float32", "float64", "float16", "bfloat16"])
def test_normal_initializers_preserve_dtype_gpu(dtype):
    with paddle.device.device_guard("gpu:0"):
        for fn in (
            lambda tensor: initializer.normal_(tensor, mean=0.5, std=0.2),
            initializer.xavier_normal_,
            initializer.kaiming_normal_,
        ):
            t = paddle.zeros([16, 8], dtype=dtype)
            expected_dtype = t.dtype
            out = fn(t)
            assert out is t
            assert t.dtype == expected_dtype
            assert bool(paddle.isfinite(t).all())
            assert bool((t.astype("float32") != 0.0).any())


if __name__ == "__main__":
    pytest.main()
