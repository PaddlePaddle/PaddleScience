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

"""Smoke tests for the plotting helpers and visualizer classes."""

from os import path as osp

import matplotlib

matplotlib.use("Agg")

import numpy as np
import paddle
import pytest

from ppsci.visualize import plot
from ppsci.visualize import visualizer


@pytest.fixture(autouse=True)
def _cpu():
    prev = paddle.device.get_device()
    paddle.device.set_device("cpu")
    yield
    paddle.device.set_device(prev)


def test_save_plot_from_1d_dict(tmp_path):
    data = {
        "x": np.array([[1.0], [2.0], [3.0], [4.0]]),
        "u": np.array([[4.0], [5.0], [6.0], [4.0]]),
    }
    plot.save_plot_from_1d_dict(str(tmp_path / "1d"), data, ("x",), ("u",))
    assert (tmp_path / "1d_u").exists() or any(tmp_path.iterdir())


def test_save_plot_from_1d_dict_rejects_bad_ndim(tmp_path):
    data = {"u": np.zeros((2, 1))}
    with pytest.raises(ValueError, match="ndim of space coord"):
        plot.save_plot_from_1d_dict(
            str(tmp_path / "bad"), data, ("a", "b", "c", "d"), ("u",)
        )


def test_save_plot_from_2d_dict(tmp_path):
    n = 8
    data = {"u": np.random.rand(1, n, n).astype("float32")}
    plot.save_plot_from_2d_dict(
        str(tmp_path / "2d"),
        data,
        ("u",),
        xticks=np.linspace(0.0, 1.0, n),
        yticks=np.linspace(0.0, 1.0, n),
    )
    assert any(tmp_path.iterdir())


def test_save_plot_from_3d_dict(tmp_path):
    data = {"u": np.random.rand(1, 4, 4, 4, 1).astype("float32")}
    plot.save_plot_from_3d_dict(str(tmp_path / "3d"), data, ("u",))
    assert any(tmp_path.iterdir())


def test_scatter1d_visualizer_saves(tmp_path):
    input_dict = {"x": np.random.rand(4, 1).astype("float32")}
    vis = visualizer.VisualizerScatter1D(
        input_dict, ("x",), {"u": lambda out: out["u"]}, prefix="v"
    )
    data = {"x": input_dict["x"], "u": np.random.rand(4, 1).astype("float32")}
    vis.save(str(tmp_path / "v1d"), data)
    assert any(tmp_path.iterdir())


def test_visualizer2d_plot(tmp_path):
    input_dict = {
        "x": np.random.rand(4, 1).astype("float32"),
        "y": np.random.rand(4, 1).astype("float32"),
    }
    vis = visualizer.Visualizer2DPlot(
        input_dict,
        {"u": lambda out: out["u"]},
        num_timestamps=1,
        xticks=np.linspace(0.0, 1.0, 4),
        yticks=np.linspace(0.0, 1.0, 4),
        prefix="v",
    )
    vis.save(str(tmp_path / "v2dplot"), {"u": np.random.rand(1, 4, 4).astype("float32")})
    assert any(tmp_path.iterdir())


if __name__ == "__main__":
    pytest.main()
