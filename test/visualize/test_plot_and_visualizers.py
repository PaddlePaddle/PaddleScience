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

import inspect

import matplotlib

matplotlib.use("Agg")

import imageio.v2 as imageio
import numpy as np
import paddle
import pytest
from matplotlib import pyplot as plt

import ppsci
from ppsci.visualize import base
from ppsci.visualize import plot
from ppsci.visualize import radar
from ppsci.visualize import visualizer


@pytest.fixture(autouse=True)
def _cpu():
    with paddle.device.device_guard("cpu"):
        yield


def test_save_plot_from_1d_dict(tmp_path):
    data = {
        "x": np.array([[1.0], [2.0], [3.0], [4.0]]),
        "u": np.array([[4.0], [5.0], [6.0], [4.0]]),
    }
    plot.save_plot_from_1d_dict(str(tmp_path / "1d"), data, ("x",), ("u",))
    assert (tmp_path / "1d_u").exists() or any(tmp_path.iterdir())


@pytest.mark.parametrize(
    "coord_keys",
    [("x", "y"), ("x", "y", "z"), ("t", "x", "y"), ("a", "b", "c", "d")],
)
def test_save_plot_from_1d_dict_rejects_bad_ndim(tmp_path, coord_keys):
    data = {"u": np.zeros((2, 1))}
    with pytest.raises(ValueError, match="ndim of space coord"):
        plot.save_plot_from_1d_dict(str(tmp_path / "bad"), data, coord_keys, ("u",))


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
    vis.save(
        str(tmp_path / "v2dplot"), {"u": np.random.rand(1, 4, 4).astype("float32")}
    )
    assert any(tmp_path.iterdir())


def test_save_plot_from_2d_dict_none_ticks_and_target_second(tmp_path):
    n = 8
    data = {
        "pred_u": np.random.rand(1, n, n).astype("float32"),
        "target_u": np.random.rand(1, n, n).astype("float32") * 2.0,
    }
    out_none = tmp_path / "2d_none.png"
    plot.save_plot_from_2d_dict(
        str(out_none),
        data,
        ("pred_u", "target_u"),
        xticks=None,
        yticks=None,
    )
    assert out_none.is_file()

    out_tuple = tmp_path / "2d_tuple.png"
    plot.save_plot_from_2d_dict(
        str(out_tuple),
        data,
        ("pred_u", "target_u"),
        xticks=(0.0, 0.5, 1.0),
        yticks=(0.0, 0.5, 1.0),
    )
    assert out_tuple.is_file()


def test_visualizer3d_time_list_none(tmp_path):
    input_dict = {
        "x": np.random.rand(4, 1).astype("float32"),
        "y": np.random.rand(4, 1).astype("float32"),
        "z": np.random.rand(4, 1).astype("float32"),
    }
    data_dict = {**input_dict, "u": np.random.rand(4, 1).astype("float32")}
    vis = visualizer.Visualizer3D(
        input_dict,
        {"u": lambda out: out["u"]},
        time_list=None,
    )
    assert vis.num_timestamps == 1
    assert vis.time_list is None
    steady_dir = tmp_path / "steady"
    vis.save(str(steady_dir), data_dict)
    assert (steady_dir / "predict_1.vtu").is_file()

    vis_empty = visualizer.Visualizer3D(
        input_dict,
        {"u": lambda out: out["u"]},
        time_list=(),
    )
    assert vis_empty.num_timestamps == 0
    empty_dir = tmp_path / "empty"
    vis_empty.save(str(empty_dir), data_dict)
    assert not empty_dir.exists()


def test_plot_functions_close_figures_and_preserve_global_state(tmp_path):
    caller_fig = plt.figure()
    prev_xtick = matplotlib.rcParams["xtick.labelsize"]
    prev_ytick = matplotlib.rcParams["ytick.labelsize"]
    try:
        before_fignums = plt.get_fignums()

        data_1d = {
            "x": np.linspace(0.0, 1.0, 8, dtype="float32").reshape(-1, 1),
            "u": np.linspace(1.0, 2.0, 8, dtype="float32").reshape(-1, 1),
        }
        plot.save_plot_from_1d_dict(
            str(tmp_path / "p1d"), data_1d, ("x",), ("u",), num_timestamps=2
        )
        assert plt.get_fignums() == before_fignums

        data_2d = {"u": np.random.rand(1, 8, 8).astype("float32")}
        plot.save_plot_from_2d_dict(str(tmp_path / "p2d"), data_2d, ("u",))
        assert plt.get_fignums() == before_fignums
        assert caller_fig.number in plt.get_fignums()
        assert matplotlib.rcParams["xtick.labelsize"] == prev_xtick
        assert matplotlib.rcParams["ytick.labelsize"] == prev_ytick

        data_3d = {"u": np.linspace(0.0, 1.0, 30, dtype="float32").reshape(10, 3)}
        plot.save_plot_from_3d_dict(
            str(tmp_path / "p3d"), data_3d, ("u",), num_timestamps=2
        )
        assert plt.get_fignums() == before_fignums
    finally:
        plt.close(caller_fig)


def test_save_plot_1d_multi_timestamp_and_many_keys(tmp_path):
    x = (
        np.concatenate([np.linspace(0.0, 1.0, 10), np.linspace(0.0, 1.0, 10)])
        .astype("float32")
        .reshape(-1, 1)
    )
    u = (
        np.concatenate([np.linspace(0.0, 1.0, 10), np.linspace(1.0, 0.0, 10)])
        .astype("float32")
        .reshape(-1, 1)
    )
    stem = tmp_path / "multi1d"
    plot.save_plot_from_1d_dict(
        str(stem), {"x": x, "u": u}, ("x",), ("u",), num_timestamps=2
    )

    assert not (tmp_path / "multi1d.png").exists()
    out0 = tmp_path / "multi1d_0.png"
    out1 = tmp_path / "multi1d_1.png"
    assert out0.is_file() and out0.stat().st_size > 0
    assert out1.is_file() and out1.stat().st_size > 0

    img0 = imageio.imread(out0)
    img1 = imageio.imread(out1)
    assert img0.shape == img1.shape
    assert not np.array_equal(img0, img1)
    # Single-column plot has colored scatter/legend content in the right half,
    # rather than an empty unplotted second subplot column.
    _, w = img0.shape[:2]
    right_rgb = img0[:, w // 2 :, :3]
    assert np.any(
        (right_rgb[:, :, 0] != right_rgb[:, :, 1])
        | (right_rgb[:, :, 1] != right_rgb[:, :, 2])
    )

    # 15 output keys (> len(plot.cnames) == 13) cycle colors without IndexError.
    keys = tuple(f"u{i}" for i in range(15))
    many_data = {"x": np.linspace(0.0, 1.0, 4, dtype="float32").reshape(-1, 1)}
    for i, k in enumerate(keys):
        many_data[k] = np.full((4, 1), float(i), dtype="float32")
    plot.save_plot_from_1d_dict(str(tmp_path / "many1d"), many_data, ("x",), keys)
    assert (tmp_path / "many1d.png").is_file()


def test_save_plot_3d_multi_timestamp(tmp_path):
    t = np.linspace(0.0, 2.0 * np.pi, 20, dtype="float32")
    traj = np.stack([np.cos(t), np.sin(t), t], axis=1)
    stem = tmp_path / "multi3d"
    plot.save_plot_from_3d_dict(str(stem), {"u": traj}, ("u",), num_timestamps=2)

    assert not (tmp_path / "multi3d.png").exists()
    out0 = tmp_path / "multi3d_0.png"
    out1 = tmp_path / "multi3d_1.png"
    assert out0.is_file() and out0.stat().st_size > 0
    assert out1.is_file() and out1.stat().st_size > 0

    img0 = imageio.imread(out0)
    img1 = imageio.imread(out1)
    assert img0.shape == img1.shape
    assert not np.array_equal(img0, img1)
    # Single-column 3D plot occupies the right half rather than leaving a blank second slot.
    _, w = img0.shape[:2]
    assert np.any(img0[:, (w * 6) // 10 :, :3] < 255)


def test_save_plot_dict_mixed_tensor_and_numpy(tmp_path):
    x_np = np.linspace(0.0, 1.0, 4, dtype="float32").reshape(-1, 1)
    u_np = np.linspace(1.0, 2.0, 4, dtype="float32").reshape(-1, 1)
    v_tensor = paddle.to_tensor(
        np.linspace(2.0, 3.0, 4, dtype="float32").reshape(-1, 1)
    )

    plot.save_plot_from_1d_dict(
        str(tmp_path / "mix1d_np_first"),
        {"x": x_np, "u": u_np, "v": v_tensor},
        ("x",),
        ("u", "v"),
    )
    assert (tmp_path / "mix1d_np_first.png").is_file()

    plot.save_plot_from_1d_dict(
        str(tmp_path / "mix1d_tensor_first"),
        {"x": paddle.to_tensor(x_np), "u": v_tensor, "v": u_np},
        ("x",),
        ("u", "v"),
    )
    assert (tmp_path / "mix1d_tensor_first.png").is_file()

    arr2d = np.random.rand(1, 6, 6).astype("float32")
    for idx, keys in enumerate((("u", "v"), ("v", "u"))):
        plot.save_plot_from_2d_dict(
            str(tmp_path / f"mix2d_{idx}"),
            {"u": arr2d, "v": paddle.to_tensor(arr2d)},
            keys,
        )
        assert (tmp_path / f"mix2d_{idx}.png").is_file()

    arr3d = np.linspace(0.0, 1.0, 15, dtype="float32").reshape(5, 3)
    for idx, keys in enumerate((("u", "v"), ("v", "u"))):
        plot.save_plot_from_3d_dict(
            str(tmp_path / f"mix3d_{idx}"),
            {"u": arr3d, "v": paddle.to_tensor(arr3d)},
            keys,
        )
        assert (tmp_path / f"mix3d_{idx}.png").is_file()

    arr_w = np.random.rand(6, 6).astype("float32")
    for idx, keys in enumerate((("pred", "target"), ("target", "pred"))):
        weather_dir = tmp_path / f"mix_weather_{idx}"
        before_fignums = plt.get_fignums()
        plot.save_plot_weather_from_dict(
            str(weather_dir),
            {"pred": arr_w, "target": paddle.to_tensor(arr_w)},
            keys,
            xticks=(0.0, 5.0),
            xticklabels=("0", "5"),
            yticks=(0.0, 5.0),
            yticklabels=("0", "5"),
            vmin=0.0,
            vmax=1.0,
        )
        assert plt.get_fignums() == before_fignums
        assert (weather_dir / "0.png").is_file()
        assert (weather_dir / "result.gif").is_file()


def test_visualizer_abc_and_removed_visualizer2d():
    input_dict = {"x": np.zeros((4, 1), dtype="float32")}
    output_expr = {"u": lambda d: d["u"]}

    with pytest.raises(TypeError):
        base.Visualizer(input_dict, output_expr, 4, 1, "base")

    class IncompleteVisualizer(base.Visualizer):
        pass

    with pytest.raises(TypeError):
        IncompleteVisualizer(input_dict, output_expr, 4, 1, "incomplete")

    assert not hasattr(ppsci.visualize, "Visualizer2D")
    assert not hasattr(visualizer, "Visualizer2D")
    assert issubclass(visualizer.Visualizer2DPlot, base.Visualizer)


def test_visualizer_radar_save_reversed_keys_and_existing_dir(tmp_path):
    input_tensor = paddle.zeros([1, 3, 8, 8, 2], dtype="float32")
    vis = radar.VisualizerRadar(
        {"input": input_tensor},
        {"output": lambda out: out["output"]},
        case_type="large",
        total_length=12,
    )

    out_dir = tmp_path / "radar_existing"
    out_dir.mkdir()
    data_dict = {
        "output": np.full((1, 4, 8, 8, 2), 20.0, dtype="float32"),
        "input": np.full((1, 5, 8, 8, 2), 10.0, dtype="float32"),
    }
    vis.save(str(out_dir), data_dict)

    produced = sorted(p.name for p in out_dir.glob("*.png"))
    assert produced == ["gt1.png", "gt2.png", "gt3.png", "pd10.png", "pd11.png"]
    for name in produced:
        assert (out_dir / name).stat().st_size > 0


def test_colorline3d_and_weather_default_cmap(tmp_path):
    assert inspect.signature(plot._colorline3d).parameters["cmap"].default is None

    before_fignums = plt.get_fignums()
    fig = plt.figure()
    try:
        ax = fig.add_subplot(1, 1, 1, projection="3d")
        t = np.linspace(0.0, 1.0, 5, dtype="float32")
        plot._colorline3d(t, t, t, ax=ax)
    finally:
        plt.close(fig)
    assert plt.get_fignums() == before_fignums

    traj = np.stack([t, t * 2.0, t * 3.0], axis=1)
    plot.save_plot_from_3d_dict(str(tmp_path / "default_3d"), {"u": traj}, ("u",))
    assert (tmp_path / "default_3d.png").is_file()
    assert plt.get_fignums() == before_fignums

    weather_dir = tmp_path / "default_weather"
    grid = np.linspace(0.0, 1.0, 16, dtype="float32").reshape(4, 4)
    plot.save_plot_weather_from_dict(
        str(weather_dir),
        {"pred": grid, "target": grid},
        ("pred", "target"),
        xticks=(0.0, 3.0),
        xticklabels=("0", "3"),
        yticks=(0.0, 3.0),
        yticklabels=("0", "3"),
        vmin=0.0,
        vmax=1.0,
    )
    assert (weather_dir / "0.png").is_file()
    assert (weather_dir / "result.gif").is_file()
    assert plt.get_fignums() == before_fignums


if __name__ == "__main__":
    pytest.main()
