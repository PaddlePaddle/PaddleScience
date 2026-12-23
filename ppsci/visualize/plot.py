# Copyright (c) 2023 PaddlePaddle Authors. All Rights Reserved.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import os
from typing import Dict
from typing import Optional
from typing import Tuple
from typing import Union

import imageio
import matplotlib
import numpy as np
import paddle
from matplotlib import pyplot as plt
from matplotlib.legend_handler import HandlerBase
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from ppsci.utils import logger

cnames = [
    "bisque",
    "black",
    "blanchedalmond",
    "blue",
    "blueviolet",
    "brown",
    "burlywood",
    "cadetblue",
    "chartreuse",
    "orangered",
    "orchid",
    "palegoldenrod",
    "palegreen",
]

CMAPS = [
    "Reds",
    "Blues",
    "Greys",
    "Purples",
    "Greens",
    "Oranges",
    "YlOrBr",
    "YlOrRd",
    "OrRd",
    "PuRd",
    "RdPu",
    "BuPu",
    "GnBu",
    "PuBu",
    "YlGnBu",
    "PuBuGn",
    "BuGn",
    "YlGn",
]


def _save_plot_from_1d_array(filename, coord, value, value_keys, num_timestamps=1):
    """Save plot from given 1D data.

    Args:
        filename (str): Filename.
        coord (np.ndarray): Coordinate array.
        value (Dict[str, np.ndarray]): Dict of value array.
        value_keys (Tuple[str, ...]): Value keys.
        num_timestamps (int, optional): Number of timestamps coord/value contains. Defaults to 1.
    """
    if len(os.path.dirname(filename)):
        os.makedirs(os.path.dirname(filename), exist_ok=True)
    len_ts = len(coord) // num_timestamps
    for t in range(num_timestamps):
        fig, a = plt.subplots(len(value_keys), 1, squeeze=False)
        fig.subplots_adjust(hspace=0.8)

        st = t * len_ts
        ed = (t + 1) * len_ts
        coord_t = coord[st:ed]

        for i, key in enumerate(value_keys):
            _value_t: np.ndarray = value[st:ed, i]
            a[i][0].scatter(
                coord_t,
                _value_t,
                color=cnames[i % len(cnames)],
                label=key,
                s=2,
            )
            if num_timestamps > 1:
                a[i][0].set_title(f"{key}(t={t})")
            else:
                a[i][0].set_title(f"{key}")
            a[i][0].grid(color="#c2ccd0", linestyle="--", linewidth=0.5)
            a[i][0].legend()

        if num_timestamps == 1:
            fig.savefig(filename, dpi=300)
        else:
            fig.savefig(f"{filename}_{t}", dpi=300)
        plt.close(fig)

    if num_timestamps == 1:
        logger.message(f"1D result is saved to: {filename}.png")
    else:
        logger.message(
            f"1D result is saved to: {filename}_0.png"
            f" ~ {filename}_{num_timestamps - 1}.png"
        )


def save_plot_from_1d_dict(
    filename, data_dict, coord_keys, value_keys, num_timestamps=1
):
    """Plot dict data as file.

    Args:
        filename (str): Output filename.
        data_dict (Dict[str, Union[np.ndarray, paddle.Tensor]]): Data in dict.
        coord_keys (Tuple[str, ...]): Tuple of coord key. such as ("x",).
        value_keys (Tuple[str, ...]): Tuple of value key. such as ("u", "v").
        num_timestamps (int, optional): Number of timestamp in data_dict. Defaults to 1.

    Examples:
        >>> import ppsci
        >>> import numpy as np
        >>> filename = "path/to/file"
        >>> data_dict = {
        ...     "x": np.array([[1], [2], [3],[4]]),
        ...     "u": np.array([[4], [5], [6],[4]]),
        ... }
        >>> coord_keys = ("x",)
        >>> value_keys = ("u",)
        >>> ppsci.visualize.save_plot_from_1d_dict(filename, data_dict, coord_keys, value_keys) # doctest: +SKIP
    """
    space_ndim = len(coord_keys) - int("t" in coord_keys)
    if space_ndim != 1:
        raise ValueError(f"ndim of space coord ({space_ndim}) should be 1")

    coord = [data_dict[k] for k in coord_keys if k != "t"]
    value = [data_dict[k] for k in value_keys] if value_keys else None

    coord = [x.numpy() if isinstance(x, paddle.Tensor) else x for x in coord]
    coord = np.concatenate(coord, axis=1)

    if value is not None:
        value = [x.numpy() if isinstance(x, paddle.Tensor) else x for x in value]
        value = np.concatenate(value, axis=1)

    _save_plot_from_1d_array(filename, coord, value, value_keys, num_timestamps)


def _save_plot_from_2d_array(
    filename: str,
    visu_data: Tuple[np.ndarray, ...],
    visu_keys: Tuple[str, ...],
    num_timestamps: int = 1,
    stride: int = 1,
    xticks: Optional[Tuple[float, ...]] = None,
    yticks: Optional[Tuple[float, ...]] = None,
):
    """Save plot from given 2D data.

    Args:
        filename (str): Filename.
        visu_data (Tuple[np.ndarray, ...]): Data that requires visualization.
        visu_keys (Tuple[str, ...]): Keys for visualizing data. such as ("u", "v").
        num_timestamps (int, optional): Number of timestamps coord/value contains. Defaults to 1.
        stride (int, optional): The time stride of visualization. Defaults to 1.
        xticks (Optional[Tuple[float, ...]]): Tuple of xtick locations. Defaults to None.
        yticks (Optional[Tuple[float, ...]]): Tuple of ytick locations. Defaults to None.
    """
    if len(os.path.dirname(filename)):
        os.makedirs(os.path.dirname(filename), exist_ok=True)

    fig, ax = plt.subplots(
        len(visu_keys),
        num_timestamps,
        squeeze=False,
        sharey=True,
        figsize=(num_timestamps, len(visu_keys)),
    )
    fig.subplots_adjust(hspace=0.3)
    target_flag = any("target" in key for key in visu_keys)
    c_min, c_max = None, None
    if target_flag:
        for i, data in enumerate(visu_data):
            if "target" in visu_keys[i]:
                c_max = np.amax(data)
                c_min = np.amin(data)
                break
    extent = (
        [min(xticks), max(xticks), min(yticks), max(yticks)]
        if (xticks is not None and yticks is not None)
        else None
    )
    for i, data in enumerate(visu_data):
        if target_flag is False or "target" in visu_keys[i]:
            c_max = np.amax(data)
            c_min = np.amin(data)

        for t_idx in range(num_timestamps):
            t = t_idx * stride
            ax[i, t_idx].imshow(
                data[t, :, :],
                extent=extent,
                cmap="inferno",
                origin="lower",
                vmax=c_max,
                vmin=c_min,
            )
            if xticks is not None:
                ax[i, t_idx].set_xticks(xticks)
            if yticks is not None:
                ax[i, t_idx].set_yticks(yticks)
            ax[i, t_idx].tick_params(axis="both", labelsize=5)

            ax[i, t_idx].set_title(f"t={t}", fontsize=8)
            if t_idx == 0:
                ax[i, 0].set_ylabel(visu_keys[i], fontsize=8)

        p0 = ax[i, -1].get_position().get_points().flatten()
        ax_cbar = fig.add_axes([p0[2] + 0.005, p0[1], 0.0075, p0[3] - p0[1]])
        ticks = np.linspace(0, 1, 5)
        tickLabels = np.linspace(c_min, c_max, 5)
        tickLabels = [f"{t0:02.2f}" for t0 in tickLabels]
        cbar = matplotlib.colorbar.ColorbarBase(
            ax_cbar, cmap=plt.get_cmap("inferno"), orientation="vertical", ticks=ticks
        )
        cbar.set_ticklabels(tickLabels, fontsize=5)
    fig.savefig(f"{filename}", dpi=300)
    plt.close(fig)


def save_plot_from_2d_dict(
    filename: str,
    data_dict: Dict[str, Union[np.ndarray, paddle.Tensor]],
    visu_keys: Tuple[str, ...],
    num_timestamps: int = 1,
    stride: int = 1,
    xticks: Optional[Tuple[float, ...]] = None,
    yticks: Optional[Tuple[float, ...]] = None,
):
    """Plot 2d dict data as file.

    Args:
        filename (str): Output filename.
        data_dict (Dict[str, Union[np.ndarray, paddle.Tensor]]): Data in dict.
        visu_keys (Tuple[str, ...]): Keys for visualizing data. such as ("u", "v").
        num_timestamps (int, optional): Number of timestamp in data_dict. Defaults to 1.
        stride (int, optional): The time stride of visualization. Defaults to 1.
        xticks (Optional[Tuple[float, ...]]): The list of xtick locations. Defaults to None.
        yticks (Optional[Tuple[float, ...]]): The list of ytick locations. Defaults to None.
    """
    visu_data = [data_dict[k] for k in visu_keys]
    visu_data = [x.numpy() if isinstance(x, paddle.Tensor) else x for x in visu_data]
    _save_plot_from_2d_array(
        filename, visu_data, visu_keys, num_timestamps, stride, xticks, yticks
    )


# Interface to LineCollection:
def _colorline3d(x, y, z, t=None, cmap=None, linewidth=1, alpha=1.0, ax=None):
    """
    Plot a colored line with coordinates x and y
    Optionally specify colors in the array z
    Optionally specify a colormap, a norm function and a line width
    https://stackoverflow.com/questions/52884221/how-to-plot-a-matplotlib-line-plot-using-colormap
    """
    # Default colors equally spaced on [0, 1]:
    if t is None:
        t = np.linspace(0.25, 1.0, len(x))
    if cmap is None:
        cmap = plt.get_cmap("viridis")
    if ax is None:
        ax = plt.gca()

    points = np.array([x, y, z]).T.reshape(-1, 1, 3)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)

    colors = np.array([cmap(i) for i in t])
    lc = Line3DCollection(segments, colors=colors, linewidth=linewidth, alpha=alpha)
    ax.add_collection(lc)
    ax.scatter(x, y, z, c=colors, marker="*", alpha=alpha)  # Adding line markers


class HandlerColormap(HandlerBase):
    """Class for creating colormap legend rectangles.

    Args:
        cmap (matplotlib.cm): Matplotlib colormap.
        num_stripes (int, optional): Number of contour levels (strips) in rectangle. Defaults to 8.
    """

    def __init__(self, cmap: matplotlib.cm, num_stripes: int = 8, **kw):
        HandlerBase.__init__(self, **kw)
        self.cmap = cmap
        self.num_stripes = num_stripes

    def create_artists(
        self, legend, orig_handle, xdescent, ydescent, width, height, fontsize, trans
    ):
        stripes = []
        for i in range(self.num_stripes):
            s = Rectangle(
                [xdescent + i * width / self.num_stripes, ydescent],
                width / self.num_stripes,
                height,
                fc=self.cmap((2 * i + 1) / (2 * self.num_stripes)),
                transform=trans,
            )
            stripes.append(s)
        return stripes


def _save_plot_from_3d_array(
    filename: str,
    visu_data: Tuple[np.ndarray, ...],
    visu_keys: Tuple[str, ...],
    num_timestamps: int = 1,
):
    """Save plot from given 3D data.

    Args:
        filename (str): Filename.
        visu_data (Tuple[np.ndarray, ...]): Data that requires visualization.
        visu_keys (Tuple[str, ...]): Keys for visualizing data. such as ("u", "v").
        num_timestamps (int, optional): Number of timestamps coord/value contains. Defaults to 1.
    """
    if len(os.path.dirname(filename)):
        os.makedirs(os.path.dirname(filename), exist_ok=True)

    len_ts = len(visu_data[0]) // num_timestamps
    for t in range(num_timestamps):
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(1, 1, 1, projection="3d")
        st = t * len_ts
        ed = (t + 1) * len_ts
        visu_data_t = [data[st:ed] for data in visu_data]
        cmaps = []
        for i, data in enumerate(visu_data_t):
            cmap = plt.get_cmap(CMAPS[i % len(CMAPS)])
            _colorline3d(data[:, 0], data[:, 1], data[:, 2], cmap=cmap, ax=ax)
            cmaps.append(cmap)
        cmap_handles = [Rectangle((0, 0), 1, 1) for _ in visu_keys]
        handler_map = dict(
            zip(cmap_handles, [HandlerColormap(cm, num_stripes=8) for cm in cmaps])
        )
        # Create custom legend with color map rectangles
        ax.legend(
            handles=cmap_handles,
            labels=visu_keys,
            handler_map=handler_map,
            loc="upper right",
            framealpha=0.95,
        )
        if num_timestamps == 1:
            fig.savefig(filename, dpi=300)
        else:
            fig.savefig(f"{filename}_{t}", dpi=300)
        plt.close(fig)

    if num_timestamps == 1:
        logger.message(f"3D result is saved to: {filename}.png")
    else:
        logger.message(
            f"3D result is saved to: {filename}_0.png"
            f" ~ {filename}_{num_timestamps - 1}.png"
        )


def save_plot_from_3d_dict(
    filename: str,
    data_dict: Dict[str, Union[np.ndarray, paddle.Tensor]],
    visu_keys: Tuple[str, ...],
    num_timestamps: int = 1,
):
    """Plot dict data as file.

    Args:
        filename (str): Output filename.
        data_dict (Dict[str, Union[np.ndarray, paddle.Tensor]]): Data in dict.
        visu_keys (Tuple[str, ...]): Keys for visualizing data. such as ("u", "v").
        num_timestamps (int, optional): Number of timestamp in data_dict. Defaults to 1.

    Examples:
        >>> import numpy as np
        >>> import ppsci

        >>> data_dict = {
        ...     "u": np.array([[[10], [20], [30], [40], [50]]]),
        ...     "v": np.array([[[5], [15], [25], [35], [45]]]),
        ... }

        >>> ppsci.visualize.save_plot_from_3d_dict(
        ...     "path/to/file",
        ...     data_dict,
        ...     ("u", "v"),
        ...     1,
        ... ) # doctest: +SKIP
    """
    visu_data = [data_dict[k] for k in visu_keys]
    visu_data = [x.numpy() if isinstance(x, paddle.Tensor) else x for x in visu_data]

    _save_plot_from_3d_array(filename, visu_data, visu_keys, num_timestamps)


def _save_plot_weather_from_array(
    filename: str,
    pred: np.ndarray,
    target: np.ndarray,
    pred_key: str,
    target_key: str,
    xticks: Tuple[float, ...],
    xticklabels: Tuple[str, ...],
    yticks: Tuple[float, ...],
    yticklabels: Tuple[str, ...],
    vmin: float,
    vmax: float,
    colorbar_label: str = "",
    log_norm: bool = False,
):
    """Plot weather result as file from array data.

    Args:
        filename (str): Output file name.
        pred (np.ndarray): The predict data.
        target (np.ndarray): The target data.
        pred_key (str): The key of predict data.
        target_key (str): The key of target data.
        xticks (Tuple[float, ...]): The list of xtick locations.
        xticklabels (Tuple[str, ...]): The x-axis' tick labels.
        yticks (Tuple[float, ...]): The list of ytick locations.
        yticklabels (Tuple[str, ...]): The y-axis' tick labels.
        vmin (float): Minimum value that the colormap covers.
        vmax (float):  Maximal value that the colormap covers.
        colorbar_label (str, optional): The color-bar label. Defaults to "".
        log_norm (bool, optional): Whether use log norm. Defaults to False.
    """

    def plot_weather(
        ax,
        data,
        title_text,
        xticks,
        xticklabels,
        yticks,
        yticklabels,
        vmin,
        vmax,
        log_norm,
        cmap=None,
    ):
        if cmap is None:
            cmap = plt.get_cmap("turbo", 1000)
        ax.title.set_text(title_text)
        ax.set_yticks(yticks)
        ax.set_yticklabels(yticklabels)
        ax.set_xticks(xticks)
        ax.set_xticklabels(xticklabels)
        if not log_norm:
            map_ = ax.imshow(
                data,
                interpolation="nearest",
                cmap=cmap,
                aspect="auto",
                vmin=vmin,
                vmax=vmax,
            )
        else:
            norm = matplotlib.colors.LogNorm(vmin=vmin, vmax=vmax, clip=True)
            map_ = ax.imshow(
                data, interpolation="nearest", cmap=cmap, aspect="auto", norm=norm
            )
        plt.colorbar(mappable=map_, cax=None, ax=None, shrink=0.5, label=colorbar_label)

    if len(os.path.dirname(filename)):
        os.makedirs(os.path.dirname(filename), exist_ok=True)
    fig = plt.figure(facecolor="w", figsize=(7, 7))
    ax = fig.add_subplot(2, 1, 1)
    plot_weather(
        ax,
        pred,
        pred_key,
        xticks,
        xticklabels,
        yticks,
        yticklabels,
        vmin,
        vmax,
        log_norm,
    )
    bx = fig.add_subplot(2, 1, 2)
    plot_weather(
        bx,
        target,
        target_key,
        xticks,
        xticklabels,
        yticks,
        yticklabels,
        vmin,
        vmax,
        log_norm,
    )
    fig.savefig(filename, dpi=300)
    plt.close(fig)


def save_plot_weather_from_dict(
    foldername: str,
    data_dict: Dict[str, Union[np.ndarray, paddle.Tensor]],
    visu_keys: Tuple[str, ...],
    xticks: Tuple[float, ...],
    xticklabels: Tuple[str, ...],
    yticks: Tuple[float, ...],
    yticklabels: Tuple[str, ...],
    vmin: float,
    vmax: float,
    colorbar_label: str = "",
    log_norm: bool = False,
    num_timestamps: int = 1,
):
    """Plot weather result as file from dict data.

    Args:
        foldername (str): Output folder name.
        data_dict (Dict[str, Union[np.ndarray, paddle.Tensor]]): Data in dict.
        visu_keys (Tuple[str, ...]): Keys for visualizing data. such as ("output_6h", "target_6h").
        xticks (Tuple[float, ...]): The list of xtick locations.
        xticklabels (Tuple[str, ...]): The x-axis' tick labels.
        yticks (Tuple[float, ...]): The list of ytick locations,
        yticklabels (Tuple[str, ...]): The y-axis' tick labels.
        vmin (float): Minimum value that the colormap covers.
        vmax (float): Maximal value that the colormap covers.
        colorbar_label (str, optional): The colorbar label. Defaults to "".
        log_norm (bool, optional): Whether use log norm. Defaults to False.
        num_timestamps (int): Number of timestamp in data_dict. Defaults to 1.
    """
    os.makedirs(foldername, exist_ok=True)

    visu_data = [data_dict[k] for k in visu_keys]
    visu_data = [x.numpy() if isinstance(x, paddle.Tensor) else x for x in visu_data]

    frames = []
    for t in range(num_timestamps):
        pred_key, target_key = visu_keys[2 * t], visu_keys[2 * t + 1]
        pred_data = visu_data[2 * t]
        target_data = visu_data[2 * t + 1]
        filename_t = os.path.join(foldername, f"{t}.png")
        _save_plot_weather_from_array(
            filename_t,
            pred_data,
            target_data,
            pred_key,
            target_key,
            xticks,
            xticklabels,
            yticks,
            yticklabels,
            vmin=vmin,
            vmax=vmax,
            colorbar_label=colorbar_label,
            log_norm=log_norm,
        )
        frames.append(imageio.imread(filename_t))
    filename = os.path.join(foldername, "result.gif")
    imageio.mimsave(
        filename,
        frames,
        "GIF",
        duration=1,
    )
