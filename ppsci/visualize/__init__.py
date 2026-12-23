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

from ppsci.visualize.vtu import save_vtu_to_mesh

from ppsci.visualize.base import Visualizer  # isort:skip
from ppsci.visualize.visualizer import VisualizerScatter1D  # isort:skip
from ppsci.visualize.visualizer import VisualizerScatter3D  # isort:skip
from ppsci.visualize.visualizer import VisualizerVtu  # isort:skip
from ppsci.visualize.visualizer import Visualizer2D  # isort:skip
from ppsci.visualize.visualizer import Visualizer2DPlot  # isort:skip
from ppsci.visualize.visualizer import Visualizer3D  # isort:skip
from ppsci.visualize.visualizer import VisualizerWeather  # isort:skip
from ppsci.visualize.radar import VisualizerRadar  # isort:skip
from ppsci.visualize.vtu import save_vtu_from_dict  # isort:skip
from ppsci.visualize.vtu import save_vtp_from_dict  # isort:skip
from ppsci.visualize.plot import save_plot_from_1d_dict  # isort:skip
from ppsci.visualize.plot import save_plot_from_3d_dict  # isort:skip
from ppsci.visualize.plot import save_plot_weather_from_dict  # isort:skip

__all__ = [
    "Visualizer",
    "VisualizerScatter1D",
    "VisualizerScatter3D",
    "VisualizerVtu",
    "Visualizer2D",
    "Visualizer2DPlot",
    "Visualizer3D",
    "VisualizerWeather",
    "VisualizerRadar",
    "save_vtu_from_dict",
    "save_vtp_from_dict",
    "save_vtu_to_mesh",
    "save_plot_from_1d_dict",
    "save_plot_from_3d_dict",
    "save_plot_weather_from_dict",
]
