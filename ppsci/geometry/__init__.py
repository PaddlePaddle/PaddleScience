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

import copy
from typing import TYPE_CHECKING
from typing import Dict
from typing import Mapping
from typing import Type

from ppsci.geometry.csg import CSGDifference
from ppsci.geometry.csg import CSGIntersection
from ppsci.geometry.csg import CSGUnion
from ppsci.geometry.geometry import Geometry
from ppsci.geometry.geometry_1d import Interval
from ppsci.geometry.geometry_2d import Disk
from ppsci.geometry.geometry_2d import Polygon
from ppsci.geometry.geometry_2d import Rectangle
from ppsci.geometry.geometry_2d import Triangle
from ppsci.geometry.geometry_3d import Cuboid
from ppsci.geometry.geometry_3d import Sphere
from ppsci.geometry.geometry_nd import Hypercube
from ppsci.geometry.geometry_nd import Hypersphere
from ppsci.geometry.mesh import Mesh
from ppsci.geometry.mesh import SDFMesh
from ppsci.geometry.pointcloud import PointCloud
from ppsci.geometry.timedomain import TimeDomain
from ppsci.geometry.timedomain import TimeXGeometry
from ppsci.utils import logger
from ppsci.utils import misc

__all__ = [
    "build_geometry",
    "CSGDifference",
    "CSGIntersection",
    "CSGUnion",
    "Cuboid",
    "Disk",
    "Geometry",
    "Hypercube",
    "Hypersphere",
    "Interval",
    "Mesh",
    "SDFMesh",
    "Polygon",
    "Rectangle",
    "Sphere",
    "TimeDomain",
    "TimeXGeometry",
    "Triangle",
    "PointCloud",
]

_GEOMETRY_REGISTRY: Dict[str, Type[Geometry]] = {
    "Cuboid": Cuboid,
    "Disk": Disk,
    "Hypercube": Hypercube,
    "Hypersphere": Hypersphere,
    "Interval": Interval,
    "Mesh": Mesh,
    "PointCloud": PointCloud,
    "Polygon": Polygon,
    "Rectangle": Rectangle,
    "SDFMesh": SDFMesh,
    "Sphere": Sphere,
    "TimeDomain": TimeDomain,
    "TimeXGeometry": TimeXGeometry,
    "Triangle": Triangle,
}

if TYPE_CHECKING:
    from omegaconf import DictConfig


def _resolve_geometry_cls(cls_name: str) -> Type[Geometry]:
    geom_type = _GEOMETRY_REGISTRY.get(cls_name)
    if geom_type is None:
        raise ValueError(
            f"Unknown geometry class {cls_name!r}. "
            f"Supported classes: {sorted(_GEOMETRY_REGISTRY)}."
        )
    return geom_type


def _to_plain_container(cfg):
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(cfg):
            return OmegaConf.to_container(cfg, resolve=True)
    except ImportError:
        pass
    return copy.deepcopy(cfg)


def build_geometry(cfg: DictConfig):
    """Build geometry(ies)

    Args:
        cfg (DictConfig): Geometry config list or mapping.

    Returns:
        Dict[str, Geometry]: Geometry(ies) in dict.
    """
    if cfg is None:
        return None
    plain_cfg = _to_plain_container(cfg)
    if isinstance(plain_cfg, Mapping):
        if len(plain_cfg) == 0:
            raise ValueError("Geometry config mapping must not be empty.")
        items = [{k: v} for k, v in plain_cfg.items()]
    else:
        items = list(plain_cfg)

    geom_dict = misc.PrettyOrderedDict()
    for _item in items:
        if not isinstance(_item, Mapping) or len(_item) != 1:
            raise ValueError(
                "Each geometry config item must be a single-key mapping, "
                f"got {_item!r}."
            )
        geom_cls = next(iter(_item.keys()))
        geom_cfg = dict(_item[geom_cls])
        geom_name = geom_cfg.pop("name", geom_cls)
        if geom_name in geom_dict:
            raise ValueError(
                f"Duplicate geometry name {geom_name!r} in geometry config."
            )
        if geom_cls == "TimeXGeometry":
            if "TimeDomain" not in geom_cfg:
                raise ValueError(
                    "TimeXGeometry config must contain a 'TimeDomain' entry."
                )
            time_cfg = geom_cfg.pop("TimeDomain")
            if len(geom_cfg) != 1:
                raise ValueError(
                    "TimeXGeometry config must contain exactly one spatial geometry "
                    f"entry besides 'TimeDomain', got {list(geom_cfg.keys())}."
                )
            spatial_cls = next(iter(geom_cfg.keys()))
            geom_dict[geom_name] = TimeXGeometry(
                TimeDomain(**time_cfg),
                _resolve_geometry_cls(spatial_cls)(**geom_cfg[spatial_cls]),
            )
        else:
            geom_dict[geom_name] = _resolve_geometry_cls(geom_cls)(**geom_cfg)

        logger.debug(str(geom_dict[geom_name]))
    return geom_dict
