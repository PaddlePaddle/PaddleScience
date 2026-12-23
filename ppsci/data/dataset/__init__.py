# Copyright (c) 2025 PaddlePaddle Authors. All Rights Reserved.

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
import sys
from typing import TYPE_CHECKING
from typing import Union

from paddle import io

from ppsci.data.dataset.airfoil_dataset import MeshAirfoilDataset
from ppsci.data.dataset.array_dataset import ChipHeatDataset
from ppsci.data.dataset.array_dataset import ContinuousNamedArrayDataset
from ppsci.data.dataset.array_dataset import IterableNamedArrayDataset
from ppsci.data.dataset.array_dataset import NamedArrayDataset
from ppsci.data.dataset.atmospheric_dataset import GridMeshAtmosphericDataset
from ppsci.data.dataset.cgcnn_dataset import CIFData as CGCNNDataset
from ppsci.data.dataset.climatebench_dataset import ClimateBenchDataset
from ppsci.data.dataset.csv_dataset import CSVDataset
from ppsci.data.dataset.csv_dataset import IterableCSVDataset
from ppsci.data.dataset.cylinder_dataset import MeshCylinderDataset
from ppsci.data.dataset.darcyflow_dataset import DarcyFlowDataset
from ppsci.data.dataset.dgmr_dataset import DGMRDataset
from ppsci.data.dataset.drivaernet_dataset import DrivAerNetDataset
from ppsci.data.dataset.drivaernetplusplus_dataset import DrivAerNetPlusPlusDataset
from ppsci.data.dataset.enso_dataset import ENSODataset
from ppsci.data.dataset.era5_dataset import ERA5Dataset
from ppsci.data.dataset.era5_dataset import ERA5SampledDataset
from ppsci.data.dataset.era5climate_dataset import ERA5ClimateDataset
from ppsci.data.dataset.era5meteo_dataset import ERA5MeteoDataset
from ppsci.data.dataset.era5sq_dataset import ERA5SQDataset
from ppsci.data.dataset.ext_moe_enso_dataset import ExtMoEENSODataset
from ppsci.data.dataset.fwi_dataset import FWIDataset
from ppsci.data.dataset.ifm_moe_dataset import IFMMoeDataset
from ppsci.data.dataset.latent_no_dataset import LatentNODataset
from ppsci.data.dataset.latent_no_dataset import LatentNODataset_time
from ppsci.data.dataset.mat_dataset import IterableMatDataset
from ppsci.data.dataset.mat_dataset import MatDataset
from ppsci.data.dataset.moflow_dataset import MOlFLOWDataset
from ppsci.data.dataset.mrms_dataset import MRMSDataset
from ppsci.data.dataset.mrms_dataset import MRMSSampledDataset
from ppsci.data.dataset.npz_dataset import IterableNPZDataset
from ppsci.data.dataset.npz_dataset import NPZDataset
from ppsci.data.dataset.pems_dataset import PEMSDataset
from ppsci.data.dataset.radar_dataset import RadarDataset
from ppsci.data.dataset.sevir_dataset import SEVIRDataset
from ppsci.data.dataset.spherical_swe_dataset import SphericalSWEDataset
from ppsci.data.dataset.stafnet_dataset import STAFNetDataset
from ppsci.data.dataset.synthemol_dataset import MoleculeDatasetIter
from ppsci.data.dataset.tmtdataset import TMTDataset
from ppsci.data.dataset.trphysx_dataset import CylinderDataset
from ppsci.data.dataset.trphysx_dataset import LorenzDataset
from ppsci.data.dataset.trphysx_dataset import RosslerDataset
from ppsci.data.dataset.vtu_dataset import VtuDataset
from ppsci.data.process import transform
from ppsci.utils import logger

if TYPE_CHECKING:
    from omegaconf import DictConfig

__all__ = [
    "IterableNamedArrayDataset",
    "NamedArrayDataset",
    "ContinuousNamedArrayDataset",
    "ChipHeatDataset",
    "CSVDataset",
    "IterableCSVDataset",
    "ERA5Dataset",
    "ERA5SampledDataset",
    "GridMeshAtmosphericDataset",
    "IterableMatDataset",
    "MatDataset",
    "MRMSDataset",
    "MRMSSampledDataset",
    "IterableNPZDataset",
    "NPZDataset",
    "PEMSDataset",
    "CylinderDataset",
    "LorenzDataset",
    "RadarDataset",
    "RosslerDataset",
    "VtuDataset",
    "DGMRDataset",
    "MeshAirfoilDataset",
    "MeshCylinderDataset",
    "DarcyFlowDataset",
    "SphericalSWEDataset",
    "ENSODataset",
    "ExtMoEENSODataset",
    "SEVIRDataset",
    "MOlFLOWDataset",
    "build_dataset",
    "CGCNNDataset",
    "FWIDataset",
    "DrivAerNetDataset",
    "DrivAerNetPlusPlusDataset",
    "IFMMoeDataset",
    "STAFNetDataset",
    "TMTDataset",
    "register_to_dataset",
    "ERA5MeteoDataset",
    "ERA5ClimateDataset",
    "LatentNODataset",
    "LatentNODataset_time",
    "MoleculeDatasetIter",
    "ERA5SQDataset",
    "ClimateBenchDataset",
]


def build_dataset(cfg: Union[DictConfig, io.Dataset]) -> io.Dataset:
    """Build dataset

    Args:
        cfg (Union[DictConfig, io.Dataset]): Dataset config or dataset.

    Returns:
        Dict[str, io.Dataset]: dataset.
    """
    # If cfg is already a Dataset instance, return it directly
    if isinstance(cfg, io.Dataset):
        return cfg

    cfg = copy.deepcopy(cfg)

    dataset_cls = cfg.pop("name")
    if "transforms" in cfg:
        cfg["transforms"] = transform.build_transforms(cfg.pop("transforms"))

    try:
        dataset = eval(dataset_cls)(**cfg)
    except NameError:
        import textwrap

        logger.error(
            f"name {dataset_cls} is not defined, maybe you should register your dataset class first as below:\n"
            + textwrap.indent(
                "\n"
                "import paddle\n"
                "from ppsci.data import register_to_dataset\n"
                "\n"
                "@register_to_dataset\n"
                "class MyDataset(paddle.io.Dataset):\n"
                "    pass\n"
                "\n",
                prefix=" " * 4,
            )
        )
        raise

    logger.debug(str(dataset))

    return dataset


def register_to_dataset(cls: type):
    from ppsci.utils.registry import register_cls_to_module

    if not issubclass(cls, io.Dataset):
        logger.warning(
            f"The registered class '{cls.__name__}' should be inherited from `paddle.io.Dataset`"
        )
    return register_cls_to_module(sys.modules[__name__], cls)
