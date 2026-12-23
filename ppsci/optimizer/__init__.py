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

from ppsci.optimizer import lr_scheduler
from ppsci.optimizer.optimizer import LBFGS
from ppsci.optimizer.optimizer import SGD
from ppsci.optimizer.optimizer import SOAP
from ppsci.optimizer.optimizer import Adam
from ppsci.optimizer.optimizer import AdamW
from ppsci.optimizer.optimizer import Momentum
from ppsci.optimizer.optimizer import OptimizerList
from ppsci.optimizer.optimizer import RMSProp

__all__ = [
    "LBFGS",
    "SGD",
    "Adam",
    "AdamW",
    "Momentum",
    "RMSProp",
    "OptimizerList",
    "lr_scheduler",
    "SOAP",
]
