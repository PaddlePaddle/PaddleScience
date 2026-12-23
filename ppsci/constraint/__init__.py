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

from ppsci.constraint.base import Constraint
from ppsci.constraint.boundary_constraint import BoundaryConstraint
from ppsci.constraint.initial_constraint import InitialConstraint
from ppsci.constraint.integral_constraint import IntegralConstraint
from ppsci.constraint.interior_constraint import InteriorConstraint
from ppsci.constraint.periodic_constraint import PeriodicConstraint
from ppsci.constraint.supervised_constraint import SupervisedConstraint

__all__ = [
    "Constraint",
    "BoundaryConstraint",
    "InitialConstraint",
    "IntegralConstraint",
    "InteriorConstraint",
    "PeriodicConstraint",
    "SupervisedConstraint",
]
