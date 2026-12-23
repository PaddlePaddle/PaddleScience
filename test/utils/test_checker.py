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

"""Tests for `ppsci.utils.checker.is_installed`."""

import sys

import pytest

from ppsci.utils import checker


def test_is_installed_for_stdlib_module():
    assert checker.is_installed("json") is True
    assert checker.is_installed("importlib") is True


def test_is_installed_for_missing_module():
    assert checker.is_installed("ppsci_definitely_missing_module") is False


def test_is_installed_for_submodule_of_missing_package():
    # find_spec raises (not returns None) when the parent is missing; the
    # helper must swallow that and report False
    assert checker.is_installed("ppsci_definitely_missing_module.sub") is False


def test_is_installed_does_not_import():
    """The check must not execute the module as a side effect."""
    module_name = "ppsci_is_installed_probe_module"
    assert module_name not in sys.modules
    spec = checker.is_installed(module_name)
    assert spec is False
    assert module_name not in sys.modules


@pytest.mark.parametrize("name", ["numpy", "paddle"])
def test_is_installed_required_dependencies(name):
    assert checker.is_installed(name) is True


if __name__ == "__main__":
    pytest.main()
