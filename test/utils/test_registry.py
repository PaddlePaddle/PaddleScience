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

"""Tests for `register_cls_to_module`."""

import types

from ppsci.utils import registry


def _module(with_all=True):
    module = types.ModuleType("fake_module")
    if with_all:
        module.__all__ = []
    return module


def test_register_adds_class_and_updates_all():
    module = _module()

    class Foo:
        pass

    returned = registry.register_cls_to_module(module, Foo)
    assert returned is Foo
    assert getattr(module, "Foo") is Foo
    assert "Foo" in module.__all__


def test_register_without_all_attribute():
    module = _module(with_all=False)

    class Bar:
        pass

    registry.register_cls_to_module(module, Bar)
    assert getattr(module, "Bar") is Bar


def test_register_overrides_existing_class(caplog):
    module = _module()

    class Baz:
        pass

    setattr(module, "Baz", "old")
    registry.register_cls_to_module(module, Baz)
    assert getattr(module, "Baz") is Baz


def test_register_does_not_duplicate_all_entry():
    module = _module()

    class Qux:
        pass

    registry.register_cls_to_module(module, Qux)
    registry.register_cls_to_module(module, Qux)
    assert module.__all__.count("Qux") == 1


if __name__ == "__main__":
    import pytest

    pytest.main()
