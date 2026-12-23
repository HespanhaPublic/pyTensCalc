"""The package's modules can be imported by name."""

from __future__ import annotations

import importlib
import pkgutil
import types

import pytenscalc as tc


def test_no_module_is_hidden() -> None:
    """No function or class has the name of the module it comes from: ``import package.name as m``
    would give the function, and setting an attribute of ``m`` would do nothing, silently."""
    hidden = []
    for info in pkgutil.walk_packages(tc.__path__, "pytenscalc."):
        if info.name.endswith("__main__"):
            continue
        try:
            importlib.import_module(info.name)
        except ImportError:  # an optional dependency, such as JAX
            continue
        parent, _, name = info.name.rpartition(".")
        if not isinstance(getattr(importlib.import_module(parent), name), types.ModuleType):
            hidden.append(info.name)
    assert hidden == []
