"""Load the package test DB-API fake without colliding with this tests package."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_PATH = Path(__file__).parents[2] / "tests" / "fakes.py"
_SPEC = importlib.util.spec_from_file_location("dmdb_package_test_fakes", _PATH)
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError(f"Unable to load DMDB test fakes from {_PATH}")
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)

FakeConnectionFactory = _MODULE.FakeConnectionFactory
FakeDatabase = _MODULE.FakeDatabase

__all__ = ["FakeConnectionFactory", "FakeDatabase"]
