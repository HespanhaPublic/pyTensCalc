"""pytest configuration: make the test helpers importable, and keep the cache of generated solvers
in a temporary folder."""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture(autouse=True, scope="session")
def _solver_cache(tmp_path_factory: pytest.TempPathFactory) -> None:
    """Point the default cache of generated solvers to a folder of this session, so that the tests
    neither fill the project's cache nor reuse its entries."""
    os.environ["PYTENSCALC_CACHE"] = str(tmp_path_factory.mktemp("solver_cache"))
