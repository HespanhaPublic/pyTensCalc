"""The examples with semidefinite constraints (``examples/semidefinite``), at small sizes, on the
python and C backends: each example checks its solution against an independent one (a closed form,
SciPy, brute force or a specialized algorithm) and returns the errors, which are bounded here.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "semidefinite"))
import hinf_norm
import largest_eigenvalue
import lyapunov
import max_cut
import min_volume_ellipsoid
import nearest_correlation
import state_feedback

BACKENDS = [
    "python",
    pytest.param(
        "c",
        marks=pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler"),
    ),
]


@pytest.mark.parametrize("backend", BACKENDS)
def test_largest_eigenvalue(backend):
    summary = largest_eigenvalue.example(8, backend)
    assert summary["error of the eigenvalue"] < 1e-5
    assert summary["error of the dual matrix"] < 1e-4


@pytest.mark.parametrize("backend", BACKENDS)
def test_lyapunov(backend):
    summary = lyapunov.example(5, backend)
    assert summary["error of P"] < 1e-5


@pytest.mark.parametrize("backend", BACKENDS)
def test_hinf_norm(backend):
    summary = hinf_norm.example(4, backend)
    assert summary["relative error of the norm"] < 1e-5


@pytest.mark.parametrize("backend", BACKENDS)
def test_state_feedback(backend):
    summary = state_feedback.example(4, backend)
    assert summary["largest real part, open loop"] > 0
    assert summary["largest real part, closed loop"] < 0
    assert summary["largest eigenvalue of the inequality minus t"] < 1e-6


@pytest.mark.parametrize("backend", BACKENDS)
def test_max_cut(backend):
    summary = max_cut.example(8, backend)
    assert summary["relative gap to the dual value"] < 1e-5
    assert summary["smallest eigenvalue of the dual matrix"] > -1e-6
    assert 0.878 <= summary["largest cut / bound"] <= 1 + 1e-6


@pytest.mark.parametrize("backend", BACKENDS)
def test_nearest_correlation(backend):
    summary = nearest_correlation.example(6, backend)
    assert summary["smallest eigenvalue of G"] < 0
    assert summary["error of X"] < 1e-3


@pytest.mark.parametrize("backend", BACKENDS)
def test_min_volume_ellipsoid(backend):
    summary = min_volume_ellipsoid.example(20, backend)
    assert summary["relative error of E"] < 1e-3
    assert summary["error of the center"] < 1e-3
