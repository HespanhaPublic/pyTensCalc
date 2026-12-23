"""The examples with semidefinite constraints (``examples/semidefinite``), at small sizes, on the
python and C backends: each example checks its solution against an independent one (a closed form,
SciPy, brute force or a specialized algorithm) and returns the errors, which are bounded here.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

import pytenscalc as tc

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples" / "semidefinite"))
import covariance_steering
import hinf_norm
import information_trajectory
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


# the examples with one matrix inequality per time step (the structure of MPC) also on c-blocks
STAGE_BACKENDS = BACKENDS + [
    pytest.param(
        "c-blocks",
        marks=pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler"),
    ),
]


@pytest.mark.parametrize("backend", STAGE_BACKENDS)
def test_covariance_steering(backend):
    summary = covariance_steering.example(6, backend)
    assert summary["relative error of the cost (LQR)"] < 1e-5
    assert summary["error of the closed-loop covariances"] < 1e-5
    # K = U S^-1: the small eigenvalues of S (about 0.01) amplify the errors of U
    assert summary["error of the gains (LQR)"] < 1e-2


@pytest.mark.parametrize("backend", STAGE_BACKENDS)
def test_covariance_steering_bound(backend):
    summary = covariance_steering.example(10, backend, bound=True)
    assert summary["steps where the LQR exceeds the bound"] > 0
    assert summary["largest eigenvalue of S(k+1) - smax(k) I"] < 1e-6
    assert summary["error of the closed-loop covariances"] < 1e-5
    if "relative error of the cost (cvxpy)" in summary:
        assert summary["relative error of the cost (cvxpy)"] < 1e-5


@pytest.mark.parametrize("backend", STAGE_BACKENDS)
def test_information_trajectory(backend):
    summary = information_trajectory.example(20, backend)
    assert summary["smallest margin of the thresholds"] > -1e-8
    assert summary["largest turn rate / omega_max"] <= 1 + 1e-8
    assert summary["error of the trajectory (m)"] < 1e-3
    assert summary["relative error of the information"] < 1e-6


AFFINE_CASES = [
    (largest_eigenvalue, 8, "error of the eigenvalue", 1e-5),
    (lyapunov, 5, "error of P", 1e-5),
    (hinf_norm, 4, "relative error of the norm", 1e-5),
    (max_cut, 8, "relative gap to the dual value", 1e-5),
    (nearest_correlation, 6, "error of X", 1e-3),
]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "module, size, error, bound", AFFINE_CASES, ids=[c[0].__name__ for c in AFFINE_CASES]
)
def test_affine_step(backend, module, size, error, bound, monkeypatch):
    # the affine step with matrix inequalities and Mehrotra's whole correction; nearest_correlation needs the
    # fallback of the barrier update when the affine step is short
    monkeypatch.setattr(
        module,
        "OPTIONS",
        tc.OptimizeOptions(verbose_level=0, affine_step=True, weight_correction=False),
    )
    summary = module.example(size, backend)
    assert summary[error] < bound


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "module, size, error, bound", AFFINE_CASES[:2], ids=[c[0].__name__ for c in AFFINE_CASES[:2]]
)
def test_weighted_correction(backend, module, size, error, bound, monkeypatch):
    # Mehrotra's correction weighted by the affine step, with matrix inequalities
    options = tc.OptimizeOptions(verbose_level=0, affine_step=True, weight_correction=True)
    monkeypatch.setattr(module, "OPTIONS", options)
    summary = module.example(size, backend)
    assert summary[error] < bound


@pytest.mark.parametrize("backend", BACKENDS)
def test_affine_step_state_feedback(backend, monkeypatch):
    monkeypatch.setattr(
        state_feedback,
        "OPTIONS",
        tc.OptimizeOptions(verbose_level=0, affine_step=True, weight_correction=False),
    )
    summary = state_feedback.example(4, backend)
    assert summary["largest real part, closed loop"] < 0
    assert summary["largest eigenvalue of the inequality minus t"] < 1e-6


@pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")
def test_affine_step_nan_pivot_same_on_backends(monkeypatch):
    # the full affine step of max_cut makes a trial dual matrix with a zero diagonal, whose LDL
    # pivot is NaN: the smallest inequality is NaN (outside) on every backend, so the paths agree
    monkeypatch.setattr(
        max_cut,
        "OPTIONS",
        tc.OptimizeOptions(verbose_level=0, affine_step=True, weight_correction=False),
    )
    steps = {backend: max_cut.example(8, backend)["Newton steps"] for backend in ("python", "c")}
    assert steps["python"] == steps["c"]


UNCOUPLED_CASES = [
    (lyapunov, 5, "error of P", 1e-5),
    (hinf_norm, 4, "relative error of the norm", 1e-5),
    (max_cut, 8, "relative gap to the dual value", 1e-5),
]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "module, size, error, bound", UNCOUPLED_CASES, ids=[c[0].__name__ for c in UNCOUPLED_CASES]
)
def test_uncoupled_alphas(backend, module, size, error, bound, monkeypatch):
    # same_step=False: the dual matrices take a step of their own, halved until they are
    # positive definite
    options = tc.OptimizeOptions(verbose_level=0, same_step=False)
    monkeypatch.setattr(module, "OPTIONS", options)
    summary = module.example(size, backend)
    assert summary[error] < bound


@pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")
def test_uncoupled_alphas_same_on_backends(monkeypatch):
    # the C loop's search of the dual step is the Python loop's
    options = tc.OptimizeOptions(verbose_level=0, same_step=False)
    monkeypatch.setattr(state_feedback, "OPTIONS", options)
    steps = {b: state_feedback.example(4, b)["Newton steps"] for b in ("python", "c")}
    assert steps["python"] == steps["c"]
