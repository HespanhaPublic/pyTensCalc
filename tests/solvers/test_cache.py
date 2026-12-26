"""Cache of generated solvers: hits, misses, its folder, and two C
libraries with the same class name loaded in one process."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pedigrees
import pytest

import pytenscalc as tc
import pytenscalc.solvers.equilibrium_solver as equilibrium_module
import pytenscalc.solvers.minmax_solver as minmax_module
import pytenscalc.solvers.optimize_solver as optimize_module
from pytenscalc.solvers import cache as solver_cache

# the modules (the package's names optimize, minmax and equilibrium are the functions)

BACKENDS = [
    "python",
    "python-sparse",
    pytest.param(
        "c",
        marks=pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler"),
    ),
]
# without the affine step: these tests compare solutions more closely than the solver's tolerances
QUIET = tc.OptimizeOptions(verbose_level=0, affine_step=False)

x = tc.variable("x", 3)
c = tc.variable("c", 3)


def _count_builds(monkeypatch: pytest.MonkeyPatch, module, name: str) -> list[int]:
    """Count the calls of the function that declares a solver's computations."""
    calls: list[int] = []
    original = getattr(module, name)

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(module, name, counted)
    return calls


def _projection(backend: str, cache, bound: float = 0.5, options=QUIET, **kwargs):
    """Projection of c onto the box [-bound, bound]^3."""
    return tc.optimize(
        objective=tc.sum_squares(x - c), variables=[x], constraints=[x <= bound, x >= -bound],
        parameters=[c], outputs={"x": x}, options=options, backend=backend, classname="Projection",
        cache=cache, **kwargs,
    )  # fmt: skip


def _solve(solver_class, c0: np.ndarray) -> np.ndarray:
    solver = solver_class()
    solver.set_c(c0)
    solver.set_x(np.zeros(3))
    assert solver.solve(max_iter=50).success
    return solver.get_outputs()["x"]


C0 = np.array([1.0, -0.2, -3.0])


@pytest.mark.parametrize("backend", BACKENDS)
def test_second_build_is_a_hit(backend, tmp_path, monkeypatch):
    calls = _count_builds(monkeypatch, optimize_module, "declare_ipm")
    first = _projection(backend, tmp_path)
    assert len(calls) == 1
    entry = first.cache_entry
    assert entry is not None and entry.parent == tmp_path
    assert entry.name.startswith("Projection-")
    second = _projection(backend, tmp_path)
    assert len(calls) == 1  # neither generated nor compiled again
    assert second.cache_entry == entry
    assert second.sizes == first.sizes and second.__doc__ == first.__doc__
    np.testing.assert_allclose(_solve(second, C0), [0.5, -0.2, -0.5], atol=1e-6)
    pedigree = json.loads((entry / pedigrees.PEDIGREE_FILE).read_text())
    parameters = pedigree["parameters"]
    assert parameters["classname"] == "Projection" and parameters["backend"] == backend
    assert parameters["variables"][0]["text"] == "x[3]"
    assert parameters["generator"] == "pytenscalc.optimize"
    assert "folder" not in parameters and "cache" not in parameters
    assert parameters["options"]["fields"]["verbose_level"] == 0
    assert [e.folder for e in solver_cache.cache_entries(tmp_path)] == [entry]
    # the default options, given explicitly: the same entry
    explicit = _projection(
        backend, tmp_path, options=tc.OptimizeOptions(verbose_level=0, affine_step=False)
    )
    assert explicit.cache_entry == entry and len(calls) == 1
    # another option, or another backend, is another entry
    _projection(
        backend,
        tmp_path,
        options=tc.OptimizeOptions(verbose_level=0, affine_step=False, affine_exponent=2),
    )
    assert len(calls) == 2 and len(solver_cache.cache_entries(tmp_path)) == 2


@pytest.mark.parametrize("backend", BACKENDS)
def test_same_class_name_other_problem(backend, tmp_path):
    """The same class name with another problem makes another entry; on the C backend, both
    libraries (same file names, same C symbols) are loaded and used in one process."""
    narrow = _projection(backend, tmp_path, bound=0.5)
    wide = _projection(backend, tmp_path, bound=2.0)
    assert narrow.cache_entry != wide.cache_entry
    assert narrow.cache_entry.name.startswith("Projection-")
    assert wide.cache_entry.name.startswith("Projection-")
    for _ in range(2):  # alternate between the two
        np.testing.assert_allclose(_solve(narrow, C0), [0.5, -0.2, -0.5], atol=1e-6)
        np.testing.assert_allclose(_solve(wide, C0), [1.0, -0.2, -2.0], atol=1e-6)


def test_cache_off_and_explicit_folder(tmp_path, monkeypatch):
    calls = _count_builds(monkeypatch, optimize_module, "declare_ipm")
    off = _projection("python", False)
    assert off.cache_entry is None
    _projection("python", False)
    assert len(calls) == 2
    folder = tmp_path / "files"
    explicit = _projection("python", True, folder=folder)
    assert explicit.cache_entry is None and (folder / "Projection.py").exists()
    np.testing.assert_allclose(_solve(explicit, C0), [0.5, -0.2, -0.5], atol=1e-6)


def test_default_folder_from_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTENSCALC_CACHE", str(tmp_path / "env"))
    assert solver_cache.cache_folder(True) == tmp_path / "env"
    assert solver_cache.cache_folder(tmp_path / "other") == tmp_path / "other"
    assert solver_cache.cache_folder(False) is None
    solver_class = _projection("python", True)
    assert solver_class.cache_entry.parent == tmp_path / "env"
    assert solver_cache.clear_cache(True) == 1
    assert solver_cache.cache_entries(True) == []
    monkeypatch.delenv("PYTENSCALC_CACHE")
    # next to the virtual environment
    monkeypatch.setattr(sys, "prefix", str(tmp_path / "project" / ".venv"))
    monkeypatch.setattr(sys, "base_prefix", str(tmp_path / "python"))
    assert solver_cache.cache_folder(True) == (tmp_path / "project" / ".pytenscalc-cache").resolve()
    # without one, in the user's folder for caches
    monkeypatch.setattr(sys, "base_prefix", sys.prefix)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.delenv("LOCALAPPDATA", raising=False)
    for platform, folder in (
        ("darwin", tmp_path / "home" / "Library" / "Caches" / "pytenscalc"),
        ("linux", tmp_path / "home" / ".cache" / "pytenscalc"),
        ("win32", tmp_path / "home" / "AppData" / "Local" / "pytenscalc"),
    ):
        monkeypatch.setattr(sys, "platform", platform)
        assert solver_cache.cache_folder(True) == folder
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    solver_class = _projection("python", True)
    assert solver_class.cache_entry.parent == tmp_path / "xdg" / "pytenscalc"
    assert solver_cache.cache_folder(tmp_path / "given") == tmp_path / "given"


def test_failed_build_leaves_no_entry(tmp_path):
    with pytest.raises(ValueError, match="scalar"):
        tc.optimize(objective=x, variables=[x], cache=tmp_path)
    assert solver_cache.cache_entries(tmp_path) == []
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("backend", BACKENDS)
def test_minmax_and_equilibrium_hits(backend, tmp_path, monkeypatch):
    minmax_calls = _count_builds(monkeypatch, minmax_module, "declare_minmax")
    equilibrium_calls = _count_builds(monkeypatch, equilibrium_module, "declare_equilibrium")
    u = tc.variable("u")
    d = tc.variable("d")
    a = tc.variable("a")
    options = tc.MinmaxOptions(verbose_level=0, regularization="inertia_refinement")
    classes = []
    for _ in range(2):
        solver_class = tc.minmax(
            (u - a) ** 2 - d**2 + u * d, [u], [d], [u >= -2, u <= 2], [d >= -1, d <= 1],
            parameters=[a], outputs={"u": u, "d": d}, options=options, backend=backend,
            cache=tmp_path,
        )  # fmt: skip
        classes.append(solver_class)
    assert len(minmax_calls) == 1
    assert classes[1].inertia_desired == classes[0].inertia_desired
    assert isinstance(classes[1].inertia_desired, tuple)
    values = []
    for solver_class in classes:
        solver = solver_class()
        solver.set_a(1.0)
        solver.set_u(0.1)
        solver.set_d(0.1)
        assert solver.solve(max_iter=30).success
        values.append(solver.get_outputs())
    assert values[1]["u"] == pytest.approx(values[0]["u"], abs=1e-12)

    p = tc.variable("p", 2)
    q = tc.variable("q", 2)
    game = tc.variable("G", 2, 2)
    J = p @ game @ q
    for _ in range(2):
        tc.equilibrium(
            J, -J, [p], [q], [tc.sum(p) == 1, p >= 0], [tc.sum(q) == 1, q >= 0],
            parameters=[game], options=tc.EquilibriumOptions(verbose_level=0), backend=backend,
            cache=tmp_path,
        )  # fmt: skip
    assert len(equilibrium_calls) == 1


@pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler")
def test_compiler_in_the_key(tmp_path, monkeypatch):
    """The C compiler, from the argument or the environment variable CC, is in the key and the
    pedigree; the Python backends ignore it."""
    path = shutil.which("cc")  # the same compiler under another name

    def compiler_of(solver_class) -> object:
        pedigree = json.loads((solver_class.cache_entry / pedigrees.PEDIGREE_FILE).read_text())
        return pedigree["parameters"]["compiler"]

    monkeypatch.delenv("CC", raising=False)
    default = _projection("c", tmp_path)
    assert compiler_of(default) == "cc"
    monkeypatch.setenv("CC", path)
    from_environment = _projection("c", tmp_path)
    assert from_environment.cache_entry != default.cache_entry
    assert compiler_of(from_environment) == path
    np.testing.assert_allclose(_solve(from_environment, C0), [0.5, -0.2, -0.5], atol=1e-6)
    monkeypatch.delenv("CC")
    given = _projection("c", tmp_path, compiler=path)
    assert given.cache_entry == from_environment.cache_entry
    # the Python backends compile nothing: CC does not change their entry
    python = _projection("python", tmp_path)
    monkeypatch.setenv("CC", "no-such-compiler")
    assert _projection("python", tmp_path).cache_entry == python.cache_entry
    assert compiler_of(python) is None


@pytest.mark.parametrize(
    "backend",
    [
        "python",
        *[
            pytest.param(
                b,
                marks=pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler"),
            )
            for b in ("c", "c-blocks")
        ],
    ],
)
def test_code_statistics(backend: str, tmp_path) -> None:
    """The statistics of the code generation are plain data, and a solver loaded from the cache
    has those of the solver generated."""
    options = tc.OptimizeOptions(
        verbose_level=0, rewrite_rules=tuple(tc.codegen.core.rewrites.RULES), rewrite_rounds=2
    )
    generated = _projection(backend, tmp_path, options=options)
    loaded = _projection(backend, tmp_path, options=options)
    statistics = generated.code_statistics
    assert json.loads(json.dumps(statistics)) == statistics
    assert loaded.code_statistics == statistics
    graph = statistics["graph"]
    assert graph["nodes"] == sum(graph["nodes_by_kind"].values())
    assert graph["groups"]["count"] > 0
    assert graph["rewrites"]["rules"] == list(options.rewrite_rules)
    assert set(graph["rewrites"]["by_rule"]) == set(options.rewrite_rules)
    files = statistics["files"]
    assert all(entry["bytes"] > 0 for entry in files.values())
    if backend == "python":
        assert set(files) == {"Projection.py"}
        return
    assert statistics["memory"]["state_bytes"] >= statistics["memory"]["bytes"]
    assert any(name.startswith("Projection-") for name in files)  # the library
    if backend == "c":
        scalar = statistics["scalar"]
        assert scalar["instructions"] == sum(scalar["by_type"].values())
        sparsity = statistics["sparsity"]
        assert sum(sparsity[k] for k in ("zero", "dense", "diagonal", "sparse")) == graph["nodes"]
    else:
        blocks = statistics["blocks"]
        assert blocks["instructions"] == sum(blocks["by_type"].values())


@pytest.mark.parametrize(
    "backend",
    [
        "python",
        *[
            pytest.param(
                b,
                marks=pytest.mark.skipif(shutil.which("cc") is None, reason="needs a C compiler"),
            )
            for b in ("c", "c-blocks")
        ],
    ],
)
@pytest.mark.parametrize("measure", ["measured_memory", "measured_code_size"])
def test_measured_rewrite_objective(backend: str, measure: str, tmp_path) -> None:
    """With a measured ``rewrite_objective``, the code is generated with each estimate, the
    statistics say which one won and with what numbers, the extraction used it, and the solver
    solves."""
    options = tc.OptimizeOptions(
        verbose_level=0,
        rewrite_rules=tuple(tc.codegen.core.rewrites.RULES),
        rewrite_rounds=2,
        rewrite_objective=measure,
    )
    solver = _projection(backend, tmp_path, options=options)
    choice = solver.code_statistics["rewrite_choice"]
    candidates = choice["candidates"]
    assert choice["measure"] == measure
    assert set(candidates) == set(tc.codegen.core.rewrites.OBJECTIVES)
    key = "memory" if measure == "measured_memory" else "source_bytes"
    assert candidates[choice["chosen"]][key] == min(c[key] for c in candidates.values())
    assert solver.code_statistics["graph"]["rewrites"]["objective"] == choice["chosen"]
    np.testing.assert_allclose(_solve(solver, C0), [0.5, -0.2, -0.5], atol=1e-4)
