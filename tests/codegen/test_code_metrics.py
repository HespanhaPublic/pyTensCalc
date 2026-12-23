"""Regression tests on the size and shape of the generated C code.

Small versions of the problems of ``benchmarks/bench_pytenscalc.py`` are generated (not compiled)
and measured: instructions, operands, size of the state, the longest statement, the largest
function and the number of loops. Each metric must not get worse than its baseline in
``code_metrics.json``. After a change that improves a metric on purpose, rewrite the baselines with

    UPDATE_CODE_METRICS=1 uv run python -m pytest tests/codegen/test_code_metrics.py

and commit the new file with the change. Compile and solve times are not tested here (they depend
on the machine's load): run the benchmark script for them.
"""

from __future__ import annotations

import importlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
BASELINES = Path(__file__).with_name("code_metrics.json")
sys.path.insert(0, str(ROOT / "benchmarks"))
bench = importlib.import_module("bench_pytenscalc")
optimize_module = importlib.import_module("pytenscalc.solvers.optimize_solver")
c_backend = importlib.import_module("pytenscalc.codegen.backends.c.c_backend")
c_blocks = importlib.import_module("pytenscalc.codegen.backends.c.c_blocks")

PROBLEMS = {
    "sls_box_40_8": lambda: bench.sls_box(40, 8),
    "l2_50": lambda: bench.l2_smoothing(50),
    "l1l2_50": lambda: bench.l1l2_smoothing(50),
    "mpc_unicycle_20": lambda: bench.mpc_unicycle_problem(20),
}

# the C backends: scalar instructions, and loop nests over blocks (baselines named
# "<problem> c-blocks")
BACKENDS = ("c", "c-blocks")

# metrics where a larger value is better; for the others, smaller is better
LARGER_IS_BETTER = {"loops"}


class _Generated(Exception):
    """Raised instead of compiling, carrying the generated code."""

    def __init__(self, generated: Any) -> None:
        super().__init__("generated")
        self.generated = generated


def _generate(
    name: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, backend: str = "c"
) -> Any:
    """The C code of a benchmark problem, as ``build_c`` would compile it."""

    def capture(code, classname, folder=None, *args, extra_source="", extra_header="", **kwargs):
        generator = c_blocks.generate_c_blocks if kwargs.get("blocks") else c_backend.generate_c
        raise _Generated(generator(code, classname, extra_source, extra_header))

    monkeypatch.setattr(optimize_module, "build_c", capture)
    problem = PROBLEMS[name]()
    with pytest.raises(_Generated) as raised:
        problem.build(backend, tmp_path)
    return raised.value.generated


def _metrics(generated: Any) -> dict[str, int]:
    """Size and shape of the generated code (on ``c-blocks``, ``instructions`` counts the loop
    nests and the scalar statements of the groups, ``operands`` those of their bodies)."""
    source = generated.source
    state = re.search(r"double m\[(\d+)\];", generated.header)
    # the bodies of the group functions (the parts of the groups)
    functions = re.findall(
        r"static void group\d+_\d+\(double \*m\)\n\{\n(.*?)\n\}", source, re.DOTALL
    )
    return {
        "instructions": generated.instruction_count,
        "operands": generated.operand_count,
        "groups": generated.group_count,
        "state_doubles": int(state.group(1)),
        "longest_statement_operands": max(
            (line.count("m[") - 1 for body in functions for line in body.split("\n")),
            default=0,
        ),
        # distinct places per statement, as the splitter counts (``c_max_operands_per_function``):
        # a stage operation names the slot it updates twice, read and written
        "largest_function_operands": max(
            (
                sum(len(set(re.findall(r"m\[[^\]]*\]", line))) for line in body.split("\n"))
                for body in functions
            ),
            default=0,
        ),
        "functions": len(functions),
        "loops": len(re.findall(r"\bfor *\(", "\n".join(functions))),
        "source_bytes": len(source),
    }


def _load_baselines() -> dict[str, dict[str, int]]:
    return json.loads(BASELINES.read_text()) if BASELINES.exists() else {}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", list(PROBLEMS))
def test_code_metrics(name, backend, monkeypatch, tmp_path):
    metrics = _metrics(_generate(name, monkeypatch, tmp_path, backend))
    baselines = _load_baselines()
    if backend != "c":
        name = f"{name} {backend}"
    if os.environ.get("UPDATE_CODE_METRICS"):
        baselines[name] = metrics
        BASELINES.write_text(json.dumps(baselines, indent=2, sort_keys=True) + "\n")
        return
    assert name in baselines, f"no baseline for {name}: run with UPDATE_CODE_METRICS=1"
    worse = {}
    for key, value in metrics.items():
        baseline = baselines[name].get(key)
        if baseline is None:
            continue
        if (value < baseline) if key in LARGER_IS_BETTER else (value > baseline):
            worse[key] = (baseline, value)
    assert not worse, f"metrics worse than the baseline (baseline, now): {worse}"
