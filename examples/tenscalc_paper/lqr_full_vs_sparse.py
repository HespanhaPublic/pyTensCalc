"""The two formulations of the constrained LQR of the TensCalc paper, side by side.

This is the counterpart of the paper's figure "sparsity_full_vs_sparse" (Section 5.1, "Promoting
sparsity"). The full formulation (:mod:`lqr_sparsity`, ``"full"``) eliminates the states: its
Newton matrix is 3 times smaller but dense, with O(N^2) nonzero entries. The sparse one keeps the
states as variables, with O(N) nonzero entries.

For each formulation and each size (default the paper's, ``N = 10, 17, 30, 53, 92, 160``), the
script measures what ``scaling.py`` measures (:func:`scaling.measure`): the Newton matrix and its
factor, the code and the solves. With ``--paper FOLDER``, it also reads the paper's measurements
(``sparsity_full_...`` and ``sparsity_sparse_...``).

Run from the repository root with (the plot needs the dependency group ``examples``)::

    uv run --group examples python examples/tenscalc_paper/lqr_full_vs_sparse.py OUTPUT_FOLDER
        [--sizes 10 17 30 53 92 160] [--repeats 10000] [--seconds 60] [--paper FOLDER]
        [--no-plots]

It writes ``OUTPUT_FOLDER/lqr_full_vs_sparse.json`` (updated after each size, and resumed) and,
unless ``--no-plots``, ``OUTPUT_FOLDER/lqr_full_vs_sparse.png``, and prints a table.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from scaling import PROBLEMS, measure, paper_measurements

PAPER_SIZES = [10, 17, 30, 53, 92, 160]  # the LQR's sizes in the paper (sparsity_*.m)
FORMULATIONS = {"full": "lqr_full", "sparse": "lqr_sparse"}
# quantity -> label, for the table and the plot
QUANTITIES = {
    "matrix_size": "Newton matrix size",
    "matrix_nonzeros": "Newton matrix nonzeros",
    "factor_nonzeros": "factor nonzeros",
    "library_bytes": "object code [bytes]",
    "median_time": "median solve time [s]",
    "mean_iterations": "mean Newton steps",
}


def plot(results: dict, folder: Path) -> None:
    """Each quantity against ``N``, for both formulations, with the paper's."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for axis, (quantity, label) in zip(axes.flat, QUANTITIES.items()):
        for formulation, color in (("full", "C0"), ("sparse", "C1")):
            entry = results["formulations"][formulation]
            for data, style, who in (
                (entry["rows"], "o-", ""),
                (entry.get("paper"), "s--", ", paper"),
            ):
                points = [(r["N"], r[quantity]) for r in data or [] if r.get(quantity) is not None]
                if points:
                    axis.plot(*zip(*points), style, color=color, label=f"{formulation}{who}")
        axis.set_xscale("log")
        if quantity != "mean_iterations":
            axis.set_yscale("log")
        axis.set_xlabel("N")
        axis.set_title(label)
        axis.grid(True, which="both", alpha=0.3)
        axis.legend(fontsize=8)
    figure.suptitle("Constrained LQR: full vs sparse formulation")
    figure.savefig(folder / "lqr_full_vs_sparse.png", dpi=120)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path, help="folder of lqr_full_vs_sparse.json and the plot")
    parser.add_argument("--sizes", nargs="+", type=int, default=PAPER_SIZES)
    parser.add_argument("--repeats", type=int, default=10000, help="most solves per size")
    parser.add_argument("--seconds", type=float, default=60.0, help="time limit of the solves")
    parser.add_argument("--paper", type=Path, help="folder of the paper's .mat files")
    parser.add_argument("--no-plots", action="store_true", help="write no plot")
    arguments = parser.parse_args()

    arguments.output.mkdir(parents=True, exist_ok=True)
    path = arguments.output / "lqr_full_vs_sparse.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    formulations = results.setdefault("formulations", {})
    for formulation, name in FORMULATIONS.items():
        problem = PROBLEMS[name]
        entry = formulations.setdefault(formulation, {"script": problem.script, "rows": []})
        if arguments.paper is not None:
            entry["paper"] = paper_measurements(arguments.paper, problem.script)
        done = {row["N"] for row in entry["rows"]}
        for N in arguments.sizes:
            if N in done:
                continue
            row = measure(problem, N, "c", arguments.repeats, arguments.seconds)
            entry["rows"] = sorted(entry["rows"] + [row], key=lambda r: r["N"])
            print(
                f"{formulation} N = {N}: {row['matrix_nonzeros']} nonzeros, "
                f"{1e6 * row['median_time']:.1f} us, {row['mean_iterations']:.1f} steps, "
                f"{row['failures']} of {row['solves']} failed",
                flush=True,
            )
            path.write_text(json.dumps(results, indent=1))
    if not arguments.no_plots:
        plot(results, arguments.output)

    print(
        f"\n{'N':>5s}"
        + "".join(f"{f + ' ' + q:>28s}" for q in ("median_time",) for f in FORMULATIONS)
    )
    for N in arguments.sizes:
        cells = []
        for formulation in FORMULATIONS:
            entry = formulations[formulation]
            ours = next((r for r in entry["rows"] if r["N"] == N), None)
            paper = next((r for r in entry.get("paper") or [] if r["N"] == N), None)
            text = f"{1e6 * ours['median_time']:.1f} us" if ours else "-"
            if paper:
                text += f" (paper {1e6 * paper['median_time']:.1f})"
            cells.append(f"{text:>28s}")
        print(f"{N:5d}" + "".join(cells))


if __name__ == "__main__":
    main()
