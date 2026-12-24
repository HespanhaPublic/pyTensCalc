"""Regenerate the figures of the examples (``docs/examples/``).

Each example runs with ``--plot`` into a temporary folder; the figures that the pages show are then
shrunk (to at most ``WIDTH`` pixels wide, with a palette of at most 256 colors) and saved in this
folder as ``<example>_<figure>.png``. The plots of the scaling study are made by
``examples/tenscalc_paper/scaling.py OUTPUT_FOLDER`` (hours of solves); give that folder with
``--scaling`` to copy them as well.

Run from the repository root with (minutes; the examples build C solvers)::

    uv run --group examples python docs/examples/figures/make_figures.py [--scaling FOLDER]
        [--only EXAMPLE ...]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
WIDTH = 1000  # pixels: the width of the page's text, at twice the resolution of a screen

# example: (script, its arguments, the figures the pages show)
EXAMPLES: dict[str, tuple[str, list[str], list[str]]] = {
    "sls": ("examples/sls.py", [], ["solutions"]),
    "l1l2estimationCS": ("examples/l1l2estimationCS.py", [], ["estimates"]),
    "portfolio": ("examples/portfolio.py", [], ["frontier"]),
    "mpc_dcmotor": ("examples/mpc_dcmotor.py", [], ["closed_loop"]),
    "mpc_quadcopter": ("examples/mpc_quadcopter.py", [], ["closed_loop_3d", "closed_loop"]),
    "mpc_unicycle": ("examples/mpc_unicycle.py", [], ["closed_loop"]),
    "mpcmhe_dcmotor": ("examples/mpcmhe_dcmotor.py", [], ["closed_loop"]),
    "mpcmhe_unicycle": ("examples/mpcmhe_unicycle.py", [], ["closed_loop"]),
    "tutorialNN1": ("examples/csparse/tutorialNN1.py", [], ["costs", "test"]),
    "disturbance_attenuation": (
        "examples/disturbance_attenuation.py",
        ["gain"],
        ["fig5_gain"],
    ),
    "min_volume_ellipsoid": (
        "examples/semidefinite/min_volume_ellipsoid.py",
        [],
        ["ellipsoid"],
    ),
    "information_trajectory": (
        "examples/semidefinite/information_trajectory.py",
        [],
        ["trajectory", "cramer_rao_bound"],
    ),
    "covariance_steering": (
        "examples/semidefinite/covariance_steering.py",
        ["--bound"],
        ["covariances", "standard_deviations"],
    ),
}

# the plots of examples/tenscalc_paper/scaling.py that the pages show
SCALING = ["scaling_lasso", "scaling_mpcmhe_arx"]


def shrink(source: Path, target: Path) -> None:
    """Save a PNG at most ``WIDTH`` pixels wide, with a palette.

    Args:
        source (Path): the figure, as saved by the example.
        target (Path): where the smaller copy goes.
    """
    image = Image.open(source).convert("RGB")
    if image.width > WIDTH:
        height = round(image.height * WIDTH / image.width)
        image = image.resize((WIDTH, height), Image.Resampling.LANCZOS)
    image = image.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    image.save(target, optimize=True)
    print(f"{target.relative_to(Path.cwd())}: {target.stat().st_size // 1000} kB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scaling", type=Path, help="output folder of scaling.py")
    parser.add_argument("--only", nargs="+", choices=list(EXAMPLES), help="examples to run")
    arguments = parser.parse_args()
    with tempfile.TemporaryDirectory() as temporary:
        for example in arguments.only or list(EXAMPLES):
            script, options, figures = EXAMPLES[example]
            folder = Path(temporary) / example
            command = [sys.executable, script, *options, "--plot", str(folder)]
            print(" ".join(command), flush=True)
            subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
            for figure in figures:
                shrink(folder / f"{figure}.png", HERE / f"{example}_{figure}.png")
    if arguments.scaling is not None:
        for name in SCALING:
            shrink(arguments.scaling / f"{name}.png", HERE / f"{name}.png")


if __name__ == "__main__":
    main()
