"""Tools for debugging a solver that fails: a guide written for an AI coding agent
(``GUIDE.md`` in this package), the experiments it runs, and an agent skill (``SKILL.md``) that
loads it.

Command line (``python -m pytenscalc.debugging --help``)::

    python -m pytenscalc.debugging backends PROBLEM [--backends python,c,c-blocks]
    python -m pytenscalc.debugging starts PROBLEM [--backend c] [--seeds 7] [--scale 1e-14]
    python -m pytenscalc.debugging trace PROBLEM [--backends python,c] [--steps 30]
    python -m pytenscalc.debugging factors PROBLEM [--seed 0]
    python -m pytenscalc.debugging guide
    python -m pytenscalc.debugging install-skill [--project DIR | --user]
        [--agents all|claude|shared]

``PROBLEM`` is ``path/to/module.py:function``, a function with no arguments that returns the
problem: ``name``, ``data`` (the values to set, by variable name), ``build(backend, folder)``
(returns the solver class), ``mu0`` and ``max_iter``; ``example_problem.py`` in this package is a
template. In a checkout of the repository, it can also be the name of a benchmark problem.

From Python, after a solve: :func:`second_order_directions` (and :func:`describe_second_order`)
give the curvatures of each player's reduced Hessian and the directions with the wrong ones.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from .second_order import PlayerCurvature, describe_second_order, second_order_directions

HERE = Path(__file__).resolve().parent
__all__ = [
    "PlayerCurvature",
    "describe_second_order",
    "guide_path",
    "install_skill",
    "second_order_directions",
]

SKILL_NAME = "pytenscalc-debug-solver"
SKILL_FILES = ("SKILL.md", "GUIDE.md", "example_problem.py")


def guide_path() -> Path:
    """The path of the debugging guide installed with the package."""
    return HERE / "GUIDE.md"


SKILL_FOLDERS = {"claude": Path(".claude/skills"), "shared": Path(".agents/skills")}
"""Where coding agents look for skills, relative to a project or the home folder: Claude Code in
``.claude/skills``; Codex, GitHub Copilot, Cursor, Gemini CLI, OpenCode and others in the shared
folder ``.agents/skills``."""


def install_skill(
    project: str | Path | None = None,
    user: bool = False,
    agents: str = "all",
) -> list[Path]:
    """Install the agent skill ``pytenscalc-debug-solver``: the skill, the guide and the problem
    template, copied into ``<project>/.claude/skills/pytenscalc-debug-solver/`` (read by Claude
    Code) and ``<project>/.agents/skills/pytenscalc-debug-solver/`` (the shared folder of the
    Agent Skills format, read by Codex, GitHub Copilot, Cursor, Gemini CLI and others), or under
    the home folder with ``user``. Running it again replaces them with the installed package's
    versions.

    Args:
        project (str | Path | None): the project's folder (default: the current folder).
        user (bool): install for every project of the user instead.
        agents (str): ``"all"`` (both folders), ``"claude"`` or ``"shared"``.

    Returns:
        list[Path]: the skill's folders.
    """
    if agents not in ("all", *SKILL_FOLDERS):
        raise ValueError(f"agents must be 'all', 'claude' or 'shared', not {agents!r}")
    base = Path.home() if user else Path(project if project is not None else ".")
    kinds = list(SKILL_FOLDERS) if agents == "all" else [agents]
    folders = []
    for kind in kinds:
        folder = base / SKILL_FOLDERS[kind] / SKILL_NAME
        folder.mkdir(parents=True, exist_ok=True)
        for name in SKILL_FILES:
            shutil.copyfile(HERE / name, folder / name)
        folders.append(folder)
    return folders
