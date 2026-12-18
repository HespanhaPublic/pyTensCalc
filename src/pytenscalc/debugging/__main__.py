"""``python -m pytenscalc.debugging``: see :mod:`pytenscalc.debugging`."""

from __future__ import annotations

import argparse

from . import guide_path, install_skill


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m pytenscalc.debugging",
        description="Experiments for debugging a pytenscalc solver, and the agent skill.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    problem_help = "path/to/module.py:function returning the problem (see the package's docstring)"
    command = commands.add_parser("backends", help="one solve per backend, from the same values")
    command.add_argument("problem", help=problem_help)
    command.add_argument("--backends", default="python,c,c-blocks")
    command = commands.add_parser("starts", help="solves from slightly perturbed values")
    command.add_argument("problem", help=problem_help)
    command.add_argument("--backend", default="c")
    command.add_argument("--seeds", type=int, default=7)
    command.add_argument("--scale", type=float, default=1e-14)
    command = commands.add_parser("trace", help="two backends after 1, 2, ... Newton steps")
    command.add_argument("problem", help=problem_help)
    command.add_argument("--backends", default="python,c")
    command.add_argument("--steps", type=int, default=30)
    command = commands.add_parser("factors", help="the factorizations on random values")
    command.add_argument("problem", help=problem_help)
    command.add_argument("--seed", type=int, default=0)
    commands.add_parser("guide", help="print the path of the debugging guide")
    command = commands.add_parser("install-skill", help="install the skill for coding agents")
    where = command.add_mutually_exclusive_group()
    where.add_argument("--project", default=None, help="the project's folder (default: here)")
    where.add_argument("--user", action="store_true", help="for every project (in the home folder)")
    command.add_argument(
        "--agents",
        choices=("all", "claude", "shared"),
        default="all",
        help="claude: .claude/skills (Claude Code); shared: .agents/skills (Codex, GitHub Copilot, "
        "Cursor, Gemini CLI, ...); all: both (default)",
    )
    args = parser.parse_args()
    if args.command == "guide":
        print(guide_path())
        return
    if args.command == "install-skill":
        for folder in install_skill(args.project, args.user, args.agents):
            print(f"installed the skill in {folder}")
        return
    from .solver_checks import backends, load_problem, starts, trace

    problem = load_problem(args.problem)
    if args.command == "backends":
        backends(problem, args.backends.split(","))
    elif args.command == "starts":
        starts(problem, args.backend, args.seeds, args.scale)
    elif args.command == "trace":
        trace(problem, args.backends.split(",")[:2], args.steps)
    else:
        from .factor_checks import factors

        factors(problem, args.seed)


if __name__ == "__main__":
    main()
