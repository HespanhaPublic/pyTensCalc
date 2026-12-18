"""Code generation (phase 2).

- ``core/``: declarations, dependency groups, sparsity and scalar instructions, shared by all
  backends;
- ``backends/``: one subpackage per target (``python``, ``c``; ``jax`` planned).
"""

from .backends.c import compile_c, generate_c
from .backends.python import compile_python, generate_python
from .core import (
    CSparse,
    Graph,
    InstructionTable,
    ScalarGroups,
    Scalarization,
    Sparsity,
    run_instructions,
    scalar_groups,
    scalarize,
)

__all__ = [
    "CSparse",
    "Graph",
    "InstructionTable",
    "ScalarGroups",
    "Scalarization",
    "Sparsity",
    "compile_c",
    "compile_python",
    "generate_c",
    "generate_python",
    "run_instructions",
    "scalar_groups",
    "scalarize",
]
