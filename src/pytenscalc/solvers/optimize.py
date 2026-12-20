"""Front end of the interior-point solver (port of ``class2optimizeCS.m``).

Example::

    import pytenscalc as tc

    A = tc.variable("A", 20, 5)
    b = tc.variable("b", 20)
    x = tc.variable("x", 5)
    Solver = tc.optimize(
        objective=tc.norm2(A @ x - b),
        variables=[x],
        constraints=[x >= 0, x <= 0.05],
        parameters=[A, b],
        outputs={"J": tc.norm2(A @ x - b), "x": x},
    )
    solver = Solver()
    solver.set_A(A0)
    solver.set_b(b0)
    solver.set_x(x0)  # initial value
    result = solver.solve(mu0=1.0, max_iter=30)
    outputs = solver.get_outputs()  # {"J": ..., "x": ...}
"""

from __future__ import annotations

import dataclasses
import functools
import importlib.metadata
import json
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pedigrees

from ..codegen.backends.c import build_c, load_c
from ..codegen.backends.python import VALUE_FORMATS, load_python, write_python
from ..codegen.core.csparse import CSparse
from ..symbolic.constructors import as_expression, variable, zeros
from ..symbolic.node import Expression
from ..symbolic.substitute import substitute
from .cache import cache_folder, versions
from .ipm_build import declare_ipm
from .ipm_solver import ADD_EYE_DEFAULT, SolveResult, ipm_solve
from .ipm_solver_c import generate_ipm_loop, make_c_solve, verbose_flags
from .options import OptimizeOptions
from .problem import (
    pack_expressions,
    pack_variables,
    parse_constraints,
    unpack,
    variables_in,
)
from .structure import Player, check_structure

# the Python backend's value formats, the JAX backend (the Python backend's class with JAX arrays,
# see the developer notes) and the C backends: scalar instructions (``c``) and loop nests
# over blocks (``c-blocks``)
C_BACKENDS = ("c", "c-blocks")
BACKENDS = (*VALUE_FORMATS, "jax", *C_BACKENDS)
LOOPS = ("c", "python", "jax")
# the C compiler, when neither the argument ``compiler`` nor the environment variable gives one
C_COMPILER = "cc"
COMPILER_ENVIRONMENT_VARIABLE = "CC"
# file of a cache entry with what the class needs besides the generated code
SOLVER_FILE = "solver.json"


class OptimizerMixin:
    """Methods added to the generated class of :func:`optimize`.

    Attributes:
        options (OptimizeOptions): the options used to generate the class.
        sizes (tuple[int, int, int]): numbers of primal variables, equality constraints and
            inequality constraints (an ``n`` by ``n`` matrix inequality counts as ``n``).
        inertia_desired (tuple[int, int] | None): the numbers of positive and negative
            eigenvalues of the Newton matrix at a local solution, when they are not
            ``(sizes[0], sizes[1] + sizes[2])``; for a min-max, see its class.
        output_names (tuple[str, ...]): names of the outputs, in order.
        backend (str): a value format of the Python backend (``"python"``, ``"python-sparse"``,
            ``"python-scipy"``), ``"jax"``, ``"c"`` or ``"c-blocks"``.
        problem (dict[str, dict[str, list[int]]]): shapes of the variables and parameters, by
            group (``variables``, ``parameters``, ...) and name.
        expressions (dict[str, Any]): the problem's arguments (objective, variables, constraints,
            parameters, outputs, ...), each expression described by its structural hash, shape and
            a short text (``Expression.__pedigree__``), as in the key of the cache.
        cache_entry (Path | None): folder of the entry of the cache that holds the generated
            code (with its ``pedigree.json``), or ``None`` when the cache was not used.
        blocks (dict[str, int] | None): for a min-max or an equilibrium, the sizes of the
            blocks of the Newton matrix (the variables and constraints of each player), for
            :func:`pytenscalc.debugging.second_order_directions`; ``None`` for an optimization.
    """

    options: OptimizeOptions
    sizes: tuple[int, int, int]
    inertia_desired: tuple[int, int] | None = None
    output_names: tuple[str, ...]
    backend: str
    problem: dict[str, dict[str, list[int]]]
    expressions: dict[str, Any]
    cache_entry: Path | None
    blocks: dict[str, int] | None = None
    variant: str = "optimize"
    _last_solve: dict[str, Any] | None = None

    def set(self, **values: Any) -> None:
        """Set several parameters and variables (initial values) at once, by name.

        ``solver.set(A=A0, x=x0)`` is ``solver.set_A(A0)`` followed by ``solver.set_x(x0)``.

        Args:
            **values (Any): the values, by the name of the parameter or variable.

        Raises:
            TypeError: if a name is not a parameter or variable of the problem.
        """
        for name, value in values.items():
            setter = None if name.startswith("_") else getattr(self, f"set_{name}", None)
            if setter is None:
                raise TypeError(f"{name!r} is not a parameter or variable of the problem")
            setter(value)

    def solve(
        self,
        mu0: float = 1.0,
        max_iter: int = 200,
        add_eye_to_hessian: float | tuple[float, ...] = ADD_EYE_DEFAULT,
        loop: str | None = None,
    ) -> SolveResult:
        """Solve the optimization from the values set for the parameters and variables.

        The primal variables start at the values given to their ``set_<name>`` methods, which
        the solver does not change: calling ``solve`` again restarts from them.

        Args:
            mu0 (float): initial barrier parameter.
            max_iter (int): maximum number of iterations.
            add_eye_to_hessian (float | tuple[float, ...]): initial multiples of the identity
                added to the Hessian(s) and to the equality block.
            loop (str | None): ``"c"`` runs the whole loop in one call to the generated C function
                ``<classname>_solve`` (C backend only); ``"jax"`` runs it in one jitted JAX
                function (JAX backend only; :mod:`pytenscalc.solvers.ipm_solver_jax`, compiled at
                the class's first solve, with no table at ``verbose_level`` 3); ``"python"`` runs
                the loop in Python, calling the generated methods (any backend). Default ``"c"`` on
                the C backend, ``"jax"`` on the JAX backend, ``"python"`` on the others. The loops
                take the same steps (on the JAX backend, up to rounding).

        Returns:
            SolveResult: status (``Status.SUCCESS``, 0, on success), iterations and time.

        Raises:
            ValueError: if ``loop`` is not ``"c"``, ``"python"``, ``"jax"`` or ``None``, or is
                ``"c"`` or ``"jax"`` on another backend.
        """
        has_c_loop = hasattr(self, "_solve_c")
        if loop is None:
            loop = "c" if has_c_loop else "jax" if self.backend == "jax" else "python"
        if loop not in LOOPS:
            raise ValueError(f"loop must be one of {LOOPS} (not {loop!r})")
        self._last_solve = {
            "mu0": float(mu0),
            "max_iter": int(max_iter),
            "add_eye_to_hessian": (
                float(add_eye_to_hessian)
                if isinstance(add_eye_to_hessian, (int, float))
                else [float(v) for v in add_eye_to_hessian]
            ),
            "loop": loop,
        }
        if loop == "c":
            if not has_c_loop:
                raise ValueError('loop="c" needs the C backend')
            return self._solve_c(mu0, max_iter, add_eye_to_hessian)
        if loop == "jax":
            if self.backend != "jax":
                raise ValueError('loop="jax" needs the JAX backend')
            from .ipm_solver_jax import ipm_solve_jax

            return ipm_solve_jax(self, mu0, max_iter, add_eye_to_hessian, self.variant)
        return ipm_solve(
            self, self.options, self.sizes, mu0, max_iter, add_eye_to_hessian, self.variant
        )

    def solve_batch(
        self,
        values: Mapping[str, Any],
        mu0: float = 1.0,
        max_iter: int = 200,
        add_eye_to_hessian: float | tuple[float, ...] = ADD_EYE_DEFAULT,
        devices: list[Any] | None = None,
    ) -> dict[str, Any]:
        """Solve a batch of problems at once with the JAX loop under ``jax.vmap`` (JAX backend
        only), split across devices (:func:`pytenscalc.solvers.ipm_solver_jax.ipm_solve_batch`).

        The solver instance does not change: its values are those of the problems' parameters and
        variables not in ``values``.

        Args:
            values (Mapping[str, Any]): values of parameters and variables (initial values) with
                a leading batch dimension, by name.
            mu0 (float): initial barrier parameter.
            max_iter (int): maximum number of iterations.
            add_eye_to_hessian (float | tuple[float, ...]): initial multiples of the identity.
            devices (list[Any] | None): JAX devices over which to split the batch; default all.
                On the CPU, JAX has several devices only if the environment variable
                ``XLA_FLAGS`` holds ``--xla_force_host_platform_device_count=<n>`` when JAX is
                imported.

        Returns:
            dict[str, Any]: ``status`` and ``iterations`` (one entry per problem; a status is a
            :class:`Status` value), ``outputs`` (by name, with the batch dimension first) and
            ``time`` (seconds of the call, compilation included on the first call).

        Raises:
            ValueError: on a backend other than JAX.
        """
        if self.backend != "jax":
            raise ValueError("solve_batch needs the JAX backend")
        from .ipm_solver_jax import ipm_solve_batch

        return ipm_solve_batch(
            self, dict(values), mu0, max_iter, add_eye_to_hessian, self.variant, devices
        )

    def get_parameters(self) -> dict[str, Any]:
        """Everything that defines a run of this solver, as a dictionary of plain values (for
        logging, e.g. with ``track_results``): the generator, backend and version, the options,
        the sizes, the shapes of the variables and parameters, the names of the outputs, the
        problem's expressions (by their structural hashes, so that two problems with the same
        shapes differ), how the C code was built, and the arguments of the last ``solve``, its
        defaults included (``None`` before the first). The values of the parameters are not
        included.

        Returns:
            dict[str, Any]: the parameters (nested dictionaries, lists, strings, numbers, booleans
            and ``None``).
        """
        nU, nG, nF = self.sizes
        parameters: dict[str, Any] = {
            "class": f"pytenscalc.{self.variant}",
            "classname": type(self).__name__,
            "version": _version(),
            "backend": self.backend,
            "options": dataclasses.asdict(self.options),
            "sizes": {"primal": nU, "equalities": nG, "inequalities": nF},
            **{group: dict(shapes) for group, shapes in self.problem.items()},
            "outputs": list(self.output_names),
            "expressions": self.expressions,
        }
        build = getattr(self, "build", None)
        if build is not None:
            parameters["build"] = {
                key: list(value) if isinstance(value, (list, tuple)) else value
                for key, value in build.items()
            }
        parameters["solve"] = dict(self._last_solve) if self._last_solve is not None else None
        return parameters

    def get_outputs(self) -> dict[str, Any]:
        """Values of the output expressions at the last iterate.

        Returns:
            dict[str, Any]: the values, by output name.
        """
        if not self.output_names:
            return {}
        values = self._get_outputs()
        if len(self.output_names) == 1:
            values = (values,)
        return dict(zip(self.output_names, values))


def solver_generator(
    variant: str, mixin: type
) -> Callable[[Callable[..., None]], Callable[..., type]]:
    """The decorator of :func:`optimize`, :func:`~pytenscalc.solvers.equilibrium` and
    :func:`~pytenscalc.solvers.minmax`: ``pedigrees.cached`` with pytenscalc's cache folder, key
    and loading (:mod:`pytenscalc.solvers.cache`).

    The decorated function generates the solver's code into its argument ``folder`` (with
    :func:`write_solver`); the decorator calls it only when the cache has no entry for the
    arguments, and returns the class loaded from the folder (:func:`load_solver`). With
    ``folder`` given or ``cache=False``, there is no cache: the function writes into ``folder``,
    or into a new temporary folder.

    The key is the arguments of the call, defaults included, without ``folder`` and ``cache``
    (the expressions described by their structural hashes, ``Expression.__pedigree__``), with the
    generator and :func:`~pytenscalc.solvers.cache.versions` added. The decorated function resolves
    the argument ``compiler`` (:func:`c_compiler`) and passes it to ``pedigrees.checkpoint``, so
    that the key and the pedigree hold the compiler used, also when it comes from the environment.

    Args:
        variant (str): ``"optimize"``, ``"equilibrium"`` or ``"minmax"``.
        mixin (type): the class of the solver's methods (``OptimizerMixin``, ...).

    Returns:
        Callable[[Callable[..., None]], Callable[..., type]]: the decorator.
    """
    return pedigrees.cached(
        folder=_cache_folder_of,
        name=lambda arguments: arguments["classname"],
        # where the files go, not what they contain
        exclude=("folder", "cache"),
        extra=lambda: {"generator": f"pytenscalc.{variant}", "versions": versions()},
        load=functools.partial(load_solver, variant, mixin),
        output="folder",
        checkpoint=True,
    )


def c_compiler(compiler: str | None, backend: str) -> str | None:
    """The C compiler of a solver generator's call.

    Args:
        compiler (str | None): the argument ``compiler``.
        backend (str): the backend.

    Returns:
        str | None: ``None`` for the Python backends, which compile nothing; else ``compiler``, or
        the environment variable ``CC``, or ``"cc"``.
    """
    if backend not in C_BACKENDS:
        return None
    return compiler or os.environ.get(COMPILER_ENVIRONMENT_VARIABLE) or C_COMPILER


# arguments of the solver generators that are not part of the problem
_NOT_PROBLEM = ("options", "backend", "classname", "compiler", "folder", "cache")


def _cache_folder_of(arguments: dict[str, Any]) -> Path | None:
    """The cache folder of a call of a solver generator, ``None`` without a cache."""
    if arguments["folder"] is not None:
        return None
    return cache_folder(arguments["cache"])


def write_solver(
    code: CSparse,
    backend: str,
    classname: str,
    folder: Path,
    variant: str,
    options: OptimizeOptions,
    info: dict[str, Any],
    compiler: str | None = None,
    typical: dict[str, np.ndarray] | None = None,
) -> None:
    """Write the code of a solver into a folder (:func:`write_code`), with ``solver.json``,
    which holds what :func:`load_solver` needs besides the code.

    Args:
        code (CSparse): the declarations.
        backend (str): a value format of the Python backend (``"python"``, ``"python-sparse"``,
            ``"python-scipy"``), ``"jax"``, ``"c"`` or ``"c-blocks"``.
        classname (str): name of the class (and of the files).
        folder (Path): folder for the files.
        variant (str): ``"optimize"``, ``"equilibrium"`` or ``"minmax"``.
        options (OptimizeOptions): the options.
        info (dict[str, Any]): plain data: ``sizes`` (numbers of primal variables, equality
            constraints and inequality constraints), ``problem`` (shapes of the variables and
            parameters, by group and name), ``output_names``, ``doc`` (the class's docstring),
            for a min-max or an optimization with matrix inequalities ``inertia_desired``, and for a min-max or an equilibrium ``blocks``
            (the sizes of the blocks of the Newton matrix).
        compiler (str | None): the C compiler, for the C backend; default ``"cc"``.
        typical (dict[str, np.ndarray] | None): see :func:`write_code`.
    """
    write_code(
        code, backend, classname, folder, variant, options, info["sizes"],
        info.get("inertia_desired"), compiler, typical,
    )  # fmt: skip
    (folder / SOLVER_FILE).write_text(json.dumps(info, indent=1) + "\n")


def load_solver(
    variant: str,
    mixin: type,
    folder: Path,
    arguments: dict[str, Any],
    entry: pedigrees.Entry | None,
) -> type:
    """Load the class of a solver written by :func:`write_solver`.

    Args:
        variant (str): ``"optimize"``, ``"equilibrium"`` or ``"minmax"``.
        mixin (type): the class of the solver's methods.
        folder (Path): the folder of the files.
        arguments (dict[str, Any]): the arguments of the solver generator.
        entry (pedigrees.Entry | None): the entry of the cache, ``None`` without a cache.

    Returns:
        type: the class.
    """
    info = json.loads((folder / SOLVER_FILE).read_text())
    options = arguments["options"]
    backend = arguments["backend"]
    classname = arguments["classname"]
    generated = load_code(folder, backend, classname, variant, options)
    namespace = {
        "options": options,
        "backend": backend,
        "sizes": tuple(info["sizes"]),
        "problem": info["problem"],
        "expressions": pedigrees.describe(
            {k: v for k, v in arguments.items() if k not in _NOT_PROBLEM}
        ),
        "output_names": tuple(info["output_names"]),
        "cache_entry": None if entry is None else entry.folder,
        "__doc__": info["doc"],
    }
    if info.get("inertia_desired") is not None:
        namespace["inertia_desired"] = tuple(info["inertia_desired"])
    if info.get("blocks") is not None:
        namespace["blocks"] = {name: int(size) for name, size in info["blocks"].items()}
    return type(classname, (mixin, generated), namespace)


@solver_generator("optimize", OptimizerMixin)
def optimize(
    objective: Any,
    variables: Sequence[Expression],
    constraints: Sequence[Expression] = (),
    parameters: Sequence[Expression] = (),
    outputs: Mapping[str, Any] | None = None,
    options: OptimizeOptions = OptimizeOptions(),
    backend: str = "python",
    classname: str = "Optimizer",
    compiler: str | None = None,
    folder: str | Path | None = None,
    cache: bool | str | Path = True,
) -> None:
    """Generate a solver class for ``min objective(variables, parameters)`` subject to the
    constraints (``class2optimizeCS``), or load it from the cache when it was generated before
    (:mod:`pytenscalc.solvers.cache`, :func:`solver_generator`).

    Instances of the class have the methods ``set_<name>`` for each parameter and each variable
    (its initial value), :meth:`OptimizerMixin.set` to set several at once,
    :meth:`OptimizerMixin.solve` and :meth:`OptimizerMixin.get_outputs`.

    Output expressions may use, besides the variables and parameters, these variables, which the
    solver replaces by its own values at the last iterate (create them with ``tc.variable`` and the
    right shape): ``lambda1_``, ``lambda2_``, ... (duals of the inequality constraints, in order,
    with their shapes), ``nu1_``, ``nu2_``, ... (duals of the equalities), ``Lambda1_``,
    ``Lambda2_``, ... (dual matrices of the matrix inequalities), ``u_`` (all primal
    variables, packed), ``F_``, ``G_``, ``lambda_``, ``nu_`` (all inequalities, equalities and
    their duals, packed), ``mu_`` (barrier parameter), ``Hess_`` (Newton matrix), ``dHess_`` and
    ``lHess_`` (its LDL factors), ``Lf_u_`` and ``Lf_uu_`` (gradient and Hessian of the Lagrangian),
    ``b_`` and ``dx_`` (right-hand side and solution of the Newton system), ``addEye2HessianU_``
    and ``addEye2HessianEq_``.

    Args:
        objective (Any): scalar expression to minimize.
        variables (Sequence[Expression]): the optimization variables.
        constraints (Sequence[Expression]): constraints built with ``==``, ``>=`` and ``<=``,
            and matrix inequalities built with ``matrix_ge`` and ``matrix_le`` (symmetric
            matrices; a log-det barrier, not in TensCalc's solvers, needs ``skip_affine=True``).
        parameters (Sequence[Expression]): variables whose values are given before solving.
        outputs (Mapping[str, Any] | None): output expressions, by name.
        options (OptimizeOptions): solver options.
        backend (str): ``"python"`` (dense numpy), ``"python-sparse"`` (numpy with a fixed
            sparsity pattern), ``"python-scipy"`` (SciPy sparse matrices; these three are the value
            formats in ``codegen.backends.python.VALUE_FORMATS``), ``"jax"`` (dense JAX arrays,
            float64; needs the extra ``pytenscalc[jax]``), ``"c"`` (scalarized C) or ``"c-blocks"``
            (C loop nests over blocks).
        classname (str): name of the class (and of the generated files).
        compiler (str | None): the C compiler, for the C backend; default the environment
            variable ``CC``, else ``"cc"``. The compiler used is part of the cache key.
        folder (str | Path | None): folder for the generated files, which are then neither looked
            up in the cache nor saved there; default an entry of the cache.
        cache (bool | str | Path): the cache folder: ``True`` for the default one
            (``PYTENSCALC_CACHE``, else ``.pytenscalc-cache`` next to the virtual environment;
            outside one, an error), a path for another, ``False``
            for no cache (the files go to a temporary folder).

    Returns:
        type: the class (this function's body writes its code into ``folder``; its decorator
        loads it).
    """
    compiler = c_compiler(compiler, backend)
    folder = pedigrees.checkpoint(compiler=compiler).folder
    objective = _scalar(objective, "objective")
    variables = list(variables)
    parameters = list(parameters)
    outputs = {name: as_expression(e) for name, e in (outputs or {}).items()}
    code = start_code(backend, [variables, parameters])
    output_expressions = list(outputs.values())

    parsed = parse_constraints(constraints)
    check_structure(
        {"variables": variables},
        {"constraints": list(constraints)},
        [Player(objective, ["variables"], ["constraints"])],
    )
    G = pack_expressions(parsed.equalities)
    F = pack_expressions(parsed.inequalities)

    # pack the primal variables
    expressions: list[Any] = [objective, G, F, parsed.matrix_inequalities, output_expressions]
    u = pack_variables(variables, "u__", expressions)
    objective, G, F, matrix_inequalities, output_expressions = expressions
    code.declare_set(u, "_set_u")
    code.declare_copy(u, pack_expressions(variables), "_init_primal")

    # dual variables
    nu = dual_vector("nu__", parsed.equalities, parsed.nu_placeholders, code, output_expressions)
    lambda_ = dual_vector(
        "lambda__", parsed.inequalities, parsed.lambda_placeholders, code, output_expressions
    )

    special = declare_ipm(code, u, objective, G, F, nu, lambda_, options, matrix_inequalities)
    output_expressions = unscale_duals(
        output_expressions, [nu, lambda_], special["duals"], ["nu", "lambda"]
    )
    output_expressions = replace_placeholders(output_expressions, special)
    if output_expressions:
        code.declare_get(output_expressions, "_get_outputs")
    nU, nG, nF, nM = (int(special[n]) for n in ("nU", "nG", "nF", "nM"))
    info = {
        # the solver loop counts an n by n matrix inequality as n inequalities
        "sizes": [nU, nG, nF + nM],
        "problem": describe(variables=variables, parameters=parameters),
        "output_names": list(outputs),
        "doc": (
            f"Solver generated by pytenscalc.optimize ({backend} backend): "
            f"{special['nU']} primal variables, {special['nG']} equality constraints, "
            f"{special['nF']} inequality constraints"
            + (f", matrix inequalities of total size {nM}" if nM else "")
            + ". Parameters: "
            f"{', '.join(p.name for p in parameters) or 'none'}; variables: "
            f"{', '.join(v.name for v in variables)}; outputs: {', '.join(outputs)}."
        ),
    }
    if nM > 0:
        # the inertia of the Newton matrix, which does not count the matrix inequalities
        info["inertia_desired"] = [nU, nF + nG]
    write_solver(code, backend, classname, Path(folder), "optimize", options, info, compiler)


def _version() -> str:
    """Installed version of pytenscalc (``"unknown"`` when it is not installed)."""
    try:
        return importlib.metadata.version("pytenscalc")
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def describe(**groups: Sequence[Expression]) -> dict[str, dict[str, list[int]]]:
    """Shapes of variables, by group and name (for ``get_parameters``).

    Args:
        **groups (Sequence[Expression]): the variables of each group (``variables``,
            ``parameters``, ...).

    Returns:
        dict[str, dict[str, list[int]]]: the shapes, as lists.
    """
    return {group: {v.name: list(v.shape) for v in members} for group, members in groups.items()}


def _scalar(expression: Any, what: str) -> Expression:
    """The expression, checked to be a scalar."""
    expression = as_expression(expression)
    if expression.shape != ():
        raise ValueError(f"the {what} must be a scalar (not shape {expression.shape})")
    return expression


def start_code(backend: str, groups: list[list[Expression]]) -> CSparse:
    """Check the backend and the variables and parameters, and declare their sets.

    Args:
        backend (str): the backend.
        groups (list[list[Expression]]): groups of variables, then the parameters; each gets a
            ``set_<name>`` method.

    Returns:
        CSparse: the declarations.
    """
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS} (not {backend!r})")
    everything = [v for group in groups for v in group]
    for v in everything:
        if not isinstance(v, Expression) or v.kind != "variable":
            raise TypeError(f"variables and parameters must be variables (not {v!r})")
        if v.name.endswith("_"):
            raise ValueError(f"names ending in '_' are reserved for the solver ({v.name})")
    names = [v.name for v in everything]
    if len(set(names)) != len(names):
        raise ValueError("a name appears twice among the variables and parameters")
    code = CSparse()
    for v in everything:
        code.declare_set(v, f"set_{v.name}")
    return code


def dual_vector(
    name: str,
    constraints: list[Expression],
    placeholders: list[Expression],
    code: CSparse,
    outputs: list[Expression],
) -> Expression:
    """Vector of the dual variables of constraints, set by the solver; its pieces replace the
    placeholders (``lambda1_``, ...) in the outputs, in place.

    Args:
        name (str): name of the vector variable.
        constraints (list[Expression]): the constraints, in order.
        placeholders (list[Expression]): their placeholders.
        code (CSparse): where the set is declared.
        outputs (list[Expression]): the output expressions.

    Returns:
        Expression: the vector (a vector of size 0 when there are no constraints).
    """
    size = sum(c.size for c in constraints)
    if size == 0:
        return zeros(0)
    dual = variable(name, size)
    code.declare_set(dual, f"_set_{name.rstrip('_')}")
    for placeholder, piece in zip(placeholders, unpack(dual, constraints)):
        outputs[:] = substitute(outputs, placeholder, piece)
    return dual


def unscale_duals(
    outputs: list[Expression],
    duals: list[Expression],
    unscaled: dict[str, Expression],
    names: list[str],
) -> list[Expression]:
    """Replace the solver's dual variables in the outputs by the duals of the problem as written.

    The solver works on a scaled problem (options ``scale_cost`` and ``scale_inequalities``), whose
    duals are multiples of the original ones; the outputs (``lambda1_``, ``nu_``, ...) give the
    original ones. Call before :func:`replace_placeholders`, whose expressions use the solver's own
    duals.

    Args:
        outputs (list[Expression]): the output expressions.
        duals (list[Expression]): the solver's dual vectors (variables, or of size 0).
        unscaled (dict[str, Expression]): the duals of the problem as written, by name (absent for
            dual vectors of size 0).
        names (list[str]): their names, one per dual vector.

    Returns:
        list[Expression]: the outputs.
    """
    for dual, name in zip(duals, names):
        if dual.kind == "variable":
            outputs = substitute(outputs, dual, unscaled[name])
    return outputs


def replace_placeholders(outputs: list[Expression], special: dict[str, Any]) -> list[Expression]:
    """Replace the solver's placeholders (``Hess_``, ``mu_``, ...) in the outputs.

    Args:
        outputs (list[Expression]): the output expressions.
        special (dict[str, Any]): the solver's expressions, by placeholder name without the
            trailing ``_``.

    Returns:
        list[Expression]: the outputs.
    """
    placeholders = {k: v for k, v in special.items() if isinstance(v, Expression)}
    for name, used in variables_in(outputs).items():
        if not name.endswith("_") or name.endswith("__"):
            continue
        if name[:-1] not in placeholders:
            raise ValueError(f"output variable {name} is neither set nor a solver placeholder")
        value = placeholders[name[:-1]]
        if value.shape != used.shape:
            raise ValueError(f"output variable {name} must have shape {value.shape}")
        outputs = substitute(outputs, used, value)
    return outputs


def typical_inputs(
    code: CSparse,
    instance: Mapping[str, Any],
    options: OptimizeOptions,
    mu0: float = 1.0,
    add_eye_to_hessian: float = ADD_EYE_DEFAULT,
) -> dict[str, np.ndarray]:
    """The values of the input variables of a solver's computations at the start of a solve from
    a typical instance: the solver loop's initialization (:func:`~pytenscalc.solvers.ipm_solver.
    ipm_solve`: the primal variables, the scaling, the barrier parameter, the duals and the
    multiples of the identity), done with :func:`~pytenscalc.symbolic.evaluate.evaluate` on the
    sources of its copies.

    Args:
        code (CSparse): the declarations of the solver.
        instance (Mapping[str, Any]): values of the parameters and of the variables (the start),
            by name.
        options (OptimizeOptions): the options.
        mu0 (float): the initial barrier parameter.
        add_eye_to_hessian (float): the initial multiples of the identity.

    Returns:
        dict[str, np.ndarray]: the values, by the name of the variable.

    Raises:
        ValueError: when the instance lacks a value that the initialization needs.
    """
    from ..symbolic.evaluate import evaluate

    values = {name: np.asarray(v, dtype=float) for name, v in instance.items()}
    copies = {c.name: c for c in code.copies}
    sets = {d.name: d.variable for d in code.sets}

    def copy(name: str) -> None:
        if name not in copies:
            return
        declaration = copies[name]
        try:
            results = evaluate(declaration.sources, values)
        except KeyError as error:
            raise ValueError(f"the typical instance has no value for {error}") from None
        for destination, result in zip(declaration.destinations, results):
            values[destination.name] = np.asarray(result, dtype=float).reshape(destination.shape)

    copy("_init_primal")
    if options.scale_cost:
        copy("_scale_cost")
    if "_set_mu" in sets:
        values[sets["_set_mu"].name] = np.asarray(mu0)
    if options.scale_inequalities:
        copy("_scale_inequalities")
    copy("_init_dual_inequalities")
    copy("_init_dual_equalities")
    for name in ("_set_add_eye_u", "_set_add_eye_d", "_set_add_eye_eq"):
        if name in sets:
            values[sets[name].name] = np.asarray(add_eye_to_hessian)
    return values


def write_code(
    code: CSparse,
    backend: str,
    classname: str,
    folder: Path,
    variant: str,
    options: OptimizeOptions,
    sizes: tuple[int, int, int] | list[int],
    inertia_desired: tuple[int, int] | list[int] | None = None,
    compiler: str | None = None,
    typical: dict[str, np.ndarray] | None = None,
) -> None:
    """Generate the code of the computations into a folder, without loading it; on the C
    backend, with the solver loop in C (:mod:`pytenscalc.solvers.ipm_solver_c`), compiled.

    Args:
        code (CSparse): the declarations.
        backend (str): a value format of the Python backend (``"python"``, ``"python-sparse"``,
            ``"python-scipy"``), ``"jax"``, ``"c"`` or ``"c-blocks"``.
        classname (str): name of the class (and of the files).
        folder (Path): folder for the files (created if needed).
        variant (str): ``"optimize"``, ``"equilibrium"`` or ``"minmax"``.
        options (OptimizeOptions): the options.
        sizes (tuple[int, int, int] | list[int]): numbers of primal variables, equality
            constraints and inequality constraints.
        inertia_desired (tuple[int, int] | list[int] | None): for a min-max, or an optimization
            with matrix inequalities, the desired inertia.
        compiler (str | None): the C compiler, for the C backend; default ``"cc"``.
        typical (dict[str, np.ndarray] | None): on the backend ``c``, the values of the input
            variables at a typical instance (:func:`typical_inputs`), from which the pivot orders
            of the LU factorizations come; default random values.
    """
    folder.mkdir(parents=True, exist_ok=True)
    if backend in VALUE_FORMATS or backend == "jax":
        write_python(code, classname, folder / f"{classname}.py", _value_format(backend))
        return
    sizes = tuple(sizes)
    inertia = None if inertia_desired is None else tuple(inertia_desired)
    loop, prototype = generate_ipm_loop(classname, variant, options, sizes, inertia)
    build_c(
        code,
        classname,
        folder,
        compiler or C_COMPILER,
        flags=None if options.c_flags is None else tuple(options.c_flags),
        extra_source=loop,
        extra_header=prototype,
        extra_flags=verbose_flags(classname, options),
        max_operands_per_function=options.c_max_operands_per_function,
        max_operands_for_o1=options.c_max_operands_for_o1,
        min_instructions_for_loop=options.c_min_instructions_for_loop,
        blocks=backend == "c-blocks",
        ldl_ordering=options.c_ldl_ordering,
        typical_inputs=typical,
    )


def load_code(
    folder: Path, backend: str, classname: str, variant: str, options: OptimizeOptions
) -> type:
    """Load the class written by :func:`write_code`; on the C backend, with the solver loop in C
    as the method ``_solve_c``.

    Args:
        folder (Path): the folder of the files.
        backend (str): a value format of the Python backend (``"python"``, ``"python-sparse"``,
            ``"python-scipy"``), ``"jax"``, ``"c"`` or ``"c-blocks"``.
        classname (str): name of the class.
        variant (str): ``"optimize"``, ``"equilibrium"`` or ``"minmax"``.
        options (OptimizeOptions): the options.

    Returns:
        type: the class.
    """
    if backend == "jax":
        # imports JAX (and switches on its float64) before the generated module does
        _value_format(backend)
    if backend in VALUE_FORMATS or backend == "jax":
        return load_python(folder / f"{classname}.py", classname)
    generated = load_c(folder, classname)
    generated._solve_c = make_c_solve(generated._library, classname, variant, options)
    return generated


def _value_format(backend: str) -> type:
    """The value format of a backend of the Python generator: one of ``VALUE_FORMATS``, or
    :class:`~pytenscalc.codegen.backends.jax.JaxFormat` for ``"jax"`` (imported only then, since
    JAX is an optional dependency)."""
    if backend == "jax":
        from ..codegen.backends.jax import JaxFormat

        return JaxFormat
    return VALUE_FORMATS[backend]
