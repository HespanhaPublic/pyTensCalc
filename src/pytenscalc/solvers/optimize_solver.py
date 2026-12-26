"""Front end of the interior-point solver (port of ``class2optimizeCS.m``).

Example::

    import pytenscalc as tc

    A = tc.variable("A", 20, 5)
    b = tc.variable("b", 20)
    x = tc.variable("x", 5)
    Solver = tc.optimize(
        objective=tc.sum_squares(A @ x - b),
        variables=[x],
        constraints=[x >= 0, x <= 0.05],
        parameters=[A, b],
        outputs={"J": tc.sum_squares(A @ x - b), "x": x},
    )
    solver = Solver()
    solver.set(A=A0, b=b0)
    solver.set(x=x0)  # initial value
    result = solver.solve(mu0=1.0, max_iter=30)
    outputs = solver.get_outputs()  # {"J": ..., "x": ...}
"""

from __future__ import annotations

import dataclasses
import functools
import importlib.metadata
import json
import os
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pedigrees

from ..codegen.backends.c import build_c, load_c
from ..codegen.backends.c.c_backend import generate_c
from ..codegen.backends.c.c_blocks import generate_c_blocks
from ..codegen.backends.python import VALUE_FORMATS, load_python, write_python
from ..codegen.backends.python.python_backend import generate_python
from ..codegen.core.computation import Computation
from ..codegen.core.rewrites import OBJECTIVES
from ..codegen.core.statistics import file_statistics
from ..symbolic.constructors import as_expression, variable, zeros
from ..symbolic.node import Expression
from ..symbolic.substitute import substitute
from .cache import cache_folder, versions
from .convexity import Convexity, prove_convex
from .ipm_build import declare_ipm
from .ipm_solver import ADD_EYE_DEFAULT, ADD_EYE_DEFAULT_SINGLE, ipm_solve
from .ipm_solver_c import generate_ipm_loop, make_c_solve, verbose_flags
from .options import MEASURED_OBJECTIVES, OptimizeOptions
from .problem import (
    add_slacks,
    pack_expressions,
    pack_variables,
    parse_constraints,
    unpack,
    variables_in,
)
from .progress import AFFINE_STEP, FILTER, current_build, end_build, start_build
from .restoration import declare_restoration
from .result import SolveResult
from .structure import Player, check_structure

SLACK_GUIDE = (
    "https://pytenscalc.readthedocs.io/en/latest/guide/optimization.html#optimization-slack-start"
)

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
        convexity (Convexity | None): for an optimization, whether the solver treats it as convex,
            and if not, what the rules could not prove (:mod:`~pytenscalc.solvers.convexity`).
        nonnegative_parameters (tuple[str, ...]): the parameters declared with ``nonneg=True``.
        value_names (tuple[str, ...]): the variables and parameters, whose values must be set
            before a solve.
        slacks (dict[str, list[int]]): shapes of the slacks that ``slack_inequalities`` adds after
            the variables, by name; empty without that option.
        code_statistics (dict[str, Any]): what the code generation did
            (:mod:`pytenscalc.codegen.core.statistics`): the graph (nodes by operation, entries,
            dependency groups, the rules of the e-graph used), on the C backends the instructions
            by type, the sparsity patterns or the block program, the memory, the sizes of the
            files (source, header, library) and the times to generate and compile; kept in the
            cache with the code.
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
    convexity: Convexity | None = None
    nonnegative_parameters: tuple[str, ...] = ()
    value_names: tuple[str, ...] = ()
    slacks: dict[str, list[int]]
    code_statistics: dict[str, Any]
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

    def _check_all_set(self, given: Collection[str] = ()) -> None:
        """Refuse to solve while a parameter or an initial value has no value.

        Args:
            given (Collection[str]): names whose values come with the call instead.

        Raises:
            ValueError: if a value was never set, with the names.
        """
        names_set = self.__dict__.get("_names_set", ())
        if len(names_set) == len(self.value_names):
            return  # every one was set (the common case, in the time of each solve)
        missing = [n for n in self.value_names if n not in names_set and n not in given]
        if missing:
            calls = ", ".join(f"{name}=..." for name in missing)
            raise ValueError(
                f"no value was set for {', '.join(missing)}: call solver.set({calls}) before solving"
                " (parameters and initial values have no default)"
            )

    def solve(
        self,
        mu0: float = 1.0,
        max_iter: int = 200,
        initial_regularization: float | tuple[float, ...] | None = None,
        loop: str | None = None,
    ) -> SolveResult:
        """Solve the optimization from the values set for the parameters and variables.

        The primal variables start at the values given to :meth:`set`, which
        the solver does not change: calling ``solve`` again restarts from them.

        Args:
            mu0 (float): initial barrier parameter.
            max_iter (int): maximum number of iterations.
            initial_regularization (float | tuple[float, ...] | None): initial multiples of the
                identity added to the Hessian(s) and to the equality block; default 1e-9, or
                1e-6 with ``precision="single"`` or ``"mixed"``, whose factors in single
                precision lose 1e-9. With
                ``regularization="inertia_refinement"``, used only before the first step: that
                rule then chooses its own.
            loop (str | None): ``"c"`` runs the whole loop in one call to the generated C function
                ``<classname>_solve`` (C backend only); ``"jax"`` runs it in one jitted JAX
                function (JAX backend only; :mod:`pytenscalc.solvers.ipm_solver_jax`, compiled at
                the class's first solve, with no table at ``verbose_level`` 3); ``"python"`` runs
                the loop in Python, calling the generated methods (any backend). Default ``"c"`` on
                the C backend, ``"jax"`` on the JAX backend (``"python"`` with
                ``line_search="filter"``), ``"python"`` on the others. The loops take the same steps (on the JAX backend, up to rounding).

        Returns:
            SolveResult: why the solver stopped (``success``, ``reason``), the iterations, the
                time, and the values that the exit tests compare with their tolerances.

        Raises:
            ValueError: if a parameter or an initial value was never set, or if ``loop`` is not
                ``"c"``, ``"python"``, ``"jax"`` or ``None``, or is ``"c"`` or ``"jax"`` on another
                backend.
        """
        has_c_loop = hasattr(self, "_solve_c")
        if loop is None:
            loop = "c" if has_c_loop else "python"
            if self.backend == "jax" and self.options.line_search != "filter":
                loop = "jax"
        if loop not in LOOPS:
            raise ValueError(f"loop must be one of {LOOPS} (not {loop!r})")
        if loop == "c" and not has_c_loop:
            raise ValueError('loop="c" needs the C backend')
        if loop == "jax" and self.backend != "jax":
            raise ValueError('loop="jax" needs the JAX backend')
        if self.options.line_search == "filter" and loop == "jax":
            raise ValueError('line_search="filter" has no loop in JAX')
        self._check_all_set()
        if initial_regularization is None:
            initial_regularization = self._add_eye_default()
        self._last_solve = {
            "mu0": float(mu0),
            "max_iter": int(max_iter),
            "initial_regularization": (
                float(initial_regularization)
                if isinstance(initial_regularization, (int, float))
                else [float(v) for v in initial_regularization]
            ),
            "loop": loop,
        }
        return self._run_loop(loop, mu0, max_iter, initial_regularization)

    def _run_loop(
        self,
        loop: str,
        mu0: float,
        max_iter: int,
        initial_regularization: float | tuple[float, ...],
    ) -> SolveResult:
        """Run the solver's loop that :meth:`solve` chose."""
        if loop == "c":
            return self._solve_c(mu0, max_iter, initial_regularization)
        if loop == "jax":
            from .ipm_solver_jax import ipm_solve_jax

            return ipm_solve_jax(self, mu0, max_iter, initial_regularization, self.variant)
        return ipm_solve(
            self, self.options, self.sizes, mu0, max_iter, initial_regularization, self.variant
        )

    def solve_batch(
        self,
        values: Mapping[str, Any],
        mu0: float = 1.0,
        max_iter: int = 200,
        initial_regularization: float | tuple[float, ...] | None = None,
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
            initial_regularization (float | tuple[float, ...] | None): initial multiples of the
                identity; default as for :meth:`solve`.
            devices (list[Any] | None): JAX devices over which to split the batch; default all.
                On the CPU, JAX has several devices only if the environment variable
                ``XLA_FLAGS`` holds ``--xla_force_host_platform_device_count=<n>`` when JAX is
                imported.

        Returns:
            dict[str, Any]: arrays with one entry per problem, ``success``, ``reason`` (the values of
            :class:`~pytenscalc.solvers.result.ExitReason`), ``iterations`` and the values of the
            exit tests (:data:`~pytenscalc.solvers.result.VALUES`); ``outputs`` (by name, with the batch dimension first) and
            ``time`` (seconds of the call, compilation included on the first call).

        Raises:
            ValueError: on a backend other than JAX, or if a parameter or an initial value was
                neither set nor given in ``values``.
        """
        if self.backend != "jax":
            raise ValueError("solve_batch needs the JAX backend")
        self._check_all_set(values)
        for name in self.nonnegative_parameters:
            check_nonnegative(name, values.get(name, 0.0))
        if initial_regularization is None:
            initial_regularization = self._add_eye_default()
        from .ipm_solver_jax import ipm_solve_batch

        return ipm_solve_batch(
            self, dict(values), mu0, max_iter, initial_regularization, self.variant, devices
        )

    def _add_eye_default(self) -> float:
        """The default of the initial multiples of the identity."""
        return ADD_EYE_DEFAULT if self.options.precision == "double" else ADD_EYE_DEFAULT_SINGLE

    def get_parameters(self) -> dict[str, Any]:
        """Everything that defines a run of this solver, as a dictionary of plain values (for
        logging, e.g. with ``track_results``): the generator, backend and version, the options, with
        the values used where the solver chooses them (``affine_step``, for example), the sizes, the shapes of the variables and parameters, the names of the outputs, what was found
        about the problem's convexity, the problem's expressions (by their structural hashes, so
        that two problems with the same shapes differ), how the C code was built, and the arguments
        of the last ``solve``, its defaults included (``None`` before the first). The values of the
        parameters are not included.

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
            "options": {
                name: list(value) if isinstance(value, tuple) else value
                for name, value in dataclasses.asdict(self.options).items()
            },
            "sizes": {"primal": nU, "equalities": nG, "inequalities": nF},
            **{group: dict(shapes) for group, shapes in self.problem.items()},
            "outputs": list(self.output_names),
            "convexity": None if self.convexity is None else dataclasses.asdict(self.convexity),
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
    code: Computation,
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
        code (Computation): the declarations.
        backend (str): a value format of the Python backend (``"python"``, ``"python-sparse"``,
            ``"python-scipy"``), ``"jax"``, ``"c"`` or ``"c-blocks"``.
        classname (str): name of the class (and of the files).
        folder (Path): folder for the files.
        variant (str): ``"optimize"``, ``"equilibrium"`` or ``"minmax"``.
        options (OptimizeOptions): the options.
        info (dict[str, Any]): plain data: ``sizes`` (numbers of primal variables, equality
            constraints and inequality constraints), ``problem`` (shapes of the variables and
            parameters, by group and name), ``output_names``, ``doc`` (the class's docstring),
            for a min-max or an optimization with matrix inequalities ``inertia_desired``,
            ``matrix_inequalities`` (the sum of their sizes, when there are some), and for a
            min-max or an equilibrium ``blocks`` (the sizes of the blocks of the Newton matrix).
        compiler (str | None): the C compiler, for the C backend; default ``"cc"``.
        typical (dict[str, np.ndarray] | None): see :func:`write_code`.
    """
    progress = current_build(classname)
    if progress is not None:
        nU, nG, nF = info["sizes"]
        work = "writing and compiling" if backend in C_BACKENDS else "writing"
        progress.info(
            f"{nU} variables, {nG} equalities, {nF} inequalities; derivatives and Newton system done"
            f" in {progress.seconds:.2f} s; {work} the code"
        )
    start = time.perf_counter()
    statistics = write_code(
        code, backend, classname, folder, variant, options, info["sizes"],
        info.get("inertia_desired"), compiler, typical,
    )  # fmt: skip
    statistics.setdefault("seconds", {})["write_code"] = time.perf_counter() - start
    info = {**info, "code_statistics": statistics}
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
    convexity = None if info.get("convexity") is None else Convexity(**info["convexity"])
    backend = arguments["backend"]
    inequalities = info["sizes"][2] > 0
    matrix_inequalities = info.get("matrix_inequalities", 0) > 0
    options = settled_options(options, convexity, backend, inequalities, matrix_inequalities)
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
    namespace["convexity"] = convexity
    nonnegative = tuple(p.name for p in arguments["parameters"] if p.nonneg)
    namespace["nonnegative_parameters"] = nonnegative
    names = tuple(name for shapes in info["problem"].values() for name in shapes)
    namespace["value_names"] = names
    namespace["slacks"] = info.get("slacks", {})
    for name in names:
        namespace[f"set_{name}"] = _recording_setter(generated, name, name in nonnegative)
    if info.get("inertia_desired") is not None:
        namespace["inertia_desired"] = tuple(info["inertia_desired"])
    if info.get("blocks") is not None:
        namespace["blocks"] = {name: int(size) for name, size in info["blocks"].items()}
    statistics = dict(info.get("code_statistics", {}))
    # the C library adds the bytes of its state, known once loaded
    memory = getattr(generated, "code_statistics", {}).get("memory")
    if memory is not None:
        statistics["memory"] = memory
    namespace["code_statistics"] = statistics
    end_build(folder, classname, options, convexity)
    return type(classname, (mixin, generated), namespace)


def settled_options(
    options: OptimizeOptions,
    convexity: Convexity | None,
    backend: str,
    inequalities: bool,
    matrix_inequalities: bool,
) -> OptimizeOptions:
    """The options of a solver once it is known whether its problem is convex: that of a convex
    problem leaves out the inertia and, unless ``affine_step`` says otherwise, takes the affine step;
    that of another problem takes the filter, unless ``line_search`` says otherwise or the filter
    does not accept the problem, the other options or the backend's loop.

    Args:
        options (OptimizeOptions): the options given.
        convexity (Convexity | None): what is known of the problem, ``None`` when it was not asked.
        backend (str): the backend.
        inequalities (bool): whether the problem has inequalities, scalar or matrix ones.
        matrix_inequalities (bool): whether it has matrix inequalities.

    Returns:
        OptimizeOptions: the options, with a value of ``affine_step`` and of ``line_search``.
    """
    convex = convexity is not None and convexity.convex
    line_search = options.line_search
    if line_search is None:
        accepted = (
            not options.affine_step
            and options.inertia_refinement
            and not matrix_inequalities
            and backend != "jax"
        )
        line_search = "filter" if accepted and not convex else "distance"
    options = dataclasses.replace(options, line_search=line_search)
    affine_step = options.affine_step
    if affine_step is None:
        # the JAX loop and the filter have no affine step
        affine_step = (
            convex and inequalities and backend != "jax" and options.line_search != "filter"
        )
    if not convex:
        return dataclasses.replace(options, affine_step=affine_step)
    return dataclasses.replace(
        options, affine_step=affine_step, convexity="assume", check_inertia=False
    )


def check_nonnegative(name: str, value: Any) -> None:
    """Refuse a negative value of a parameter declared with ``nonneg=True``."""
    if np.any(np.asarray(value) < 0):
        raise ValueError(f"{name} was declared with nonneg=True, but a value is negative")


def _recording_setter(generated: type, name: str, nonnegative: bool) -> Callable[[Any, Any], None]:
    """The method ``set_<name>`` of a parameter or variable, which records that it was called (for
    :meth:`OptimizerMixin.solve` to name the values never set) and, for a parameter declared
    nonnegative, checks its values."""
    setter = getattr(generated, f"set_{name}")

    @functools.wraps(setter)
    def recorded(self: Any, value: Any) -> None:
        if nonnegative:
            check_nonnegative(name, value)
        setter(self, value)
        self.__dict__.setdefault("_names_set", set()).add(name)

    return recorded


def refuse_curved_inequalities(
    variables: Sequence[Expression], inequalities: Sequence[Expression]
) -> None:
    """Check that slacks keep a problem convex: that every inequality is linear.

    Args:
        variables (Sequence[Expression]): the optimization variables.
        inequalities (Sequence[Expression]): expressions that must be nonnegative.

    Raises:
        ValueError: when the rules cannot prove that an inequality is linear.
    """
    curved = [
        str(k)
        for k, F in enumerate(inequalities, start=1)
        if not prove_convex(zeros(()), variables, [F], [], []).convex
    ]
    if curved:
        raise ValueError(
            'slack_inequalities=True and convexity="assume" need linear inequalities, and these '
            f"were not recognized as linear: {', '.join(curved)} (counting only the inequalities, "
            "from 1, in the order given). A slack turns a curved inequality F >= 0 into the curved "
            "equality F == s: the problem is then no longer convex, and the solver would not check it. "
            'Either leave out convexity="assume", or add slacks by hand to the linear '
            "inequalities only and start strictly inside the others. See "
            f"{SLACK_GUIDE}"
        )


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
    typical_instance: Mapping[str, Any] | None = None,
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
    with their shapes), ``slack1_``, ``slack2_``, ... (with ``slack_inequalities``, the slacks of the
    inequality constraints), ``nu1_``, ``nu2_``, ... (duals of the equalities), ``Lambda1_``,
    ``Lambda2_``, ... (dual matrices of the matrix inequalities), ``u_`` (all primal
    variables, packed), ``F_``, ``G_``, ``lambda_``, ``nu_`` (all inequalities, equalities and
    their duals, packed), ``mu_`` (barrier parameter), ``Hess_`` (Newton matrix), ``dHess_`` and
    ``lHess_`` (its LDL factors, not with ``factorization="lu"``), ``Lf_u_`` and ``Lf_uu_`` (gradient and Hessian of the Lagrangian),
    ``b_`` and ``dx_`` (right-hand side and solution of the Newton system), ``addEye2HessianU_``
    and ``addEye2HessianEq_``.

    Args:
        objective (Any): scalar expression to minimize.
        variables (Sequence[Expression]): the optimization variables.
        constraints (Sequence[Expression]): constraints built with ``==``, ``>=`` and ``<=``,
            and matrix inequalities built with ``matrix_ge`` and ``matrix_le`` (symmetric
            matrices; a log-det barrier, not in TensCalc's solvers).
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
            outside one, a folder of the user), a path for another, ``False``
            for no cache (the files go to a temporary folder).
        typical_instance (Mapping[str, Any] | None): on the backend ``"c"`` with
            ``factorization="lu"``, the values of the parameters and of the variables (a start), by
            name, of a typical instance, from which the order of the pivots is chosen, as in
            :func:`~pytenscalc.solvers.equilibrium_solver.equilibrium`; ignored otherwise.

    Returns:
        type: the class (this function's body writes its code into ``folder``; its decorator
        loads it).
    """
    compiler = c_compiler(compiler, backend)
    folder = pedigrees.checkpoint(compiler=compiler).folder
    progress = start_build(classname, backend, options)
    objective = _scalar(objective, "objective")
    variables = list(variables)
    parameters = list(parameters)
    outputs = {name: as_expression(e) for name, e in (outputs or {}).items()}
    code = start_code(backend, [variables, parameters], options)
    output_expressions = list(outputs.values())

    parsed = parse_constraints(constraints)
    check_structure(
        {"variables": variables},
        {"constraints": list(constraints)},
        [Player(objective, ["variables"], ["constraints"])],
    )
    starts = list(variables)
    slacks: list[Expression] = []
    if options.slack_inequalities:
        # checked here, since the options of a problem proved convex also say "assume"
        if options.convexity == "assume":
            refuse_curved_inequalities(variables, parsed.inequalities)
        slacks, slack_starts = add_slacks(parsed)
        starts += slack_starts
    primal = variables + slacks
    convexity = None  # with convexity="ignore"
    if options.convexity == "assume":
        convexity = Convexity(True, proved=False)
    elif options.convexity == "detect":
        convexity = prove_convex(
            objective, primal, parsed.equalities, parsed.inequalities, parsed.matrix_inequalities
        )
    if convexity is not None:
        progress.info(convexity.describe())
    inequalities = bool(parsed.inequalities or parsed.matrix_inequalities)
    options = settled_options(
        options, convexity, backend, inequalities, bool(parsed.matrix_inequalities)
    )
    if options.affine_step:
        progress.info(AFFINE_STEP)
    if options.line_search == "filter":
        progress.info(FILTER)
    G = pack_expressions(parsed.equalities)
    F = pack_expressions(parsed.inequalities)

    # pack the primal variables
    expressions: list[Any] = [objective, G, F, parsed.matrix_inequalities, output_expressions]
    u = pack_variables(primal, "u__", expressions)
    objective, G, F, matrix_inequalities, output_expressions = expressions
    code.declare_set(u, "_set_u")
    code.declare_copy(u, pack_expressions(starts), "_init_primal")

    # dual variables
    nu = dual_vector("nu__", parsed.equalities, parsed.nu_placeholders, code, output_expressions)
    lambda_ = dual_vector(
        "lambda__", parsed.inequalities, parsed.lambda_placeholders, code, output_expressions
    )

    special = declare_ipm(code, u, objective, G, F, nu, lambda_, options, matrix_inequalities)
    if options.line_search == "filter" and G.size > 0:
        declare_restoration(code, special.pop("restoration"))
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
        "slacks": describe(slacks=slacks)["slacks"],
        "output_names": list(outputs),
        "convexity": None if convexity is None else dataclasses.asdict(convexity),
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
        info["matrix_inequalities"] = nM
    typical = None
    if typical_instance is not None and backend == "c" and options.factorization == "lu":
        typical = typical_inputs(code, typical_instance, options)
    write_solver(
        code, backend, classname, Path(folder), "optimize", options, info, compiler, typical
    )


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


def start_code(
    backend: str, groups: list[list[Expression]], options: OptimizeOptions
) -> Computation:
    """Check the backend and the variables and parameters, and declare their sets.

    Args:
        backend (str): the backend.
        groups (list[list[Expression]]): groups of variables, then the parameters; each gets a
            ``set_<name>`` method.
        options (OptimizeOptions): the options (their rules of the e-graph go to the code).

    Returns:
        Computation: the declarations.

    Raises:
        NotImplementedError: for ``precision="single"`` or ``"mixed"`` on the JAX backend.
    """
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS} (not {backend!r})")
    if backend == "jax" and options.precision != "double":
        raise NotImplementedError(
            "the JAX backend runs in double precision only (it switches on JAX's float64); "
            'use precision="single" with "c", "c-blocks" or a Python backend'
        )
    everything = [v for group in groups for v in group]
    for v in everything:
        if not isinstance(v, Expression) or v.kind != "variable":
            raise TypeError(f"variables and parameters must be variables (not {v!r})")
        if v.name.endswith("_"):
            raise ValueError(f"names ending in '_' are reserved for the solver ({v.name})")
    for v in (v for group in groups[:-1] for v in group):
        if v.nonneg:
            raise ValueError(
                f"{v.name} is a variable to optimize: write the constraint {v.name} >= 0 instead of"
                " declaring it with nonneg=True"
            )
    names = [v.name for v in everything]
    if len(set(names)) != len(names):
        raise ValueError("a name appears twice among the variables and parameters")
    code = Computation(options.code_precision)
    code.rewrite_rules = options.rewrite_rules
    code.rewrite_rounds = options.rewrite_rounds
    if options.rewrite_objective not in MEASURED_OBJECTIVES:
        code.rewrite_objective = options.rewrite_objective
    for v in everything:
        code.declare_set(v, f"set_{v.name}")
    return code


def dual_vector(
    name: str,
    constraints: list[Expression],
    placeholders: list[Expression],
    code: Computation,
    outputs: list[Expression],
) -> Expression:
    """Vector of the dual variables of constraints, set by the solver; its pieces replace the
    placeholders (``lambda1_``, ...) in the outputs, in place.

    Args:
        name (str): name of the vector variable.
        constraints (list[Expression]): the constraints, in order.
        placeholders (list[Expression]): their placeholders.
        code (Computation): where the set is declared.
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
    code: Computation,
    instance: Mapping[str, Any],
    options: OptimizeOptions,
    mu0: float = 1.0,
    initial_regularization: float = ADD_EYE_DEFAULT,
) -> dict[str, np.ndarray]:
    """The values of the input variables of a solver's computations at the start of a solve from
    a typical instance: the solver loop's initialization (:func:`~pytenscalc.solvers.ipm_solver.
    ipm_solve`: the primal variables, the scaling, the barrier parameter, the duals and the
    multiples of the identity), done with :func:`~pytenscalc.symbolic.evaluate.evaluate` on the
    sources of its copies.

    Args:
        code (Computation): the declarations of the solver.
        instance (Mapping[str, Any]): values of the parameters and of the variables (the start),
            by name.
        options (OptimizeOptions): the options.
        mu0 (float): the initial barrier parameter.
        initial_regularization (float): the initial multiples of the identity.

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
            values[sets[name].name] = np.asarray(initial_regularization)
    if "_set_add_eye_ineq" in sets:
        values[sets["_set_add_eye_ineq"].name] = np.asarray(0.0)
    return values


def write_code(
    code: Computation,
    backend: str,
    classname: str,
    folder: Path,
    variant: str,
    options: OptimizeOptions,
    sizes: tuple[int, int, int] | list[int],
    inertia_desired: tuple[int, int] | list[int] | None = None,
    compiler: str | None = None,
    typical: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Generate the code of the computations into a folder, without loading it; on the C
    backend, with the solver loop in C (:mod:`pytenscalc.solvers.ipm_solver_c`), compiled.

    Args:
        code (Computation): the declarations.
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

    Returns:
        dict[str, Any]: the statistics of the code generation
        (:mod:`~pytenscalc.codegen.core.statistics`): those of ``code.statistics``, and the
        ``files``; on the C backend, those of :func:`~pytenscalc.codegen.backends.c.build_c`.
        With a measured ``rewrite_objective``, also ``rewrite_choice``
        (:func:`choose_rewrite_objective`).
    """
    folder.mkdir(parents=True, exist_ok=True)
    choice = {}
    if options.rewrite_objective in MEASURED_OBJECTIVES:
        choice = {"rewrite_choice": choose_rewrite_objective(code, backend, options, typical)}
    if backend in VALUE_FORMATS or backend == "jax":
        path = folder / f"{classname}.py"
        write_python(code, classname, path, _value_format(backend))
        files = file_statistics([path, path.with_suffix(".pkl")])
        return {**code.statistics, "files": files, **choice}
    sizes = tuple(sizes)
    inertia = None if inertia_desired is None else tuple(inertia_desired)
    dual_matrices = any(d.name == "_get_min_dual_matrices" for d in code.gets)
    loop, prototype = generate_ipm_loop(classname, variant, options, sizes, inertia, dual_matrices)
    interface = build_c(
        code,
        classname,
        folder,
        compiler or C_COMPILER,
        flags=None if options.c_flags is None else tuple(options.c_flags),
        extra_source=loop,
        extra_header=prototype,
        extra_flags=verbose_flags(classname, options),
        blocks=backend == "c-blocks",
        typical_inputs=typical,
        options=options.c_options(),
    )
    return {**interface["statistics"], **choice}


def choose_rewrite_objective(
    code: Computation,
    backend: str,
    options: OptimizeOptions,
    typical: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Generate the code of a computation with each estimate the e-graph can minimize
    (:data:`~pytenscalc.codegen.core.rewrites.OBJECTIVES`), and set ``code.rewrite_objective`` to
    the one whose code is best by the measure of ``options.rewrite_objective``:
    ``"measured_memory"`` (memory slots on the C backends, entries of the graph on the Python
    ones) or ``"measured_code_size"`` (bytes of the source). Ties go to the first estimate
    (``"estimated_operations"``).

    Args:
        code (Computation): the declarations; its ``rewrite_objective`` is set.
        backend (str): the backend, as in :func:`write_code`.
        options (OptimizeOptions): the options (the measure, and those of the C generators).
        typical (dict[str, np.ndarray] | None): see :func:`write_code`.

    Returns:
        dict[str, Any]: ``measure`` (the option), ``candidates`` (for each estimate, its
        ``memory`` and ``source_bytes``) and ``chosen``.
    """
    candidates: dict[str, dict[str, int]] = {}
    for objective in OBJECTIVES:
        code.rewrite_objective = objective
        if backend in VALUE_FORMATS or backend == "jax":
            source = generate_python(code, "Measure", _value_format(backend))
            memory = int(code.statistics["graph"]["entries"])
        else:
            if backend == "c-blocks":
                generated = generate_c_blocks(code, "measure", options=options.c_options())
            else:
                generated = generate_c(
                    code, "measure", typical_inputs=typical, options=options.c_options()
                )
            source = generated.source
            memory = int(generated.slot_count + generated.single_count)
        candidates[objective] = {"memory": memory, "source_bytes": len(source.encode())}
    key = "memory" if options.rewrite_objective == "measured_memory" else "source_bytes"
    chosen = min(OBJECTIVES, key=lambda objective: candidates[objective][key])
    code.rewrite_objective = chosen
    return {"measure": options.rewrite_objective, "candidates": candidates, "chosen": chosen}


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
