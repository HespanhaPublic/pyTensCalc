"""Python/numpy code generation (phase 2.1, analogue of TensCalc's ``class2compute``).

:func:`compile_python` writes the source of a Python class with

- one ``set_*`` method per set, which stores the value and invalidates the groups that depend on it;
- one ``get_*`` method per get, which computes the invalid groups it needs and returns the values;
- one method per copy, which computes its sources, then assigns them to the destinations;
- one ``_group<g>`` method per dependency group, with one numpy statement per node.

How the values are stored, and the statements of the operations on them, come from a value format
(:mod:`pytenscalc.codegen.backends.python.formats`); the default, :class:`DenseFormat`, stores dense
arrays. The generated module only imports numpy and
:mod:`pytenscalc.codegen.backends.python.runtime`.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

from ...core.csparse import CSparse, Graph
from .formats import DenseFormat, ValueFormat


def generate_python(
    code: CSparse, classname: str, value_format: type[ValueFormat] = DenseFormat
) -> str:
    """Source of a Python class that performs the computations declared in ``code``.

    Args:
        code (CSparse): the declarations.
        classname (str): name of the class.
        value_format (type[ValueFormat]): how the class stores its values.

    Returns:
        str: the source of a module defining the class (with a format that keeps data out of the
        source, it needs the data of :func:`generate_python_with_data`).
    """
    return generate_python_with_data(code, classname, value_format)[0]


def generate_python_with_data(
    code: CSparse, classname: str, value_format: type[ValueFormat] = DenseFormat
) -> tuple[str, dict[str, Any]]:
    """Source of a Python class that performs the computations declared in ``code``, and the data
    it reads from its global ``_DATA`` (:meth:`ValueFormat.data`).

    Args:
        code (CSparse): the declarations.
        classname (str): name of the class.
        value_format (type[ValueFormat]): how the class stores its values.

    Returns:
        tuple[str, dict[str, Any]]: the source of a module defining the class, and the data.
    """
    code = value_format.rewrite(code)
    graph: Graph = code.graph()
    writer = value_format(code, graph)

    def value(k: int) -> str:
        node = graph.nodes[k]
        if node.kind == "variable":
            return f"self._input_{node.name}"
        return f"self._v{k}"

    group_methods = []
    for g, members in enumerate(graph.groups):
        if writer.jit_groups:
            group_methods.append(_jitted_group(writer, graph, g, members, value))
            continue
        lines = [f"    def _group{g}(self) -> None:"]
        for k in members:
            args = [value(i) for i in graph.operands[k]]
            lines.append("        " + writer.statement(graph.nodes[k], value(k), args))
        lines.append(f"        self._valid[{g}] = True")
        group_methods.append("\n".join(lines))

    def invalidate(names: set[str], indent: str) -> list[str]:
        groups = [g for g, inputs in enumerate(graph.group_inputs) if inputs & names]
        return [f"{indent}self._valid[{g}] = False" for g in groups]

    def compute(output: str, indent: str) -> list[str]:
        return [
            f"{indent}if not self._valid[{g}]:\n{indent}    self._group{g}()"
            for g in graph.output_groups[output]
        ]

    methods = []
    for declaration in code.sets:
        variable = declaration.variable
        lines = [
            f"    def {declaration.name}(self, value: Any) -> None:",
            f'        """Set {variable.name}, shape {variable.shape}."""',
        ]
        if variable.structure is not None:
            # the free entries, given as themselves or as the structured matrix
            lines.append(
                f"        value = structured_value({variable.name!r}, value, "
                f"Structure({variable.structure.shape!r}, {variable.structure.pattern!r}))"
            )
        lines += [
            f"        value = {writer.convert('value')}",
            f"        if value.shape != {variable.shape!r}:",
            (
                f"            raise ValueError(f'{variable.name} must have shape "
                f"{variable.shape}, not {{value.shape}}')"
            ),
            f"        self._input_{variable.name} = {writer.store(variable, 'value')}",
        ]
        lines += invalidate({variable.name}, "        ")
        methods.append("\n".join(lines))
    for declaration in code.gets:
        lines = [f"    def {declaration.name}(self) -> Any:"]
        lines.append(f'        """Values of {len(declaration.expressions)} expression(s)."""')
        lines += compute(declaration.name, "        ")
        results = [value(graph.index[e.key]) for e in declaration.expressions]
        outputs = [writer.output(e, r) for e, r in zip(declaration.expressions, results)]
        if len(outputs) == 1:
            lines.append(f"        return {outputs[0]}")
        else:
            lines.append("        return (" + ", ".join(outputs) + ")")
        methods.append("\n".join(lines))
    for declaration in code.copies:
        lines = [f"    def {declaration.name}(self) -> None:"]
        lines.append('        """Copy the values of the sources to the destinations."""')
        lines += compute(declaration.name, "        ")
        pairs = zip(declaration.sources, declaration.destinations)
        for k, (source, destination) in enumerate(pairs):
            stored = writer.copy(source, destination, value(graph.index[source.key]))
            lines.append(f"        source{k} = {stored}")
        for k, destination in enumerate(declaration.destinations):
            lines.append(f"        self._input_{destination.name} = source{k}")
        lines += invalidate({d.name for d in declaration.destinations}, "        ")
        methods.append("\n".join(lines))

    initial = [
        "    def __init__(self) -> None:",
        f"        self._valid = [False] * {len(graph.groups)}",
    ]
    initial += [
        f"        self._input_{v.name} = {writer.initial(v)}" for v in code.input_variables()
    ]

    header = [
        f'"""Generated by pytenscalc: class {classname}."""',
        "",
        "from typing import Any",
        "",
        "import numpy as np",
        "",
        "from pytenscalc.codegen.backends.python import runtime",
        "from pytenscalc.symbolic.node import Structure",
        "from pytenscalc.symbolic.structured import structured_value",
        "from pytenscalc.symbolic.affine import AffineBlock  # in the parameters of runtime.Node",
        *writer.imports,
        "",
        "",
        *(_DATA_LOADER if writer.data_values else []),
        f"class {classname}:",
        (
            f'    """Computation with {len(code.sets)} sets, {len(code.gets)} gets and '
            f'{len(code.copies)} copies ({len(graph.groups)} dependency groups)."""'
        ),
        "",
    ]
    description = []
    if writer.jit_groups:
        # what the JAX solver loop needs to carry the state and keep the groups' laziness
        # (pytenscalc.solvers.ipm_solver_jax)
        names = tuple(v.name for v in code.input_variables())
        input_groups = {
            name: tuple(g for g, inputs in enumerate(graph.group_inputs) if name in inputs)
            for name in names
        }
        group_values = tuple(tuple(value(k) for k in members) for members in graph.groups)
        description = [
            f"    _INPUTS = {names!r}",
            f"    _INPUT_GROUPS = {input_groups!r}",
            f"    _GROUP_VALUES = {tuple(tuple(v[5:] for v in g) for g in group_values)!r}",
            "",
        ]
    body = "\n\n".join(["\n".join(initial)] + methods + group_methods)
    source = "\n".join(header + description + writer.constants + [""]) + "\n" + body + "\n"
    return source, writer.data_values


def _jitted_group(writer: ValueFormat, graph: Graph, g: int, members: list[int], value: Any) -> str:
    """Methods of a dependency group whose format jits it (:attr:`ValueFormat.jit_groups`): a
    pure function ``_pure<g>`` of the values the group reads, jitted, which returns the values of
    its members, and the method ``_group<g>``, which calls it and stores them.

    Args:
        writer (ValueFormat): the format.
        graph (Graph): the vectorized graph.
        g (int): the group.
        members (list[int]): its nodes.
        value (Any): the stored value of a node, by its index (``self._v<k>``).

    Returns:
        str: the source of the two methods.
    """
    inside = set(members)
    reads = sorted({i for k in members for i in graph.operands[k] if i not in inside})

    def local(k: int) -> str:
        return value(k).replace("self.", "")

    lines = [
        "    @classmethod",
        "    @functools.partial(jax.jit, static_argnums=0)",
        f"    def _pure{g}(cls{''.join(', ' + local(i) for i in reads)}) -> tuple:",
    ]
    for k in members:
        args = [local(i) for i in graph.operands[k]]
        statement = writer.statement(graph.nodes[k], local(k), args)
        # class-level constants
        statement = statement.replace("self._C", "cls._C").replace("self._D", "cls._D")
        lines.append("        " + statement)
    lines.append("        return (" + "".join(local(k) + ", " for k in members) + ")")
    stored = "".join(value(k) + ", " for k in members)
    lines += [
        "",
        f"    def _group{g}(self) -> None:",
        f"        ({stored}) = self._pure{g}({', '.join(value(i) for i in reads)})",
        f"        self._valid[{g}] = True",
    ]
    return "\n".join(lines)


# lines of a generated module whose format keeps data out of the source: compile_python provides
# _DATA; a saved module imported on its own reads it from the pickle file next to it
_DATA_LOADER = [
    "try:",
    "    _DATA",
    "except NameError:",
    "    import pickle",
    "    from pathlib import Path",
    "",
    '    _DATA = pickle.loads(Path(__file__).with_suffix(".pkl").read_bytes())',
    "",
    "",
]


def compile_python(
    code: CSparse,
    classname: str,
    path: str | Path | None = None,
    value_format: type[ValueFormat] = DenseFormat,
) -> type:
    """Generate the Python class of a computation and load it.

    Args:
        code (CSparse): the declarations.
        classname (str): name of the class.
        path (str | Path | None): file where to save the source (optional); the data of the
            format, if any, goes next to it, pickled, with the suffix ``.pkl``.
        value_format (type[ValueFormat]): how the class stores its values.

    Returns:
        type: the class; ``classname()`` creates an instance.
    """
    source, data = generate_python_with_data(code, classname, value_format)
    if path is not None:
        _save(source, data, Path(path))
    return _load_source(source, data, classname, str(path or f"<{classname}>"))


def write_python(
    code: CSparse,
    classname: str,
    path: str | Path,
    value_format: type[ValueFormat] = DenseFormat,
) -> None:
    """Generate the Python class of a computation and save it, without loading it (load it with
    :func:`load_python`).

    Args:
        code (CSparse): the declarations.
        classname (str): name of the class.
        path (str | Path): file where to save the source; the data of the format, if any, goes
            next to it, pickled, with the suffix ``.pkl``.
        value_format (type[ValueFormat]): how the class stores its values.
    """
    source, data = generate_python_with_data(code, classname, value_format)
    _save(source, data, Path(path))


def _save(source: str, data: dict[str, Any], path: Path) -> None:
    """Write generated source, and its data if any (pickled, with the suffix ``.pkl``)."""
    path.write_text(source)
    if data:
        path.with_suffix(".pkl").write_bytes(pickle.dumps(data))


def load_python(path: str | Path, classname: str) -> type:
    """Load a class saved by :func:`compile_python` (its source, and its data if any).

    Args:
        path (str | Path): the file of the source.
        classname (str): name of the class.

    Returns:
        type: the class; ``classname()`` creates an instance.
    """
    path = Path(path)
    data_file = path.with_suffix(".pkl")
    data = pickle.loads(data_file.read_bytes()) if data_file.exists() else {}
    return _load_source(path.read_text(), data, classname, str(path))


def _load_source(source: str, data: Any, classname: str, filename: str) -> type:
    """Run generated source and return its class.

    Args:
        source (str): the source.
        data (Any): the data of the value format (``_DATA`` in the source).
        classname (str): name of the class.
        filename (str): file name shown in tracebacks.

    Returns:
        type: the class.
    """
    namespace: dict[str, Any] = {"__name__": f"pytenscalc_generated_{classname}", "_DATA": data}
    # runs the generated code
    program = compile(source, filename, "exec")
    exec(program, namespace)  # noqa: S102
    return namespace[classname]
