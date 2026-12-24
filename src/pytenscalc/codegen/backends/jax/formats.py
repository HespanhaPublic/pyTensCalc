"""The JAX value format: the generated class of the Python backend, with JAX
arrays as values and ``jax.numpy`` statements.

The class keeps its ``_valid`` flags, which are plain Python values while JAX traces a method, so
the laziness of the dependency groups also works inside a traced function: a get emits only the
groups that are invalid, and a set invalidates only those that depend on it.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from ....symbolic.affine import expand_index, expand_subscripts
from ....symbolic.constructors import constant_array
from ....symbolic.node import FACTORIZATION_KINDS, Expression
from ..python.formats import ValueFormat, _einsum_subscripts

# kinds whose value is a factorization (jax_runtime.JaxFactor)
_FACTORIZATIONS = FACTORIZATION_KINDS


def _array_literal(array: np.ndarray) -> str:
    return f"jnp.array({array.ravel().tolist()!r}, dtype=float).reshape({array.shape!r})"


class JaxFormat(ValueFormat):
    """Dense JAX arrays of the nodes' shapes, in float64: ``jnp.einsum`` for ``tprod``, dense
    factorizations (:class:`pytenscalc.codegen.backends.jax.jax_runtime.JaxFactor`: an LU with
    partial pivoting for ``ldl``, ``lu`` and ``lu_sym``, as the dense reference, and a Cholesky
    factorization; ``ldl_l`` and ``ldl_d`` from an LDL without pivoting in a ``lax.fori_loop``,
    whose ``d`` gives the inertia), and the JAX version of each componentwise function (generating code
    with a function that has none is an error).

    Sets store a copy of the value as a JAX array; gets return the values as they are (JAX arrays
    are immutable, so no copies are needed).
    """

    name: ClassVar[str] = "jax"
    imports: ClassVar[tuple[str, ...]] = (
        "",
        "import functools",
        "",
        "import jax",
        "import jax.numpy as jnp",
        "",
        "from pytenscalc.codegen.backends.jax import jax_runtime",
    )
    jit_groups: ClassVar[bool] = True

    def statement(self, node: Expression, target: str, args: list[str]) -> str:
        return f"{target} = {self._value(node, args)}"

    def _value(self, node: Expression, args: list[str]) -> str:
        """Expression of the value of a node."""
        kind = node.kind
        shape = node.shape
        if kind == "constant":
            return self.constant(_array_literal(constant_array(node)))
        if kind == "zeros":
            return self.constant(f"jnp.zeros({shape!r})")
        if kind == "ones":
            return self.constant(f"jnp.ones({shape!r})")
        if kind == "eye":
            half = int(np.prod(shape[: len(shape) // 2], dtype=int))
            return self.constant(f"jnp.eye({half}).reshape({shape!r})")
        if kind == "tprod":
            subscripts = _einsum_subscripts(node)
            return f"jnp.einsum({subscripts!r}, {', '.join(args)}).reshape({shape!r})"
        if kind == "plus":
            terms = ""
            for k, (arg, sign) in enumerate(zip(args, node.op_parameters)):
                if k == 0:
                    terms = arg if sign > 0 else f"-{arg}"
                else:
                    terms += f" + {arg}" if sign > 0 else f" - {arg}"
            return f"jnp.broadcast_to({terms}, {shape!r})"
        if kind == "subsref":
            index = (
                "np.ix_(" + ", ".join(repr(expand_index(s).tolist()) for s in node.parameters) + ")"
            )
            return f"{args[0]}[{self.constant(index)}]"
        if kind == "reshape":
            return f"{args[0]}.reshape({shape!r})"
        if kind == "vec2tensor":
            axis, new_dims, subscripts = node.parameters
            columns = expand_subscripts(subscripts, len(new_dims)).T
            index = "(" + "slice(None), " * axis
            index += "".join(f"np.array({c.tolist()!r}, dtype=int), " for c in columns) + ")"
            zeros = self.constant(f"jnp.zeros({shape!r})")
            return f"{zeros}.at[{self.constant(index)}].set({args[0]})"
        if kind == "cat":
            return f"jnp.concatenate([{', '.join(args)}], axis={node.parameters})"
        if kind in ("as_dense", "iszero", "ispositive", "ispositivedefinite"):
            return args[0]
        if kind == "ctranspose":
            return f"{args[0]}.T"
        if kind == "sum_squares":
            return f"jnp.sum(jnp.square({args[0]}))"
        if kind == "norminf":
            operand_size = int(np.prod(node.operands[0].shape, dtype=np.int64))
            return f"jnp.max(jnp.abs({args[0]}))" if operand_size else "jnp.zeros(())"
        if kind in ("min", "max", "all", "any"):
            axes = tuple(node.parameters)
            return f"jnp.{kind}({args[0]}, axis={axes!r}).astype(float)"
        if kind == "min2":
            return f"jnp.broadcast_to(jnp.minimum({args[0]}, {args[1]}), {shape!r})"
        if kind == "max2":
            return f"jnp.broadcast_to(jnp.maximum({args[0]}, {args[1]}), {shape!r})"
        if kind == "where":
            test = "!=" if node.parameters else "=="
            return f"jnp.where({args[0]} {test} 0, {args[1]}, 0.0)"
        if kind == "largest_step":
            return f"jax_runtime.largest_step({args[0]}, {args[1]})"
        if kind == "rdivide":
            return f"jnp.broadcast_to({args[0]} / {args[1]}, {shape!r})"
        if kind == "mrdivide":
            rows = node.operands[0].shape[0]
            return (
                f"jnp.linalg.solve({args[1]}.T, {args[0]}.reshape({rows}, -1)).reshape({shape!r})"
            )
        if kind == "componentwise":
            name, parameters = node.parameters
            from ....symbolic.componentwise import function

            if function(name).jax_function is None:
                raise ValueError(
                    f"componentwise function {name!r} has no JAX version: "
                    "give jax_function to register()"
                )
            jax_function = self.constant(
                f"staticmethod(jax_runtime.componentwise_function({name!r}))"
            )
            extra = "".join(f", {p!r}" for p in parameters)
            return f"{jax_function}({args[0]}{extra})"
        if kind in _FACTORIZATIONS:
            return f"jax_runtime.factorize({kind!r}, {args[0]})"
        if kind == "solve":
            if node.operands[0].kind in _FACTORIZATIONS:
                return f"{args[0]}.solve({args[1]})"
            return f"jax_runtime.factorize('lu', {args[0]}).solve({args[1]})"
        if kind in ("inv", "det", "logdet"):
            return f"{args[0]}.{kind}()"
        if kind == "traceinv":
            return f"jnp.trace({args[0]}.inv())"
        if kind == "ldl_l":
            return f"{args[0]}.ldl_factors()[0]"
        if kind == "ldl_d":
            return f"{args[0]}.ldl_factors()[1]"
        if kind == "lu_l":
            return f"{args[0]}.lu_factors()[0]"
        if kind == "lu_u":
            return f"{args[0]}.lu_factors()[1]"
        if kind == "lu_d":
            return f"jnp.diagonal({args[0]}.lu_factors()[1])"
        raise NotImplementedError(f"the JAX backend does not implement {kind!r}")

    def initial(self, variable: Expression) -> str:
        # float64 and not weakly typed, as the values a solve returns (or jit would compile again)
        return f"jnp.full({variable.shape!r}, jnp.nan, dtype=float)"

    def convert(self, value: str) -> str:
        return f"jnp.asarray({value}, dtype=float)"

    def store(self, variable: Expression, value: str) -> str:
        return f"jnp.array({value})"

    def output(self, node: Expression, value: str) -> str:
        return value

    def copy(self, source: Expression, destination: Expression, value: str) -> str:
        return value
