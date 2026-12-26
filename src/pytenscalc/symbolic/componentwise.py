"""Functions applied to each entry of a tensor (TensCalc's ``componentwise``).

TensCalc stores MATLAB function handles in the expression. Here each function is registered once
under a name, with its numpy implementation, a C template and its derivative, so that expressions
stay hashable and every backend (numpy, C, JAX) can translate them. Users can register their own
functions with :func:`register`.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .constructors import as_expression, ones, zeros
from .node import Expression


@dataclass(frozen=True)
class ComponentwiseFunction:
    """A function applied to each entry of a tensor.

    Attributes:
        name (str): name under which it is registered.
        numpy_function (Callable[..., np.ndarray]): ``f(x, *parameters)`` on numpy arrays.
        c_template (Callable[..., str]): ``c(argument, *parameters)``: C expression for one entry,
            given the C expression of the argument.
        derivative (Callable[..., Expression] | None): ``d(x, *parameters)``: Expression with the
            derivative at the entries of the Expression ``x``; None when not differentiable.
        zero_at_zero (bool): whether ``f(0) == 0`` (sparse tensors stay sparse).
        jax_function (Callable[..., Any] | None): ``f(x, *parameters)`` on JAX arrays, for the JAX
            backend; None when not given (generating JAX code that uses the function is then an
            error).
    """

    name: str
    numpy_function: Callable[..., np.ndarray]
    c_template: Callable[..., str]
    derivative: Callable[..., Expression] | None
    zero_at_zero: bool
    jax_function: Callable[..., Any] | None = None


_REGISTRY: dict[str, ComponentwiseFunction] = {}


def register(
    name: str,
    numpy_function: Callable[..., np.ndarray],
    c_template: Callable[..., str] | str,
    derivative: Callable[..., Expression] | None = None,
    jax_function: Callable[..., Any] | None = None,
) -> None:
    """Register a componentwise function.

    Args:
        name (str): its name, used by :func:`componentwise`.
        numpy_function (Callable[..., np.ndarray]): ``f(x, *parameters)`` on numpy arrays.
        c_template (Callable[..., str] | str): C expression for one entry: either a function of
            the argument's C expression (and the parameters), or a string where ``{x}`` stands for
            the argument, put in parentheses, e.g. ``"exp({x})"`` or ``"{x} * {x}"``.
        derivative (Callable[..., Expression] | None): ``d(x, *parameters)`` returning an
            Expression with the derivative, e.g. ``lambda x: componentwise(x, "cos")`` for sin.
        jax_function (Callable[..., Any] | None): ``f(x, *parameters)`` on JAX arrays, needed only
            by the JAX backend, e.g. ``lambda x: jax.numpy.sin(x)``.
    """
    if isinstance(c_template, str):
        template = c_template

        def c_function(argument: str, *parameters: Any) -> str:
            return template.format(x=f"({argument})", p=parameters)

    else:
        c_function = c_template
    try:
        with np.errstate(all="ignore"):
            zero_at_zero = bool(numpy_function(np.zeros(())) == 0)
    except TypeError:  # needs parameters: assume f(0) != 0
        zero_at_zero = False
    _REGISTRY[name] = ComponentwiseFunction(
        name, numpy_function, c_function, derivative, zero_at_zero, jax_function
    )


def function(name: str) -> ComponentwiseFunction:
    """The registered function with a given name.

    Args:
        name (str): its name.

    Returns:
        ComponentwiseFunction: the function.
    """
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(f"unknown componentwise function {name!r}") from None


def componentwise(x: Any, name: str, *parameters: float) -> Expression:
    """Apply a registered function to each entry of a tensor.

    Args:
        x (Any): the tensor.
        name (str): the name of a registered function.
        *parameters (float): its numeric parameters (e.g. the exponent of ``power``).

    Returns:
        Expression: tensor with the shape of ``x``.
    """
    function(name)
    x = as_expression(x)
    parameters = tuple(float(p) for p in parameters)
    return Expression("componentwise", x.shape, (name, parameters), (x,))


# ----------------------------------------------------------------------
# Built-in functions (TensCalc's Tcalculus methods)
# ----------------------------------------------------------------------


def _c(template: str) -> Callable[..., str]:
    def c_function(argument: str, *parameters: Any) -> str:
        return template.replace("%s", f"({argument})")

    return c_function


def _zero_derivative(x: Expression, *parameters: float) -> Expression:
    return zeros(x.shape)


def _with_errors_ignored(numpy_function: Callable[..., np.ndarray]) -> Callable[..., np.ndarray]:
    def wrapped(x: np.ndarray, *parameters: float) -> np.ndarray:
        with np.errstate(all="ignore"):
            return numpy_function(x, *parameters)

    return wrapped


def _heaviside(x: np.ndarray) -> np.ndarray:
    return np.heaviside(x, 0.5)


def _lngamma(x: np.ndarray) -> np.ndarray:
    def lgamma(value: float) -> float:
        try:
            return math.lgamma(value)
        except ValueError:  # poles at 0, -1, -2, ...
            return math.inf

    return np.vectorize(lgamma, otypes=[float])(x)


def _to_single(x: np.ndarray) -> np.ndarray:
    return np.asarray(x).astype(np.float32)[()]


def _to_double(x: np.ndarray) -> np.ndarray:
    return np.asarray(x).astype(np.float64)[()]


_BUILTINS: list[tuple[str, Callable[..., np.ndarray], str, Callable[..., Expression] | None]] = [
    ("exp", np.exp, "exp(%s)", lambda x: componentwise(x, "exp")),
    ("log", np.log, "log(%s)", lambda x: 1 / x),
    ("sin", np.sin, "sin(%s)", lambda x: componentwise(x, "cos")),
    ("cos", np.cos, "cos(%s)", lambda x: -componentwise(x, "sin")),
    ("tan", np.tan, "tan(%s)", lambda x: componentwise(x, "sec2")),
    (
        "sec2",
        lambda x: 1 / np.cos(x) ** 2,
        "1/(cos(%s)*cos(%s))",
        lambda x: 2 * componentwise(x, "sec2") * componentwise(x, "tan"),
    ),
    ("atan", np.arctan, "atan(%s)", lambda x: componentwise(x, "datan")),
    # (unlike TensCalc, the chains of derivatives below never end, so derivatives of any order
    # are available)
    (
        "datan",
        lambda x: 1 / (1 + x**2),
        "1/(1+%s*%s)",
        lambda x: -2 * x * componentwise(componentwise(x, "datan"), "square"),
    ),
    (
        "ddatan",
        lambda x: -2 * x / (1 + x**2) ** 2,
        "-2*%s/((1+%s*%s)*(1+%s*%s))",
        lambda x: (
            (6 * componentwise(x, "square") - 2) * componentwise(componentwise(x, "datan"), "cube")
        ),
    ),
    ("square", lambda x: x**2, "%s*%s", lambda x: 2 * x),
    ("cube", lambda x: x**3, "%s*%s*%s", lambda x: 3 * componentwise(x, "square")),
    ("sqrt", np.sqrt, "sqrt(%s)", lambda x: 0.5 / componentwise(x, "sqrt")),
    ("round", np.round, "round(%s)", _zero_derivative),
    ("ceil", np.ceil, "ceil(%s)", _zero_derivative),
    ("floor", np.floor, "floor(%s)", _zero_derivative),
    ("abs", np.abs, "fabs(%s)", lambda x: componentwise(x, "sign")),
    ("sign", np.sign, "(%s>0)?1:((%s<0)?-1:%s)", _zero_derivative),
    # 0 at NaN in C, on purpose: the solvers count pivots with it, and a NaN pivot counts as missing
    ("heaviside", _heaviside, ".5*((%s>0)+(%s>=0))", _zero_derivative),
    ("relu", lambda x: np.maximum(x, 0), "(%s<=0)?0:%s", lambda x: componentwise(x, "heaviside")),
    (
        "softplus",
        lambda x: np.logaddexp(0, x),
        "log(1+exp(%s))",
        lambda x: componentwise(x, "sigmoid"),
    ),
    (
        "sigmoid",
        lambda x: 1 / (1 + np.exp(-x)),
        "1/(1+exp(-%s))",
        lambda x: componentwise(x, "dsigmoid"),
    ),
    (
        "dsigmoid",
        lambda x: 1 / (2 + np.exp(x) + np.exp(-x)),
        "1/(2+exp(%s)+exp(-%s))",
        lambda x: componentwise(x, "dsigmoid") * (1 - 2 * componentwise(x, "sigmoid")),
    ),
    (
        "normpdf",
        lambda x: np.exp(-(x**2) / 2) / np.sqrt(2 * np.pi),
        "exp(-%s*%s/2)/sqrt(2*M_PI)",
        lambda x: -x * componentwise(x, "normpdf"),
    ),
    ("lngamma", _lngamma, "lgamma(%s)", None),
    # conversions between precisions: the values computed from single ones are single
    ("single", _to_single, "(float)%s", lambda x: ones(x.shape)),
    ("double", _to_double, "(double)%s", lambda x: ones(x.shape)),
]


def _jnp() -> Any:
    """``jax.numpy``, imported when a JAX version of a built-in is first called (so that this
    module does not need JAX)."""
    import jax.numpy as jnp  # pyright: ignore[reportMissingImports]

    return jnp


def _gammaln(x: Any) -> Any:
    import jax.scipy.special  # pyright: ignore[reportMissingImports]

    return jax.scipy.special.gammaln(x)


# JAX versions of the built-ins, by name (those written with arithmetic only work on any array)
_JAX_BUILTINS: dict[str, Callable[..., Any]] = {
    "exp": lambda x: _jnp().exp(x),
    "log": lambda x: _jnp().log(x),
    "sin": lambda x: _jnp().sin(x),
    "cos": lambda x: _jnp().cos(x),
    "tan": lambda x: _jnp().tan(x),
    "sec2": lambda x: 1 / _jnp().cos(x) ** 2,
    "atan": lambda x: _jnp().arctan(x),
    "sqrt": lambda x: _jnp().sqrt(x),
    "round": lambda x: _jnp().round(x),
    "ceil": lambda x: _jnp().ceil(x),
    "floor": lambda x: _jnp().floor(x),
    "abs": lambda x: _jnp().abs(x),
    "sign": lambda x: _jnp().sign(x),
    "heaviside": lambda x: _jnp().heaviside(x, 0.5),
    "relu": lambda x: _jnp().maximum(x, 0),
    "softplus": lambda x: _jnp().logaddexp(0, x),
    "sigmoid": lambda x: 1 / (1 + _jnp().exp(-x)),
    "dsigmoid": lambda x: 1 / (2 + _jnp().exp(x) + _jnp().exp(-x)),
    "normpdf": lambda x: _jnp().exp(-(x**2) / 2) / math.sqrt(2 * math.pi),
    "lngamma": _gammaln,
    "single": lambda x: _jnp().asarray(x, dtype="float32"),
    "double": lambda x: _jnp().asarray(x, dtype="float64"),
}

for _name, _numpy_function, _template, _derivative in _BUILTINS:
    _REGISTRY[_name] = ComponentwiseFunction(
        _name,
        _with_errors_ignored(_numpy_function),
        _c(_template),
        _derivative,
        bool(_with_errors_ignored(_numpy_function)(np.zeros(())) == 0),
        # the others (datan, ddatan, square, cube) are arithmetic, so their numpy version works
        _JAX_BUILTINS.get(_name, _numpy_function),
    )

_REGISTRY["power"] = ComponentwiseFunction(
    "power",
    _with_errors_ignored(lambda x, p: np.power(x, p)),
    lambda argument, p: f"pow({argument},{p!r})",
    lambda x, p: p * componentwise(x, "power", p - 1) if p - 1 != 0 else p * ones(x.shape),
    True,
    lambda x, p: _jnp().power(x, p),
)


def _with_domain(x: Any, name: str, nonneg: bool) -> Expression:
    """A function defined only for nonnegative numbers, with what the user says of its argument."""
    result = componentwise(x, name)
    result.argument_nonneg = nonneg
    return result


def _make_function(name: str) -> Callable[[Any], Expression]:
    def apply(x: Any) -> Expression:
        return componentwise(x, name)

    apply.__name__ = name
    apply.__doc__ = f"Apply ``{name}`` to each entry of a tensor."
    return apply


exp = _make_function("exp")


def log(x: Any, *, nonneg: bool = False) -> Expression:
    """Apply ``log`` to each entry of a tensor.

    Args:
        x (Any): the tensor.
        nonneg (bool): declare that ``x`` is nonnegative at every point that the solver visits, for
            a reason that the build cannot find. It only prevents the warning
            :class:`~pytenscalc.solvers.structure.DomainWarning`: it changes no value, and nothing
            checks it.

    Returns:
        Expression: tensor with the shape of ``x``.
    """
    return _with_domain(x, "log", nonneg)


def sqrt(x: Any, *, nonneg: bool = False) -> Expression:
    """Apply ``sqrt`` to each entry of a tensor.

    Args:
        x (Any): the tensor.
        nonneg (bool): declare that ``x`` is nonnegative, as in :func:`log`.

    Returns:
        Expression: tensor with the shape of ``x``.
    """
    return _with_domain(x, "sqrt", nonneg)


sin = _make_function("sin")
cos = _make_function("cos")
tan = _make_function("tan")
atan = _make_function("atan")
square = _make_function("square")
cube = _make_function("cube")
round = _make_function("round")
ceil = _make_function("ceil")
floor = _make_function("floor")
abs = _make_function("abs")
sign = _make_function("sign")
heaviside = _make_function("heaviside")
relu = _make_function("relu")
softplus = _make_function("softplus")
sigmoid = _make_function("sigmoid")
normpdf = _make_function("normpdf")
lngamma = _make_function("lngamma")


def single(x: Any) -> Expression:
    """The tensor rounded to single precision (float32), as the start of a part of a computation in
    single precision.

    An operation whose tensors are all single (constants aside) is computed in single precision;
    one with a double operand, in double. So ``tc.double(tc.solve(tc.ldl(tc.single(A)),
    tc.single(b)))`` factors ``A`` and solves in single, whatever computes ``A`` and ``b``. The sets
    and gets stay in double. The derivative of the conversion is 1.

    Args:
        x (Any): the tensor.

    Returns:
        Expression: tensor with the shape of ``x``.
    """
    return componentwise(x, "single")


def double(x: Any) -> Expression:
    """The tensor in double precision: ends a part of a computation in single precision
    (:func:`single`).

    Args:
        x (Any): the tensor.

    Returns:
        Expression: tensor with the shape of ``x``.
    """
    return componentwise(x, "double")
