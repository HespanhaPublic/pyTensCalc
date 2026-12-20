"""pytenscalc: Python port of TensCalc.

Symbolic tensor-valued expressions with operator overloading, symbolic derivatives, code
generation for numpy and C (JAX planned), and primal-dual interior-point solvers for optimization,
Nash equilibria and min-max problems.

Example::

    import pytenscalc as tc

    A = tc.variable("A", 5, 3)
    b = tc.variable("b", 5)
    x = tc.variable("x", 3)
    J = tc.norm2(A @ x - b)
    g = tc.gradient(J, x)  # shape (3,)
    H = tc.hessian(J, x)  # shape (3, 3)
    tc.evaluate([J, g, H], {"A": ..., "b": ..., "x": ...})
"""

from . import timeseries
from .codegen.core.block_instructions import ScalarNodesWarning
from .codegen.core.orderings import VanishingPivotWarning
from .solvers import (
    DecoupledWarning,
    EquilibriumOptions,
    MinmaxOptions,
    OptimizeOptions,
    SolveResult,
    Status,
    StructureWarning,
    equilibrium,
    minmax,
    optimize,
)
from .symbolic.affine import AffineBlock
from .symbolic.aliases import (
    dot,
    fmax,
    fmin,
    horzcat,
    multiply,
    quad_form,
    square,
    sumsqr,
    vertcat,
)
from .symbolic.arithmetic import (
    clp,
    full,
    maximum,
    minimum,
    minus,
    mtimes,
    norm,
    norm1,
    norm2,
    norminf,
    plus,
    power,
    rdivide,
    sum_squares,
    tensor_all,
    tensor_any,
    tensor_max,
    tensor_min,
    tensor_sum,
    times,
)
from .symbolic.componentwise import (
    abs,
    atan,
    ceil,
    componentwise,
    cos,
    cube,
    exp,
    floor,
    heaviside,
    lngamma,
    log,
    normpdf,
    register,
    relu,
    round,
    sheaviside,
    sign,
    sin,
    sqr,
    sqrt,
    srelu,
    tan,
)
from .symbolic.constraints import (
    matrix_ge,
    matrix_le,
)
from .symbolic.constructors import (
    ConstantZerosWarning,
    as_expression,
    constant,
    eye,
    ones,
    variable,
    zeros,
)
from .symbolic.display import to_string
from .symbolic.evaluate import Factorization, evaluate
from .symbolic.gradient import gradient, hessian
from .symbolic.linalg import (
    chol,
    det,
    inv,
    ldl,
    ldl_d,
    ldl_l,
    logdet,
    lu,
    lu_d,
    lu_l,
    lu_sym,
    lu_u,
    matrix_power,
    mldivide,
    mrdivide,
    trace,
    traceinv,
)
from .symbolic.node import (
    Expression,
    ExpressionKey,
    Structure,
)
from .symbolic.shaping import (
    concatenate,
    diag,
    getitem,
    hstack,
    repmat,
    reshape,
    subsasgn,
    subsref,
    tile,
    transpose,
    vec2tensor,
    vstack,
)
from .symbolic.structured import (
    diagonal,
    hankel,
    structured,
    structured_from,
    structured_matrix,
    structured_value,
    symmetric,
    symmetric_from,
    toeplitz,
)
from .symbolic.substitute import substitute, substitute_all
from .symbolic.tprod import einsum, tprod

# numpy-like aliases
sum = tensor_sum
max = tensor_max
min = tensor_min
all = tensor_all
any = tensor_any
cat = concatenate

# TensCalc names
Tvariable = variable
Tconstant = constant
Tzeros = zeros
Tones = ones
Teye = eye

__all__ = [name for name in dir() if not name.startswith("_")]
