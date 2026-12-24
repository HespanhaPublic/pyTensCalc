"""One Newton step that minimizes a linear-quadratic cost, with the LU and the LDL factorizations.

As in ``tutorialLQ.py``, the state ``x`` depends linearly on the control ``u``, and the cost is
quadratic::

    x = A x0 + B u
    J = |x|^2 + |u|^2

so one Newton step from ``u = 0``, with the gradient ``g`` and the Hessian ``H``, gives the
minimum::

    u* = -H^{-1} g

Here the step is computed twice, with ``H`` factored by LU and by LDL, and both are applied from
``u = 0``. The script also prints the methods of the generated class. The computation is generated
in C, in a temporary folder.

This is a port of TensCalc's ``examples/csparse/tutorialLQextended.m``. The data are the same as
MATLAB's ``rand`` after ``RandStream('mt19937ar', 'Seed', 0)``: numpy's ``RandomState(5489)`` is
the same Mersenne twister, and MATLAB fills arrays column by column.

Run from the repository root with::

    uv run python examples/csparse/tutorialLQextended.py
"""

import tempfile

import numpy as np

import pytenscalc as tc
from pytenscalc.codegen import Computation, compile_c


def matlab_rand(rng: np.random.RandomState, *shape: int) -> np.ndarray:
    """MATLAB's ``rand(shape)``: same numbers, filled column by column."""
    return rng.rand(*reversed(shape)).T


def print_help(cls: type, code: Computation) -> None:
    """Print the methods of a generated class, as MATLAB's ``help`` on a TensCalc class."""
    print(cls.__doc__)
    for declaration in code.sets:
        variable = declaration.variable
        print(f"  {declaration.name}({variable.name} {variable.shape})")
    for declaration in code.gets:
        print(f"  {declaration.name}() -> shapes {[e.shape for e in declaration.expressions]}")
    for declaration in code.copies:
        print(f"  {declaration.name}()")


# Sizes
N = 100  # length of x
n = 2  # length of x0
k = 10  # length of u

# Symbolic expressions
A = tc.variable("A", N, n)
x0 = tc.variable("x0", n)
B = tc.variable("B", N, k)
u = tc.variable("u", k)

x = A @ x0 + B @ u
J = tc.sum_squares(x) + tc.sum_squares(u)
g = tc.gradient(J, u)
h = tc.gradient(g, u)
factor1 = tc.lu(h)
ustar1 = -tc.solve(factor1, g)
factor2 = tc.ldl(h)
ustar2 = -tc.solve(factor2, g)

# Code generation
code = Computation()
code.declare_set(A, "set_A")
code.declare_set(x0, "set_x0")
code.declare_set(B, "set_B")
code.declare_set(u, "set_u")
code.declare_get([J, g, h], "get_Jgh")  # cost, gradient and Hessian
code.declare_get(ustar1, "get_ustar1")  # optimal u, by LU
code.declare_get(ustar2, "get_ustar2")  # optimal u, by LDL
code.declare_copy(u, ustar1, "copy_ustar12u")  # copy ustar1 to u
code.declare_copy(u, ustar2, "copy_ustar22u")  # copy ustar2 to u

with tempfile.TemporaryDirectory() as folder:
    cls = compile_c(code, "tmpLQextended", folder)
    print_help(cls, code)
    obj = cls()

    # Call the code
    rng = np.random.RandomState(5489)  # MATLAB's mt19937ar with seed 0
    value_A = matlab_rand(rng, N, n)
    value_x0 = matlab_rand(rng, n, 1)[:, 0]
    value_B = matlab_rand(rng, N, k)

    obj.set_A(value_A)
    obj.set_B(value_B)
    obj.set_x0(value_x0)
    obj.set_u(np.zeros(k))

    J0, g0, h0 = obj.get_Jgh()  # cost, gradient and Hessian for u = 0
    print(f"cost for u=0 is {J0:f}")

    value_ustar1 = obj.get_ustar1()
    print("ustar (LU) =", value_ustar1)
    obj.copy_ustar12u()
    J1, g1, h1 = obj.get_Jgh()
    print(f"J = {J1:.4f}")

    obj.set_u(np.zeros(k))
    value_ustar2 = obj.get_ustar2()
    print("ustar (LDL) =", value_ustar2)
    obj.copy_ustar22u()

    J2, g2, h2 = obj.get_Jgh()  # cost, gradient and Hessian for the optimal u
    print(f"cost for optimal u is {J2:f}")

    # Check against numpy
    free = value_A @ value_x0
    np.testing.assert_allclose(J0, free @ free)
    np.testing.assert_allclose(h0, 2 * (value_B.T @ value_B + np.eye(k)))
    optimum = np.linalg.solve(value_B.T @ value_B + np.eye(k), -value_B.T @ free)
    np.testing.assert_allclose(value_ustar1, optimum)
    np.testing.assert_allclose(value_ustar2, optimum)
    residual = free + value_B @ optimum
    for J_optimal, g_optimal in ((J1, g1), (J2, g2)):
        np.testing.assert_allclose(J_optimal, residual @ residual + optimum @ optimum)
        np.testing.assert_allclose(g_optimal, 0, atol=1e-10)
    print("matches numpy")
