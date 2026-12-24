"""One Newton step that minimizes a linear-quadratic cost, computed by generated code.

The state ``x`` depends linearly on the control ``u``, and the cost is quadratic::

    x = A x0 + B u
    J = |x|^2 + |u|^2

so one Newton step from ``u = 0``, with the gradient ``g`` and the Hessian ``H`` (factored by LDL),
gives the minimum::

    u* = -H^{-1} g

The computation is generated in C, in a temporary folder.

This is a port of TensCalc's ``examples/csparse/tutorialLQ.m``. The data are the same as MATLAB's
``rand`` after ``RandStream('mt19937ar', 'Seed', 0)``: numpy's ``RandomState(5489)`` is the same
Mersenne twister, and MATLAB fills arrays column by column.

Run from the repository root with::

    uv run python examples/csparse/tutorialLQ.py
"""

import tempfile

import numpy as np

import pytenscalc as tc
from pytenscalc.codegen import Computation, compile_c


def matlab_rand(rng: np.random.RandomState, *shape: int) -> np.ndarray:
    """MATLAB's ``rand(shape)``: same numbers, filled column by column."""
    return rng.rand(*reversed(shape)).T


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
factor = tc.ldl(h)  # faster than lu, but less robust and needs a symmetric matrix
ustar = -tc.solve(factor, g)

# Code generation
code = Computation()
code.declare_set(A, "set_A")
code.declare_set(x0, "set_x0")
code.declare_set(B, "set_B")
code.declare_set(u, "set_u")
code.declare_get([J, g, h], "get_Jgh")  # cost, gradient and Hessian
code.declare_get(ustar, "get_ustar")  # optimal u
code.declare_copy(u, ustar, "copy_ustar2u")  # copy ustar to u

with tempfile.TemporaryDirectory() as folder:
    obj = compile_c(code, "tmpLQ", folder)()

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

    value_ustar = obj.get_ustar()
    obj.copy_ustar2u()  # careful: after the copy, ustar changes

    J1, g1, h1 = obj.get_Jgh()  # cost, gradient and Hessian for the optimal u
    print(f"cost for optimal u is {J1:f}")

    # Check against numpy
    free = value_A @ value_x0
    np.testing.assert_allclose(J0, free @ free)
    np.testing.assert_allclose(h0, 2 * (value_B.T @ value_B + np.eye(k)))
    optimum = np.linalg.solve(value_B.T @ value_B + np.eye(k), -value_B.T @ free)
    np.testing.assert_allclose(value_ustar, optimum)
    residual = free + value_B @ optimum
    np.testing.assert_allclose(J1, residual @ residual + optimum @ optimum)
    np.testing.assert_allclose(g1, 0, atol=1e-10)
    print("matches numpy")
