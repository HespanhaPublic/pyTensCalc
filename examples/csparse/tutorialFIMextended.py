"""The Fisher information matrix of 100,000 camera images taken at the same time.

A point moves with constant velocity, and a camera with matrix ``M``, at the position ``p``, sees
it at ``mu``, with an error of covariance ``S``::

    q  = theta[0:3] + theta[3:6] t
    mu = M[0:2] (p - q) / (M[2] (p - q))

The Fisher information matrix of ``theta`` for one image tells how much the image says about the
motion::

    FIM = g' S^{-1} g,    g the gradient of mu with respect to theta

The script sums it over 100,000 images taken at one random time from random positions
(``tutorialFIM.py`` draws a new time for each image), so what depends only on the time is computed
once. It also prints the methods of the generated class. The computation is generated in C, in a
temporary folder.

This is a port of TensCalc's ``examples/csparse/tutorialFIMextended.m``. The data are the same as
MATLAB's ``rand`` after ``RandStream('mt19937ar', 'Seed', 0)``: numpy's ``RandomState(5489)`` is
the same Mersenne twister, and MATLAB fills arrays column by column.

Run from the repository root with::

    uv run python examples/csparse/tutorialFIMextended.py
"""

import tempfile
import time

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


def numpy_fim(
    theta: np.ndarray,
    t: np.ndarray,
    M: np.ndarray,
    p: np.ndarray,
    invS: np.ndarray,
) -> np.ndarray:
    """Sum of the Fisher information matrices over all images, computed with numpy.

    Args:
        theta (np.ndarray): initial position and velocity, shape (6,).
        t (np.ndarray): times, shape (K,).
        M (np.ndarray): camera matrix, shape (3, 3).
        p (np.ndarray): camera positions, shape (K, 3).
        invS (np.ndarray): inverse of the error covariance, shape (2, 2).

    Returns:
        np.ndarray: the sum, shape (6, 6).
    """
    q = theta[:3] + t[:, None] * theta[3:]  # shape: (K, 3)
    d = p - q  # shape: (K, 3)
    numerator = d @ M[:2].T  # shape: (K, 2)
    denominator = d @ M[2]  # shape: (K,)
    # d mu / d d, shape: (K, 2, 3)
    dmu_dd = (
        M[None, :2, :] * denominator[:, None, None] - numerator[:, :, None] * M[None, 2, None, :]
    ) / denominator[:, None, None] ** 2
    dd_dtheta = -np.concatenate(  # shape: (K, 3, 6)
        [np.broadcast_to(np.eye(3), (len(t), 3, 3)), t[:, None, None] * np.eye(3)], axis=2
    )
    gradient = dmu_dd @ dd_dtheta  # shape: (K, 2, 6)
    return np.einsum("kai,ab,kbj->ij", gradient, invS, gradient)  # shape: (6, 6)


# Symbolic expressions
theta = tc.variable("theta", 6)  # initial position and velocity
t = tc.variable("t")  # time
M = tc.variable("M", 3, 3)  # camera matrix parameter
p = tc.variable("p", 3)  # camera position
invS = tc.variable("invS", 2, 2)  # inverse of the error covariance

q = theta[0:3] + theta[3:6] * t
mu = (M[0:2, :] @ (p - q)) / (M[[2, 2], :] @ (p - q))

g = tc.gradient(mu, theta)  # shape: (2, 6)

FIM = tc.tprod(g, (-1, 1), invS, (-1, -2), g, (-2, 2))  # g.T @ invS @ g, shape: (6, 6)

# Code generation
code = Computation()
code.declare_set(theta, "set_theta")
code.declare_set(t, "set_t")
code.declare_set(M, "set_M")
code.declare_set(p, "set_p")
code.declare_set(invS, "set_invS")
code.declare_get(FIM, "get_FIM")

with tempfile.TemporaryDirectory() as folder:
    cls = compile_c(code, "tmpFIM", folder)
    print_help(cls, code)
    obj = cls()

    # Call the code
    rng = np.random.RandomState(5489)  # MATLAB's mt19937ar with seed 0

    value_theta = matlab_rand(rng, 6, 1)[:, 0]
    obj.set_theta(value_theta)
    value_t = rng.rand()
    obj.set_t(value_t)
    value_M = np.eye(3) + matlab_rand(rng, 3, 3)
    obj.set_M(value_M)
    value_invS = matlab_rand(rng, 2, 2)
    value_invS = value_invS.T @ value_invS
    obj.set_invS(value_invS)

    images = 100_000
    times = np.full(images, value_t)
    positions = np.empty((images, 3))
    total = np.zeros((6, 6))
    print("Computing FIMs... ", end="", flush=True)
    start = time.perf_counter()
    for i in range(images):
        positions[i] = 5 + matlab_rand(rng, 3, 1)[:, 0]  # 5 + keeps p away from q
        obj.set_p(positions[i])
        total += obj.get_FIM()
    print(f"done {time.perf_counter() - start:.3f} sec")
    with np.printoptions(precision=4, suppress=True, linewidth=100):
        print("FIM =")
        print(total)

    # Check against numpy
    np.testing.assert_allclose(
        total, numpy_fim(value_theta, times, value_M, positions, value_invS), rtol=1e-10
    )
    print("matches numpy")
