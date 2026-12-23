"""Port of TensCalc's examples/csparse/tutorialNN1.m: train a neural network by gradient descent.

A network with layers of 1, 30, 5, 10 and 1 neurons (ReLU activations, linear output) learns
``y = sin(u)`` on ``[-2 pi, 2 pi]`` by stochastic gradient descent on the loss
``J = |x_out - y|^2 + 1e-3 (sum of |W|^2 + |b|^2)``, with batches of 5 samples. The gradient is
accumulated and the parameters updated by copies inside the generated code (TensCalc's
``declareCopy``), so each sample costs a few calls to C. The computation is generated in C
(TensCalc's ``cmex2compute``, with ``-O0``), in a temporary folder.

The tutorial plots the low-pass filtered mean costs during training and the network's output on a
test set; this script prints them, and with ``--plot`` also saves the two figures (the costs at the
end of the training). The data are drawn as MATLAB's ``rand`` after
``RandStream('mt19937ar', 'Seed', 0)``: numpy's ``RandomState(5489)`` is the same Mersenne
twister, so the samples match TensCalc's run.

Run from the repository root with
``uv run python examples/csparse/tutorialNN1.py [samples] [--plot [FOLDER]] [--show]``
(``samples``: number of training samples, default 1,000,000 as in the tutorial).
"""

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import pytenscalc as tc
from pytenscalc.codegen import Computation, compile_c

EXAMPLES = Path(__file__).resolve().parents[1]
if str(EXAMPLES) not in sys.path:  # plotting.py is in the examples folder
    sys.path.insert(0, str(EXAMPLES))
import plotting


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


def low_pass(values: np.ndarray, tau: float) -> np.ndarray:
    """First-order low-pass filter ``tau dz/dt = values - z``, from ``z = values[0]``.

    The tutorial filters with MATLAB's ``lsim``; this samples it at unit steps with a zero-order
    hold.

    Args:
        values (np.ndarray): the signal, shape (K, m).
        tau (float): time constant, in samples.

    Returns:
        np.ndarray: the filtered signal, shape same as values.shape.
    """
    decay = np.exp(-1 / tau)
    filtered = np.empty_like(values)  # shape: same as values.shape
    filtered[0] = values[0]
    for k in range(1, len(values)):
        filtered[k] = decay * filtered[k - 1] + (1 - decay) * values[k - 1]
    return filtered


def numpy_network(u: float, weights: list[np.ndarray], biases: list[np.ndarray]) -> np.ndarray:
    """Output of the network, computed with numpy.

    Args:
        u (float): the input.
        weights (list[np.ndarray]): the matrices ``W``, shapes (n[i + 1], n[i]).
        biases (list[np.ndarray]): the vectors ``b``, shapes (n[i + 1],).

    Returns:
        np.ndarray: the output, shape (1,).
    """
    x = np.array([u])  # shape: (1,)
    for i, (W, b) in enumerate(zip(weights, biases)):
        x = W @ x + b
        if i < len(weights) - 1:
            x = np.maximum(x, 0)
    return x


def plot_costs(plots: plotting.Plots, filtered: np.ndarray, batches: int) -> None:
    """The tutorial's figure 1 at the end of the training: the low-pass filtered mean costs ``J``,
    ``Jloss`` and ``Jreg`` of each batch, in logarithmic scale.

    Args:
        plots (plotting.Plots): where the figure goes.
        filtered (np.ndarray): the filtered costs, shape (number of finished batches, 3).
        batches (int): the number of batches of the training.
    """
    figure, axes = plots.subplots(3, 1, figsize=(8, 8), sharex=True)
    index = np.arange(1, len(filtered) + 1)  # MATLAB's 1-based batch numbers
    start = min(len(filtered), 100) - 1  # the upper limit skips the first 100 batches
    for column, (axis, name) in enumerate(zip(axes, ("J    ", "Jloss", "Jreg "))):
        values = filtered[:, column]
        axis.semilogy(index, values, label=f"{name} -> {values[-1]:10.3e}")
        axis.set_ylim(values.min(), 1.01 * values[start:].max())
        axis.grid(True)
        axis.legend(prop={"family": "monospace"})
    axes[-1].set_xlabel(f"batch # out of {batches}")
    plots.save(figure, "costs")


def plot_test(plots: plotting.Plots, u: np.ndarray, y: np.ndarray, yhat: np.ndarray) -> None:
    """The tutorial's figure 2: the desired and the network's outputs on the test set.

    Args:
        plots (plotting.Plots): where the figure goes.
        u (np.ndarray): the inputs, shape (K,).
        y (np.ndarray): the desired outputs, shape (K,).
        yhat (np.ndarray): the network's outputs, shape (K,).
    """
    figure, axis = plots.subplots(figsize=(8, 5))
    axis.plot(u, y, "*g", label="y")
    axis.plot(u, yhat, "o", markerfacecolor="none", color="r", label="yhat")
    axis.grid(True)
    axis.set_xlabel("u(1)")
    axis.legend()
    axis.set_title(f"mean err = {np.linalg.norm(y - yhat) / len(y):.2e}")
    plots.save(figure, "test")


parser = argparse.ArgumentParser(description="train a neural network by gradient descent")
parser.add_argument(
    "samples", nargs="?", type=int, default=1_000_000, help="number of training samples"
)
plotting.add_arguments(parser)
arguments = parser.parse_args()
plots = plotting.Plots("tutorialNN1", arguments.plot, arguments.show)

N = arguments.samples  # number of training samples
batch_size = 5

# Symbolic variables and computations
n = [1, 30, 5, 10, 1]  # number of neurons from the first (input) to the last (output) layer
layers = len(n) - 1
u = tc.variable("u", 1)  # input
y = tc.variable("y", 1)  # desired output

x = [u]  # node values
W, b, gW, gb = [], [], [], []  # parameters and their gradients
for i in range(layers):
    W.append(tc.variable(f"W{i + 1}", n[i + 1], n[i]))
    b.append(tc.variable(f"b{i + 1}", n[i + 1]))
    gW.append(tc.variable(f"gW{i + 1}", n[i + 1], n[i]))
    gb.append(tc.variable(f"gb{i + 1}", n[i + 1]))
    if i < layers - 1:
        x.append(tc.relu(W[i] @ x[i] + b[i]))
    else:
        x.append(W[i] @ x[i] + b[i])

# loss function
Jreg = sum(tc.sum_squares(W[i]) + tc.sum_squares(b[i]) for i in range(layers))
Jloss = tc.sum_squares(x[-1] - y)
regularization = 1e-3
J = Jloss + regularization * Jreg

# gradient step
alpha = tc.variable("alpha")

new_gW = [gW[i] + tc.gradient(J, W[i]) for i in range(layers)]  # gradient update (within batch)
new_gb = [gb[i] + tc.gradient(J, b[i]) for i in range(layers)]
new_W = [W[i] - alpha * gW[i] for i in range(layers)]  # parameter update (at the batch end)
new_b = [b[i] - alpha * gb[i] for i in range(layers)]
zero_gW = [tc.as_dense(tc.zeros(*gW[i].shape)) for i in range(layers)]  # reset the gradients
zero_gb = [tc.as_dense(tc.zeros(*gb[i].shape)) for i in range(layers)]

# Code generation
code = Computation()
code.declare_set(u, "set_u")
code.declare_set(y, "set_y")
code.declare_get(x[-1], "get_output")
for i in range(layers):
    code.declare_set(W[i], f"set_W{i + 1}")
    code.declare_set(b[i], f"set_b{i + 1}")
code.declare_set(alpha, "set_alpha")

code.declare_copy(gW + gb, zero_gW + zero_gb, "resetGradient")
code.declare_copy(gW + gb, new_gW + new_gb, "updateGradient")
code.declare_copy(W + b, new_W + new_b, "updateParameters")

code.declare_get(tc.concatenate([J, Jloss, Jreg]), "get_J")

code.declare_get(x, "get_x")
code.declare_get(W + b, "get_Wb")
code.declare_get(gW + gb, "get_gWb")

with tempfile.TemporaryDirectory() as folder:
    start = time.perf_counter()
    cls = compile_c(code, "tmpNN", folder, flags=("-O0",))
    print(f"code generated and compiled in {time.perf_counter() - start:.3f} sec")
    print_help(cls, code)
    obj = cls()

    # Train
    rng = np.random.RandomState(5489)  # MATLAB's mt19937ar with seed 0

    # initialize the parameters
    for i in range(layers):
        getattr(obj, f"set_W{i + 1}")((matlab_rand(rng, n[i + 1], n[i]) - 0.5) / n[i])  # both signs
        getattr(obj, f"set_b{i + 1}")(matlab_rand(rng, n[i + 1], 1)[:, 0])  # positive: activated

    mean_J = np.full((N // batch_size, 3), np.nan)
    obj.set_alpha(1e-2 / batch_size)
    obj.resetGradient()
    sum_J = np.zeros(3)
    batch = 0  # number of finished batches
    start = time.perf_counter()
    for k in range(1, N + 1):
        value_u = 4 * np.pi * rng.rand() - 2 * np.pi
        obj.set_u(np.array([value_u]))
        obj.set_y(np.array([np.sin(value_u)]))

        obj.updateGradient()
        sum_J += obj.get_J()

        # end of batch
        if k % batch_size == 0:
            mean_J[batch] = sum_J / batch_size
            obj.updateParameters()
            obj.resetGradient()
            batch += 1
            sum_J = np.zeros(3)

        # output (the tutorial plots the filtered costs)
        if k % 100_000 == 0 or k == N:
            tau = (batch + 1) / 100  # low-pass filter with 100 time constants over all batches
            filtered = low_pass(mean_J[:batch], tau)
            print(
                f"sample {k:7d}, batch {batch} out of {N // batch_size}: "
                f"J -> {filtered[-1, 0]:10.3e}, Jloss -> {filtered[-1, 1]:10.3e}, "
                f"Jreg -> {filtered[-1, 2]:10.3e} ({time.perf_counter() - start:.1f} sec)"
            )

    values_Wb = obj.get_Wb()
    weights, biases = list(values_Wb[:layers]), list(values_Wb[layers:])
    for i in range(layers):
        print(
            f"norm2(W{{{i + 1}}})={np.sum(weights[i] ** 2):10.3e}, "
            f"norm2(b{{{i + 1}}})={np.sum(biases[i] ** 2):10.3e}"
        )

    # Test, always on the same samples
    rng = np.random.RandomState(5489)
    K = 400
    test_u = np.empty(K)
    test_y = np.empty(K)
    test_yhat = np.empty(K)
    print(f"{'u':>10}{'y':>10}{'yhat':>10}{'error':>10}")
    for k in range(K):
        value_u = 4 * np.pi * rng.rand() - 2 * np.pi
        value_y = np.sin(value_u)
        obj.set_u(np.array([value_u]))
        obj.set_y(np.array([value_y]))
        yhat = obj.get_output()
        value_J = obj.get_J()
        print(f"{value_u:10.4f}{value_y:10.4f}{yhat[0]:10.4f}{np.sqrt(value_J[1]):10.4f}")
        test_u[k], test_y[k], test_yhat[k] = value_u, value_y, yhat[0]
        # Check against numpy
        np.testing.assert_allclose(yhat, numpy_network(value_u, weights, biases), rtol=1e-12)
    print(f"mean err = {np.linalg.norm(test_y - test_yhat) / K:.2e}")
    print("outputs match numpy")

if plots.enabled:
    plot_costs(plots, filtered, N // batch_size)
    plot_test(plots, test_u, test_y, test_yhat)
plots.finish()
