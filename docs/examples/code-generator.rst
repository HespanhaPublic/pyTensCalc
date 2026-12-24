.. _examples-code-generator:

Evaluating formulas many times, without a solver
================================================

These three lessons teach the code generator that the solvers are built on, on problems that need no
solver. They follow a tutorial on TensCalc, whose scripts (``examples/csparse/*.m``) are ported in
``examples/csparse/``. Each lesson adds one idea:

1. the controls that keep a linear system close to zero, found with one :term:`Newton step`: how to
   write a computation, ask for its derivatives and turn it into a class;
2. how well 100,000 pictures of a moving point determine its motion, measured by a matrix computed for
   each picture (the Fisher information matrix): why a computation that is evaluated many times is
   worth generating, and what the class does not compute again;
3. a small neural network fitted to a sine, by many small steps against the gradient (gradient
   descent): how to keep the values that an iteration updates inside the generated code.

All follow the same four steps: declare the variables, write the expressions, declare the methods
that the class should have, and compile. :doc:`/guide/computation` describes each step in full. The code
below runs on the :term:`backend` that writes Python, which needs no compiler; the scripts write C, with
``compile_c(code, "Name", folder)`` in place of ``compile_python(code, "Name")``, and the rest is the
same.

.. _example-newton-step:

Lesson 1: one Newton step on a quadratic cost
---------------------------------------------

A linear system starts from :math:`x_0` and is driven by the controls :math:`u`. All its outputs, over
time, are stacked in one vector :math:`x = A x_0 + B u`. We want the controls that keep both the outputs and
the controls small:

.. math::

   \min_u J(u), \qquad J(u) = \|A x_0 + B u\|^2 + \|u\|^2

**Variables and expressions.** A variable has a name and a shape, and no value. Expressions are
written as in numpy, and nothing is computed yet:

.. code-block:: python

   import numpy as np

   import pytenscalc as tc
   from pytenscalc.codegen import Computation, compile_python

   N, n, k = 100, 2, 10  # lengths of x, x0 and u
   A = tc.variable("A", N, n)
   x0 = tc.variable("x0", n)
   B = tc.variable("B", N, k)
   u = tc.variable("u", k)

   x = A @ x0 + B @ u
   J = tc.sum_squares(x) + tc.sum_squares(u)

**Derivatives.** The :term:`gradient` :math:`g` says how the cost changes with each control, and the
:term:`Hessian` :math:`H` how the gradient changes. Both are expressions, like :math:`J`, that
pyTensCalc finds from it:

.. code-block:: python

   g = tc.gradient(J, u)
   H = tc.gradient(g, u)
   print(g.shape, H.shape)
   # (10,) (10, 10)

The cost is quadratic, so its gradient is a straight line in :math:`u`: moving by :math:`d` changes it by
exactly :math:`H d`. The minimum is where the gradient is zero, so from any :math:`u` one step reaches it,

.. math::

   u^* = u - H^{-1} g .

This is a Newton step. On a cost that is not quadratic, the same step is only approximate, and it is
repeated: that is what the solvers of :doc:`/guide/optimization` do. From :math:`u = 0`, the step is
:math:`u^* = -H^{-1} g`. We do not compute the inverse: we factor :math:`H` and solve the linear system
with the factors, which is faster and more accurate:

.. code-block:: python

   factor = tc.ldl(H)  # for symmetric matrices; tc.lu(H) takes any square matrix
   ustar = -tc.solve(factor, g)  # -H^{-1} g, from u = 0

**The methods of the class.** Three kinds of declarations say what the class can do. A *set* gives a value
to a variable, a *get* returns the values of expressions, and a *copy* assigns expressions to
variables, inside the class:

.. code-block:: python

   code = Computation()
   code.declare_set(A, "set_A")
   code.declare_set(x0, "set_x0")
   code.declare_set(B, "set_B")
   code.declare_set(u, "set_u")
   code.declare_get([J, g, H], "get_Jgh")
   code.declare_get(ustar, "get_ustar")
   code.declare_copy(u, ustar, "copy_ustar2u")  # u <- ustar

   LQ = compile_python(code, "LQ")

**Using it.** The data are random, the same as in TensCalc's script (MATLAB fills arrays column by
column, hence the transposes):

.. code-block:: python

   rng = np.random.RandomState(5489)  # MATLAB's random numbers with seed 0
   problem = LQ()
   problem.set_A(rng.rand(n, N).T)
   problem.set_x0(rng.rand(n))
   problem.set_B(rng.rand(k, N).T)

   problem.set_u(np.zeros(k))
   cost, gradient, hessian = problem.get_Jgh()
   print(f"{cost:.6f}")
   # 30.825968

   problem.copy_ustar2u()
   cost, gradient, hessian = problem.get_Jgh()
   print(f"{cost:.6f}")
   # 4.661181
   print(np.abs(gradient).max() < 1e-10)  # the gradient is zero: this is the minimum
   # True

.. warning::

   After the copy, ``get_ustar`` returns something else. The class knows that ``ustar`` depends on
   ``u``, which has just changed, so it computes it again from the new ``u``, where it is no longer the
   minimum: the formula :math:`-H^{-1} g` holds from :math:`u = 0` only. To keep the first value, get it before
   the copy; or declare ``u - tc.solve(factor, g)``, which is right from any ``u``.

Full script: ``examples/csparse/tutorialLQ.py``, which checks each value against numpy. The script
``tutorialLQextended.py`` solves the same problem with ``ldl`` and with ``lu``: ``ldl`` does less work, but
needs a symmetric matrix and does not reorder the rows while it factors, so ``lu`` is the safer choice
when the matrix may be close to singular.

.. _example-fisher:

Lesson 2: a Fisher information matrix, computed 100,000 times
-------------------------------------------------------------

A point moves in space with a constant velocity, and a camera takes pictures of it. How well do
the pictures determine the motion? The motion has six unknowns, the position at time 0 and the velocity,
stacked in :math:`\theta`; at time :math:`t` the point is at

.. math::

   q = \theta_{1:3} + \theta_{4:6}\, t .

A camera at :math:`p`, with the matrix :math:`M` that describes its orientation and lens, sees the point at two
coordinates in the picture, which divide by the depth, the last entry of :math:`M (p - q)`:

.. math::

   \mu = \frac{M_{1:2,\cdot}\,(p - q)}{M_{3,\cdot}\,(p - q)} .

The measured coordinates are :math:`\mu` plus an error with covariance :math:`S`. The *Fisher information
matrix* of one picture is

.. math::

   \mathrm{FIM} = \Big(\frac{\partial \mu}{\partial \theta}\Big)' S^{-1} \,\frac{\partial \mu}{\partial \theta},

a 6 by 6 matrix. It is large in the directions of :math:`\theta` that the picture determines well: a small
change of :math:`\theta` in such a direction moves the point in the picture by much more than the error. The
information of independent pictures adds up, and the inverse of the sum bounds from below the covariance
of any unbiased estimate of :math:`\theta` (the Cramér-Rao bound).

**Expressions.** The derivative of the vector :math:`\mu` with respect to :math:`\theta` is a matrix, and the
division makes it tedious by hand. Here it is one line:

.. code-block:: python

   theta = tc.variable("theta", 6)  # initial position and velocity
   t = tc.variable("t")  # time: a scalar
   M = tc.variable("M", 3, 3)  # camera matrix
   p = tc.variable("p", 3)  # camera position
   invS = tc.variable("invS", 2, 2)  # inverse of the covariance of the error

   q = theta[0:3] + theta[3:6] * t
   mu = (M[0:2, :] @ (p - q)) / (M[[2, 2], :] @ (p - q))  # the depth, repeated for both
   g = tc.gradient(mu, theta)
   print(g.shape)  # one row per coordinate of the picture, one column per unknown
   # (2, 6)
   FIM = g.T @ invS @ g

The script writes the last product with ``tc.tprod``, which multiplies any number of tensors at once and
sums over the axes with negative labels (see :doc:`/guide/operations`):
``tc.tprod(g, (-1, 1), invS, (-1, -2), g, (-2, 2))``. The result is the same.

**A computation evaluated many times.** The class has one set per variable and a single get:

.. code-block:: python

   code = Computation()
   for variable in (theta, t, M, p, invS):
       code.declare_set(variable)  # set_theta, set_t, ...
   code.declare_get(FIM, "get_FIM")
   Camera = compile_python(code, "Camera")

The loop below adds the information of pictures taken at random times and places. The script does it for
100,000 pictures, in C, in about 1.4 s, with the Python loop included:

.. code-block:: python

   rng = np.random.RandomState(5489)
   camera = Camera()
   camera.set_theta(rng.rand(6))
   camera.set_M(np.eye(3) + rng.rand(3, 3).T)
   root = rng.rand(2, 2).T
   camera.set_invS(root.T @ root)

   total = np.zeros((6, 6))
   for picture in range(100):
       camera.set_t(rng.rand())
       camera.set_p(5 + rng.rand(3))  # 5 + keeps the camera away from the point
       total += camera.get_FIM()
   print(np.linalg.eigvalsh(total).min() > 0)  # every direction of theta is determined
   # True

**What is not computed again.** Only ``t`` and ``p`` change from one picture to the next. The class keeps its
intermediate values, and a get computes only those that depend on what was set since the last one.
In ``tutorialFIMextended.py``, the pictures are taken at the same time from different places, so ``t`` is
set once, and :math:`q`, which depends on ``theta`` and ``t`` only, is computed once for the 100,000
pictures. Nothing in the loop has to say so.

Full scripts: ``examples/csparse/tutorialFIM.py`` and ``tutorialFIMextended.py``, which check the sums
against numpy.

.. _example-network:

Lesson 3: training a neural network
-----------------------------------

The last lesson fits a small neural network to :math:`y = \sin u` for :math:`u` between :math:`-2\pi` and
:math:`2\pi`. It is not the way to train large networks, for which there are dedicated libraries, but
it shows an iteration whose state (the parameters, and a running sum of gradients) never leaves
the generated code.

**The network.** Each layer multiplies its input by a matrix :math:`W_i`, adds a vector :math:`b_i`, and replaces
the negative entries by zero (the function ``relu``), except the last layer, which leaves them:

.. math::

   x_1 = u, \qquad x_{i+1} = \max(W_i x_i + b_i, 0), \qquad \hat y = W_4 x_4 + b_4 .

An ordinary Python loop writes the expressions, one layer at a time:

.. code-block:: python

   n = [1, 30, 5, 10, 1]  # neurons of each layer, from the input to the output
   layers = len(n) - 1
   u = tc.variable("u", 1)  # input
   y = tc.variable("y", 1)  # desired output
   W = [tc.variable(f"W{i + 1}", n[i + 1], n[i]) for i in range(layers)]
   b = [tc.variable(f"b{i + 1}", n[i + 1]) for i in range(layers)]

   x = [u]
   for i in range(layers):
       value = W[i] @ x[i] + b[i]
       x.append(tc.relu(value) if i < layers - 1 else value)

**The cost** is the squared error on one sample, plus a small multiple of the squares of all the
parameters, which keeps them from growing (*regularization*):

.. code-block:: python

   parameters = W + b
   Jloss = tc.sum_squares(x[-1] - y)
   Jreg = sum(tc.sum_squares(parameter) for parameter in parameters)
   J = Jloss + 1e-3 * Jreg

**Gradient descent in batches.** Each sample gives a gradient, a noisy estimate of the direction in which
the parameters should not go. The gradients of 5 samples (a *batch*) are added, and the parameters then
move against their sum, by a step :math:`\alpha`:

.. math::

   G \leftarrow G + \nabla J \quad\text{(each sample)}, \qquad
   W \leftarrow W - \alpha G, \quad G \leftarrow 0 \quad\text{(each batch)}.

The sum :math:`G` is a variable for each parameter, which the user never sets. The three assignments are copies:

.. code-block:: python

   alpha = tc.variable("alpha")
   G = [tc.variable(f"g{parameter.name}", *parameter.shape) for parameter in parameters]

   code = Computation()
   code.declare_set(u)
   code.declare_set(y)
   code.declare_set(alpha)
   for parameter in parameters:
       code.declare_set(parameter)

   zeros = [tc.as_dense(tc.zeros(*parameter.shape)) for parameter in parameters]
   sums = [G[i] + tc.gradient(J, parameters[i]) for i in range(len(parameters))]
   moved = [parameters[i] - alpha * G[i] for i in range(len(parameters))]
   code.declare_copy(G, zeros, "reset_gradient")
   code.declare_copy(G, sums, "update_gradient")
   code.declare_copy(parameters, moved, "update_parameters")

   code.declare_get(x[-1], "get_output")
   code.declare_get([J, Jloss, Jreg], "get_J")
   Network = compile_python(code, "Network")

``tc.gradient`` applied to each parameter is what is called *backpropagation*: the terms that the
gradients of different layers share are computed once. A copy assigns all its variables at the same time, from the
values before the copy, so the order of the parameters in the lists does not matter. ``tc.as_dense`` marks the
zeros as ordinary values: the variables :math:`G` start at zero, but do not stay there.

**Training.** The loop only sends samples and calls the copies. This one trains on 1,000 batches; the script,
in C, on 200,000:

.. code-block:: python

   rng = np.random.RandomState(5489)
   network = Network()
   for i in range(layers):
       getattr(network, f"set_W{i + 1}")((rng.rand(n[i], n[i + 1]).T - 0.5) / n[i])
       getattr(network, f"set_b{i + 1}")(rng.rand(n[i + 1]))  # positive: no neuron starts at 0

   batch_size = 5
   network.set_alpha(1e-2 / batch_size)
   network.reset_gradient()
   losses = []
   for sample in range(1, 5001):
       value = 4 * np.pi * rng.rand() - 2 * np.pi
       network.set_u([value])
       network.set_y([np.sin(value)])
       network.update_gradient()
       losses.append(float(network.get_J()[1]))
       if sample % batch_size == 0:
           network.update_parameters()
           network.reset_gradient()
   print(np.mean(losses[-1000:]) < np.mean(losses[:1000]))  # the error decreases
   # True

The biases start positive, so that the neurons' outputs are positive too: a neuron whose output is 0 for
every sample has a zero gradient, and never learns.

.. figure:: figures/tutorialNN1_costs.png
   :width: 80%
   :alt: Costs during the training of the network

   The costs during the training on 1,000,000 samples, averaged over each batch and smoothed: the total,
   the squared error and the regularization term.

.. figure:: figures/tutorialNN1_test.png
   :width: 80%
   :alt: The network's output against the sine

   The trained network (circles) against the sine (stars), on 400 samples.

Full script: ``examples/csparse/tutorialNN1.py``, which also checks the outputs against the same network
written with numpy. It runs as

.. code-block:: sh

   uv run python examples/csparse/tutorialNN1.py [samples] [--plot [FOLDER]] [--show]

where ``samples`` is the number of training samples (1,000,000 by default), and ``--plot`` saves the two
figures above. The other scripts run with ``uv run python examples/csparse/<name>.py`` and take no
options.
