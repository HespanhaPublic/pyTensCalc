.. _examples-semidefinite:

Semidefinite constraints
========================

The folder ``examples/semidefinite`` has nine problems with :term:`matrix inequalities <matrix inequality>`
(:func:`tc.matrix_ge <pytenscalc.symbolic.constraints.matrix_ge>`, ``tc.matrix_le``) or a
log-determinant, solved with :func:`tc.optimize <pytenscalc.solvers.optimize_solver.optimize>`; how to
write such problems is in :ref:`optimization-semidefinite`. In the mathematics, :math:`M \succ 0`
means that the symmetric matrix :math:`M` is positive definite (all its eigenvalues are positive),
and :math:`M \succeq 0` that it is positive semidefinite (none is negative); :math:`M \prec 0` and
:math:`M \preceq 0` say the same of :math:`-M`, and :math:`X \succeq Y` that :math:`X - Y \succeq 0`.
Both kinds are written in the same way, with ``tc.matrix_ge`` or ``tc.matrix_le``: the solver keeps the
matrix positive definite at every step, and can approach the boundary, where an eigenvalue is 0, as
closely as its tolerances ask. The start must therefore satisfy every matrix inequality strictly.

All the scripts share their command line: the size of the problem, ``--backend`` (default ``c``) and
``--seed``, the seed of the random data (default 0):

.. code-block:: sh

   uv run python examples/semidefinite/lyapunov.py 10 --backend c --seed 0

Each script solves the problem once, checks the solution against an independent one, and prints the
:term:`Newton steps <Newton step>`, the time of the solve and the errors. The results below are on
``c`` at the default sizes, with the default stopping tolerances (a :term:`duality gap` of
``1e-5``). The times are gathered in `Timings`_. Unless an entry has a part **Options**, its script
uses the solver's default options.

The symmetric matrix unknowns are built from their free entries (``tc.symmetric``), so the solver
has only those as unknowns, which makes it faster (see `Timings`_).

.. _example-largest-eigenvalue:

Largest eigenvalue
------------------

The largest eigenvalue of a symmetric matrix is the simplest quantity that a matrix inequality can
compute, so this is the example to start with; :ref:`optimization-semidefinite` explains it step by
step. For a random symmetric matrix :math:`A` of size :math:`n \times n` (default :math:`n = 20`),
the unknown is the number :math:`t`:

.. math::

   \min_t \; t \quad \text{subject to} \quad tI - A \succ 0.

The constraint holds when :math:`t` is above every eigenvalue of :math:`A`, so the smallest such
:math:`t` is the largest eigenvalue. The solver also returns the dual matrix :math:`\Lambda` of the
constraint, which at the solution is :math:`vv^\top` for the unit eigenvector :math:`v` of that
eigenvalue. The solver must start strictly inside the constraint: any :math:`t` above every eigenvalue will
do, and the script takes the sum of the absolute values of the entries of :math:`A`, plus 1.

.. code-block:: python
   :class: no-test

   A = tc.variable("A", n, n)
   t = tc.variable("t")
   Lambda1 = tc.variable("Lambda1_", n, n)  # the dual matrix of the matrix inequality
   Solver = tc.optimize(
       objective=t,
       variables=[t],
       constraints=[tc.matrix_ge(t * tc.eye(n, n), A)],
       parameters=[A],
       outputs={"t": t, "Lambda": Lambda1},
       ...
   )

**Run it.** ``uv run python examples/semidefinite/largest_eigenvalue.py 20``, where the size is
:math:`n`.

**Results.** The solver takes 9 :term:`Newton steps <Newton step>`. The eigenvalue is checked
against ``numpy.linalg.eigh``, and the dual matrix against :math:`vv^\top`: both errors are
:math:`2.5 \times 10^{-7}`.

**Reference.** L. Vandenberghe and S. Boyd, *Semidefinite Programming*, SIAM Review 38(1):49-95,
1996 (DOI 10.1137/1038003).

.. _example-lyapunov:

Lyapunov certificate
--------------------

A linear system :math:`\dot x = Ax` is stable when some function :math:`x^\top P x`, with
:math:`P \succ 0`, decreases along all its trajectories; such a matrix :math:`P` is a proof
(a certificate) of stability. For a random stable matrix :math:`A` of size :math:`n \times n`
(default :math:`n = 10`; all its eigenvalues have negative real parts), the script finds the
:math:`P` of smallest trace:

.. math::

   \min_{P = P^\top} \; \mathrm{trace}(P)
   \quad \text{subject to} \quad A^\top P + PA + I \prec 0.

The condition :math:`P \succ 0` is not among the constraints, because the inequality implies it when
:math:`A` is stable. To test a matrix :math:`A` that may be unstable, add it:
``tc.matrix_ge(P, tc.zeros(n, n))``; when :math:`A` is unstable, no :math:`P` then satisfies both. The
answer is known here, which gives the check: it is the solution of the Lyapunov equation
:math:`A^\top P + PA + I = 0`. The script starts from twice that solution, for which
:math:`A^\top P + PA + I = -I`, strictly inside the constraint.

.. code-block:: python
   :class: no-test

   A = tc.variable("A", n, n)
   p, P = tc.symmetric("P", n)  # the free entries and the matrix
   Solver = tc.optimize(
       objective=tc.trace(P),
       variables=[p],
       constraints=[tc.matrix_le(A.T @ P + P @ A + tc.eye(n, n), tc.zeros(n, n))],
       parameters=[A],
       outputs={"P": P},
       ...
   )

**Run it.** ``uv run python examples/semidefinite/lyapunov.py 10``, where the size is :math:`n`.

**Results.** The solver takes 5 :term:`Newton steps <Newton step>`, and the error of :math:`P`
against ``scipy.linalg.solve_continuous_lyapunov`` is :math:`5.6 \times 10^{-7}`.

**Reference.** S. Boyd, L. El Ghaoui, E. Feron and V. Balakrishnan, *Linear Matrix Inequalities in
System and Control Theory*, SIAM, 1994 (DOI 10.1137/1.9781611970777), Section 1.2 (the Lyapunov
inequality).

.. _example-hinf:

H-infinity norm
---------------

The :math:`H_\infty` norm :math:`\gamma` of a stable linear system is its largest gain: how much it
can amplify an input, over all frequencies. The system is :math:`\dot x = Ax + Bw`,
:math:`z = Cx`, with random matrices, :math:`n` states (default 8), 2 inputs :math:`w` and 2 outputs
:math:`z`. A theorem, the bounded-real lemma, turns a bound on the norm into a matrix inequality: the
square of the norm is the smallest :math:`g = \gamma^2` for which some symmetric :math:`P`
satisfies it.

.. math::

   \min_{P = P^\top, g} \; g
   \quad \text{subject to} \quad
   \begin{bmatrix} A^\top P + PA + C^\top C & PB \\ B^\top P & -g I \end{bmatrix} \prec 0.

.. code-block:: python
   :class: no-test

   p, P = tc.symmetric("P", n)  # the free entries and the matrix
   g = tc.variable("g")  # gamma^2
   matrix = tc.vstack(
       [
           tc.hstack([A.T @ P + P @ A + C.T @ C, P @ B]),
           tc.hstack([B.T @ P, -g * tc.eye(INPUTS, INPUTS)]),
       ]
   )
   Solver = tc.optimize(
       objective=g,
       variables=[p, g],
       constraints=[tc.matrix_le(matrix, tc.zeros(n + INPUTS, n + INPUTS))],
       parameters=[A, B, C],
       outputs={"g": g},
       ...
   )

The solver must start strictly inside the constraints. Here such a start comes from the structure of
the problem: :math:`P` from a Lyapunov equation, and then :math:`g` above :math:`\|PB\|^2`.

**Run it.** ``uv run python examples/semidefinite/hinf_norm.py 8``, where the size is the number of
states.

**Results.** The solver takes 13 :term:`Newton steps <Newton step>`. The norm is checked against the
peak over frequency of the largest singular value of :math:`C(j\omega I - A)^{-1}B` (a sweep refined
with SciPy): the relative error is :math:`1.6 \times 10^{-8}`.

**Reference.** S. Boyd, L. El Ghaoui, E. Feron and V. Balakrishnan, *Linear Matrix Inequalities in
System and Control Theory*, SIAM, 1994 (DOI 10.1137/1.9781611970777), Section 2.7.3 (the
bounded-real lemma).

.. _example-state-feedback:

Stabilizing state feedback
--------------------------

This example designs a controller: a gain :math:`K` for which the feedback :math:`u = Kx` stabilizes
an unstable system :math:`\dot x = Ax + Bu`, that is, makes :math:`A + BK` stable. The matrices are
random, with :math:`n` states (default 6) and 2 inputs. The conditions on :math:`K` and on the matrix
that proves stability multiply the two unknowns; with the unknowns :math:`Q = Q^\top` and
:math:`Y = KQ` instead, they become linear:

.. math::

   \min_{Q = Q^\top, Y, t} \; t + \rho \|Y\|^2
   \quad \text{subject to} \quad AQ + QA^\top + BY + Y^\top B^\top \preceq tI, \quad
   I \preceq Q \preceq 100\, I,

with :math:`\rho = 10^{-4}`, which keeps the gain moderate. The bounds on :math:`Q` keep :math:`t`
finite. A negative :math:`t` proves that :math:`K = YQ^{-1}` stabilizes the system, with the Lyapunov
function :math:`x^\top Q^{-1} x`. The script starts strictly inside the constraints, from
:math:`Q = 2I`, :math:`Y = 0` and :math:`t` equal to the largest eigenvalue of :math:`AQ + QA^\top` plus 1.

.. code-block:: python
   :class: no-test

   q, Q = tc.symmetric("Q", n)  # the free entries and the matrix
   Y = tc.variable("Y", INPUTS, n)
   t = tc.variable("t")
   eye = tc.eye(n, n)
   lyapunov = A @ Q + Q @ A.T + B @ Y + Y.T @ B.T
   Solver = tc.optimize(
       objective=t + RHO * tc.sum_squares(Y),
       variables=[q, Y, t],
       constraints=[
           tc.matrix_le(lyapunov, t * eye),
           tc.matrix_ge(Q, eye),
           tc.matrix_le(Q, Q_MAX * eye),
       ],
       parameters=[A, B],
       outputs={"Q": Q, "Y": Y, "t": t},
       ...
   )

**Run it.** ``uv run python examples/semidefinite/state_feedback.py 6``, where the size is the number
of states.

**Results.** The solver takes 21 :term:`Newton steps <Newton step>` and finds :math:`t = -5.7`. The
check is on the eigenvalues: their largest real part is 1.58 for :math:`A` (unstable) and -0.53 for
:math:`A + BK` (stable). The bound on :math:`Q` matters, since it limits the condition number of
:math:`Q`: with :math:`Q \preceq 10\, I`, the optimal :math:`t` is positive and the gain does not
stabilize.

**Reference.** S. Boyd, L. El Ghaoui, E. Feron and V. Balakrishnan, *Linear Matrix Inequalities in
System and Control Theory*, SIAM, 1994 (DOI 10.1137/1.9781611970777), Section 7.2.1 (the change of
variables :math:`Y = KQ`).

.. _example-max-cut:

Max-cut relaxation
------------------

The max-cut problem splits the nodes of a graph into two groups so that the edges between the groups
have the largest total weight. Trying every split takes too long on large graphs, but a semidefinite
program (the relaxation of Goemans and Williamson) bounds the weight of the largest cut from above.
For a random weighted graph with :math:`n` nodes (default 12), weights :math:`W` and Laplacian
:math:`L = \mathrm{diag}(W\mathbf{1}) - W`, the bound is

.. math::

   \max_X \; \tfrac{1}{4}\,\mathrm{trace}(LX) \quad \text{subject to} \quad
   \mathrm{diag}(X) = 1, \quad X \succeq 0.

The script minimizes :math:`-\mathrm{trace}(LX)/4`, from :math:`X = I`. The diagonal of :math:`X` is
known, so it need not be an unknown: ``tc.symmetric_from`` builds the symmetric :math:`X` from a
constant unit diagonal and the entries below it, which are the only unknowns, and
:math:`\mathrm{diag}(X) = 1` needs no constraint.

.. code-block:: python
   :class: no-test

   L = tc.variable("L", n, n)
   x = tc.variable("x", n * (n - 1) // 2)  # the entries below the diagonal
   X = tc.symmetric_from(tc.ones(n), x)  # the matrix, with unit diagonal
   Lambda1 = tc.variable("Lambda1_", n, n)  # the dual matrix of the matrix inequality
   Solver = tc.optimize(
       objective=-tc.trace(L @ X) / 4,
       variables=[x],
       constraints=[tc.matrix_ge(X, tc.zeros(n, n))],
       parameters=[L],
       outputs={"X": X, "Lambda": Lambda1},
       ...
   )

**Run it.** ``uv run python examples/semidefinite/max_cut.py 12``, where the size is the number of
nodes; the check by brute force tries :math:`2^{n-1}` cuts, so keep it small.

**Results.** The solver takes 9 :term:`Newton steps <Newton step>`. Two checks:

- The dual matrix :math:`\Lambda` proves the bound: when :math:`\Lambda \succeq 0`, the sum of the entries
  of :math:`y = \mathrm{diag}(\Lambda + L/4)` is at least the weight of any cut, and it matches the bound within a relative :math:`3.7 \times 10^{-7}`.
- Brute force over the :math:`2^{n-1}` cuts finds a largest cut of 0.988 times the bound, above the
  0.878 that Goemans and Williamson guarantee.

The constant unit diagonal makes each Newton step 1.7 times faster on ``c`` (1.5 times on
``c-blocks``) than 12 more unknowns and the constraint :math:`\mathrm{diag}(X) = 1`, with the same
steps and solution. The :term:`Newton matrix` is dense in the 66 entries below the diagonal.

**Reference.** M. X. Goemans and D. P. Williamson, *Improved approximation algorithms for maximum
cut and satisfiability problems using semidefinite programming*, Journal of the ACM
42(6):1115-1145, 1995 (DOI 10.1145/227683.227684).

.. _example-nearest-correlation:

Nearest correlation matrix
--------------------------

A matrix of correlations estimated from incomplete data may not be a valid one: it can have negative
eigenvalues. This example repairs it, by finding the correlation matrix nearest to a symmetric matrix
:math:`G` with a unit diagonal that is not positive semidefinite (random, of size
:math:`n \times n`, default :math:`n = 10`):

.. math::

   \min_X \; \|X - G\|^2 \quad \text{subject to} \quad \mathrm{diag}(X) = 1, \quad X \succeq 0.

As in :ref:`example-max-cut`, :math:`X` has a constant unit diagonal, so its unknowns are the entries
below the diagonal, and :math:`\mathrm{diag}(X) = 1` needs no constraint. The script starts from
:math:`X = I`.

.. code-block:: python
   :class: no-test

   G = tc.variable("G", n, n)
   x = tc.variable("x", n * (n - 1) // 2)  # the entries below the diagonal
   X = tc.symmetric_from(tc.ones(n), x)  # the matrix, with unit diagonal
   Solver = tc.optimize(
       objective=tc.sum_squares(X - G),
       variables=[x],
       constraints=[tc.matrix_ge(X, tc.zeros(n, n))],
       parameters=[G],
       outputs={"X": X},
       ...
   )

**Run it.** ``uv run python examples/semidefinite/nearest_correlation.py 10``, where the size is
:math:`n`.

**Results.** The solver takes 8 :term:`Newton steps <Newton step>`, and the error of :math:`X` against
Higham's alternating projections is :math:`2 \times 10^{-5}`. The solution is singular (several zero
eigenvalues), so the stopping tolerance of the :term:`duality gap`, ``1e-5``, leaves an error of that
order; a smaller ``gap_tolerance`` gives more digits. Each Newton step is 2.1 times faster than with
the diagonal as unknowns and the constraint (1.9 times on ``c-blocks``), with the same steps and
solution.

**Reference.** N. J. Higham, *Computing the nearest correlation matrix: a problem from finance*,
IMA Journal of Numerical Analysis 22(3):329-343, 2002 (DOI 10.1093/imanum/22.3.329).

.. _example-ellipsoid:

Minimum-volume ellipsoid
------------------------

The smallest ellipsoid around a set of points summarizes where they are. The script finds the
ellipsoid :math:`\{x : \|Ax + b\| \le 1\}` of least volume that contains :math:`m` random points
:math:`x_k` in 3 dimensions (default :math:`m = 50`); the unknowns are the :math:`3 \times 3` matrix
:math:`A` and the vector :math:`b`, and the volume is proportional to :math:`1/\det A`:

.. math::

   \min_{A = A^\top, b} \; -\log\det A
   \quad \text{subject to} \quad \|Ax_k + b\|^2 \le 1, \quad k = 1, \dots, m.

Two choices make this easy to solve. Any :math:`QA` with a rotation :math:`Q` describes the same
ellipsoid; the symmetric :math:`A` is the positive definite one, which the problem then determines.
And no matrix inequality is needed to keep :math:`A` positive definite: the log-determinant is a
barrier of its own, since the cost grows without bound as :math:`A` approaches a singular matrix. The script starts from a ball around the mean of the points, with a
radius 1.1 times the distance to the farthest one.

.. code-block:: python
   :class: no-test

   a, A = tc.symmetric("A", DIMENSION)  # the free entries and the matrix
   b = tc.variable("b", DIMENSION, 1)
   image = A @ points + b @ tc.ones(1, m)  # shape: (DIMENSION, m)
   Solver = tc.optimize(
       objective=-tc.logdet(tc.ldl(A)),
       variables=[a, b],
       constraints=[tc.sum(image * image, axis=0) <= tc.ones(m)],
       parameters=[points],
       outputs={"A": A, "b": b},
       options=tc.OptimizeOptions(verbose_level=0, affine_step=True),
       ...
   )

**Options.** The script changes one default (see :ref:`optimization-options`). With
``affine_step=True``, the solver takes the :term:`affine step`, which lowers the
:term:`barrier parameter` faster on this problem: without it, the solver takes 25
:term:`Newton steps <Newton step>` instead of 17, and on other data 100 were not enough
(:ref:`the measurements <measurements-affine>`).

**Run it.** ``uv run python examples/semidefinite/min_volume_ellipsoid.py 50``, where the size is the
number of points. With ``--plot [FOLDER]``, the script saves the figure below; with ``--show``, it
displays it.

**Results.** The solver takes 17 Newton steps. Against Khachiyan's algorithm, a specialized method
for this problem, the errors are :math:`2.9 \times 10^{-5}` (shape) and
:math:`5.4 \times 10^{-5}` (center).

.. figure:: figures/min_volume_ellipsoid_ellipsoid.png
   :width: 80%
   :alt: The points and the ellipsoid of minimum volume that contains them

   The 50 points and the smallest ellipsoid that contains them. The few points in red, which lie on
   the ellipsoid, determine it: without the others, it would be the same.

**References.**

* S. Boyd and L. Vandenberghe, *Convex Optimization*, Cambridge University Press, 2004, Section
  8.4.1 (the formulation, problem (8.11)).
* L. G. Khachiyan, *Rounding of polytopes in the real number model of computation*, Mathematics of
  Operations Research 21(2):307-320, 1996 (DOI 10.1287/moor.21.2.307).
* M. J. Todd and E. A. Yildirim, *On Khachiyan's algorithm for the computation of minimum-volume
  enclosing ellipsoids*, Discrete Applied Mathematics 155(13):1731-1744, 2007 (DOI
  10.1016/j.dam.2007.02.013).

.. _example-covariance-steering:

Covariance steering
-------------------

Noise makes the state of a system uncertain, and feedback can shape that uncertainty over time. This
example finds the linear feedback :math:`u(k) = K(k)x(k)` that minimizes the expected quadratic cost
of a system with noise, and can also keep the covariance of the state below a bound at every step.
The system is a double integrator (a position and a velocity, sampled every 0.2),
:math:`x(k+1) = Ax(k) + Bu(k) + w(k)`, over a :term:`horizon` of :math:`T` steps (default 20), with
noise :math:`w(k)` of covariance :math:`W = \mathrm{diag}(0.001, 0.01)`.

The unknowns are not the gains but the covariances :math:`S(k)` of :math:`x(k)`, the products
:math:`U(k) = K(k)S(k)`, and bounds :math:`Y(k)` of :math:`K(k)S(k)K(k)^\top`. In them, the expected
cost is linear:

.. math::

   \min_{S, U, Y} \; \sum_{k=0}^{T} \mathrm{trace}(Q S(k)) + \sum_{k=0}^{T-1} R\, Y(k),

with the weights :math:`Q = \mathrm{diag}(1, 0.1)` of the state and :math:`R = 0.1` of the control,
from :math:`S(0) = \mathrm{diag}(1, 0.5)`. The dynamics of the covariances and the bound :math:`Y(k)`
are, at every step, two matrix inequalities:

.. math::

   \begin{bmatrix} S(k+1) - W & AS(k) + BU(k) \\ (AS(k) + BU(k))^\top & S(k) \end{bmatrix}
   \succeq 0, \qquad
   \begin{bmatrix} Y(k) & U(k) \\ U(k)^\top & S(k) \end{bmatrix} \succeq 0.

A block matrix :math:`\begin{bmatrix} M & N \\ N^\top & S \end{bmatrix}` with :math:`S \succ 0` is positive
semidefinite exactly when :math:`M \succeq N S^{-1} N^\top` (the *Schur complement*). So the first says :math:`S(k+1) \succeq (AS + BU) S^{-1} (AS + BU)^\top + W`,
the propagation of the covariance relaxed to an inequality, and the second
:math:`Y(k) \succeq U S^{-1} U^\top = K S K^\top`; both hold with equality at the solution. With ``--bound``, a
third one, :math:`S(k+1) \preceq s_{\max}(k) I`, keeps the covariances below a bound.

.. code-block:: python
   :class: no-test

   s = tc.variable("s", 3, T)  # free entries of S(1), ..., S(T)
   U = tc.variable("U", NU, NX, T)  # U(0), ..., U(T-1)
   y = tc.variable("y", T)  # Y(0), ..., Y(T-1)
   pattern = np.array([[0, 1], [1, 2]])  # the free entries of a symmetric 2 x 2 matrix
   S = [S0] + [tc.structured_from(pattern, s[:, k]) for k in range(T)]  # S(0), ..., S(T)
   constraints = []
   for k in range(T):
       AS_BU = A @ S[k] + B @ U[:, :, k]  # shape: (NX, NX)
       dynamics = tc.vstack([tc.hstack([S[k + 1] - W, AS_BU]), tc.hstack([AS_BU.T, S[k]])])
       effort = tc.vstack(
           [tc.hstack([tc.reshape(y[k], [1, 1]), U[:, :, k]]), tc.hstack([U[:, :, k].T, S[k]])]
       )
       constraints += [
           tc.matrix_ge(dynamics, tc.zeros(2 * NX, 2 * NX)),
           tc.matrix_ge(effort, tc.zeros(NU + NX, NU + NX)),
       ]
       if bound:
           constraints.append(tc.matrix_le(S[k + 1], smax[k] * tc.eye(NX, NX)))
   cost = sum(tc.trace(Q @ S[k]) for k in range(T + 1)) + R * tc.sum(y)

Each matrix inequality is on the variables of one or two consecutive steps, the structure of an
:term:`MPC` with a semidefinite constraint at each time step. The :term:`Newton matrix` then has
:term:`stages <stage>` (blocks that repeat once per time step), which the backend ``c-blocks`` factors
stage by stage.

The start, and the bound :math:`s_{\max}(k)`, come from the classical solution of the problem without
the bound, the finite-horizon LQR (linear-quadratic regulator), computed by a Riccati recursion. With
``--bound``, a more aggressive LQR gives the start, and :math:`s_{\max}(k)` is 1.02 times the largest
eigenvalue of its covariances. The covariances of the ordinary LQR exceed that bound in the middle of
the horizon, so the bound is active there.

**Run it.** ``uv run python examples/semidefinite/covariance_steering.py 20 --bound``, where the size
is the horizon :math:`T`; without ``--bound``, the covariances are free. The data are fixed, so
``--seed`` changes nothing. When cvxpy is installed, the script also solves the program with the bound
with cvxpy, and compares the costs. With ``--plot [FOLDER]``, it saves the figures below; with
``--show``, it displays them.

**Results.** Without the bound, the solver takes 10 :term:`Newton steps <Newton step>`. The LQR is the
optimal linear feedback, which gives the check: the cost is within a relative
:math:`4 \times 10^{-7}` of the LQR's, and the gains :math:`K(k) = U(k)S(k)^{-1}` within
:math:`9 \times 10^{-4}` (the small eigenvalues of :math:`S(k)`, about 0.01, amplify the errors of
:math:`U(k)`).

With the bound (60 matrix inequalities), the solver takes 31 Newton steps. The check is against the
closed-loop covariances of the gains found and cvxpy's solution of the same program: the cost is
within a relative :math:`3 \times 10^{-7}` of cvxpy's.

.. figure:: figures/covariance_steering_covariances.png
   :width: 80%
   :alt: Ellipses of the covariance of the state along the horizon, inside the ellipses of the bound

   The covariance of the state along the horizon, with the bound: each ellipse holds the states
   within one standard deviation of the mean, and stays inside the ellipse of the bound (dotted).

.. figure:: figures/covariance_steering_standard_deviations.png
   :width: 80%
   :alt: Standard deviations of the state, and largest eigenvalue of the covariance, over time

   The standard deviations of the position and of the velocity, and the largest eigenvalue of the
   covariance, for the LQR and for the solution with the bound. The LQR breaks the
   bound from :math:`t = 0.8` to about 1.6; the solution meets it, by moving faster at the start.

**References.**

* A. Hotz and R. E. Skelton, *Covariance control theory*, International Journal of Control
  46(1):13-32, 1987 (DOI 10.1080/00207178708933880), where the state's covariance is what the
  feedback assigns.
* F. Liu, G. Rapakoulias and P. Tsiotras, *Optimal covariance steering for discrete-time linear
  stochastic systems*, IEEE Transactions on Automatic Control 70(4):2289-2304, 2025 (DOI
  10.1109/TAC.2024.3472788), Section IV.B, for the finite horizon and its semidefinite program
  (there, with a given final covariance).

.. _example-information-trajectory:

Information along a trajectory
------------------------------

Where should an aircraft fly so that its measurements tell the most about the position of an emitter
on the ground? The aircraft flies at constant speed (50 m/s) and altitude (1000 m), with a
bounded turn rate, and measures the Doppler shift (the range rate) of the emitter every 2 seconds.
The position :math:`\theta` of the emitter has a Gaussian prior, with a standard deviation of 10 m.
Over :math:`T` steps (default 60), the script solves

.. math::

   \max \; \log\det F(T-1) - \lambda_u \textstyle\sum_k u(k)^2 \quad \text{subject to the
   vehicle's dynamics,} \quad |u(k)| \le \omega_{\max}, \quad F(k+1) = F(k) + Q(x(k+1)),
   \quad F(k) \succeq \gamma(k) I,

where

- :math:`x(k)` is the aircraft's position and heading, and :math:`u(k)` its turn rate, bounded by
  :math:`\omega_{\max} = 0.05` rad/s and weighted by :math:`\lambda_u = 100`;
- :math:`F(k)`, a :math:`2 \times 2` matrix, is the Fisher information of :math:`\theta`: the larger
  it is, the better the prior and the measurements so far determine the position;
- :math:`Q(x) = gg^\top/\sigma^2` is what one measurement adds to it, with :math:`g` the
  :term:`gradient` of the range rate at the prior's mean and :math:`\sigma = 0.5` m/s the standard
  deviation of a measurement;
- :math:`\gamma(k)` is a threshold: the last constraint keeps the Cramér-Rao bound
  :math:`F(k)^{-1}`, which limits how accurate an estimate of :math:`\theta` can be, below
  :math:`I/\gamma(k)` at every step. The threshold is half the smallest eigenvalue of the start's
  :math:`F(k)`.

That constraint is one :math:`2 \times 2` matrix inequality per step, on the state :math:`F(k)` of
that step.

.. code-block:: python
   :class: no-test

   constraints = [
       x[:, 0] == x_init,
       x[0, 1:] == x[0, :-1] + step * tc.cos(x[2, :-1]),
       x[1, 1:] == x[1, :-1] + step * tc.sin(x[2, :-1]),
       x[2, 1:] == x[2, :-1] + DT * OMEGA_MAX * w,
       w <= 1,
       w >= -1,
       f[:, 0] == f_init,
       f[:, 1:] == f[:, :-1] + UPSILON**2 * tc.vstack([q11, q21, q22]),
   ]
   pattern = np.array([[0, 1], [1, 2]])  # the free entries of a symmetric 2 x 2 matrix
   F = [tc.structured_from(pattern, f[:, k]) for k in range(T)]
   constraints += [tc.matrix_ge(F[k], gamma[k] * tc.eye(2, 2)) for k in range(1, T)]
   log_det = tc.log(F[-1][0, 0] * F[-1][1, 1] - F[-1][1, 0] ** 2) - 4 * np.log(UPSILON)
   objective = -log_det + LAMBDA_U * OMEGA_MAX**2 * tc.sum(w**2)

The variables are scaled to be of order one: positions in km, the information in units of the
prior's (``f`` holds the free entries of :math:`F(k)` times ``UPSILON**2``, with ``UPSILON`` the
prior's standard deviation, 10 m), and turn rates as fractions of :math:`\omega_{\max}` (``w``). Scaling matters:
without it, the solver did not converge on ``c`` with the option ``regularization="curvature"``.

The problem is not :term:`convex`, and the solver finds a local optimum near where it starts: a circle
at 80% of the largest turn rate.

**Run it.** ``uv run python examples/semidefinite/information_trajectory.py 60``, where the size is
the horizon :math:`T`. The data are fixed, so ``--seed`` changes nothing. The solver converges for
horizons from 20 to 120; at 10 and 15 it reaches a :term:`saddle point`, which the second-order check
rejects, and does not converge. With ``--plot [FOLDER]``, the script saves the figures below; with
``--show``, it displays them.

**Results.** The solver takes 27 :term:`Newton steps <Newton step>`. The check recomputes the
trajectory and the information matrices from the turn rates found, and the thresholds: the trajectory
is within :math:`4 \times 10^{-4}` m, and the information within a relative :math:`2 \times 10^{-7}`. Two of
the bounds :math:`F(k) \succeq \gamma(k) I` hold with equality at the solution.

.. figure:: figures/information_trajectory_trajectory.png
   :width: 80%
   :alt: Trajectory of the start and of the solution, in three dimensions

   The trajectory of the start, which circles near the emitter, and that of the solution, which
   turns less and flies away from it.

.. figure:: figures/information_trajectory_cramer_rao_bound.png
   :width: 80%
   :alt: Cramér-Rao bound on the error of the emitter's position, and turn rate, over time

   Above, the bound on the standard deviation of the estimate of the emitter's position, in the
   worst direction: the solution stays below the threshold, and touches it at two times. Below, the
   turn rates, within their limits.

**Notes.** The problem is after the paper below, which maximizes the information at the end only, by
Hamilton-Jacobi equations; the thresholds along the way and the turning penalty are the example's.

**Reference.** M. R. Kirchner, D. Grimsman, J. P. Hespanha and J. R. Marden, *Trajectories for the
Optimal Collection of Information*, IEEE Aerospace Conference, 2023 (DOI
10.1109/AERO55745.2023.10115945).

Timings
-------

The table gives the :term:`Newton steps <Newton step>` and the median times of 20 solves in ms,
on the backend ``c``, at the default sizes, on a MacBook Pro with an Intel Core i7-8850H. The solves were
timed apart: each script prints the time of its one solve.

.. list-table::
   :header-rows: 1
   :widths: 6 3 3 3

   * - Problem and size
     - Newton steps
     - ``"c"``
     - ``"c"``, per Newton step
   * - :ref:`example-largest-eigenvalue`, :math:`n = 20`
     - 9
     - 0.51
     - 0.056
   * - :ref:`example-lyapunov`, :math:`n = 10`
     - 5
     - 0.73
     - 0.15
   * - :ref:`example-hinf`, :math:`n = 8`
     - 13
     - 0.97
     - 0.074
   * - :ref:`example-state-feedback`, :math:`n = 6`
     - 21
     - 0.85
     - 0.040
   * - :ref:`example-max-cut`, :math:`n = 12`
     - 9
     - 0.67
     - 0.074
   * - :ref:`example-nearest-correlation`, :math:`n = 10`
     - 8
     - 0.33
     - 0.041
   * - :ref:`example-ellipsoid`, :math:`m = 50`
     - 17
     - 0.25
     - 0.014
   * - :ref:`example-covariance-steering`, :math:`T = 20`
     - 10
     - 0.53
     - 0.053
   * - :ref:`example-covariance-steering`, :math:`T = 20`, with the bound
     - 31
     - 2.0
     - 0.065
   * - :ref:`example-information-trajectory`, :math:`T = 60`
     - 27
     - 2.4
     - 0.087

Compared with full matrix variables (with the penalty
:math:`\|X - X^\top\|^2` in the cost where nothing else sets their antisymmetric part, see
:ref:`optimization-semidefinite`), ``tc.symmetric`` makes the time per Newton step 1.4 to 2.3 times
smaller (14.7 times on the max-cut relaxation, 1.2 and 3.6 times on the ellipsoid and the nearest
correlation matrix), with the same solutions.

Notes on the tests
------------------

The repository's tests (``tests/solvers/test_semidefinite_examples.py``) run all nine at small sizes
on ``python`` and ``c``, and the covariance steering and the information trajectory on ``c-blocks``
too.
