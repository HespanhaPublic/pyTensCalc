.. _examples-allocation:

Sharing a total under limits
============================

Many decisions split a total: money among investments, a budget among projects, a load among
machines. Each part has a cost or a gain and a limit, and the parts add up to the total. The example
splits money among investments, with :func:`tc.optimize <pytenscalc.solvers.optimize_solver.optimize>`.

.. _example-portfolio:

Portfolio: return against risk
------------------------------

There are 20 investments. For each we know the return to expect, and for each pair how much their
returns vary together. We look for the fraction :math:`x_i` of the money to put in each, for a large
return and a small risk:

.. math::

   \max_x \; r^\top x - \gamma \, x^\top C x
   \quad \text{subject to} \quad
   \sum_i x_i = 1, \quad 0 \le x_i \le x_\text{most}

The vector :math:`r` holds the expected returns, and :math:`C` is their covariance matrix, so
:math:`x^\top C x` is the variance of the return of the whole, which measures its risk. The number
:math:`\gamma` says how much the investor dislikes risk. No investment gets more than
:math:`x_\text{most} = 15\%` of the money. The data are made up.

.. code-block:: python
   :class: no-test

   expected = r @ x
   variance = x @ C @ x
   Portfolio = tc.optimize(
       objective=aversion * variance - expected,  # minimized, so the signs change
       variables=[x],
       constraints=[tc.sum(x) == 1, x >= 0, x <= most],
       parameters=[r, C, aversion, most],
       outputs={"x": x, "expected": expected, "variance": variance},
       backend="python",
       classname="Portfolio",
   )

Since ``aversion`` is a parameter, one solver gives the whole *efficient frontier*, the largest
expected return for each level of risk: the script calls it for 25 values.

**Run it.** The script is ``examples/portfolio.py``:

.. code-block:: sh

   uv run python examples/portfolio.py [--plot [FOLDER]] [--show]

**Results.** Each solve takes 12 to 14 :term:`Newton steps <Newton step>`. The cost of the solution in
the middle of the frontier matches SciPy's ``minimize`` (SLSQP) within :math:`10^{-4}`.

.. figure:: figures/portfolio_frontier.png
   :width: 100%
   :alt: The efficient frontier above and to the left of the investments, and the split of the money

   Left: every solution has less risk than any investment alone, because the variations of different
   investments partly cancel. Right: the split of the money along the frontier, one band for each
   investment; those that accept more risk use fewer investments, up to the limit of 15% in each.

**Notes.** Written for pyTensCalc. A test checks the solution against SciPy's on every
:term:`backend`.
