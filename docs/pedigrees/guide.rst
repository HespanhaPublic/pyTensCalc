pedigrees: a cache of outputs
=============================

``pedigrees`` saves the outputs of a long computation on disk, keyed by its parameters, and gives
them back when the same computation is asked for again, in this run or in a later one. Each saved
result is a folder (an *entry*) with the outputs and a readable file, ``pedigree.json``, that
records the parameters that produced them: the *pedigree* of the outputs. It needs nothing outside
Python's standard library, and is installed with ``pip install pedigrees``.

When to use it
--------------

Use ``pedigrees`` when a computation takes long enough that redoing it is worth avoiding, and its
result must outlive the Python process: generated and compiled code, simulations, fits, processed
data sets. It suits these cases in particular:

- **The outputs are files**, or objects that cannot be pickled (a compiled library, a database):
  the function writes them into a folder, and a function of yours loads them.
- **You want to see what is in the cache.** Each entry's ``pedigree.json`` lists its parameters,
  and the cache can be listed, searched by parameter and cleaned from Python.
- **A function fills in defaults from its data** (a scale, a tolerance, a size): a *checkpoint*
  records the values it actually used, so that two calls that end up with the same values share
  an entry, and the pedigree says what was used.
- **Several processes may compute the same entry at once** (jobs on a cluster): an entry is built
  in a temporary folder and renamed when complete, so no process ever sees half an entry.

It is not the right tool when:

- **The computation is cheap, or its result is needed only during one run**: use
  :func:`functools.cache` (or :func:`functools.lru_cache`), which keeps results in memory, with no
  disk access.
- **The arguments are arbitrary objects** with no stable description (open files, models defined
  by code): ``pedigrees`` refuses to build a key from them, rather than guess from their ``repr``
  or their pickle, which can change between runs. You can give such objects a method
  ``__pedigree__`` that describes them (see `What goes in the key`_).
- **You need automatic invalidation or eviction**: ``pedigrees`` never removes an entry by
  itself, and it detects only changes to the source of the decorated function; versions of the
  code it calls go in the key explicitly (``extra``).

An example: a parameter study
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A script runs a slow simulation for a grid of parameters, then analyzes the results. While the
study evolves, the script is run again and again: the grid grows, a run is interrupted, the analysis
changes. With the simulation cached, each run computes only the points it has not computed before,
in any earlier run:

.. code-block:: python
   :class: fresh

   import pedigrees

   computed = []


   @pedigrees.cached(folder="study")
   def simulate(damping: float, stiffness: float, steps: int = 1000) -> list[float]:
       """Positions of a damped oscillator, by the explicit Euler rule (stands for hours of work)."""
       computed.append((damping, stiffness))
       position, velocity, dt = 1.0, 0.0, 0.01
       trajectory = []
       for _ in range(steps):
           position, velocity = (
               position + dt * velocity,
               velocity - dt * (damping * velocity + stiffness * position),
           )
           trajectory.append(position)
       return trajectory


   for damping in (0.1, 0.5):
       for stiffness in (1.0, 4.0):
           simulate(damping, stiffness)
   print(len(computed))  # 4

   # the next day: the grid grows; only the new points are computed
   for damping in (0.1, 0.5, 1.0):
       for stiffness in (1.0, 4.0):
           final = simulate(damping, stiffness)[-1]
   print(len(computed))  # 6

   # which runs does the cache hold? the pedigrees say
   for entry in pedigrees.Cache("study").entries():
       print(entry.parameters["damping"], entry.parameters["stiffness"])
   # 0.1 1.0
   # 0.1 4.0
   # ...

Without the cache, the second loop would redo the four simulations of the first; with
:func:`functools.cache`, it would redo them in every new run of the script. Changing the function
``simulate`` changes its key (a hash of its source is part of it), so its old results are not
reused; changing only the analysis after it reuses every simulation. A change to another function
that ``simulate`` calls is not detected: put a version of that code in the key, with ``extra`` (see
`What goes in the key`_).

Compared with memoization
~~~~~~~~~~~~~~~~~~~~~~~~~

Memoization (:func:`functools.cache`) keeps the result of each call in memory, keyed by the
arguments' hashes, for the life of the process. ``pedigrees`` is memoization on disk, with these
differences:

.. list-table::
   :header-rows: 1
   :widths: 25 35 40

   * -
     - :func:`functools.cache`
     - ``pedigrees``
   * - Where results live
     - in memory, until the process ends
     - in folders on disk, until removed
   * - Key
     - the arguments' ``hash`` and ``==``
     - a hash of a canonical JSON description of the arguments (defaults included), which is
       also written out readably
   * - Results
     - the return value
     - the pickled return value, or files the function writes
   * - Arguments allowed
     - hashable objects
     - plain data, dataclasses, numpy arrays, objects with ``__pedigree__``
   * - Changes to the code
     - not an issue (memory only)
     - the source of the function is part of the key; other versions via ``extra``
   * - Removal
     - ``cache_clear()``
     - :meth:`~pedigrees.Cache.entries`, :meth:`~pedigrees.Cache.remove`,
       :meth:`~pedigrees.Cache.clear`

Disk caches such as ``joblib.Memory`` are closer: they also pickle results to disk. ``pedigrees``
differs from them mainly in keys made from a description of the arguments (never from a pickle),
in readable pedigrees, in outputs that are folders of files, and in checkpoints.

A first cache
-------------

The decorator :func:`~pedigrees.cached` caches a function: a call with the same arguments as an
earlier one returns the saved result without running the function. The result is pickled into the
entry:

.. code-block:: python

   import pedigrees

   runs = []


   @pedigrees.cached(folder="cache")
   def simulate(n: int, method: str = "newton") -> dict:
       runs.append(n)  # stands for a long computation
       return {"n": n, "method": method, "value": n**2}


   print(simulate(10))  # {'n': 10, 'method': 'newton', 'value': 100}
   print(simulate(10))  # the same, loaded from the cache
   print(simulate(10, method="newton"))  # the same arguments, defaults filled in: a hit
   print(simulate(11))  # other arguments: computed
   print(runs)  # [10, 11]

The cache folder ``cache`` now holds one folder per entry, named after the function and a hash of
the key, ``simulate-<hash>``, with the pickled result and the pedigree:

.. code-block:: python

   import json
   from pathlib import Path

   cache = pedigrees.Cache("cache")
   for entry in cache.entries():
       print(entry.folder.name.startswith("simulate-"))  # True
       print(sorted(path.name for path in entry.folder.iterdir()))
       # ['pedigree.json', 'result.pickle']

   pedigree = json.loads((cache.entries()[0].folder / "pedigree.json").read_text())
   print(pedigree["parameters"]["n"], pedigree["parameters"]["method"])  # 10 newton
   print(sorted(pedigree))  # ['created', 'info', 'key', 'name', 'parameters']

``pedigree.json`` holds the name of the entry, its key, when it was created, its parameters and
information that is not part of the key (``info``, see `Outputs that are files`_). Its
``parameters`` also hold ``function_source``, a hash of the function's source (see below).

What goes in the key
--------------------

The key of a call is made of:

- **the arguments**, by parameter name, with the defaults filled in, so ``simulate(10)`` and
  ``simulate(10, "newton")`` are the same call;
- **minus** those named in ``exclude``: arguments that do not change the result, such as
  ``verbose`` or a flag for plots;
- **plus** the items of ``extra``: what the result depends on besides the arguments, such as the
  versions of the libraries the function calls (a dictionary, or a function that returns one);
- **plus** a hash of the function's source (``function_source``; turn it off with
  ``source_hash=False``), so that an entry saved by other code is not reused after the function
  changes.

.. code-block:: python

   import numpy as np


   @pedigrees.cached(folder="cache", exclude=("verbose",), extra={"model": "v2"})
   def fit(data: np.ndarray, degree: int = 2, verbose: bool = False) -> list[float]:
       if verbose:
           print("fitting")
       return np.polyfit(np.arange(len(data)), data, degree).tolist()


   data = np.array([1.0, 2.0, 5.0, 10.0])
   first = fit(data)
   print(fit(data, verbose=True) == first)  # True: verbose is not in the key, so a hit
   print(fit(data, degree=3) == first)  # False: another entry

A key is built from a canonical description of each value (:func:`~pedigrees.describe`), never
from its ``repr`` or its pickle:

- ``None``, booleans, numbers and strings as they are; lists, tuples and dictionaries with string
  keys, item by item;
- dataclasses by their class name and fields;
- numpy arrays by their shape and type, and by their values when they have at most 100 entries,
  else by a hash of their data;
- any other object by what its method ``__pedigree__()`` returns; without one, it is refused with
  a :class:`TypeError`.

.. code-block:: python

   from dataclasses import dataclass


   @dataclass(frozen=True)
   class Settings:
       tolerance: float = 1e-6
       iterations: int = 100


   print(pedigrees.describe(Settings()))
   # {'dataclass': 'Settings', 'fields': {'tolerance': 1e-06, 'iterations': 100}}
   print(pedigrees.describe(np.zeros(2)))
   # {'array': [2], 'dtype': 'float64', 'values': [0.0, 0.0]}


   class Model:
       """An object described by its name and size, as the key should see it."""

       def __init__(self, name: str, size: int) -> None:
           self.name = name
           self.size = size

       def __pedigree__(self) -> dict:
           return {"name": self.name, "size": self.size}


   print(pedigrees.key_of({"model": Model("a", 3)}) == pedigrees.key_of({"model": Model("a", 3)}))
   # True: equal descriptions give equal keys

The description is turned into JSON with sorted keys and exact numbers
(:func:`~pedigrees.canonical`), and the key is its blake2b hash (:func:`~pedigrees.key_of`). The
first 16 hexadecimal digits of the key name the entry's folder; on a hit, the stored parameters are
compared with the new ones, so two keys that share those digits get two entries
(``<name>-<hash>-1``), never each other's result.

Outputs that are files
----------------------

Some results are files, or objects that cannot be pickled (a compiled library is both).
For them, give ``output``, the name of the function's parameter that receives the folder to write
into, and ``load``, which makes the result from that folder. The function then returns ``None``, or
a dictionary of information to store in the pedigree (not part of the key). Every call returns
``load(folder, parameters, entry)``, on a miss and on a hit alike: ``folder`` holds the outputs,
``parameters`` the arguments by name, with the defaults filled in, and ``entry`` is the
:class:`~pedigrees.Entry`, or ``None`` when the call runs without a cache (see
`Choosing the cache per call`_):

.. code-block:: python

   def read_table(folder: Path, parameters: dict, entry: pedigrees.Entry | None) -> list[str]:
       return (folder / "table.txt").read_text().splitlines()


   @pedigrees.cached(folder="cache", load=read_table, output="folder")
   def make_table(rows: int, folder: Path | None = None) -> dict:
       (folder / "table.txt").write_text("\n".join(f"row {k}" for k in range(rows)))
       return {"note": "written by make_table"}  # stored in the pedigree's info


   print(make_table(3))  # ['row 0', 'row 1', 'row 2']
   print(make_table(3))  # the same, read from the entry
   entry = [e for e in pedigrees.Cache("cache").entries() if e.name == "make_table"][0]
   print(entry.info)  # {'note': 'written by make_table'}

The output parameter needs a default (``None``), since callers leave it out: the decorator passes
the entry's temporary folder, which becomes the entry when the function returns.

Choosing the cache per call
---------------------------

``folder`` and ``name`` can be functions of the parameters (the arguments by name, defaults
filled in). A ``folder`` function that returns ``None`` runs the function without a cache: then,
with ``load``, it writes into the folder that the caller gives in the parameter named by ``output``
(``folder`` in ``make_table``), else into a new temporary folder. A library can expose its cache this way: an argument that turns it off, another
that names the entries.

.. code-block:: python

   @pedigrees.cached(
       folder=lambda parameters: "cache" if parameters["use_cache"] else None,
       name=lambda parameters: f"square_{parameters['x']}",
       exclude=("use_cache",),
   )
   def square(x: int, use_cache: bool = True) -> int:
       return x * x


   print(square(4), square(5, use_cache=False))  # 16 25
   names = [entry.name for entry in pedigrees.Cache("cache").entries()]
   print("square_4" in names, "square_5" in names)  # True False

Defaults computed from the data: checkpoints
--------------------------------------------

A function often accepts ``None`` for a parameter and computes its value from the data. Looked up
before the function runs, the key would hold ``None``: two calls that end up with the same value,
one given and one computed, would make two entries, and the pedigree would not say which value was
used. With ``checkpoint=True``, the function calls :func:`~pedigrees.checkpoint` once, after it has
filled in those values, and passes them to it; the cache is looked up there, with the values in
place:

.. code-block:: python

   computed = []


   @pedigrees.cached(folder="cache", checkpoint=True)
   def normalize(data: list[float], scale: float | None = None) -> list[float]:
       if scale is None:
           scale = max(data)  # filled in from the data
       point = pedigrees.checkpoint(scale=scale)  # a hit stops here and returns the saved result
       computed.append(point.parameters["scale"])
       return [value / point.parameters["scale"] for value in point.parameters["data"]]


   print(normalize([1.0, 2.0, 4.0]))  # [0.25, 0.5, 1.0]: computed, with scale 4.0
   print(normalize([1.0, 2.0, 4.0], scale=4.0))  # the same entry: a hit
   print(computed)  # [4.0]

The rules of a checkpoint:

- The code before the checkpoint runs on a hit too, so it should only compute values, and be
  quick; a slow default can be computed after the checkpoint (it is then recorded as given,
  ``None``).
- The function must reach the checkpoint exactly once, on every path; returning without it is an
  error.
- A hit is signaled by the exception :class:`~pedigrees.CacheHit`, which the decorator catches. It
  derives from :class:`BaseException`, like :class:`KeyboardInterrupt`, so ``except Exception`` in
  the function does not stop it.
- With ``load``, the folder to write into is ``point.folder``, not an argument.

The class ``Cache``
-------------------

The decorator is built on :class:`~pedigrees.Cache`, which can be used directly when the
computation is not one function call. :meth:`~pedigrees.Cache.get_or_build` returns the entry of a
name and parameters, calling ``build(folder)`` to write its outputs only when there is none:

.. code-block:: python

   store = pedigrees.Cache("store")


   def build(folder: Path) -> dict:
       (folder / "result.txt").write_text("42")
       return {"seconds": 0.1}  # information for the pedigree


   entry = store.get_or_build("answer", {"question": "everything"}, build)
   print(entry.hit, (entry.folder / "result.txt").read_text())  # False 42
   entry = store.get_or_build("answer", {"question": "everything"}, build)
   print(entry.hit)  # True: build was not called

When the outputs are written in several steps, :meth:`~pedigrees.Cache.find` looks an entry up,
and :meth:`~pedigrees.Cache.start` returns a :class:`~pedigrees.Build`, whose temporary folder
receives the outputs until :meth:`~pedigrees.Build.commit` makes it the entry (or
:meth:`~pedigrees.Build.abandon` drops it):

.. code-block:: python

   parameters = {"question": "life"}
   if store.find("answer", parameters) is None:
       started = store.start("answer", parameters)
       try:
           (started.temporary / "result.txt").write_text("42")
           entry = started.commit({"note": "two steps"})
       finally:
           started.abandon()  # removes the temporary folder if commit did not happen
   print(store.find("answer", parameters).info)  # {'note': 'two steps'}

Managing the entries
--------------------

Entries are never removed automatically. :meth:`~pedigrees.Cache.entries` lists them, oldest
first, as :class:`~pedigrees.Entry` objects with their folder, name, key, parameters, creation
date and information; :meth:`~pedigrees.Cache.remove` removes one, and
:meth:`~pedigrees.Cache.clear` removes those a function selects (all by default):

.. code-block:: python

   for entry in store.entries():
       print(entry.name, entry.parameters)
   # answer {'question': 'everything'}
   # answer {'question': 'life'}
   removed = store.clear(lambda entry: entry.parameters["question"] == "life")
   print(removed, len(store.entries()))  # 1 1

For a cache folder in the user's usual place, :func:`~pedigrees.user_cache_folder` gives
``~/Library/Caches/<application>`` on macOS, ``%LOCALAPPDATA%\<application>\Cache`` on Windows and
``~/.cache/<application>`` (or ``$XDG_CACHE_HOME/<application>``) elsewhere.

Safety
------

- **Partial entries**: an entry is written into a temporary folder (its name starts with ``.``)
  and renamed when complete. A crash leaves at most a temporary folder, which
  :meth:`~pedigrees.Cache.entries` ignores and which can be deleted.
- **Concurrent builds**: when two processes build the same entry at once, the first rename wins;
  the second process discards its outputs and uses the first one's entry.
- **Wrong hits**: an entry is returned only if its stored parameters equal the new ones, not just
  its hash.
- **Pickles**: results without ``load`` are pickled, and unpickling runs code, so use only cache
  folders that you or your own programs write.

Origins
-------

``pedigrees`` ports the part of the MATLAB toolbox FunParTools that saves the outputs of a function
with their pedigree and skips a call made before with the same parameters. It was written for
pyTensCalc, the Python port of the MATLAB toolbox TensCalc, which caches its generated and compiled
solvers with it, and is developed in pyTensCalc's repository
(`<https://github.com/HespanhaPublic/pyTensCalc>`_, folder ``packages/pedigrees``). It imports
nothing from pyTensCalc.
