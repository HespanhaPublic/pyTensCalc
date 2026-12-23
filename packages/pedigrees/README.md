# pedigrees

A cache on disk for long computations. `pedigrees` saves the outputs of a function in a folder,
keyed by the function's parameters, and gives them back when the same computation is asked for
again, in this run or any later one. Next to the outputs it writes `pedigree.json`, a readable
record of the parameters that produced them (their _pedigree_), so that you can see what the cache
holds and find results by what they were computed from.

```sh
pip install pedigrees
```

It needs nothing outside Python's standard library (3.12 or later).

## Why

Research and engineering scripts are run again and again while they evolve: a parameter study grows,
a run is interrupted, the analysis at the end changes. Every run recomputes the same slow
simulations, fits or builds, unless their results are saved and found again. `functools.cache`
forgets everything when the process ends; saving files by hand needs names that encode the
parameters, and a way to tell which file came from which parameters and which version of the code.
`pedigrees` does that bookkeeping:

```python
import pedigrees


@pedigrees.cached(folder="study")
def simulate(
    damping: float, stiffness: float, steps: int = 1000
) -> list[float]: ...  # hours of work


for damping in (0.1, 0.5, 1.0):
    for stiffness in (1.0, 4.0):
        trajectory = simulate(damping, stiffness)  # computed once, ever, for each pair
```

Run the script again, with a larger grid, and only the new points are computed. Change `simulate`
and its old results are not reused, since a hash of its source is part of the key; change only the
analysis after it, and every simulation is reused. The cache can be listed and cleaned by parameter:

```python
cache = pedigrees.Cache("study")
for entry in cache.entries():
    print(entry.parameters["damping"], entry.parameters["stiffness"], entry.created)
cache.clear(lambda entry: entry.parameters["damping"] > 0.5)  # remove some results
```

## When to use it

Use `pedigrees` when a computation takes long enough that redoing it is worth avoiding, and its
results should outlive the process: simulations, fits, processed data sets, generated and compiled
code. It fits best when:

- **the outputs are files**, or objects that cannot be pickled (a compiled library, a database): the
  function writes them into the entry's folder, and a function you give reads them back;
- **you want to see what is in the cache**: each entry's `pedigree.json` lists its parameters;
- **a function fills in defaults from its data** (a scale, a tolerance): a _checkpoint_ records the
  value it used, not the `None` it received, so that the same computation is found whichever way it
  was asked for;
- **several processes may compute the same entry at once** (jobs on a cluster): an entry appears
  only when complete, and the first to finish wins.

It is not the right tool when the computation is cheap, or its result is needed only during one run
(use `functools.cache`), when the arguments are objects with no stable description (open files,
instances of classes without a `__pedigree__` method), or when entries should be removed
automatically, by age or size: `pedigrees` never removes one by itself.

## Outputs that are files

```python
from pathlib import Path


def read_table(folder: Path, parameters: dict, entry) -> list[str]:
    return (folder / "table.csv").read_text().splitlines()


@pedigrees.cached(folder="tables", load=read_table, output="folder")
def make_table(source: str, rows: int, folder: Path | None = None) -> None:
    lines = [f"{source},{k}" for k in range(rows)]  # stands for a slow processing step
    (folder / "table.csv").write_text("\n".join(lines))


table = make_table("sensor-a", 1000)  # written once into tables/make_table-<hash>/
```

The class `Cache` gives the same without a decorator, for computations that are not one function
call:

```python
cache = pedigrees.Cache(pedigrees.user_cache_folder("myapp"))  # e.g. ~/.cache/myapp


def build(folder: Path) -> dict:
    (folder / "result.txt").write_text("42")
    return {"seconds": 0.1}  # information stored in the pedigree, not part of the key


entry = cache.get_or_build("answer", {"question": "everything"}, build)
print(entry.hit, (entry.folder / "result.txt").read_text())
```

## What goes in the key

The arguments by parameter name, with the defaults filled in; minus those you `exclude` (a `verbose`
flag); plus an `extra` dictionary (the versions of the libraries the function calls); plus a hash of
the function's source. Each value is described canonically: plain data, dataclasses and numpy arrays
as they are, other objects through their method `__pedigree__`, and anything else is refused rather
than guessed from its `repr` or pickle. The key is a hash of that description, and on a hit the
stored parameters are compared with the new ones, so a hash collision never returns another
computation's result.

Compared with `joblib.Memory`, which also pickles results to disk: keys come from a description of
the arguments, never from a pickle; the pedigrees are readable; outputs can be folders of files; and
checkpoints record defaults computed from the data.

## Documentation

The user guide covers the key, outputs that are files, checkpoints, managing the entries and the
safety rules, with examples:
[pytenscalc.readthedocs.io/en/latest/pedigrees/guide.html](https://pytenscalc.readthedocs.io/en/latest/pedigrees/guide.html).
The API reference is at
[pytenscalc.readthedocs.io/en/latest/api/pedigrees.html](https://pytenscalc.readthedocs.io/en/latest/api/pedigrees.html).

Results without a `load` function are pickled, and unpickling runs code: use only cache folders that
you or your own programs write.

## Origins

`pedigrees` ports the part of the MATLAB toolbox FunParTools that saves the outputs of a function
with their pedigree. It was written for [pyTensCalc](https://github.com/HespanhaPublic/pyTensCalc),
which caches its generated solvers with it, and is developed in that repository (folder
`packages/pedigrees`), but it imports nothing from pyTensCalc. MIT license.
