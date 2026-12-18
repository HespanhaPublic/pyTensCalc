# pedigrees

A cache on disk of the outputs of a computation, keyed by its parameters (its pedigree), which it
writes readably next to the outputs. A port of the part of FunParTools (MATLAB) that saves the
outputs of a function with a pedigree and skips a call made before with the same parameters.

## When to use it

Use `pedigrees` when a computation takes long enough that redoing it is worth avoiding, and its
results should survive the process: simulations, fits, generated and compiled code. It fits best
when:

- **the outputs are files**, or objects that cannot be pickled (a compiled library): the function
  writes them into the entry's folder, and a function you give reads them back;
- **you want to see what is in the cache**: each entry's `pedigree.json` lists its parameters, so
  you can find, compare and remove entries by what they were computed from;
- **a function fills in defaults from its data**: a checkpoint records the value it chose, not the
  `None` it received;
- **several processes may compute the same entry at once**: an entry appears only when complete.

It is not the right tool when the computation is cheap, or its result is needed only during one run
(use `functools.cache`), when the arguments are objects with no stable description (open files,
arbitrary class instances without a `__pedigree__` method), or when you need entries removed
automatically (by age or size): `pedigrees` never removes one by itself.

## Compared with memoization

Memoization (`functools.cache`) keeps results in memory, keyed by the arguments' hashes, for the
length of one process. `pedigrees` keeps them on disk, across processes and machines, keyed by a
hash of a canonical description of the arguments (by parameter name, defaults filled in, plus a hash
of the function's source), and writes that description next to the outputs. It is slower per call (a
lookup reads a file) and refuses arguments it cannot describe, rather than trusting their `repr`.

## Quick start

```python
import pedigrees


@pedigrees.cached(folder="cache", exclude=("verbose",))
def simulate(n: int, method: str = "newton", verbose: bool = False) -> dict:
    return run_simulation(n, method)  # long; the result is pickled into the entry


simulate(10)  # computed, saved in cache/simulate-<hash>/ with pedigree.json
simulate(10, verbose=True)  # loaded from there: verbose is not part of the key
```

The same with the class `Cache`, for outputs written as files:

```python
cache = pedigrees.Cache(pedigrees.user_cache_folder("myapp"))


def build(folder):
    (folder / "result.txt").write_text("...")  # write the outputs into folder


entry = cache.get_or_build("solver", {"n": 10, "method": "newton"}, build)
entry.folder  # the outputs, with pedigree.json; entry.hit says whether build was skipped
```

## Documentation

The full documentation is part of pyTensCalc's Sphinx documentation ([docs/](../../docs/) in the
repository; it is not hosted online yet: build it as the
[repository's README](../../README.md#development) explains, then open
`docs/_build/html/index.html`):

- the user guide, [docs/pedigrees/guide.rst](../../docs/pedigrees/guide.rst): when to use it, what
  goes in the key, outputs that are files, checkpoints, managing the entries, with examples;
- the API reference, [docs/api/pedigrees.rst](../../docs/api/pedigrees.rst): the cache and its
  entries, the decorator and the checkpoint, the key.

The package imports nothing outside the standard library (numpy arrays are described only when numpy
is already imported). It lives in the pyTensCalc repository as a uv workspace member for now.
