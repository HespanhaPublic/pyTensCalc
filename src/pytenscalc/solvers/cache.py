"""Cache of generated solvers, on the package ``pedigrees``.

:func:`~pytenscalc.solvers.optimize`, :func:`~pytenscalc.solvers.equilibrium` and
:func:`~pytenscalc.solvers.minmax` save the generated code (and, on the C backend, the compiled
library) in an entry of the cache, keyed by the problem (the structural hashes of its
expressions), the options, the backend, the class name, the compiler and the versions of the
packages; a later call with the same key loads the entry, skipping both the generation and the
compilation. Each entry has a readable ``pedigree.json`` with its parameters.

The cache folder is, in order: the argument ``cache`` of those functions when it is a path, the
environment variable ``PYTENSCALC_CACHE``, or ``.pytenscalc-cache`` next to the virtual
environment that runs Python (for a project's ``.venv``, in the project's folder; whether git
ignores it is the user's choice). Without a virtual environment, it is a folder of the user, shared
by all projects (:func:`user_cache_folder`). The build of a solver prints its folder. Entries are never removed automatically: :func:`cache_entries` lists them and
:func:`clear_cache` removes them.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.metadata
import os
import platform
import sys
import warnings
from collections.abc import Callable
from pathlib import Path

import pedigrees

CACHE_ENVIRONMENT_VARIABLE = "PYTENSCALC_CACHE"
# name of the default cache folder, next to the virtual environment
CACHE_FOLDER_NAME = ".pytenscalc-cache"
# name of the default cache folder in the user's folder for caches, without a virtual environment
USER_CACHE_FOLDER_NAME = "pytenscalc"


def cache_folder(cache: bool | str | Path = True) -> Path | None:
    """The folder of the cache of generated solvers.

    Args:
        cache (bool | str | Path): ``True`` for the default folder (``PYTENSCALC_CACHE``, else
            ``.pytenscalc-cache`` next to the virtual environment, else
            :func:`user_cache_folder`), a path for that folder, ``False`` for no cache.

    Returns:
        Path | None: the folder, or ``None`` when the cache is off.
    """
    if cache is False:
        return None
    if cache is not True:
        return Path(cache)
    folder = os.environ.get(CACHE_ENVIRONMENT_VARIABLE)
    if folder:
        return Path(folder)
    if sys.prefix == sys.base_prefix:
        return user_cache_folder()
    return Path(sys.prefix).resolve().parent / CACHE_FOLDER_NAME


def user_cache_folder() -> Path:
    """The default folder outside a virtual environment, ``pytenscalc`` in the user's folder for
    caches: ``~/Library/Caches`` on macOS, ``%LOCALAPPDATA%`` on Windows and ``$XDG_CACHE_HOME``, else
    ``~/.cache``, elsewhere. All the user's projects share it."""
    if sys.platform == "darwin":
        parent = Path.home() / "Library" / "Caches"
    elif sys.platform == "win32":
        parent = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        parent = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return parent / USER_CACHE_FOLDER_NAME


@functools.cache
def versions() -> dict[str, str]:
    """Versions that the generated code depends on, part of the key of every entry.

    ``pytenscalc_source`` is a hash of the package's Python files, so that an entry made by other
    code is never reused even when the version number did not change (during development).

    Returns:
        dict[str, str]: the versions of Python, pytenscalc, numpy, scipy and jax (``"unknown"``
        when not installed), and the hash.
    """
    package = Path(__file__).resolve().parent.parent
    hasher = hashlib.blake2b(digest_size=16)
    for path in sorted(package.rglob("*.py")):
        hasher.update(str(path.relative_to(package)).encode() + b"\0")
        hasher.update(path.read_bytes() + b"\0")
    result = {"python": platform.python_version()}
    for name in ("pytenscalc", "numpy", "scipy", "jax"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = "unknown"
    result["pytenscalc_source"] = hasher.hexdigest()
    return result


def cache_entries(cache: bool | str | Path = True) -> list[pedigrees.Entry]:
    """The entries of the cache of generated solvers, oldest first.

    Args:
        cache (bool | str | Path): the cache folder, as in :func:`cache_folder`.

    Returns:
        list[pedigrees.Entry]: the entries; ``entry.parameters`` holds the key, readably.
    """
    folder = cache_folder(cache)
    return [] if folder is None else pedigrees.Cache(folder).entries()


def clear_cache(
    cache: bool | str | Path = True,
    select: Callable[[pedigrees.Entry], bool] | None = None,
) -> int:
    """Remove entries of the cache of generated solvers.

    Args:
        cache (bool | str | Path): the cache folder, as in :func:`cache_folder`.
        select (Callable[[pedigrees.Entry], bool] | None): which entries to remove; default
            all (e.g. ``lambda e: e.name == "Optimizer"``).

    An entry whose C library is loaded on Windows, which locks it, is kept (with a warning)
    rather than half removed; it can be removed once no Python process has it loaded.

    Returns:
        int: the number of entries removed.
    """
    folder = cache_folder(cache)
    if folder is None:
        return 0
    entries = pedigrees.Cache(folder)
    removed = 0
    kept = []
    for entry in entries.entries():
        if select is not None and not select(entry):
            continue
        if not _remove_libraries(entry.folder):
            kept.append(entry.folder.name)
            continue
        entries.remove(entry)
        removed += 1
    if kept:
        warnings.warn(
            f"kept {len(kept)} entries of the cache whose libraries are in use: {', '.join(kept)}",
            stacklevel=2,
        )
    return removed


def _remove_libraries(folder: Path) -> bool:
    """Remove the compiled libraries in an entry's folder (the files Windows locks while they
    are loaded), first, so that a locked one leaves the entry whole.

    Args:
        folder (Path): the entry's folder.

    Returns:
        bool: whether all of them were removed.
    """
    for library in folder.iterdir():
        if library.suffix in (".so", ".dylib", ".dll"):
            try:
                library.unlink()
            except OSError:
                return False
    return True
