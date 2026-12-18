"""Cache of the outputs of a computation, keyed by its parameters (its pedigree).

A port of the part of FunParTools (MATLAB) that saves the outputs of a function with a pedigree
and skips a call made before with the same parameters. The pedigree is the dictionary of the
parameters (names to values): its canonical serialization gives the key, and it is written
readably as ``pedigree.json`` next to the outputs.

Example, with the decorator :func:`cached` (the result is pickled into the entry)::

    import pedigrees

    @pedigrees.cached(folder="cache")
    def simulate(n: int, method: str = "newton") -> dict:
        ...  # long computation

    simulate(10)  # computed, saved in cache/simulate-<hash>/
    simulate(10)  # loaded from there

and with the class :class:`Cache` directly::

    cache = pedigrees.Cache(pedigrees.user_cache_folder("myapp"))
    entry = cache.get_or_build("solver", {"n": 10, "method": "newton"}, build)
    # build(folder) writes the outputs into folder; on a later call with the same parameters,
    # it is not called again; entry.folder holds the outputs either way

Each entry is a folder of the cache folder, named ``<name>-<hash>``; it is created in a
temporary folder and renamed when complete, so concurrent builds cannot leave a partial entry.
A hit compares the stored parameters with the new ones, so a hash collision makes another entry
instead of returning the wrong one. Entries are never removed automatically:
:meth:`Cache.entries` lists them with their parameters, and :meth:`Cache.remove` and
:meth:`Cache.clear` remove them.

Values of the parameters are described as plain JSON data (:func:`describe`): numbers, strings,
booleans, ``None``, lists, tuples and dictionaries as they are; dataclasses as their fields;
numpy arrays whole when small, else by shape, type and hash; other objects by the value returned
by their method ``__pedigree__()``. Anything else is refused, so that a key never depends on a
``repr`` that changes between runs.
"""

from __future__ import annotations

import contextvars
import dataclasses
import datetime
import functools
import hashlib
import inspect
import json
import os
import pickle
import shutil
import sys
import tempfile
from collections.abc import Callable, Collection, Mapping
from pathlib import Path
from typing import Any

__all__ = [
    "PEDIGREE_FILE",
    "Build",
    "Cache",
    "CacheHit",
    "Checkpoint",
    "Entry",
    "cached",
    "canonical",
    "checkpoint",
    "describe",
    "key_of",
    "user_cache_folder",
]

PEDIGREE_FILE = "pedigree.json"
# file of an entry of :func:`cached` without ``load``: the pickled result
RESULT_FILE = "result.pickle"

# numpy arrays with at most this number of entries are described by their values
MAX_ARRAY_ENTRIES = 100

# hexadecimal digits of the hash in the names of the entries
HASH_DIGITS = 16


def describe(value: Any) -> Any:
    """Plain JSON data describing a value of a parameter.

    Args:
        value (Any): the value: plain data (``None``, booleans, numbers, strings, and lists,
            tuples and dictionaries with string keys of plain data), a dataclass, a numpy array or
            scalar, or an object with a method ``__pedigree__()`` returning a value that can be
            described.

    Returns:
        Any: nested dictionaries, lists, strings, numbers, booleans and ``None``.

    Raises:
        TypeError: for a value of another type.
    """
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    method = getattr(type(value), "__pedigree__", None)
    if method is not None:
        return describe(method(value))
    if isinstance(value, (list, tuple)):
        return [describe(item) for item in value]
    if isinstance(value, Mapping):
        if not all(isinstance(k, str) for k in value):
            raise TypeError("the keys of a dictionary in a pedigree must be strings")
        return {k: describe(v) for k, v in value.items()}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = {f.name: describe(getattr(value, f.name)) for f in dataclasses.fields(value)}
        return {"dataclass": type(value).__qualname__, "fields": fields}
    numpy = sys.modules.get("numpy")
    if numpy is not None:
        if isinstance(value, numpy.generic):
            return describe(value.item())
        if isinstance(value, numpy.ndarray):
            return _describe_array(numpy, value)
    raise TypeError(
        f"cannot describe a value of type {type(value).__qualname__} in a pedigree "
        "(give it a method __pedigree__)"
    )


def _describe_array(numpy: Any, value: Any) -> dict[str, Any]:
    """Description of a numpy array: its values when small, else its hash."""
    description: dict[str, Any] = {
        "array": list(value.shape),
        "dtype": str(value.dtype),
    }
    if value.size <= MAX_ARRAY_ENTRIES and value.dtype.kind in "biuf":
        description["values"] = value.tolist()
    else:
        data = numpy.ascontiguousarray(value).tobytes()
        description["blake2b"] = hashlib.blake2b(data, digest_size=16).hexdigest()
    return description


def canonical(parameters: Mapping[str, Any]) -> str:
    """Canonical serialization of parameters: JSON with sorted keys and exact numbers.

    Args:
        parameters (Mapping[str, Any]): the parameters, by name.

    Returns:
        str: the serialization; equal parameters give equal strings.
    """
    return json.dumps(describe(parameters), sort_keys=True, separators=(",", ":"))


def key_of(parameters: Mapping[str, Any]) -> str:
    """Key of parameters: hash of their canonical serialization.

    Args:
        parameters (Mapping[str, Any]): the parameters, by name.

    Returns:
        str: hexadecimal hash (blake2b, 128 bits).
    """
    return hashlib.blake2b(canonical(parameters).encode(), digest_size=16).hexdigest()


def user_cache_folder(application: str) -> Path:
    """The user's cache folder for an application.

    Args:
        application (str): name of the application.

    Returns:
        Path: ``~/Library/Caches/<application>`` on macOS,
        ``%LOCALAPPDATA%\\<application>\\Cache`` on Windows, else
        ``$XDG_CACHE_HOME/<application>`` (default ``~/.cache/<application>``).
    """
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / application
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / application / "Cache"
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / application


@dataclasses.dataclass(frozen=True)
class Entry:
    """An entry of a cache.

    Attributes:
        folder (Path): the folder of the outputs, with ``pedigree.json``.
        name (str): the name given when it was built.
        key (str): the key of its parameters.
        parameters (dict[str, Any]): its parameters, as described by :func:`describe`.
        created (str): when it was built (ISO 8601).
        info (dict[str, Any]): information stored with it, not part of the key.
        hit (bool): whether :meth:`Cache.get_or_build` found it rather than built it.
    """

    folder: Path
    name: str
    key: str
    parameters: dict[str, Any]
    created: str
    info: dict[str, Any]
    hit: bool = False


def _key_of_described(described: Any) -> str:
    """Key of parameters already described by :func:`describe`."""
    text = json.dumps(described, sort_keys=True, separators=(",", ":"))
    return hashlib.blake2b(text.encode(), digest_size=16).hexdigest()


class Build:
    """An entry being built in a temporary folder (:meth:`Cache.start`).

    Attributes:
        cache (Cache): the cache.
        folder (Path): the folder the entry will have.
        temporary (Path): the temporary folder, where the outputs are written.
        name (str): the name of the entry.
        key (str): the key of its parameters.
        parameters (Any): its parameters, as described by :func:`describe`.
    """

    cache: Cache
    folder: Path
    temporary: Path
    name: str
    key: str
    parameters: Any

    def __init__(
        self, cache: Cache, folder: Path, temporary: Path, name: str, key: str, parameters: Any
    ) -> None:
        self.cache = cache
        self.folder = folder
        self.temporary = temporary
        self.name = name
        self.key = key
        self.parameters = parameters

    def commit(self, info: Mapping[str, Any] | None = None) -> Entry:
        """Write the pedigree and rename the temporary folder to the entry's folder.

        Args:
            info (Mapping[str, Any] | None): information to store, not part of the key.

        Returns:
            Entry: the entry (``hit`` true if another process built it meanwhile; then its entry
            is kept and these outputs are discarded).
        """
        pedigree = {
            "name": self.name,
            "key": self.key,
            "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            "parameters": self.parameters,
            "info": describe(dict(info or {})),
        }
        (self.temporary / PEDIGREE_FILE).write_text(json.dumps(pedigree, indent=2) + "\n")
        try:
            self.temporary.rename(self.folder)
        except OSError:
            # another process built it meanwhile: use theirs
            entry = self.cache._read(self.folder)
            if entry is None or entry.key != self.key:
                raise
            self.abandon()
            return dataclasses.replace(entry, hit=True)
        entry = self.cache._read(self.folder)
        assert entry is not None
        return entry

    def abandon(self) -> None:
        """Remove the temporary folder, if it is still there."""
        if self.temporary.exists():
            shutil.rmtree(self.temporary, ignore_errors=True)


class Cache:
    """A folder of entries, each the outputs of one build with its pedigree.

    Attributes:
        folder (Path): the cache folder (created when needed).
    """

    folder: Path

    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder)

    def find(self, name: str, parameters: Mapping[str, Any]) -> Entry | None:
        """The entry of these parameters, if there is one.

        Args:
            name (str): the name of the entry (the start of the name of its folder).
            parameters (Mapping[str, Any]): the parameters (the key).

        Returns:
            Entry | None: the entry (``hit`` true), or ``None``.
        """
        entry, _ = self._locate(name, parameters)
        return entry

    def start(self, name: str, parameters: Mapping[str, Any]) -> Build:
        """Start building the entry of these parameters, in a temporary folder.

        Args:
            name (str): the name of the entry (the start of the name of its folder).
            parameters (Mapping[str, Any]): the parameters (the key).

        Returns:
            Build: the build; write the outputs into ``build.temporary``, then call
            ``build.commit()`` (or ``build.abandon()``).
        """
        _, folder = self._locate(name, parameters)
        described = describe(parameters)
        self.folder.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=self.folder))
        return Build(self, folder, temporary, name, _key_of_described(described), described)

    def get_or_build(
        self,
        name: str,
        parameters: Mapping[str, Any],
        build: Callable[[Path], dict[str, Any] | None],
        info: Mapping[str, Any] | None = None,
    ) -> Entry:
        """The entry of these parameters, built if there is none.

        Args:
            name (str): readable name of the entry (the start of the name of its folder).
            parameters (Mapping[str, Any]): the parameters (the key).
            build (Callable[[Path], dict[str, Any] | None]): writes the outputs into the folder
                it is given; it may return information to store in the pedigree, not part of the
                key.
            info (Mapping[str, Any] | None): more information to store, not part of the key
                (e.g. versions).

        Returns:
            Entry: the entry; ``hit`` says whether it existed.
        """
        entry = self.find(name, parameters)
        if entry is not None:
            return entry
        started = self.start(name, parameters)
        try:
            returned = build(started.temporary)
            return started.commit({**dict(info or {}), **dict(returned or {})})
        finally:
            started.abandon()

    def _locate(self, name: str, parameters: Mapping[str, Any]) -> tuple[Entry | None, Path]:
        """The entry of these parameters (``hit`` true) or ``None``, and its folder."""
        if not name or any(c in name for c in "/\\:"):
            raise ValueError(f"invalid name of a cache entry: {name!r}")
        text = json.dumps(describe(parameters), sort_keys=True, separators=(",", ":"))
        key = hashlib.blake2b(text.encode(), digest_size=16).hexdigest()
        for suffix in range(100):
            folder = self.folder / f"{name}-{key[:HASH_DIGITS]}{f'-{suffix}' if suffix else ''}"
            entry = self._read(folder)
            if entry is None:
                return None, folder
            if canonical(entry.parameters) == text:
                return dataclasses.replace(entry, hit=True), folder
        raise RuntimeError(f"too many entries with the hash of {name}-{key[:HASH_DIGITS]}")

    def _read(self, folder: Path) -> Entry | None:
        """The entry in a folder, or ``None`` when there is none."""
        try:
            pedigree = json.loads((folder / PEDIGREE_FILE).read_text())
        except (OSError, ValueError):
            return None
        return Entry(
            folder=folder,
            name=pedigree["name"],
            key=pedigree["key"],
            parameters=pedigree["parameters"],
            created=pedigree["created"],
            info=pedigree.get("info", {}),
        )

    def entries(self) -> list[Entry]:
        """The entries of the cache, oldest first.

        Returns:
            list[Entry]: the entries (folders without a readable pedigree are skipped).
        """
        if not self.folder.is_dir():
            return []
        entries = []
        for folder in sorted(self.folder.iterdir()):
            if folder.name.startswith(".") or not folder.is_dir():
                continue
            entry = self._read(folder)
            if entry is not None:
                entries.append(entry)
        # by the time their pedigrees were written: ``created`` has whole seconds only
        return sorted(entries, key=lambda e: (e.folder / PEDIGREE_FILE).stat().st_mtime_ns)

    def remove(self, entry: Entry) -> None:
        """Remove an entry.

        Args:
            entry (Entry): the entry, from :meth:`entries` or :meth:`get_or_build`.
        """
        if entry.folder.parent != self.folder:
            raise ValueError(f"{entry.folder} is not an entry of {self.folder}")
        shutil.rmtree(entry.folder)

    def clear(self, select: Callable[[Entry], bool] | None = None) -> int:
        """Remove entries.

        Args:
            select (Callable[[Entry], bool] | None): which entries to remove; default all.

        Returns:
            int: the number of entries removed.
        """
        removed = 0
        for entry in self.entries():
            if select is None or select(entry):
                self.remove(entry)
                removed += 1
        return removed


@dataclasses.dataclass(frozen=True)
class Checkpoint:
    """What :func:`checkpoint` returns.

    Attributes:
        parameters (dict[str, Any]): the arguments of the call, defaults filled in, with the
            values given to the checkpoint in place (without the argument ``output``): the
            values to use from here on, those recorded.
        folder (Path | None): with ``load``, the folder where the function writes its outputs;
            else ``None``.
    """

    parameters: dict[str, Any]
    folder: Path | None


class CacheHit(BaseException):
    """Raised by :func:`checkpoint` on a hit, to stop the function; the decorator catches it.

    A ``BaseException``, as ``KeyboardInterrupt``, so that ``except Exception`` in the function
    does not catch it.
    """

    call: _Call
    entry: Entry

    def __init__(self, call: _Call, entry: Entry) -> None:
        super().__init__(f"cache hit: {entry.folder}")
        self.call = call
        self.entry = entry


# the call of a function decorated by `cached` that is running (the innermost, when nested)
_CURRENT_CALL: contextvars.ContextVar[_Call | None] = contextvars.ContextVar(
    "pedigrees_current_call", default=None
)


def checkpoint(**values: Any) -> Checkpoint:
    """Look up the cache from inside a function decorated with ``cached(..., checkpoint=True)``.

    The key is the arguments of the call with ``values`` in place (the defaults the function
    filled in, e.g. computed from the data). On a hit, the function stops here and the decorator
    returns the cached result; on a miss, it goes on, and its result is saved when it returns.
    Code before the checkpoint runs on a hit too: it should only compute values.

    Args:
        **values (Any): values filled in by the function, by name (the names of arguments whose
            default it resolved, or new names).

    Returns:
        Checkpoint: the parameters to use from here on, and the folder for the outputs (with
        ``load``).

    Raises:
        RuntimeError: outside such a function, or when called twice in one call.
    """
    call = _CURRENT_CALL.get()
    if call is None:
        raise RuntimeError("pedigrees.checkpoint called outside a function decorated by cached")
    if not call.uses_checkpoint:
        raise RuntimeError(
            f"{call.function.__qualname__} calls pedigrees.checkpoint: decorate it with "
            "cached(..., checkpoint=True)"
        )
    return call.reach(values)


def _source_hash(function: Callable[..., Any]) -> str:
    """Hash of a function's source (of its compiled code when the source is not available)."""
    try:
        source = inspect.getsource(function).encode()
    except (OSError, TypeError):
        code = function.__code__
        source = code.co_code + repr(code.co_consts).encode()
    return hashlib.blake2b(source, digest_size=8).hexdigest()


class _Call:
    """State of one call of a function decorated by :func:`cached`."""

    function: Callable[..., Any]
    uses_checkpoint: bool
    arguments: dict[str, Any]
    settings: dict[str, Any]
    reached: bool
    parameters: dict[str, Any]
    output_folder: Path | None
    build: Build | None

    def __init__(
        self,
        function: Callable[..., Any],
        uses_checkpoint: bool,
        arguments: dict[str, Any],
        settings: dict[str, Any],
    ) -> None:
        self.function = function
        self.uses_checkpoint = uses_checkpoint
        self.arguments = arguments
        self.settings = settings
        self.reached = False
        self.parameters = {}
        self.output_folder = None
        self.build = None

    def reach(self, values: Mapping[str, Any]) -> Checkpoint:
        """The checkpoint: look up the cache with the arguments and ``values``."""
        if self.reached:
            raise RuntimeError(f"{self.function.__qualname__} reached its checkpoint twice")
        self.reached = True
        settings = self.settings
        output = settings["output"]
        parameters = {**self.arguments, **values}
        self.parameters = parameters
        public = {k: v for k, v in parameters.items() if k != output}
        folder = settings["folder"]
        cache_folder = folder(parameters) if callable(folder) else folder
        if cache_folder is None:
            if settings["load"] is not None:
                given = parameters.get(output)
                target = Path(given) if given is not None else Path(tempfile.mkdtemp())
                target.mkdir(parents=True, exist_ok=True)
                self.output_folder = target
            return Checkpoint(public, self.output_folder)
        key = settings["key"]
        if key is not None:
            key_parameters = dict(key(parameters))
        else:
            left_out = settings["exclude"] | {output}
            key_parameters = {k: v for k, v in parameters.items() if k not in left_out}
        added = {}
        extra = settings["extra"]
        if extra is not None:
            added.update(extra() if callable(extra) else extra)
        if settings["source_hash"]:
            added["function_source"] = _source_hash(self.function)
        clashes = set(added) & set(key_parameters)
        if clashes:
            raise ValueError(f"extra items of the key clash with arguments: {clashes}")
        key_parameters.update(added)
        name = settings["name"]
        entry_name = name(parameters) if callable(name) else (name or self.function.__name__)
        cache = Cache(cache_folder)
        entry = cache.find(entry_name, key_parameters)
        if entry is not None:
            raise CacheHit(self, entry)
        self.build = cache.start(entry_name, key_parameters)
        if settings["load"] is not None:
            self.output_folder = self.build.temporary
        return Checkpoint(public, self.output_folder)

    def result_of_hit(self, entry: Entry) -> Any:
        """The result of a call that hit ``entry``."""
        load = self.settings["load"]
        if load is not None:
            return load(entry.folder, self.parameters, entry)
        return pickle.loads((entry.folder / RESULT_FILE).read_bytes())

    def finish(self, result: Any) -> Any:
        """Save the result of a miss (or return the result without a cache)."""
        load = self.settings["load"]
        if self.build is None:
            if load is not None:
                assert self.output_folder is not None
                return load(self.output_folder, self.parameters, None)
            return result
        if load is not None:
            entry = self.build.commit(result)
            return load(entry.folder, self.parameters, entry)
        (self.build.temporary / RESULT_FILE).write_bytes(pickle.dumps(result))
        entry = self.build.commit()
        if entry.hit:  # another process saved it meanwhile
            return pickle.loads((entry.folder / RESULT_FILE).read_bytes())
        return result

    def abandon(self) -> None:
        """Remove the temporary folder of an unfinished build."""
        if self.build is not None:
            self.build.abandon()


def cached(
    folder: str | Path | Callable[[dict[str, Any]], str | Path | None],
    *,
    name: str | Callable[[dict[str, Any]], str] | None = None,
    key: Callable[[dict[str, Any]], Mapping[str, Any]] | None = None,
    exclude: Collection[str] = (),
    extra: Mapping[str, Any] | Callable[[], Mapping[str, Any]] | None = None,
    source_hash: bool = True,
    load: Callable[[Path, dict[str, Any], Entry | None], Any] | None = None,
    output: str | None = None,
    checkpoint: bool = False,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator that skips a call made before with the same parameters, using a :class:`Cache`.

    The parameters of a call are its arguments, by parameter name and with the defaults filled
    in. Without a checkpoint, the cache is looked up before the function runs. With
    ``checkpoint=True``, the function calls :func:`checkpoint` once, after filling in the defaults
    it computes (e.g. from the data), with their values; the cache is looked up there, with those
    values in place, so that the key and the pedigree record the values actually used, and the
    function stops there on a hit.

    The key is the parameters without those in ``exclude`` (and ``output``), or what ``key``
    returns, with the items of ``extra`` and, with ``source_hash``, a hash of the function's
    source (``function_source``) added, so that an entry made by other code is not reused.
    Inputs that do not change the result (``verbose``, plots) belong in ``exclude``.

    Without ``load``, the result of the function is pickled into the entry
    (``result.pickle``) and unpickled on a hit. With ``load``, the function writes its outputs
    into a folder: the argument ``output`` without a checkpoint, ``checkpoint().folder`` with
    one. The result of a call is then ``load(folder, parameters, entry)``, on a miss and on a hit
    alike (the function's return value, a dictionary or ``None``, is stored in the pedigree as
    information); this is for results that cannot be pickled, such as a loaded library.

    Args:
        folder (str | Path | Callable[[dict[str, Any]], str | Path | None]): the cache folder,
            or a function of the parameters that returns it, or ``None`` to call the function
            without a cache (with ``load``, it then writes into the argument ``output`` when it
            is given, else into a new temporary folder).
        name (str | Callable[[dict[str, Any]], str] | None): the name of the entries (the start
            of their folders' names), or a function of the parameters that returns it; default
            the function's name.
        key (Callable[[dict[str, Any]], Mapping[str, Any]] | None): the items of the key, from
            the parameters; default the parameters without ``exclude``.
        exclude (Collection[str]): parameters left out of the default key (``output`` always
            is).
        extra (Mapping[str, Any] | Callable[[], Mapping[str, Any]] | None): items added to the
            key that are not parameters (such as versions of the code the function calls), or a
            function that returns them; their names must not be those of parameters.
        source_hash (bool): add a hash of the function's source to the key.
        load (Callable[[Path, dict[str, Any], Entry | None], Any] | None): the result, from the
            folder of the outputs, the parameters, and the entry (``None`` without a cache).
        output (str | None): with ``load``, the name of the function's parameter for the folder
            of its outputs; that parameter needs a default (such as ``None``), since callers
            leave it out.
        checkpoint (bool): whether the function calls :func:`checkpoint` (once, on every path);
            ending without it is an error.

    Returns:
        Callable[[Callable[..., Any]], Callable[..., Any]]: the decorator. The decorated function
        has the signature of the function (with the return annotation of ``load``, if given).
    """
    if (load is None) != (output is None):
        raise ValueError("cached needs both load and output, or neither")
    settings = {
        "folder": folder,
        "name": name,
        "key": key,
        "exclude": set(exclude),
        "extra": extra,
        "source_hash": source_hash,
        "load": load,
        "output": output,
    }

    def decorator(function: Callable[..., Any]) -> Callable[..., Any]:
        signature = inspect.signature(function)
        if output is not None and output not in signature.parameters:
            raise ValueError(f"{function.__name__} has no parameter {output!r}")

        @functools.wraps(function)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            call = _Call(function, checkpoint, dict(bound.arguments), settings)
            token = _CURRENT_CALL.set(call)
            try:
                try:
                    if not checkpoint:
                        reached = call.reach({})
                        if reached.folder is not None:
                            bound.arguments[output] = reached.folder
                    result = function(*bound.args, **bound.kwargs)
                except CacheHit as hit:
                    if hit.call is not call:
                        raise
                    return call.result_of_hit(hit.entry)
                if not call.reached:
                    raise RuntimeError(
                        f"{function.__qualname__} returned without calling pedigrees.checkpoint"
                    )
                return call.finish(result)
            finally:
                call.abandon()
                _CURRENT_CALL.reset(token)

        if load is not None:
            returned = inspect.signature(load).return_annotation
            wrapper.__signature__ = signature.replace(return_annotation=returned)  # type: ignore[attr-defined]
        return wrapper

    return decorator
