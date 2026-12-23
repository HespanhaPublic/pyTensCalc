"""Tests of the pedigrees package: keys, entries, hits, collisions and concurrent builds."""

from __future__ import annotations

import dataclasses
import inspect
import json
import threading
from pathlib import Path

import numpy as np
import pytest

import pedigrees
from pedigrees import Cache, canonical, describe, key_of


@dataclasses.dataclass(frozen=True)
class Options:
    tolerance: float = 1e-6
    method: str = "newton"


class Described:
    def __init__(self, label: str) -> None:
        self.label = label

    def __pedigree__(self) -> dict[str, str]:
        return {"label": self.label}


def test_canonical_ignores_key_order_and_keeps_exact_numbers() -> None:
    assert canonical({"a": 1, "b": 0.1}) == canonical({"b": 0.1, "a": 1})
    assert key_of({"a": 0.1}) != key_of({"a": float(np.nextafter(0.1, 1.0))})
    assert key_of({"a": 1}) != key_of({"a": True})
    assert key_of({"a": 1}) != key_of({"a": 1.0})


def test_describe() -> None:
    assert describe(Options()) == {
        "dataclass": "Options",
        "fields": {"tolerance": 1e-6, "method": "newton"},
    }
    assert describe(Described("x")) == {"label": "x"}
    assert describe((1, [2, np.float64(3.5)])) == [1, [2, 3.5]]
    assert describe(np.arange(3)) == {"array": [3], "dtype": "int64", "values": [0, 1, 2]}
    large = describe(np.zeros((20, 20)))
    assert large["array"] == [20, 20] and "values" not in large and len(large["blake2b"]) == 32
    assert describe(np.ones((20, 20))) != large
    with pytest.raises(TypeError):
        describe(object())
    with pytest.raises(TypeError):
        describe({1: "a"})


def _without_source(parameters: dict) -> dict:
    """The parameters of a key without the hash of the function's source."""
    assert len(parameters["function_source"]) == 16
    return {k: v for k, v in parameters.items() if k != "function_source"}


def _builder(calls: list[Path], text: str = "output"):
    def build(folder: Path) -> dict[str, int]:
        calls.append(folder)
        (folder / "out.txt").write_text(text)
        return {"size": len(text)}

    return build


def test_second_build_is_a_hit(tmp_path: Path) -> None:
    cache = Cache(tmp_path / "cache")
    calls: list[Path] = []
    parameters = {"n": 10, "options": Options(), "x": np.arange(3.0)}
    first = cache.get_or_build("solver", parameters, _builder(calls), info={"version": "1"})
    assert not first.hit and len(calls) == 1
    assert first.folder.name == f"solver-{key_of(parameters)[:16]}"
    assert (first.folder / "out.txt").read_text() == "output"
    pedigree = json.loads((first.folder / pedigrees.PEDIGREE_FILE).read_text())
    assert pedigree["parameters"]["n"] == 10
    assert pedigree["info"] == {"version": "1", "size": 6}
    second = Cache(tmp_path / "cache").get_or_build("solver", dict(parameters), _builder(calls))
    assert second.hit and second.folder == first.folder and len(calls) == 1
    other = cache.get_or_build("solver", {**parameters, "n": 11}, _builder(calls))
    assert not other.hit and other.folder != first.folder and len(calls) == 2
    assert [e.folder for e in cache.entries()] == [first.folder, other.folder]
    # no temporary folders are left
    assert sorted(p.name for p in cache.folder.iterdir()) == sorted(
        [first.folder.name, other.folder.name]
    )


def test_hash_collision_makes_another_entry(tmp_path: Path) -> None:
    cache = Cache(tmp_path)
    calls: list[Path] = []
    first = cache.get_or_build("a", {"n": 1}, _builder(calls))
    # forge an entry with the folder name of {"n": 2} but other parameters
    forged = tmp_path / f"a-{key_of({'n': 2})[:16]}"
    first.folder.rename(forged)
    entry = cache.get_or_build("a", {"n": 2}, _builder(calls))
    assert not entry.hit and entry.folder.name == forged.name + "-1"
    again = cache.get_or_build("a", {"n": 2}, _builder(calls))
    assert again.hit and again.folder == entry.folder


def test_failed_build_leaves_nothing(tmp_path: Path) -> None:
    cache = Cache(tmp_path)

    def build(folder: Path) -> None:
        (folder / "partial").write_text("x")
        raise RuntimeError("compilation failed")

    with pytest.raises(RuntimeError):
        cache.get_or_build("a", {"n": 1}, build)
    assert list(tmp_path.iterdir()) == []
    assert cache.entries() == []


def test_concurrent_builds_give_one_entry(tmp_path: Path) -> None:
    cache = Cache(tmp_path)
    barrier = threading.Barrier(4)
    results = []

    def build(folder: Path) -> None:
        barrier.wait()  # all threads build at the same time
        (folder / "out.txt").write_text("x")

    def run() -> None:
        results.append(cache.get_or_build("a", {"n": 1}, build))

    threads = [threading.Thread(target=run) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len({r.folder for r in results}) == 1
    assert sum(not r.hit for r in results) == 1
    assert [p.name for p in tmp_path.iterdir()] == [results[0].folder.name]


def test_remove_and_clear(tmp_path: Path) -> None:
    cache = Cache(tmp_path)
    calls: list[Path] = []
    entries = [cache.get_or_build("a", {"n": n}, _builder(calls)) for n in range(3)]
    cache.remove(entries[0])
    # as sets: entries built within the clock's resolution have no order
    assert {e.folder for e in cache.entries()} == {e.folder for e in entries[1:]}
    assert cache.clear(lambda e: e.parameters["n"] == 2) == 1
    assert cache.clear() == 1
    assert cache.entries() == []


def test_user_cache_folder() -> None:
    folder = pedigrees.user_cache_folder("app")
    assert folder.name in ("app", "Cache") and folder.is_absolute()


def test_cached_pickles_the_result(tmp_path: Path) -> None:
    calls: list[int] = []

    @pedigrees.cached(folder=tmp_path, exclude=("verbose",))
    def square(x: float, power: int = 2, verbose: bool = False) -> float:
        calls.append(1)
        return x**power

    assert square(3.0) == 9.0 and len(calls) == 1
    assert square(3.0, verbose=True) == 9.0 and len(calls) == 1  # verbose is not in the key
    assert square(x=3.0, power=2) == 9.0 and len(calls) == 1  # defaults filled in
    assert square(3.0, 3) == 27.0 and len(calls) == 2
    entries = Cache(tmp_path).entries()
    assert [e.name for e in entries] == ["square", "square"]
    assert _without_source(entries[0].parameters) == {"x": 3.0, "power": 2}
    assert square.__name__ == "square"


def test_cached_without_cache_folder(tmp_path: Path) -> None:
    calls: list[int] = []

    @pedigrees.cached(folder=lambda arguments: arguments["cache"] or None)
    def double(x: int, cache: str | None = None) -> int:
        calls.append(1)
        return 2 * x

    assert double(1) == 2 and double(1) == 2 and len(calls) == 2
    assert double(1, cache=str(tmp_path)) == 2 and double(1, cache=str(tmp_path)) == 2
    assert len(calls) == 3


class Loaded:
    def __init__(self, text: str, entry: pedigrees.Entry | None) -> None:
        self.text = text
        self.entry = entry


def _load(folder: Path, arguments: dict, entry: pedigrees.Entry | None) -> Loaded:
    return Loaded((folder / "out.txt").read_text(), entry)


def test_cached_with_load(tmp_path: Path) -> None:
    calls: list[Path] = []

    @pedigrees.cached(
        folder=lambda a: None if a["folder"] is not None else tmp_path / "cache",
        name=lambda a: f"text_{a['n']}",
        key=lambda a: {"n": a["n"], "version": "1"},
        load=_load,
        output="folder",
    )
    def write(n: int, folder: Path | None = None) -> dict[str, int]:
        calls.append(folder)
        (folder / "out.txt").write_text("x" * n)
        return {"length": n}

    first = write(3)
    assert first.text == "xxx" and not first.entry.hit and len(calls) == 1
    assert first.entry.folder.name.startswith("text_3-")
    assert first.entry.info == {"length": 3}
    assert _without_source(first.entry.parameters) == {"n": 3, "version": "1"}
    second = write(3)
    assert second.text == "xxx" and second.entry.hit and len(calls) == 1
    # an explicit folder: no cache
    given = write(2, folder=tmp_path / "given")
    assert given.text == "xx" and given.entry is None and calls[-1] == tmp_path / "given"
    assert inspect.signature(write).return_annotation in (Loaded, "Loaded")


def test_cached_checks_its_arguments() -> None:
    with pytest.raises(ValueError, match="both load and output"):
        pedigrees.cached(folder="x", load=_load)
    with pytest.raises(ValueError, match="no parameter"):
        pedigrees.cached(folder="x", load=_load, output="folder")(lambda n: n)


def test_cached_extra_items_of_the_key(tmp_path: Path) -> None:
    version = {"version": "1"}

    @pedigrees.cached(folder=tmp_path, extra=lambda: dict(version))
    def triple(x: int) -> int:
        return 3 * x

    assert triple(1) == 3
    version["version"] = "2"  # another version: another entry
    assert triple(1) == 3
    entries = Cache(tmp_path).entries()
    assert [_without_source(e.parameters) for e in entries] == [
        {"x": 1, "version": "1"},
        {"x": 1, "version": "2"},
    ]

    @pedigrees.cached(folder=tmp_path, extra={"x": 0})
    def clash(x: int) -> int:
        return x

    with pytest.raises(ValueError, match="clash"):
        clash(1)


def test_checkpoint_records_the_resolved_default(tmp_path: Path) -> None:
    calls: list[str] = []

    @pedigrees.cached(folder=tmp_path, checkpoint=True)
    def scaled(data: list[float], scale: float | None = None) -> float:
        calls.append("before")
        if scale is None:
            scale = max(data)  # a default computed from the data
        point = pedigrees.checkpoint(scale=scale)
        calls.append("after")
        return sum(point.parameters["data"]) / point.parameters["scale"]

    assert scaled([1.0, 3.0]) == pytest.approx(4 / 3)
    assert calls == ["before", "after"]
    (entry,) = Cache(tmp_path).entries()
    assert _without_source(entry.parameters) == {"data": [1.0, 3.0], "scale": 3.0}
    # the same call: stops at the checkpoint
    assert scaled([1.0, 3.0]) == pytest.approx(4 / 3)
    assert calls == ["before", "after", "before"]
    # the resolved default given explicitly: the same entry
    assert scaled([1.0, 3.0], scale=3.0) == pytest.approx(4 / 3)
    assert calls[-1] == "before" and len(Cache(tmp_path).entries()) == 1


def test_checkpoint_errors(tmp_path: Path) -> None:
    @pedigrees.cached(folder=tmp_path, checkpoint=True)
    def missing(x: int) -> int:
        return x

    with pytest.raises(RuntimeError, match="without calling pedigrees.checkpoint"):
        missing(1)

    @pedigrees.cached(folder=tmp_path, checkpoint=True)
    def twice(x: int) -> int:
        pedigrees.checkpoint()
        pedigrees.checkpoint()
        return x

    with pytest.raises(RuntimeError, match="twice"):
        twice(1)

    @pedigrees.cached(folder=tmp_path)
    def undeclared(x: int) -> int:
        pedigrees.checkpoint()
        return x

    with pytest.raises(RuntimeError, match="checkpoint=True"):
        undeclared(1)
    with pytest.raises(RuntimeError, match="outside"):
        pedigrees.checkpoint()
    # no entry and no temporary folder was left
    assert list(tmp_path.iterdir()) == []


def test_checkpoint_hit_is_not_caught_by_except_exception(tmp_path: Path) -> None:
    calls: list[int] = []

    @pedigrees.cached(folder=tmp_path, checkpoint=True)
    def guarded(x: int) -> int:
        try:
            pedigrees.checkpoint()
        except Exception:  # noqa: BLE001 (the test: it must not catch the hit)
            calls.append(-1)
        calls.append(x)
        return x

    assert guarded(5) == 5 and guarded(5) == 5
    assert calls == [5]


def test_checkpoint_with_load_and_nesting(tmp_path: Path) -> None:
    calls: list[str] = []

    @pedigrees.cached(folder=tmp_path / "inner", checkpoint=True)
    def inner(n: int) -> int:
        pedigrees.checkpoint()
        calls.append("inner")
        return 2 * n

    @pedigrees.cached(
        folder=lambda p: None if p["folder"] is not None else tmp_path / "outer",
        load=_load,
        output="folder",
        checkpoint=True,
    )
    def outer(n: int, folder: Path | None = None) -> None:
        doubled = inner(n)  # a nested call, with its own checkpoint
        point = pedigrees.checkpoint(doubled=doubled)
        calls.append("outer")
        (point.folder / "out.txt").write_text("x" * point.parameters["doubled"])

    first = outer(2)
    assert first.text == "xxxx" and not first.entry.hit and calls == ["inner", "outer"]
    assert _without_source(first.entry.parameters) == {"n": 2, "doubled": 4}
    second = outer(2)
    assert second.text == "xxxx" and second.entry.hit and calls == ["inner", "outer"]
    given = outer(1, folder=tmp_path / "given")
    assert given.text == "xx" and given.entry is None
    assert (tmp_path / "given" / "out.txt").exists()


def test_source_change_makes_another_entry(tmp_path: Path) -> None:
    @pedigrees.cached(folder=tmp_path, name="f")
    def f(x: int) -> int:
        return x + 1

    first = f(1)

    @pedigrees.cached(folder=tmp_path, name="f")
    def f(x: int) -> int:  # another version of the function
        return x + 2

    assert (first, f(1)) == (2, 3)
    assert len(Cache(tmp_path).entries()) == 2

    @pedigrees.cached(folder=tmp_path, name="g", source_hash=False)
    def g(x: int) -> int:
        return x

    g(1)
    assert "function_source" not in Cache(tmp_path).entries()[-1].parameters
