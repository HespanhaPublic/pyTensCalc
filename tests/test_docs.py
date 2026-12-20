"""Run the Python examples of the documentation (``docs/``).

Each page's ``.. code-block:: python`` blocks run in order, in one namespace per page, so a block can
use the names defined by the blocks before it. A block with ``:class: no-test`` is shown but not
run (an example that needs a compiler setup, a long run or a file the reader has); one with
``:class: fresh`` runs in a namespace of its own, so that a self-contained example does not change
the names the page's other blocks use. The blocks run in a temporary folder, so files they write do
not land in the repository.
"""

import re
import textwrap
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"

# a code-block directive, its options (indented ":name: value" lines), a blank line, and its body
# (the lines indented deeper than the directive, blank lines included)
_BLOCK = re.compile(
    r"^(?P<indent>[ \t]*)\.\. code-block:: python[ \t]*\n"
    r"(?P<options>(?:(?P=indent)[ \t]+:[^\n]*\n)*)"
    r"[ \t]*\n"
    r"(?P<body>(?:(?:(?P=indent)[ \t]+[^\n]*)?\n)+)",
    re.MULTILINE,
)


def code_blocks(page: Path) -> list[tuple[str, bool]]:
    """The Python blocks of a page that are meant to run, in order.

    Args:
        page (Path): an ``.rst`` file.

    Returns:
        list[tuple[str, bool]]: the code of each block, dedented, and whether it runs in a fresh
            namespace (``:class: fresh``).
    """
    blocks = []
    for match in _BLOCK.finditer(page.read_text()):
        options = match.group("options")
        if "no-test" in options:
            continue
        code = textwrap.dedent(match.group("body")).strip() + "\n"
        blocks.append((code, "fresh" in options))
    return blocks


PAGES = sorted(page for page in DOCS.rglob("*.rst") if "_build" not in page.parts)


@pytest.mark.parametrize("page", PAGES, ids=[str(page.relative_to(DOCS)) for page in PAGES])
def test_page_examples(page: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every runnable Python block of the page runs without error, in order."""
    monkeypatch.chdir(tmp_path)
    namespace: dict = {"__name__": "__docs__"}
    for number, (code, fresh) in enumerate(code_blocks(page), start=1):
        scope = {"__name__": "__docs__"} if fresh else namespace
        try:
            exec(compile(code, f"{page.name}, block {number}", "exec"), scope)  # noqa: S102
        except Exception as error:
            raise AssertionError(f"{page.name}, block {number} failed:\n{code}") from error


def test_blocks_are_found() -> None:
    """The parser finds the start page's example (guards against a parser that finds nothing)."""
    blocks = code_blocks(DOCS / "index.rst")
    assert blocks
    assert "tc.variable" in blocks[0][0]
