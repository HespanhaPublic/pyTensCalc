"""Tests of the package's debugging tools: the skill installer and the commands."""

import subprocess
import sys
from pathlib import Path

import pytest

from pytenscalc import debugging

EXAMPLE = Path(debugging.__file__).parent / "example_problem.py"


def test_guide_path_exists():
    assert debugging.guide_path().is_file()


def test_install_skill_copies_the_files(tmp_path: Path):
    folders = debugging.install_skill(project=tmp_path)
    assert folders == [
        tmp_path / ".claude" / "skills" / debugging.SKILL_NAME,
        tmp_path / ".agents" / "skills" / debugging.SKILL_NAME,
    ]
    for folder in folders:
        for name in debugging.SKILL_FILES:
            source = Path(debugging.__file__).parent / name
            assert (folder / name).read_bytes() == source.read_bytes()
        skill = (folder / "SKILL.md").read_text()
        assert skill.startswith("---\nname: " + debugging.SKILL_NAME)


def test_install_skill_for_one_kind_of_agent(tmp_path: Path):
    folders = debugging.install_skill(project=tmp_path, agents="shared")
    assert folders == [tmp_path / ".agents" / "skills" / debugging.SKILL_NAME]
    assert not (tmp_path / ".claude").exists()
    with pytest.raises(ValueError):
        debugging.install_skill(project=tmp_path, agents="vim")


def test_install_skill_for_the_user(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    folders = debugging.install_skill(user=True, agents="claude")
    assert folders == [tmp_path / ".claude" / "skills" / debugging.SKILL_NAME]
    assert (folders[0] / "GUIDE.md").is_file()


def run(*arguments: str, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "pytenscalc.debugging", *arguments],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    )


def test_command_install_skill(tmp_path: Path):
    run("install-skill", cwd=tmp_path)
    for kind in (".claude", ".agents"):
        assert (tmp_path / kind / "skills" / debugging.SKILL_NAME / "SKILL.md").is_file()


def test_command_guide(tmp_path: Path):
    completed = run("guide", cwd=tmp_path)
    assert Path(completed.stdout.strip()) == debugging.guide_path()


def test_command_backends_on_the_example(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PYTENSCALC_CACHE", str(tmp_path / "cache"))
    completed = run("backends", f"{EXAMPLE}:problem", "--backends", "python", cwd=tmp_path)
    assert "SUCCESS" in completed.stdout


def test_command_factors_on_the_example(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PYTENSCALC_CACHE", str(tmp_path / "cache"))
    completed = run("factors", f"{EXAMPLE}:problem", cwd=tmp_path)
    assert completed.stdout
