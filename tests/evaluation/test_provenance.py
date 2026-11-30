import os
import subprocess
from pathlib import Path

import pytest

from computer_vision.evaluation.provenance import (
    NotFrozenError,
    assert_frozen,
    frozen_state,
)

ENV = {
    **os.environ,
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@example.com",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@example.com",
}


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-C", str(repo), *args], check=True, env=ENV, capture_output=True
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    _git(tmp_path, "init", "-q")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "model.py").write_text("THRESHOLD = 0.14\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "freeze")
    _git(tmp_path, "tag", "frozen-before-test")
    return tmp_path


def test_clean_repository_passes(repo: Path) -> None:
    state = assert_frozen(repo)
    assert state.head_commit == state.tag_commit
    assert state.changed_since_tag == ()


def test_missing_tag_fails(repo: Path) -> None:
    with pytest.raises(NotFrozenError, match="not found"):
        frozen_state(repo, tag="no-such-tag")


def test_edited_frozen_code_fails(repo: Path) -> None:
    (repo / "src" / "model.py").write_text("THRESHOLD = 0.30\n")
    with pytest.raises(NotFrozenError, match=r"src/model\.py"):
        assert_frozen(repo)


def test_new_evaluation_code_may_be_allowed(repo: Path) -> None:
    (repo / "src" / "evaluation.py").write_text("x = 1\n")
    with pytest.raises(NotFrozenError):
        assert_frozen(repo)
    assert assert_frozen(repo, allow=("src/evaluation.py",)).changed_since_tag == (
        "src/evaluation.py",
    )


def test_changes_outside_the_checked_paths_are_ignored(repo: Path) -> None:
    (repo / "src" / "mosaic.py").write_text("COLUMNS = 90\n")
    state = assert_frozen(repo, paths=("src/model.py",))
    assert state.changed_since_tag == ()


def test_later_commits_on_top_of_the_tag_pass(repo: Path) -> None:
    (repo / "notes.md").write_text("results\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "notes")
    state = assert_frozen(repo)
    assert state.head_commit != state.tag_commit


def test_head_not_descending_from_tag_fails(repo: Path) -> None:
    _git(repo, "checkout", "-q", "--orphan", "other")
    _git(repo, "commit", "-q", "-m", "unrelated")
    with pytest.raises(NotFrozenError, match="does not descend"):
        assert_frozen(repo)
