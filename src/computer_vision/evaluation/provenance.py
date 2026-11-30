"""Check that the evaluation reads results produced after the freeze.

The brief requires that test (and here also unseen) pages never influence a
setting. The project enforces this with a git tag, ``frozen-before-test``, set
on the commit that fixes code, model and threshold. This module checks three
things before any test number is shown:

1. the tag exists;
2. the checked-out commit descends from it, so the frozen choices are part of
   the code being run;
3. the code that produced the numbers is unchanged since the tag. By default
   this is all of ``src/`` and ``scripts/``; callers pass a narrower list
   (``paths``) when later, unrelated work (here the mosaic and morphing code)
   lives in the same repository.

A fourth check is softer and reported, not enforced: the evaluation outputs
should be newer than the tagged commit. File times can be changed by copying,
so this is a sanity check, not proof.
"""

import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

FREEZE_TAG = "frozen-before-test"
FROZEN_PATHS = ("src", "scripts")  # default scope: everything that is code


class NotFrozenError(RuntimeError):
    """Raised when the repository does not satisfy the freeze rules."""


@dataclass(frozen=True)
class FrozenState:
    """What the freeze check found."""

    tag: str
    tag_commit: str  # full SHA of the tagged commit
    tag_time: datetime  # commit time of the tagged commit, in UTC
    head_commit: str
    head_descends_from_tag: bool
    changed_since_tag: tuple[str, ...]  # files under the checked paths that differ


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def frozen_state(
    repo: Path,
    tag: str = FREEZE_TAG,
    paths: tuple[str, ...] = FROZEN_PATHS,
) -> FrozenState:
    """Inspect the repository against the freeze tag.

    Parameters
    ----------
    repo : Path
        Root of the git repository.
    tag : str
        Name of the freeze tag.
    paths : tuple[str, ...]
        Files or folders, relative to ``repo``, whose changes since the tag
        are reported.

    Raises
    ------
    NotFrozenError
        If the tag does not exist.
    """
    tag_commit = _git(repo, "rev-parse", "--verify", "--quiet", f"{tag}^{{commit}}")
    if tag_commit.returncode != 0:
        raise NotFrozenError(f"tag {tag!r} not found in {repo}")
    tag_sha = tag_commit.stdout.strip()
    tag_epoch = int(_git(repo, "show", "-s", "--format=%ct", tag_sha).stdout.strip())
    head_sha = _git(repo, "rev-parse", "HEAD").stdout.strip()
    descends = _git(repo, "merge-base", "--is-ancestor", tag_sha, "HEAD")
    # Compare the tagged commit with the working tree, so uncommitted edits
    # count as changes too.
    diff = _git(repo, "diff", "--name-only", tag_sha, "--", *paths)
    untracked = _git(repo, "ls-files", "--others", "--exclude-standard", "--", *paths)
    changed = sorted(
        {*diff.stdout.split(), *untracked.stdout.split()} - {""},
    )
    return FrozenState(
        tag=tag,
        tag_commit=tag_sha,
        tag_time=datetime.fromtimestamp(tag_epoch, tz=UTC),
        head_commit=head_sha,
        head_descends_from_tag=descends.returncode == 0,
        changed_since_tag=tuple(changed),
    )


def assert_frozen(
    repo: Path,
    tag: str = FREEZE_TAG,
    allow: tuple[str, ...] = (),
    paths: tuple[str, ...] = FROZEN_PATHS,
) -> FrozenState:
    """Return the freeze state, or raise if a hard rule is broken.

    Parameters
    ----------
    repo : Path
        Root of the git repository.
    tag : str
        Name of the freeze tag.
    allow : tuple[str, ...]
        Path prefixes inside ``paths`` that may change after the freeze
        because they only read results (for example the evaluation package
        itself). Listing them is a visible, reviewable decision.
    paths : tuple[str, ...]
        Files or folders whose changes since the tag break the freeze.

    Raises
    ------
    NotFrozenError
        If the tag is missing, HEAD does not descend from it, or frozen code
        changed after it.
    """
    state = frozen_state(repo, tag, paths)
    blocking = tuple(
        f for f in state.changed_since_tag if not f.startswith(tuple(allow))
    )
    if not state.head_descends_from_tag:
        raise NotFrozenError(
            f"HEAD {state.head_commit[:7]} does not descend from {tag}"
        )
    if blocking:
        raise NotFrozenError(f"frozen code changed since {tag}: " + ", ".join(blocking))
    return state


def outputs_newer_than(paths: list[Path], moment: datetime) -> dict[Path, bool]:
    """Return, per file, whether it was last modified after ``moment``."""
    return {
        p: datetime.fromtimestamp(p.stat().st_mtime, tz=UTC) >= moment for p in paths
    }
