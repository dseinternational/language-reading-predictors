# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Publish a complete output directory and preserve the previous run on failure.

Fits write every artefact to a hidden sibling directory.  The completed directory
is promoted when the caller has finished writing its output.
"""

from __future__ import annotations

import shutil
import stat
import tempfile
import time
import uuid
import weakref
from dataclasses import dataclass, field
from pathlib import Path

from dse_research_utils.storage.directories import promote_directory
from filelock import FileLock, Timeout


_STALE_PRIVATE_PATH_AGE_SECONDS = 7 * 24 * 60 * 60


def _remove_private_path(path: Path) -> None:
    """Best-effort cleanup used for staging directories and private backups."""
    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
    else:
        shutil.rmtree(path, ignore_errors=True)


def _publication_lock(final: Path) -> FileLock:
    return FileLock(final.with_name(f".{final.name}.publish.lock"))


def _stage_lock(stage: Path) -> FileLock:
    return FileLock(stage.with_name(f".lease-{stage.name}"), thread_local=False)


def _close_stage(stage: Path, lease: FileLock) -> None:
    try:
        _remove_private_path(stage)
    finally:
        lease.release()
        Path(lease.lock_file).unlink(missing_ok=True)


def _remove_stale_private_paths(final_dir: Path, *, now: float | None = None) -> None:
    """Remove week-old staging data and redundant backups for one publication.

    Recent paths may belong to a concurrent fit and are left untouched. Backups are
    removed only when the final publication exists; if it is absent, a backup may
    be the only recoverable successful fit and is therefore preserved.
    """
    current_time = time.time() if now is None else now
    staging_prefix = f".{final_dir.name}.staging-"
    prefixes = [staging_prefix]
    if final_dir.exists():
        prefixes.append(f".{final_dir.name}.backup-")
    try:
        siblings = tuple(final_dir.parent.iterdir())
    except OSError:
        return
    for candidate in siblings:
        if not any(candidate.name.startswith(prefix) for prefix in prefixes):
            continue
        try:
            age_seconds = current_time - candidate.lstat().st_mtime
        except OSError:
            continue
        if age_seconds < _STALE_PRIVATE_PATH_AGE_SECONDS:
            continue
        if candidate.name.startswith(staging_prefix):
            lease = _stage_lock(candidate)
            try:
                lease.acquire(timeout=0)
            except Timeout:
                continue
            _close_stage(candidate, lease)
        else:
            _remove_private_path(candidate)


def _apply_default_directory_mode(directory: Path) -> None:
    """Replace ``mkdtemp``'s 0700 mode with the process's normal directory mode."""
    probe = directory / ".mode-probe"
    probe.mkdir()
    try:
        mode = stat.S_IMODE(probe.stat().st_mode)
    finally:
        probe.rmdir()
    directory.chmod(mode)


@dataclass(slots=True, weakref_slot=True)
class OutputTransaction:
    """A staging directory and the final directory it will replace.

    ``publish`` uses same-filesystem renames.  When a previous publication exists,
    it is first moved to a private backup; if promotion fails, that backup is moved
    back.  The staging directory is never exposed at the final path, and only a
    complete directory is promoted.
    """

    final_dir: Path
    staging_dir: Path
    _published: bool = False
    _finalizer: weakref.finalize = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.final_dir = self.final_dir.parent.resolve() / self.final_dir.name
        self.staging_dir = self.staging_dir.parent.resolve() / self.staging_dir.name
        if self.staging_dir == self.final_dir or self.final_dir.parent != self.staging_dir.parent:
            raise ValueError("staging and final output directories must be distinct siblings")
        if self.final_dir.is_symlink() or self.staging_dir.is_symlink():
            raise ValueError("staging and final output directories cannot be symlinks")
        lease = _stage_lock(self.staging_dir)
        lease.acquire()
        self._finalizer = weakref.finalize(self, _close_stage, self.staging_dir, lease)

    @classmethod
    def create(cls, final_dir: str | Path) -> OutputTransaction:
        """Create a hidden same-filesystem staging directory for ``final_dir``."""
        path = Path(final_dir)
        final = path.parent.resolve() / path.name
        if final.is_symlink() or path.name in {"", ".."}:
            raise ValueError("final output must name a directory and cannot be a symlink")
        final.parent.mkdir(parents=True, exist_ok=True)
        with _publication_lock(final):
            _remove_stale_private_paths(final)
        staging = Path(
            tempfile.mkdtemp(
                prefix=f".{final.name}.staging-",
                dir=final.parent,
            )
        )
        try:
            _apply_default_directory_mode(staging)
            return cls(final_dir=final, staging_dir=staging)
        except BaseException:
            _remove_private_path(staging)
            raise

    @property
    def published(self) -> bool:
        return self._published

    @property
    def output_dir(self) -> Path:
        """Return the writable staging path, or the final path after publication."""
        return self.final_dir if self._published else self.staging_dir

    def publish(self) -> Path:
        """Promote the completed staging directory and return its final path."""
        if self._published:
            return self.final_dir
        if not self.staging_dir.is_dir():
            raise FileNotFoundError(f"staging output directory does not exist: {self.staging_dir}")

        # The shared helper backs up the publication and restores it on failure.
        # This class owns staging, backup names and cleanup after promotion.
        promotion = promote_directory(
            self.staging_dir,
            self.final_dir,
            backup=self.final_dir.parent / f".{self.final_dir.name}.backup-{uuid.uuid4().hex}",
            lock=_publication_lock(self.final_dir),
        )

        self._published = True
        self._finalizer()
        if promotion.backup is not None:
            _remove_private_path(promotion.backup)
        return self.final_dir

    def abandon(self) -> None:
        """Discard an unpublished staging directory without touching published data."""
        if self._published:
            return
        self._finalizer()
