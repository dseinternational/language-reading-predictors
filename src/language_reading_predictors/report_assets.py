# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Prepare and render model reports."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path


def copy_report_theme(output_dir: str | Path, *, docs_dir: str | Path) -> None:
    """Keep copied model reports independent of the source-tree theme paths."""
    destination = Path(output_dir) / "theme"
    destination.mkdir(parents=True, exist_ok=True)
    for filename in ("dse.scss", "project.scss"):
        shutil.copyfile(Path(docs_dir) / "theme" / filename, destination / filename)


def render_model_reports(directories: Iterable[str | Path]) -> set[Path]:
    """Render each fit with the active Python and return directories that failed."""
    failed: set[Path] = set()
    env = {**os.environ, "QUARTO_PYTHON": sys.executable}
    for directory in map(Path, directories):
        source = directory / "index.qmd"
        print(f"Rendering {source}", flush=True)
        try:
            if not source.is_file():
                raise FileNotFoundError(source)
            subprocess.run(["quarto", "render", str(source)], check=True, env=env)
            if not (directory / "index.html").is_file():
                raise FileNotFoundError(directory / "index.html")
        except (OSError, subprocess.CalledProcessError) as exc:
            print(f"Render failed for {directory}: {exc}", file=sys.stderr)
            failed.add(directory)
    return failed
