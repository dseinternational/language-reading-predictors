# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Small release-status checks for the statistical-model CLI."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def _script_module(name="fit_statistical_model"):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location("_fit_statistical_model_status", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_summary_distinguishes_withheld_development_and_publication_runs(tmp_path):
    module = _script_module()
    ctx = SimpleNamespace(output_dir=str(tmp_path))
    decision = tmp_path / "release_decision.json"

    decision.write_text(json.dumps({"status": "artifacts_incomplete", "publishable": False}))
    assert module._completed_run_status(ctx) == "WITHHELD: artifacts_incomplete"

    decision.write_text(
        json.dumps(
            {
                "status": "ok",
                "publishable": True,
                "scientific_publication_eligible": False,
            }
        )
    )
    assert module._completed_run_status(ctx) == "ok (development-only)"

    decision.write_text(
        json.dumps(
            {
                "status": "ok",
                "publishable": True,
                "scientific_publication_eligible": True,
            }
        )
    )
    assert module._completed_run_status(ctx) == "ok"


def test_rendering_continues_after_missing_templates_or_failed_renders(tmp_path, monkeypatch):
    from language_reading_predictors import report_assets

    missing, failed, empty, valid = [tmp_path / name for name in ("missing", "failed", "empty", "valid")]
    for directory in (failed, empty, valid):
        directory.mkdir()
        (directory / "index.qmd").touch()

    def render(command, *, check, env):
        assert env["QUARTO_PYTHON"] == report_assets.sys.executable
        directory = Path(command[-1]).parent
        if directory == failed:
            raise report_assets.subprocess.CalledProcessError(1, command)
        if directory == valid:
            (valid / "index.html").touch()

    monkeypatch.setattr(report_assets.subprocess, "run", render)
    assert report_assets.render_model_reports([missing, failed, empty, valid]) == {missing, failed, empty}


@pytest.mark.parametrize("script", ["fit_model", "fit_statistical_model"])
def test_requested_render_failure_sets_cli_exit_and_skips_upload(script, tmp_path, monkeypatch):
    module = _script_module(script)
    model_id = "example"
    context = SimpleNamespace(output_dir=tmp_path, config=SimpleNamespace(model_id=model_id))
    cfg = SimpleNamespace(model_id=model_id, fit=lambda *args, **kwargs: context)
    monkeypatch.setattr(module, "MODELS", {model_id: cfg})
    if script == "fit_model":
        monkeypatch.setattr(module, "_fit", lambda *args: context)
    monkeypatch.setattr(module.figure_io, "use_house_style", lambda: None)
    monkeypatch.setattr(module, "upload_to_blob_storage", lambda *args, **kwargs: pytest.fail("incomplete report"))
    monkeypatch.setattr(sys, "argv", [script, model_id, "--render", "--upload"])
    with pytest.raises(SystemExit) as exc:
        module.main()
    assert exc.value.code == 1
