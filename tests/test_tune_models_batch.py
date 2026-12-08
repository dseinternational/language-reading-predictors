# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Checks for resuming a batch of tuning studies under the requested policy."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
from dse_research_utils.metadata.provenance import sha256_file

from language_reading_predictors import paths as _paths
from language_reading_predictors.data_utils import RLI_DATA_PATH
from language_reading_predictors.models.registry import MODELS
from language_reading_predictors.models.tuning import tuning_design

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "tune_models_batch.py"

_MODEL_ID = "lrp-rli-gbg-012"


@pytest.fixture(scope="module")
def batch():
    spec = importlib.util.spec_from_file_location("tune_models_batch", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def tuning_root(tmp_path):
    """Redirect the output root to a temp dir; restore afterwards."""
    _paths.set_output_root(tmp_path)
    try:
        yield _paths.gb_tuning_dir()
    finally:
        _paths.set_output_root(None)


def _write_best_params(tuning_root: Path, **overrides) -> None:
    data = {
        **tuning_design(MODELS[_MODEL_ID], sha256_file(RLI_DATA_PATH)),
        "requested_trials": 150,
        "scoring": "mae",
        "n_trials": 150,
        "timeout": None,
        "seed": 47,
        "params": {"objective": "mae"},
    }
    data.update(overrides)
    out = tuning_root / _MODEL_ID
    out.mkdir(parents=True, exist_ok=True)
    (out / "best_params.json").write_text(json.dumps(data))


def test_missing_file_is_incomplete(batch, tuning_root):
    assert batch._is_complete(_MODEL_ID, "mae", "mae", 47, 150) is False


def test_exact_policy_match_is_complete(batch, tuning_root):
    _write_best_params(tuning_root)
    assert batch._is_complete(_MODEL_ID, "mae", "mae", 47, 150) is True


def test_scoring_or_objective_mismatch_is_incomplete(batch, tuning_root):
    _write_best_params(tuning_root)
    assert batch._is_complete(_MODEL_ID, "rmse", "mae", 47, 150) is False
    assert batch._is_complete(_MODEL_ID, "mae", "regression", 47, 150) is False


def test_seed_mismatch_is_incomplete(batch, tuning_root):
    _write_best_params(tuning_root, seed=42)
    assert batch._is_complete(_MODEL_ID, "mae", "mae", 47, 150) is False


def test_fewer_trials_without_timeout_is_incomplete(batch, tuning_root):
    # A study with fewer recorded trials and NO recorded timeout was tuned
    # under a smaller trial budget — it must re-tune.
    _write_best_params(tuning_root, n_trials=50, timeout=None)
    assert batch._is_complete(_MODEL_ID, "mae", "mae", 47, 150) is False


def test_fewer_trials_with_recorded_timeout_is_tolerated(batch, tuning_root):
    # A deliberately time-capped study can legitimately record fewer trials.
    _write_best_params(tuning_root, n_trials=50, timeout=1800.0)
    assert batch._is_complete(_MODEL_ID, "mae", "mae", 47, 150, timeout=1800.0)
    assert not batch._is_complete(_MODEL_ID, "mae", "mae", 47, 150)
    assert not batch._is_complete(_MODEL_ID, "mae", "mae", 47, 150, timeout=3600.0)
    assert not batch._is_complete(_MODEL_ID, "mae", "mae", 47, 200, timeout=1800.0)


def test_missing_n_trials_is_incomplete(batch, tuning_root):
    # Pre-#631 files always recorded n_trials, but fail closed if absent.
    _write_best_params(tuning_root)
    bp = tuning_root / _MODEL_ID / "best_params.json"
    data = json.loads(bp.read_text())
    del data["n_trials"]
    bp.write_text(json.dumps(data))
    assert batch._is_complete(_MODEL_ID, "mae", "mae", 47, 150) is False


def test_more_trials_than_requested_is_complete(batch, tuning_root):
    _write_best_params(tuning_root, n_trials=200)
    assert batch._is_complete(_MODEL_ID, "mae", "mae", 47, 150) is True


def test_alpha_rule_must_match_when_requested(batch, tuning_root):
    _write_best_params(tuning_root, scoring="rmse", params={"objective": "huber", "alpha": 3.9})
    # A hand-set alpha (no rule recorded) is not a rule-derived study.
    assert batch._is_complete(_MODEL_ID, "rmse", "huber", 47, 150, alpha_rule="robust-mad") is False
    _write_best_params(
        tuning_root,
        scoring="rmse",
        params={"objective": "huber", "alpha": 3.9},
        alpha_rule="robust-mad",
    )
    assert batch._is_complete(_MODEL_ID, "rmse", "huber", 47, 150, alpha_rule="robust-mad") is True
    assert not batch._is_complete(_MODEL_ID, "rmse", "huber", 47, 150)


@pytest.mark.parametrize(
    "change",
    [
        {"tuning_cv_version": 1},
        {"cv_splits": 2},
        {"model_id": "other"},
        {"target_transform": "log1p"},
        {"data_sha256": "different"},
        {"max_n_estimators": 2},
        {"predictor_vars": []},
    ],
)
def test_a_different_validation_design_or_model_requires_retuning(batch, tuning_root, change):
    _write_best_params(tuning_root, **change)
    assert not batch._is_complete(_MODEL_ID, "mae", "mae", 47, 150)


def test_batch_reports_subprocess_failure_to_the_caller(batch, tuning_root, monkeypatch):
    import sys
    from types import SimpleNamespace

    monkeypatch.setattr(
        sys, "argv", ["tune_models_batch.py", "--models", _MODEL_ID, "--output-dir", str(tuning_root.parent)]
    )
    monkeypatch.setattr(batch, "_git_commit", lambda: "test")
    monkeypatch.setattr(batch.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(returncode=1))
    with pytest.raises(SystemExit) as exc:
        batch.main()
    assert exc.value.code == 1
    record = json.loads((tuning_root / batch.MANIFEST_NAME).read_text())
    assert record["models"][_MODEL_ID]["status"] == "failed"
