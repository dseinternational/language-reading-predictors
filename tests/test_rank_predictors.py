# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Unit tests for the permutation-importance core of ``scripts/rank_predictors.py``.

``cluster_permutation_importance`` wraps the shared pooled out-of-fold
subject-block permutation core
(``language_reading_predictors.models.permutation.pooled_permutation_deltas``,
imported by the script as ``_pooled_perm_deltas``; #631 finding 1 replaced the
external per-fold ``grouped_permutation_importance``). Scripts aren't on the
import path in this repo, so the module is loaded by file path. The checks are
behavioural: with two clusters where only one carries the signal, the joint
block shuffle must rank the signal cluster well above the noise cluster, the
noise cluster's delta must sit near zero, and the per-repeat seeding must be
deterministic.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "rank_predictors.py"


@pytest.fixture(scope="module")
def rank_predictors():
    """Load ``scripts/rank_predictors.py`` as a module (not on the import path)."""
    spec = importlib.util.spec_from_file_location("rank_predictors", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fit_folds(X: pd.DataFrame, y: np.ndarray, n_splits: int):
    estimators, test_indices = [], []
    for tr, te in KFold(n_splits=n_splits, shuffle=True, random_state=0).split(X):
        estimators.append(LinearRegression().fit(X.iloc[tr], y[tr]))
        test_indices.append(te)
    return estimators, test_indices


def test_pooled_perm_deltas_ranks_signal_cluster_above_noise(rank_predictors):
    rng = np.random.default_rng(0)
    n = 200
    # cluster A: two correlated columns carrying all the signal.
    a0 = rng.normal(size=n)
    a1 = a0 + 0.05 * rng.normal(size=n)
    # cluster B: two columns of pure noise, unrelated to y.
    X = pd.DataFrame({"a0": a0, "a1": a1, "b0": rng.normal(size=n), "b1": rng.normal(size=n)})
    y = 5.0 * a0 + 0.01 * rng.normal(size=n)
    # One row per "subject": the subject-block permutation reduces to a plain
    # row permutation, which is what this cross-sectional synthetic case needs.
    groups = np.arange(n)

    estimators, test_indices = _fit_folds(X, y, n_splits=4)
    cluster_cols = {0: [0, 1], 1: [2, 3]}  # 0 = signal cluster A, 1 = noise cluster B

    deltas = rank_predictors._pooled_perm_deltas(
        estimators, X, y, test_indices, groups, cluster_cols, n_repeats=5, seed=47
    )
    signal_mean = float(deltas[0].mean())
    noise_mean = float(deltas[1].mean())

    # Permuting the signal cluster must clearly raise the pooled held-out RMSE;
    # the noise cluster must barely move it, so the signal cluster ranks first.
    assert signal_mean > 0.0
    assert signal_mean > noise_mean
    assert abs(noise_mean) < 0.25 * signal_mean


def test_make_config_honours_registered_excludes(rank_predictors):
    """``make_config`` must reuse the registered exclude/include-honouring predictor
    set, not rebuild from the raw ``DEFAULT_*`` pool.

    LRP-RLI-GBL-001 targets ``b1retau`` and excludes ``b1reto`` (= b1retau + b1rent,
    an exact superset of the target). Rebuilding from the raw pool reintroduced
    ``b1reto`` — target leakage. The fix starts from ``ModelConfig.predictor_vars``,
    which already has the target and every registered ``exclude`` stripped.
    """
    from language_reading_predictors.models.registry import MODELS

    # MODELS is canonical-keyed since #168 Phase 2, so pass the canonical CLI id.
    cfg, target, siblings = rank_predictors.make_config("lrp-rli-gbl-001", kind="full")
    assert target == "b1retau"
    assert target not in cfg.predictor_vars  # target never a predictor
    assert "b1reto" not in cfg.predictor_vars  # registered exclude stays excluded
    # The ranking set is exactly the registered predictor set for kind="full".
    assert cfg.predictor_vars == list(MODELS["lrp-rli-gbl-001"].predictor_vars)


def test_make_config_noskill_drops_curated_siblings(rank_predictors):
    """kind="noskill" additionally removes the curated same-skill siblings."""
    from language_reading_predictors.models.cluster_ranking import SAME_SKILL_SIBLINGS

    # deappav's components are curated siblings (fix #2 added this key).
    cfg_full, target, siblings = rank_predictors.make_config("lrp-rli-gbl-022", kind="full")
    cfg_ns, _, _ = rank_predictors.make_config("lrp-rli-gbl-022", kind="noskill")
    assert siblings == SAME_SKILL_SIBLINGS["deappav"]
    # Every sibling present in the full set must be gone from the no-skill set.
    for sib in siblings:
        if sib in cfg_full.predictor_vars:
            assert sib not in cfg_ns.predictor_vars


def test_pooled_perm_deltas_is_deterministic_per_seed(rank_predictors):
    """Same inputs + seed → identical deltas (repeat ``r`` reseeds with [seed, r])."""
    rng = np.random.default_rng(1)
    n = 120
    X = pd.DataFrame(
        {"a0": rng.normal(size=n), "a1": rng.normal(size=n), "b0": rng.normal(size=n)}
    )
    y = 2.0 * X["a0"].to_numpy() + 0.01 * rng.normal(size=n)
    # Multi-row subjects: exercises the subject-block remap path.
    groups = np.repeat(np.arange(n // 3), 3)
    estimators, test_indices = _fit_folds(X, y, n_splits=3)
    cluster_cols = {0: [0, 1], 1: [2]}

    d1 = rank_predictors._pooled_perm_deltas(
        estimators, X, y, test_indices, groups, cluster_cols, n_repeats=4, seed=47, waves=np.tile(np.arange(3), n // 3)
    )
    d2 = rank_predictors._pooled_perm_deltas(
        estimators, X, y, test_indices, groups, cluster_cols, n_repeats=4, seed=47, waves=np.tile(np.arange(3), n // 3)
    )
    for c in cluster_cols:
        assert np.allclose(d1[c], d2[c])


def test_failed_ranking_keeps_previous_tables_and_other_runs(rank_predictors, tmp_path, monkeypatch):
    model_id = "lrp-rli-gbg-012"
    published = tmp_path / "ranking" / model_id
    published.mkdir(parents=True)
    (published / "predictor_ranking.csv").write_text("finished")
    other_work = tmp_path / "models" / f"rank_{model_id}_full"
    other_work.mkdir(parents=True)
    (other_work / "partial.csv").write_text("another process")
    monkeypatch.setattr(rank_predictors, "_ranking_root", lambda: tmp_path / "ranking")

    def fail(cfg, run, *, scratch, **options):
        assert scratch.parent.parent == published.parent
        assert scratch.parent != published
        scratch.mkdir()
        (scratch / "incomplete.txt").write_text("incomplete")
        raise RuntimeError("failed while ranking")

    monkeypatch.setattr(rank_predictors, "run_stages", fail)
    with pytest.raises(RuntimeError, match="failed while ranking"):
        rank_predictors.run_model(model_id, quick=True)
    assert (published / "predictor_ranking.csv").read_text() == "finished"
    assert (other_work / "partial.csv").read_text() == "another process"
    assert not list(published.parent.glob(".*.staging-*"))


@pytest.mark.parametrize("constant", [True, False])
def test_all_predictors_dropped_scores_fold_training_means(rank_predictors, tmp_path, monkeypatch, constant):
    from dataclasses import replace

    from sklearn.dummy import DummyRegressor
    from sklearn.metrics import r2_score

    from language_reading_predictors.models.common import RunConfig

    model_id = "lrp-rli-gbl-001"
    original, target, siblings = rank_predictors.make_config(model_id, kind="full")
    cfg = replace(original, predictor_vars=["x"])
    monkeypatch.setattr(rank_predictors, "make_config", lambda *args, **kwargs: (cfg, target, siblings))
    run = RunConfig(name="test", cv_splits=3)
    pipe = cfg.pipeline_cls(cfg, run)
    ctx = pipe.context
    ctx.output_dir = tmp_path
    ctx.X = pd.DataFrame({"x": np.arange(6)})
    ctx.y = pd.Series([0] * 6 if constant else [0, 1, 10, 11, 30, 31])
    ctx.groups = pd.Series([1, 1, 2, 2, 3, 3])
    ctx.pipeline = DummyRegressor(strategy="mean")
    pipe.cross_validate()
    clusters = pd.DataFrame({"cluster_id": [1], "cluster_perm_imp_mean": [0.2]})
    result = rank_predictors.conditional_dropout_check(model_id, run, clusters, {"x": 1}, pipe)
    assert result["r2_drop_top_cluster"] == ctx.pooled_cv_metrics["pooled_r2"]
    if constant:
        assert result["r2_drop_top_cluster"] is None
    else:
        assert result["r2_drop_top_cluster"] == 0.0
        assert r2_score(ctx.y, ctx.oof_predictions) < 0.0
