# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (c) 2026 Down Syndrome Education International and contributors

"""Check predictor-set comparisons against held-out predictions from the saved fit."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import GroupKFold, cross_val_predict

from language_reading_predictors.models.registry import MODELS


@pytest.fixture(scope="module")
def readout():
    script = Path(__file__).resolve().parents[1] / "scripts" / "predictability_readout.py"
    spec = importlib.util.spec_from_file_location("predictability_readout", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_saved_predictions_and_transformed_comparison_use_the_same_rows(readout, monkeypatch):
    from lightgbm import LGBMRegressor

    n = 24
    x = np.repeat(np.linspace(0., 2., n // 2), 2)
    y = pd.Series(np.exp(x) + np.tile([0., 1.], n // 2))
    groups = pd.Series(np.repeat(np.arange(n // 2).astype(str), 2))
    X = pd.DataFrame({"prior_score": x, "attend": np.tile([1., 2.], n // 2)})
    frame = X.copy()
    frame.attrs["data_sha256"] = "fixture"
    monkeypatch.setattr(readout.data_utils, "load_and_filter", lambda *_: (frame, X, y, groups))
    config = {
        "target_var": "target", "outlier_threshold": None, "data_sha256": "fixture",
        "predictor_vars": list(X), "cv_splits": 3, "random_seed": 4,
        "model_params": {"n_estimators": 3, "n_jobs": 1, "verbosity": -1, "min_child_samples": 2},
        "pipeline_cls": "LGBMLogPipeline",
    }
    saved = pd.DataFrame({"subject_id": groups, "y_true": y, "y_pred_oof": y + 0.2})
    baseline, full, reduced, dropped = readout._score_predictor_sets(
        "lrp-rli-gbg-012", config, list(X), saved
    )
    assert baseline["baseline_pooled_r2"] == 0.
    assert full["pooled_rmse"] == pytest.approx(.2)
    assert dropped == ["attend"]
    estimator = TransformedTargetRegressor(
        regressor=LGBMRegressor(**config["model_params"], random_state=4),
        func=np.log1p, inverse_func=np.expm1, check_inverse=False,
    )
    expected = cross_val_predict(estimator, X[["prior_score"]], y, groups=groups, cv=GroupKFold(3))
    assert reduced["pooled_rmse"] == pytest.approx(np.sqrt(np.mean((expected-y)**2)))

    with pytest.raises(ValueError, match="source data have changed"):
        readout._score_predictor_sets("lrp-rli-gbg-012", {**config, "data_sha256": "other"}, list(X), saved)
    with pytest.raises(ValueError, match="child and outcome rows"):
        readout._score_predictor_sets("lrp-rli-gbg-012", config, list(X), saved.iloc[::-1])


def test_default_models_exist_and_missing_importance_cannot_select_a_predictor(readout, tmp_path):
    assert all(name in MODELS for name in readout._DEFAULT_MODELS)
    ranking = tmp_path / "predictor_ranking.csv"
    pd.DataFrame({
        "member": ["signal", "time"], "cluster_rank": [1, 1], "sign": ["+", None],
        "perm_imp_mean": [1., np.nan], "feature_shap_spearman": [.82, np.nan],
    }).to_csv(ranking, index=False)
    assert readout._predictors_from_ranking(str(ranking), mode="top-k") == ["signal"]
    directions = readout._direction_table_from_ranking(ranking, ["signal", "time"], 6)
    assert directions["feature"].tolist() == ["signal"]
    assert directions.loc[0, "feature_shap_spearman"] == pytest.approx(.82)
