# SPDX-License-Identifier: AGPL-3.0-or-later
"""Each tuning score must come from an estimator fitted to the outer training children."""

import importlib.util
from pathlib import Path

import lightgbm
import numpy as np
import optuna
import pandas as pd
import pytest

from language_reading_predictors.models.objective import robust_huber_delta


def test_huber_tuning_refits_with_the_training_fold_threshold(monkeypatch):
    script = Path(__file__).resolve().parents[1] / "scripts" / "tune_model.py"
    spec = importlib.util.spec_from_file_location("tuner", script)
    tuner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tuner)

    groups = pd.Series(np.repeat(np.arange(12), 2))
    X = pd.DataFrame({"value": np.arange(len(groups))})
    y = pd.Series(np.square(X["value"]) + 1)
    fits = []

    class Estimator:
        best_iteration_ = 3

        def __init__(self, **params):
            self.params = params

        def fit(self, frame, targets, eval_set=None, **kwargs):
            fits.append((self, frame.index, eval_set))
            assert np.allclose(targets, np.log1p(y.loc[frame.index]))
            assert self.params["alpha"] == pytest.approx(robust_huber_delta(targets).delta)
            return self

        def predict(self, frame):
            _, training, validation = fits[-1]
            assert validation is None
            assert set(groups[training]).isdisjoint(groups[frame.index])
            assert len(training) + len(frame) == len(X)
            return np.log1p(y.loc[frame.index])

    monkeypatch.setattr(lightgbm, "LGBMRegressor", Estimator)
    objective = tuner._lgbm_objective(
        X, y, groups, 3, 47, 2, 8, 0.25, lgbm_objective="huber", target_transform="log1p", alpha_rule="robust-mad"
    )
    study = optuna.create_study()
    study.optimize(objective, n_trials=1)
    assert study.best_value == pytest.approx(0.0)
    assert study.best_trial.user_attrs["mean_best_iteration"] == 3
    assert len(fits) == 6
    for inner, outer in zip(fits[::2], fits[1::2], strict=True):
        _, training, validation = inner
        estimator, refitted, _ = outer
        stopping = validation[0][0].index
        assert set(groups[training]).isdisjoint(groups[stopping])
        assert set(refitted) == set(training) | set(stopping)
        assert estimator.params["n_estimators"] == 3
