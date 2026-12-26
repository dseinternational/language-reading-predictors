# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (c) 2026 Down Syndrome Education International and contributors

"""Check denominators, missing scores and transformations in the exploratory analyses."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.stats import t

from language_reading_predictors import paths

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name):
    path = SCRIPTS / f"{name}.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_design_analysis_uses_registered_outcomes_and_labels_intervals(monkeypatch, tmp_path, capsys):
    script = _load("design_analysis")
    outcomes = []

    def sample(**kwargs):
        n = len(script.pm.modelcontext(None).coords["obs_id"])
        tau = np.linspace(-0.5, 1.0, 20).reshape(1, -1)
        posterior = xr.Dataset({
            "tau": (("chain", "draw"), tau),
            "eta": (("chain", "draw", "obs_id"), np.zeros((*tau.shape, n))),
        })
        return xr.DataTree.from_dict({"posterior": posterior})

    monkeypatch.setattr(sys, "argv", ["design_analysis.py"])
    monkeypatch.setattr(paths, "set_output_root", lambda root: None)
    monkeypatch.setattr(paths, "stat_models_dir", lambda: tmp_path)
    monkeypatch.setattr(script.figure_io, "use_house_fonts", lambda: None)
    monkeypatch.setattr(script.pm, "sample", sample)
    monkeypatch.setattr(script, "figure_design_analysis", lambda rows, *_: outcomes.extend(r["sym"] for r in rows))
    monkeypatch.setattr(script, "figure_rope", lambda *_: None)
    script.main()
    assert outcomes == ["L", "W", "B", "TE", "TR", "UE", "UR", "E", "R"]
    output = capsys.readouterr().out
    assert output.count("50% [") == output.count("89% [") == 2
    assert "95% [" not in output


def test_zero_adjacent_losses_can_hide_missing_trajectories():
    audit = _load("attrition_audit")
    df = pd.DataFrame({"subject_id": [1] * 4 + [2] * 4, "time": [1, 2, 3, 4] * 2})
    for symbol in audit.OUTCOMES:
        df[audit.MEASURES[symbol].column] = [1.0] * 4 + [np.nan] * 4
    table = audit.audit(df)
    assert table["itt_window_attrition"].eq(0).all()
    assert table["t2_to_t3_attrition"].eq(0).all()
    assert table["n_complete_t1_t2_t3"].eq(1).all()


def test_audit_registered_scores_and_unavailable_window_on_committed_data():
    audit = _load("measurement_audit")
    raw = pd.read_csv(paths.DATA_DIR / "rli_data_long.csv")
    properties, verdicts = audit.build_audit(raw)
    properties = properties.set_index(["symbol", "timepoint"])
    assert properties.loc[("EI", 1), "obs_max"] == 2 * raw.loc[raw.time == 1, "aptinfo"].max()
    last = properties.loc["UR2"]
    assert last["n_invalid"].sum() == 1
    assert last["obs_max"].max() <= audit.MEASURES["UR2"].n_trials
    assert verdicts.loc[verdicts.n_pairs_t1t2 == 0, "verdict"].eq("unavailable").all()
    assert np.isnan(audit._timepoint_stats(np.array([2.0]), 10)["sd"])
    with pytest.raises(pd.errors.MergeError):
        audit._change_stats(pd.concat([raw, raw.loc[raw.time == 1]]), "ewrswr")


def test_within_child_correlation_uses_means_from_shared_waves():
    script = _load("exploratory/rlm_associations")
    rows = []
    for child in range(10):
        rows.extend([(child, child, 2 * child), (child, child + 1, 2 * (child + 1)),
                     (child, 1000 - child, np.nan)])
    rows.append((10, 10, 20))
    frame = pd.DataFrame(rows, columns=["subject_id", "x", "y"])
    between, within, counts = script._paired_child_correlations(frame, ["x", "y"])
    assert between.loc["x", "y"] == pytest.approx(1)
    assert within.loc["x", "y"] == pytest.approx(1)
    pair = counts.set_index(["measure_a", "measure_b"]).loc[("x", "y")]
    assert tuple(pair) == (11, 10, 20)


def test_floor_completers_require_every_wave_and_unique_rows():
    script = _load("descriptive/floor_sitters")
    df = pd.DataFrame({"subject_id": [1, 1, 1], "time": [1, 2, 4], "score": [0, 0, 0]})
    assert script._completer_breakdown(df, "score")["completers"] == 0
    with pytest.raises(ValueError, match="duplicate"):
        script._completer_breakdown(pd.concat([df, df]), "score")


def test_screen_uses_only_training_children_to_fill_missing_features(monkeypatch):
    screen = _load("screen_interactions")
    X = pd.DataFrame({"x": [0.0, np.nan, 20.0, np.nan, 40.0, np.nan]})
    y = pd.Series(np.zeros(len(X)))
    groups = pd.Series([0, 0, 1, 1, 2, 2])

    class RecordingRegressor:
        def fit(self, train, outcome):
            self.mean = X.loc[train.index, "x"].mean()
            assert train.loc[X.loc[train.index, "x"].isna(), "x"].eq(self.mean).all()

        def predict(self, test):
            assert test.loc[X.loc[test.index, "x"].isna(), "x"].eq(self.mean).all()
            return np.zeros(len(test))

    monkeypatch.setattr(screen, "_build_model", lambda *args: RecordingRegressor())
    assert screen._cv_mae(X, y, groups, 10, 0.1) == (0, 0, 3)


def test_clustered_interaction_uses_child_degrees_of_freedom():
    mod = _load("within_child_interaction_check")
    out = mod.run_check("L", "E", "W").set_index("estimator")
    raw = pd.read_csv(paths.DATA_DIR / "rli_data_long.csv")
    count = raw.loc[raw.time.isin([2, 3, 4]), ["yarclet", "eowpvt", "ewrswr"]].dropna().shape[0]
    row = out.loc["pooled_cluster"]
    assert row.n_obs == count
    assert row.p == pytest.approx(2 * t.sf(abs(row.t), df=row.n_children - 1))


def test_cross_layer_comparison_accepts_only_one_available_fit(tmp_path, monkeypatch):
    compare = _load("compare_gb_vs_statistical")
    monkeypatch.setattr(compare.paths, "gb_models_dir", lambda: tmp_path / "gb")
    monkeypatch.setattr(compare.paths, "stat_models_dir", lambda: tmp_path / "stat")
    assert compare.level_comparison("reporting").empty
    assert compare.gain_comparison("reporting").empty
    stat = tmp_path / "stat" / "lrp-rli-pl-001-reporting"
    stat.mkdir(parents=True)
    pd.DataFrame([{"term": "beta_between", "median": 0.4, "prob_positive": 0.95}]).to_csv(
        stat / "pooled_levels_summary.csv", index=False
    )
    gb = tmp_path / "gb" / "lrp-rli-gbl-012"
    gb.mkdir(parents=True)
    pd.DataFrame({"member": ["yarclet"], "perm_imp_mean": [0.2]}).to_csv(
        gb / "predictor_ranking.csv", index=False
    )
    assert list(compare.level_comparison("reporting")["symbol"]) == ["L"]
