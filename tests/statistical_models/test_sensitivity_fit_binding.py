# SPDX-License-Identifier: AGPL-3.0-or-later
"""Post-fit calculations must use the registered prior and the archived inputs."""

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from language_reading_predictors.statistical_models import run_metadata
from language_reading_predictors.statistical_models.horseshoe import resolve_horseshoe_run_plan
from language_reading_predictors.statistical_models.itt import resolve_itt_run_plan
from language_reading_predictors.statistical_models.preprocessing import load_and_prepare
from language_reading_predictors.statistical_models.registry import discover_models


def _script(name):
    path = Path(__file__).resolve().parents[2] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_dispersion_sweep_identifies_the_current_reference_for_each_outcome():
    script = _script("dispersion_prior_sensitivity")
    for outcome in script.DISPERSION_SENSITIVITY_MODEL_IDS:
        plan = resolve_itt_run_plan(script._registered_spec(outcome))
        expected = ("halfnormal_inverse_sqrt", 0.25) if outcome == "E" else ("halfnormal_concentration", 50)
        assert script._registered_prior(plan) == expected
        assert script.DISPERSION_SENSITIVITY_CELLS.count(expected) == 1


def test_horseshoe_sweep_reads_its_verified_reference_and_rejects_changed_rows(tmp_path):
    script = _script("horseshoe_prior_sensitivity")
    assert {"lrp-rlm-hs-002", "lrp-rlm-hs-003"} <= set(script.DEFAULT_MODELS)
    model_id = "lrp-rli-hs-001"
    plan = resolve_horseshoe_run_plan(discover_models()[model_id].SPEC)
    prepared = load_and_prepare(**plan.rli_prepare_kwargs())
    built = script._build(plan, prepared, plan.tau0, plan.slab_scale)
    names = list(built.model.coords["predictor"])
    draws = np.random.default_rng(12).normal(size=(2, 20, len(names)))
    trace_path = tmp_path / "trace.nc"
    xr.Dataset({"beta": (("chain", "draw", "predictor"), draws)}, coords={"predictor": names}).to_netcdf(
        trace_path, group="posterior"
    )
    digest = hashlib.sha256(trace_path.read_bytes()).hexdigest()
    contract = {
        "data_sha256": built.prepared.data_sha256,
        "n_obs": built.prepared.n_obs,
        "n_children": built.prepared.n_children,
        "resolved_run_plan": plan.as_dict(),
        "fitted_subject_identity": run_metadata.fitted_subject_identity(built.prepared),
        "fitted_data_identity": run_metadata._fitted_data_identity(built),
        "model_design_identity": run_metadata._model_design_identity(built),
    }
    metadata = dict(model_id=model_id, config_name="reporting", data_path=prepared.data_path,
                    trace_sha256=digest, reuse_contract=contract)
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(metadata))
    diag = dict(passed=True, checks=dict(rhat=True, ess=True, divergences=True, bfmi=True),
                max_rhat=1.002, min_ess=800, divergences=0, bfmi_per_chain=[.9, .8])
    (tmp_path / "diagnostics_summary.json").write_text(json.dumps(diag))
    _, ranks, binding = script._reference(plan, tmp_path)
    assert set(ranks["predictor"]) == set(names)
    assert binding["primary_trace_sha256"] == digest
    contract["fitted_subject_identity"]["sha256"] = "different children"
    cfg.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="fitted_subject_identity"):
        script._reference(plan, tmp_path)


def test_lcsm_regeneration_uses_archived_edges_and_trace(tmp_path):
    # A single-target fit names this coefficient g_L regardless of the target.
    # Using the current registry would silently substitute another change score.
    script = _script("regenerate_lcsm_standardised_couplings")
    rng = np.random.default_rng(123)
    levels = xr.Dataset(
        {"x_latent": (("chain", "draw", "child", "wave", "outcome"), rng.normal(size=(1, 10, 4, 3, 2))),
         "g_L": (("chain", "draw"), np.ones((1, 10)))},
        coords={"outcome": ["L", "E"]},
    )
    trace_path = tmp_path / "trace.nc"
    levels.to_netcdf(trace_path, group="posterior")
    metadata = {"model_id": "an-archived-model", "extra": {"couplings": {"E": ["L"]}},
                "trace_sha256": hashlib.sha256(trace_path.read_bytes()).hexdigest()}
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(metadata))
    assert script.regenerate(tmp_path) == 1
    table = pd.read_csv(tmp_path / "standardised_couplings.csv")
    assert list(zip(table.source, table.target, strict=True)) == [("L", "E")]
    metadata["trace_sha256"] = "different trace"
    cfg.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="trace hash"):
        script.regenerate(tmp_path)



def test_horseshoe_agreement_is_invariant_to_tie_order_and_includes_cutoff_ties():
    agree = _script("horseshoe_prior_sensitivity")._ranking_agreement
    ref = pd.DataFrame({"predictor": list("ABCDE"), "p_abs_gt_delta": [.9, .7, .6, .6, .4]})
    same = agree(ref, ref.iloc[::-1])
    assert same["kendall_tau_vs_reference"] == pytest.approx(1.)
    assert same["top3_jaccard_vs_reference"] == 1
    assert same["max_abs_delta_p_vs_reference"] == 0
    changed = ref.copy()
    changed.loc[changed.predictor == "C", "p_abs_gt_delta"] = .5
    assert agree(ref, changed)["top3_jaccard_vs_reference"] == .75
    # Without ties, one adjacent reversal gives nine concordant pairs and one discordant pair.
    distinct = ref.assign(p_abs_gt_delta=[.9, .7, .65, .6, .4])
    prior = distinct.assign(p_abs_gt_delta=[.9, .7, .6, .65, .4])
    result = agree(distinct, prior)
    assert result["kendall_tau_vs_reference"] == pytest.approx(.8)
    assert result["top3_jaccard_vs_reference"] == .5
    assert result["max_abs_delta_p_vs_reference"] == pytest.approx(.05)
    flat = ref.assign(p_abs_gt_delta=.5)
    assert np.isnan(agree(flat, flat)["kendall_tau_vs_reference"])
    for bad in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="probability must be finite"):
            agree(ref, ref.assign(p_abs_gt_delta=[.9, .7, .6, .6, bad]))
