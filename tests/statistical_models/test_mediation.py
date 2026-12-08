# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Unit tests for the g-formula mediation decomposition (``mediation.decompose``).

These build the joint mediator + outcome model on synthetic data to obtain a
``MediationData`` aligned to the model, then run :func:`decompose` against a
small *synthetic* posterior (no MCMC sampling) — fast and deterministic. The
focus is the issue #85 guarantee: the g-formula adjusts for exactly the
confounder set the model was fitted with, sourced from ``MediationData`` rather
than a hardcoded ``{E, R}``.
"""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from language_reading_predictors.statistical_models.factories.mediation import (
    build_mediation_model,
    build_period_stacked_mediation_model,
    build_two_mediator_model,
)
from language_reading_predictors.statistical_models.context import ModelSpec
from language_reading_predictors.statistical_models.mediation import (
    _proportion_row,
    calibrate_session_confounding,
    decompose,
    decompose_period_stacked,
    decompose_two_mediator,
    sensitivity_sweep,
    sensitivity_sweep_two_mediator,
)
from language_reading_predictors.statistical_models.mediation_settings import (
    MediationModelSettings,
)
from language_reading_predictors.statistical_models.mediation_calibration import (
    SlopeEstimate,
    calibrate_is_scenario,
    generate_is_calibration,
)
from language_reading_predictors.statistical_models.preprocessing import (
    load_and_prepare,
)

from .test_factories import _write_synthetic

_QUANTITIES = {"total", "NDE", "NIE", "proportion_mediated"}
_INTERVENTIONAL_QUANTITIES = {"total", "IDE", "IIE", "proportion_mediated"}
# Outcome- and mediator-leg coefficients the decomposition reads, minus the
# per-confounder ``b_<s>`` / ``a_<s>`` terms (added per test to match the
# fitted confounder set).
_OUTCOME_DRAWS = ["b0", "b_G", "b_M", "b_GM", "b_W", "b_A"]
_BB_MEDIATOR_DRAWS = ["a0", "a_G", "a_L", "a_A"]
_GAUSSIAN_MEDIATOR_DRAWS = ["a0", "a_G", "a_comp", "a_A"]


@pytest.mark.parametrize("link", ["logit", "three_choice_guessing_floor"])
@pytest.mark.parametrize("estimand", ["natural", "interventional"])
def test_pipeline_zero_bias_sensitivity_matches_the_primary_fitted_outcome_scale(tmp_path, monkeypatch, link, estimand):
    from language_reading_predictors.statistical_models import mediation as med
    from language_reading_predictors.statistical_models.pipelines import mediation as pipeline

    prepared = load_and_prepare(
        path=_write_synthetic(tmp_path, n_children=15), phase_mode="itt", outcomes=("B", "L", "W")
    )
    spec = ModelSpec(
        model_id="lrp-rli-med-test",
        title="link consistency",
        kind="mediation",
        outcome_symbol="B",
        mechanism_symbol="L",
        adjustment=["W"],
        model_settings=MediationModelSettings(outcomes=("B", "L", "W"), score_mean_link=link, estimand=estimand),
    )
    plan = pipeline._settings.resolve_mediation_run_plan(spec).with_effective_confounders(("W",))
    built, _ = build_mediation_model(prepared, **plan.factory_kwargs())
    names = [str(rv.name) for rv in built.model.free_RVs]
    trace = _fake_trace(
        names,
        positive=[n for n in names if n.startswith("kappa")],
        values={"b_G": 0.4, "b_M": 0.5, "b_GM": 0.1, "a_G": 0.7},
    )
    ctx = SimpleNamespace(trace=trace, spec=spec, reporting=SimpleNamespace(ci_prob=0.89))
    saved = {}

    class _SensitivityWritten(Exception):
        pass

    def save(_ctx, name, data, **kwargs):
        saved[name] = data
        if name == "mediation_sensitivity_summary":
            raise _SensitivityWritten

    original = med.sensitivity_sweep
    monkeypatch.setattr(med, "sensitivity_sweep", lambda *a, **kw: original(*a, n_deltas=3, **kw))
    monkeypatch.setattr(pipeline, "make_context", lambda *a, **kw: ctx)
    monkeypatch.setattr(pipeline, "_prepare_mediation_data", lambda *a: (prepared, ("W",)))
    monkeypatch.setattr(pipeline._metadata, "write_model_recipe", lambda *a, **kw: None)
    monkeypatch.setattr(pipeline, "print_header", lambda *a, **kw: None)
    monkeypatch.setattr(pipeline, "render_model_graph", lambda *a, **kw: None)
    monkeypatch.setattr(pipeline, "attach_built", lambda *a: None)
    monkeypatch.setattr(pipeline, "shared_stages", lambda: SimpleNamespace(run_primary_fit=lambda *a, **kw: None))
    monkeypatch.setattr(pipeline._diag, "save_prior_posterior_plot", lambda *a, **kw: None)
    monkeypatch.setattr(pipeline._diag, "gate_derived_estimands", lambda *a, **kw: None)
    monkeypatch.setattr(pipeline, "print_table", lambda *a, **kw: None)
    monkeypatch.setattr(pipeline, "save_table", save)
    with pytest.raises(_SensitivityWritten):
        pipeline.fit_mediation(spec)
    quantity = "IIE" if estimand == "interventional" else "NIE"
    primary = saved["mediation_summary"].set_index("quantity").loc[quantity]
    zero = saved["mediation_sensitivity"].set_index("delta").loc[0]
    np.testing.assert_allclose(
        primary[["prob_median", "prob_lo", "prob_hi", "prob_pos"]].to_numpy(dtype=float),
        zero[["nie_median", "nie_lo", "nie_hi", "nie_prob_pos"]].to_numpy(dtype=float),
        rtol=1e-12,
        atol=1e-12,
    )


def _prepare(tmp_path, n_children: int = 15):
    p = _write_synthetic(tmp_path, n_children=n_children)
    return load_and_prepare(path=p, phase_mode="itt")


def _fake_trace(names, *, positive=(), values=None, chains: int = 2, draws: int = 20, seed: int = 0):
    """A minimal posterior stand-in: an xarray ``Dataset`` of (chain, draw)
    coefficient draws exposed as ``.posterior`` — exactly what ``decompose``
    consumes (``trace.posterior[name].stack(...)``).

    ``values`` pins a coefficient to a near-constant value (tiny jitter for a
    non-degenerate posterior), so a deterministic scenario can be constructed.
    """
    rng = np.random.default_rng(seed)
    values = values or {}
    data = {}
    for name in names:
        if name in values:
            arr = float(values[name]) + rng.normal(0.0, 1e-3, size=(chains, draws))
        else:
            arr = rng.normal(0.0, 0.2, size=(chains, draws))
            if name in positive:
                arr = np.abs(arr) + 5.0  # kappa / sigma must be positive
        data[name] = (("chain", "draw"), arr)
    return SimpleNamespace(posterior=xr.Dataset(data))


def test_proportion_row_handles_all_nonfinite_ratios():
    """Degenerate Total == 0 on every draw: the NIE/Total ratio is non-finite for
    all draws, so the proportion interval must be NaN, not a np.quantile crash
    (reviewer #333)."""
    total = np.zeros(50)
    nie = np.full(50, 0.1)
    row = _proportion_row(nie, total, 0.055, 0.945)
    assert row["quantity"] == "proportion_mediated"
    for col in ("prob_median", "prob_lo", "prob_hi", "prob_lo50", "prob_hi50"):
        assert np.isnan(row[col])
    # ``prob_pos`` is not applicable to a ratio row (#585); the context
    # probability keeps its own explicit name.
    assert np.isnan(row["prob_pos"])
    assert row["total_prob_pos"] == 0.0


def test_decompose_beta_binomial(tmp_path):
    """LRP59: single Beta-Binomial mediator, confounders {E, R}."""
    prep = _prepare(tmp_path)
    _, med = build_mediation_model(prep, confounder_symbols=("E", "R"))
    names = _OUTCOME_DRAWS + ["b_E", "b_R"] + _BB_MEDIATOR_DRAWS + ["a_E", "a_R", "kappa_M"]
    df = decompose(_fake_trace(names, positive=["kappa_M"]), med)
    assert set(df["quantity"]) == _QUANTITIES
    effects = df[df["quantity"].isin(["total", "NDE", "NIE"])]
    assert effects[["prob_mean", "words_mean"]].notna().all().all()


def test_word_reading_confounder_is_distinct_from_blending_baseline(tmp_path):
    """MED-087/187 adjust for baseline W while B is the graded outcome.

    The legacy outcome-own-baseline coefficient remains ``b_W`` and the distinct
    baseline-word-reading confounder coefficient is ``b_conf_W``. ``b_B`` is
    already the two-mediator blending path, so neither existing name may be
    repurposed.
    """
    prep = _prepare(tmp_path)
    built, med = build_mediation_model(
        prep,
        mediator_symbol="L",
        outcome_symbol="B",
        confounder_symbols=("W",),
    )
    assert {"b_W", "b_conf_W", "a_W"} <= set(built.model.named_vars)
    assert "b_B" not in built.model.named_vars

    from language_reading_predictors.statistical_models import priors

    prior_rows = priors.priors_table(built.model).set_index("parameter")
    assert prior_rows.loc["b_W", ["panel", "role"]].tolist() == [
        "gamma_own",
        "precision",
    ]
    assert prior_rows.loc["b_conf_W", ["panel", "role"]].tolist() == [
        "gamma_cross",
        "association",
    ]

    names = ["b0", "b_G", "b_M", "b_GM", "b_W", "b_A", "b_conf_W"] + _BB_MEDIATOR_DRAWS + ["a_W", "kappa_M"]
    df = decompose(_fake_trace(names, positive=["kappa_M"]), med)
    assert set(df["quantity"]) == _QUANTITIES


def test_decompose_offfloor_outcome(tmp_path):
    """#228 item 12 (LRP86, nonword N): an off-floor (Bernoulli) OUTCOME.

    The graded own-baseline coefficient ``b_W`` stays absent — a floored baseline
    logit is degenerate — but since #585 the leg carries the binary
    off-floor-at-baseline contrast ``b_own_offfloor`` instead of dropping the
    baseline outright, so the complete-case rule and the likelihood require the
    same measurement. Effects are still reported on the off-floor risk-difference
    scale (``n_trials_W = 1``, so ``words_* == prob_*``)."""
    path = _write_synthetic(tmp_path, n_children=15)
    prep = load_and_prepare(path=path, phase_mode="itt", outcomes=("N", "L", "W"))
    built, med = build_mediation_model(
        prep,
        outcome_symbol="N",
        confounder_symbols=("W",),
        outcome_kind="bernoulli_offfloor",
    )
    assert med.off_floor is True
    assert med.n_trials_W == 1
    assert "b_conf_W" in built.model.named_vars
    assert "b_W" not in built.model.named_vars
    # The binary off-floor-at-baseline contrast replaces it (#585 finding 4).
    assert "b_own_offfloor" in built.model.named_vars
    assert med.own_offfloor is not None
    # Fake trace without the GRADED own-baseline coefficient and without kappa_Y
    # (the Bernoulli has no dispersion), so an accidental read would raise KeyError.
    names = ["b0", "b_G", "b_M", "b_GM", "b_A", "b_conf_W", "b_own_offfloor"] + _BB_MEDIATOR_DRAWS + ["a_W", "kappa_M"]
    df = decompose(_fake_trace(names, positive=["kappa_M"]), med)
    assert set(df["quantity"]) == _QUANTITIES
    eff = df[df["quantity"].isin(["total", "NDE", "NIE"])]
    assert eff[["prob_mean", "words_mean"]].notna().all().all()
    # n_trials_W = 1 => the items ("words") columns collapse onto the risk difference.
    assert np.allclose(eff["prob_mean"].to_numpy(), eff["words_mean"].to_numpy())
    # Every row carries the off_floor flag so the report labels the scale.
    assert bool(df["off_floor"].iloc[0]) is True


@pytest.mark.parametrize("estimand", ["natural", "interventional"])
def test_t3_sensitivity_preserves_offfloor_outcome_kind(tmp_path, monkeypatch, estimand):
    """The temporal sensitivity must rebuild the primary outcome likelihood.

    MED-086 uses a Bernoulli off-floor outcome. Dropping ``outcome_kind`` from
    the t3 rebuild silently changed that sensitivity to a graded Beta-Binomial
    model, so it was not the identical later-outcome fit its contract promises.
    The estimand branch must survive too (#631 finding 9): an interventional
    companion's t3 rows carry IDE/IIE labels, never the natural default.
    """
    from language_reading_predictors.statistical_models import mediation as med
    from language_reading_predictors.statistical_models.pipelines import (
        mediation as pipeline,
    )

    path = _write_synthetic(tmp_path, n_children=15)
    prepared = load_and_prepare(
        path=path,
        phase_mode="itt",
        outcomes=("N", "L", "W"),
    )
    trace = object()
    captured = {}

    monkeypatch.setattr(
        pipeline,
        "load_and_prepare_lagged_outcome",
        lambda *args, **kwargs: prepared,
    )

    def _run_subfit(ctx, built, **kwargs):
        captured["built"] = built
        captured["subfit_kwargs"] = kwargs
        return SimpleNamespace(
            trace=trace,
            convergence={"converged": True},
            trace_file=kwargs.get("trace_filename"),
        )

    def _decompose(trace_arg, med_data, **kwargs):
        assert trace_arg is trace
        captured["med_data"] = med_data
        captured["decompose_kwargs"] = kwargs
        return pd.DataFrame([{"quantity": "NIE"}])

    monkeypatch.setattr(pipeline, "run_subfit", _run_subfit)
    monkeypatch.setattr(med, "decompose", _decompose)

    spec = ModelSpec(
        model_id="lrp-rli-med-test",
        title="off-floor mediation test",
        kind="mediation",
        outcome_symbol="N",
        mechanism_symbol="L",
        adjustment=["W"],
        model_settings=pipeline._settings.MediationModelSettings(
            outcomes=("N", "L", "W"),
            outcome_kind="bernoulli_offfloor",
        ),
    )
    plan = pipeline._settings.resolve_mediation_run_plan(spec)
    plan = plan.with_effective_confounders(("W",))
    result = pipeline._fit_t3_sensitivity(
        SimpleNamespace(reporting=SimpleNamespace(ci_prob=0.89)),
        spec,
        plan=plan,
    )

    named_vars = set(captured["built"].model.named_vars)
    assert "y_offfloor" in named_vars
    assert "y_post" not in named_vars
    assert "b_W" not in named_vars
    assert "kappa_Y" not in named_vars
    assert captured["med_data"].off_floor is True
    assert bool(result["converged"].iloc[0]) is True
    assert captured["subfit_kwargs"]["trace_filename"] == ("trace_mediation_t3_sensitivity.nc")
    assert set(result["trace_file"]) == {"trace_mediation_t3_sensitivity.nc"}


def test_decompose_interventional_offfloor_outcome(tmp_path):
    """#323 (MED-186): the interventional flag and Bernoulli off-floor outcome
    compose cleanly. The rows use IDE/IIE labels, stay on the risk-difference
    scale and do not require the graded outcome's absent ``b_W`` coefficient (the
    binary ``b_own_offfloor`` contrast takes its place since #585)."""
    prep = _prepare(tmp_path)
    _, med = build_mediation_model(prep, confounder_symbols=("E", "R"), outcome_kind="bernoulli_offfloor")
    names = (
        ["b0", "b_G", "b_M", "b_GM", "b_A", "b_E", "b_R", "b_own_offfloor"]
        + _BB_MEDIATOR_DRAWS
        + ["a_E", "a_R", "kappa_M"]
    )
    trace = _fake_trace(names, positive=["kappa_M"])
    natural = decompose(trace, med)
    df = decompose(
        trace,
        med,
        interventional=True,
    )
    assert set(df["quantity"]) == _INTERVENTIONAL_QUANTITIES
    eff = df[df["quantity"].isin(["total", "IDE", "IIE"])]
    assert np.allclose(eff["prob_median"], eff["words_median"])
    assert bool(df["off_floor"].iloc[0]) is True
    # The current parametric implementation changes estimand labels/interpretation,
    # not the numerical functional. With the same trace and random seed, the
    # parent NIE/NDE and companion IIE/IDE must be exactly equal.
    natural = natural.replace({"quantity": {"NDE": "IDE", "NIE": "IIE"}})
    numeric = [c for c in df.columns if c not in ("quantity", "off_floor")]
    assert np.allclose(
        natural.set_index("quantity").loc[df["quantity"], numeric],
        df.set_index("quantity").loc[df["quantity"], numeric],
        equal_nan=True,
    )


def test_code_route_interventional_specs_mirror_their_parents():
    """The #323 companions may change only the estimand interpretation and
    identifying metadata; adjustment sets and model-building options must remain
    exactly aligned with MED-086/087."""
    from language_reading_predictors.statistical_models.lrp_rli_med_086 import (
        SPEC as med086,
    )
    from language_reading_predictors.statistical_models.lrp_rli_med_087 import (
        SPEC as med087,
    )
    from language_reading_predictors.statistical_models.lrp_rli_med_186 import (
        SPEC as med186,
    )
    from language_reading_predictors.statistical_models.lrp_rli_med_187 import (
        SPEC as med187,
    )

    for parent, companion in ((med086, med186), (med087, med187)):
        assert companion.kind == parent.kind == "mediation"
        assert companion.outcome_symbol == parent.outcome_symbol
        assert companion.mechanism_symbol == parent.mechanism_symbol
        assert companion.adjustment == parent.adjustment
        assert companion.adjustment is not parent.adjustment
        assert companion.extra == parent.extra == {}
        parent_settings = parent.model_settings
        companion_settings = companion.model_settings
        assert isinstance(parent_settings, MediationModelSettings)
        assert isinstance(companion_settings, MediationModelSettings)
        assert companion_settings.estimand == "interventional"
        assert companion_settings.companion_of == parent.model_id
        assert (
            replace(
                companion_settings,
                estimand=parent_settings.estimand,
                companion_of=parent_settings.companion_of,
            )
            == parent_settings
        )
        assert "W" in parent.adjustment
        assert parent_settings.outcomes is not None
        assert companion_settings.outcomes is not None
        assert "W" in parent_settings.outcomes
        assert "W" in companion_settings.outcomes


def test_decompose_gaussian_composite(tmp_path):
    """LRP62: Gaussian route-composite mediator, confounders {E, R}."""
    prep = _prepare(tmp_path)
    _, med = build_mediation_model(
        prep,
        mediator_kind="gaussian_composite",
        route_symbols=("L", "B"),
        confounder_symbols=("E", "R"),
    )
    names = _OUTCOME_DRAWS + ["b_E", "b_R"] + _GAUSSIAN_MEDIATOR_DRAWS + ["a_E", "a_R", "sigma_M"]
    df = decompose(_fake_trace(names, positive=["sigma_M"]), med)
    assert set(df["quantity"]) == _QUANTITIES


def test_sensitivity_sweep(tmp_path):
    """#230: the NIE sensitivity sweep returns a delta-indexed NIE curve plus a
    summary whose flags are mutually exclusive (already-null / robust / tipping),
    reusing the g-formula via the ``b_m_shift`` lever."""
    prep = _prepare(tmp_path)
    _, med = build_mediation_model(prep, confounder_symbols=("E", "R"))
    names = _OUTCOME_DRAWS + ["b_E", "b_R"] + _BB_MEDIATOR_DRAWS + ["a_E", "a_R", "kappa_M"]
    trace = _fake_trace(names, positive=["kappa_M"], seed=1)
    sweep, summary = sensitivity_sweep(trace, med, n_deltas=6)
    assert sweep["delta"].iloc[0] == 0.0
    assert {"nie_median", "nie_lo", "nie_hi", "delta_frac_of_bM"} <= set(sweep.columns)
    assert {
        "tipping_delta",
        "tipping_frac_of_bM",
        "already_null_at_zero",
        "robust_over_full_sweep",
        "b_M_effective_mean",
    } <= set(summary)
    # Exactly one state holds: already-null at 0, robust over the whole sweep, or a
    # finite tipping point in between.
    finite_tip = not summary["already_null_at_zero"] and not summary["robust_over_full_sweep"]
    assert (int(summary["already_null_at_zero"]) + int(summary["robust_over_full_sweep"]) + int(finite_tip)) == 1
    # Tie the flags to the value they summarise: a finite tipping_delta iff finite_tip.
    assert np.isfinite(summary["tipping_delta"]) == finite_tip


def test_sensitivity_sweep_attenuates_toward_null_for_both_signs(tmp_path):
    """#289 review: the sweep must shrink the effective slope toward 0 regardless of its
    sign. A fixed positive subtraction pushed a *negative* fitted slope further from 0 and
    silently reported ``robust_over_full_sweep=True``. Here treatment raises the mediator
    (a_G>0) and |b_M| is large, so the NIE is clearly non-null at delta=0 and must reach a
    finite tipping point (not "robust") for b_M>0 AND b_M<0."""
    prep = _prepare(tmp_path)
    _, med = build_mediation_model(prep, confounder_symbols=("E", "R"))
    names = _OUTCOME_DRAWS + ["b_E", "b_R"] + _BB_MEDIATOR_DRAWS + ["a_E", "a_R", "kappa_M"]
    for b_m in (3.0, -3.0):
        vals = {
            "b0": 0.0,
            "b_G": 0.0,
            "b_M": b_m,
            "b_GM": 0.0,
            "b_W": 0.0,
            "b_A": 0.0,
            "b_E": 0.0,
            "b_R": 0.0,
            "a0": 0.0,
            "a_G": 1.5,
            "a_L": 0.0,
            "a_A": 0.0,
            "a_E": 0.0,
            "a_R": 0.0,
        }
        trace = _fake_trace(names, positive=["kappa_M"], values=vals, seed=3)
        _, summary = sensitivity_sweep(trace, med, n_deltas=21)
        assert not summary["already_null_at_zero"], f"b_M={b_m}: NIE should be non-null at 0"
        assert not summary["robust_over_full_sweep"], (
            f"b_M={b_m}: sweep must attenuate toward 0 and find a tipping point, not 'robust'"
        )
        assert np.isfinite(summary["tipping_delta"])
        assert 0.0 < summary["tipping_delta"]
        # Fraction of the fitted slope is a positive magnitude whatever the slope's sign.
        assert summary["tipping_frac_of_bM"] > 0.0
        assert np.sign(summary["b_M_effective_mean"]) == np.sign(b_m)


def test_is_calibration_maps_offfloor_delta_back_to_risk_difference():
    """#324: dose slopes locate IS on the coefficient-shift surface, while the
    Bernoulli sweep — not a constant conversion — supplies the risk difference.

    The point scenario is below the tipping point, but the deliberately wide 90%
    endpoint envelope reaches it, so the computed sentence must give the cautious
    could-plausibly-account verdict rather than claim survival.
    """
    sweep = pd.DataFrame(
        {
            "delta": [0.0, 0.5, 1.0],
            "nie_median": [0.10, 0.05, 0.00],
            "nie_lo": [0.02, -0.01, -0.05],
            "nie_hi": [0.18, 0.11, 0.05],
        }
    )
    summary = {
        "already_null_at_zero": False,
        "robust_over_full_sweep": False,
        "tipping_delta": 0.5,
    }
    row = calibrate_is_scenario(
        sweep,
        summary,
        fitted_mediator_slope=SlopeEstimate(0.5, 0.3, 0.7, "dose L"),
        fitted_outcome_slope=SlopeEstimate(0.4, -0.1, 1.0, "observed N"),
        observed_mediator_slope=SlopeEstimate(0.3, -0.2, 0.8, "observed L"),
        observed_outcome_slope=SlopeEstimate(0.2, -0.4, 0.9, "observed N"),
        n_obs=50,
        off_floor=True,
        n_trials_outcome=1,
    )
    assert row["delta_is_point"] == 0.2
    assert row["nie_response_at_is"] == 0.08
    assert row["response_scale"] == "off-floor risk difference"
    assert row["verdict"] == "could_account_band"
    assert "only the upper end of this approximate scenario" in row["sentence"]
    assert "off-floor risk difference" in row["sentence"]


def test_is_calibration_reports_already_null_without_explain_away_claim():
    """A wide NIE at delta=0 has no non-null effect for IS to explain away."""
    sweep = pd.DataFrame(
        {
            "delta": [0.0, 0.5],
            "nie_median": [0.03, 0.00],
            "nie_lo": [-0.04, -0.06],
            "nie_hi": [0.10, 0.06],
        }
    )
    row = calibrate_is_scenario(
        sweep,
        {
            # CSV regeneration may supply strings; ``bool("False")`` is True.
            "already_null_at_zero": "True",
            "robust_over_full_sweep": "False",
            "tipping_delta": float("nan"),
        },
        fitted_mediator_slope=SlopeEstimate(0.2, -0.1, 0.5, "dose L"),
        fitted_outcome_slope=SlopeEstimate(0.3, -0.2, 0.8, "dose B"),
        observed_mediator_slope=SlopeEstimate(0.1, -0.3, 0.5, "observed L"),
        observed_outcome_slope=SlopeEstimate(0.2, -0.4, 0.8, "observed B"),
        n_obs=53,
        off_floor=False,
        n_trials_outcome=10,
    )
    assert row["verdict"] == "already_null"
    assert "already includes zero" in row["sentence"]
    assert "explain away" in row["sentence"]


def test_generate_is_calibration_uses_gate_passed_dose_sources(tmp_path):
    """The fit/regenerate integration reads both source slopes, aligns raw
    attendance to the mediation sample and returns a computed MED-087 row."""
    data_path = _write_synthetic(tmp_path, n_children=30)
    prepared = load_and_prepare(
        path=data_path,
        phase_mode="itt",
        outcomes=("B", "L"),
    )
    built, med = build_mediation_model(
        prepared,
        mediator_symbol="L",
        outcome_symbol="B",
        confounder_symbols=(),
    )
    models_dir = tmp_path / "models"
    output_dir = models_dir / "lrp-rli-med-087-dev"
    for model_id, mean in (
        ("lrp-rli-dose-083", 0.4),
        ("lrp-rli-dose-084", 0.3),
    ):
        source = models_dir / f"{model_id}-dev"
        source.mkdir(parents=True)
        (source / "config.json").write_text(json.dumps({
            "model_id": model_id,
            "config_name": "dev",
            "outcome_symbol": "L" if model_id.endswith("083") else "B",
            "data_sha256": prepared.data_sha256,
        }))
        with (source / "diagnostics_summary.json").open("w") as f:
            json.dump(
                {
                    "passed": True,
                    "checks": {
                        "rhat": True,
                        "ess": True,
                        "divergences": True,
                        "bfmi": True,
                    },
                    "divergences": 0,
                    "max_rhat": 1.001,
                    "min_ess": 1000.0,
                    "bfmi_per_chain": [0.8, 0.9],
                },
                f,
            )
        pd.DataFrame(
            [
                {
                    "term": "dose_period1",
                    "median": mean,
                    "mean": mean,
                    "lo": mean - 0.2,
                    "hi": mean + 0.2,
                    "dose_sd_sessions": 25.0,
                }
            ]
        ).to_csv(source / "dose_slope_summary.csv", index=False)
    sweep = pd.DataFrame(
        {
            "delta": [0.0, 0.5, 1.0],
            "nie_median": [0.10, 0.05, 0.00],
            "nie_lo": [0.02, -0.01, -0.05],
            "nie_hi": [0.18, 0.11, 0.05],
        }
    )
    spec = ModelSpec(
        model_id="lrp-rli-med-087",
        kind="mediation",
        title="synthetic MED-087 calibration",
        outcome_symbol="B",
        mechanism_symbol="L",
        adjustment=["G", "A", "W_pre", "L_t1"],
    )
    result = generate_is_calibration(
        spec,
        config="dev",
        output_dir=output_dir,
        prepared=built.prepared,
        med=med,
        sweep=sweep,
        sensitivity_summary={
            "already_null_at_zero": False,
            "robust_over_full_sweep": False,
            "tipping_delta": 0.5,
        },
    )
    assert result is not None
    row = result.iloc[0]
    assert row["status"] == "ok"
    assert "lrp-rli-dose-083-dev" in row["mediator_source"]
    assert "lrp-rli-dose-084-dev" in row["outcome_source"]
    assert np.isfinite(row["delta_is_point"])
    assert row["n_calibration"] == built.prepared.n_obs

    companion_path = models_dir / "lrp-rli-dose-083-dev" / "config.json"
    original = companion_path.read_text()
    companion = json.loads(original)
    companion["data_sha256"] = "different source with the same number of children"
    companion_path.write_text(json.dumps(companion))
    mismatch = generate_is_calibration(
        spec, config="dev", output_dir=output_dir, prepared=built.prepared, med=med,
        sweep=sweep, sensitivity_summary={},
    )
    assert mismatch.iloc[0]["status"] == "not_available"
    assert "source data" in mismatch.iloc[0]["reason"]
    companion_path.write_text(original)

    invalid_gate = models_dir / "lrp-rli-dose-083-dev" / "diagnostics_summary.json"
    with invalid_gate.open("w") as f:
        json.dump(
            {
                "passed": True,
                "checks": {
                    "rhat": True,
                    "ess": True,
                    "divergences": False,
                    "bfmi": True,
                },
                "divergences": 1,
                "max_rhat": 1.001,
                "min_ess": 1000.0,
                "bfmi_per_chain": [0.8, 0.9],
            },
            f,
        )
    rejected = generate_is_calibration(
        spec,
        config="dev",
        output_dir=output_dir,
        prepared=built.prepared,
        med=med,
        sweep=sweep,
        sensitivity_summary={
            "already_null_at_zero": False,
            "robust_over_full_sweep": False,
            "tipping_delta": 0.5,
        },
        data_path=data_path,
    )
    assert rejected is not None
    assert rejected.iloc[0]["status"] == "not_available"
    assert "failed its convergence gate" in rejected.iloc[0]["reason"]


def test_decompose_follows_fitted_confounder_set(tmp_path):
    """The core issue #85 guarantee: ``decompose`` adjusts for exactly the
    confounders carried on ``MediationData``. Fit with a single, *non-default*
    confounder (R only) and supply a posterior that contains only the R
    coefficients — under the old hardcoded ``{E, R}`` this would ``KeyError`` on
    the missing E coefficients / ``conf_logit['E']``."""
    prep = _prepare(tmp_path)
    _, med = build_mediation_model(prep, confounder_symbols=("R",))
    assert med.confounder_symbols == ("R",)
    assert set(med.conf_logit) == {"R"}
    names = _OUTCOME_DRAWS + ["b_R"] + _BB_MEDIATOR_DRAWS + ["a_R", "kappa_M"]
    df = decompose(_fake_trace(names, positive=["kappa_M"]), med)
    assert set(df["quantity"]) == _QUANTITIES


# --- Two-mediator per-leg sensitivity + IS calibration (#335) ---------------

_TWO_MEDIATOR_DRAWS = [
    "b0",
    "b_G",
    "b_L",
    "b_E",
    "b_GL",
    "b_GE",
    "b_W",
    "b_A",
    "b_R",
    "aL0",
    "aL_G",
    "aL_L",
    "aL_A",
    "aL_R",
    "kappa_L",
    "aE0",
    "aE_G",
    "aE_E",
    "aE_A",
    "aE_R",
    "kappa_E",
]


def _prepare_two_mediator(tmp_path, n_children: int = 30):
    p = _write_synthetic(tmp_path, n_children=n_children)
    prep = load_and_prepare(path=p, phase_mode="itt", covariates=("attend",))
    built, med = build_two_mediator_model(
        prep,
        outcome_symbol="W",
        mediator_symbols=("L", "E"),
        confounder_symbols=("R",),
    )
    return built.prepared, med


def _two_mediator_trace(seed: int = 17):
    values = {name: 0.0 for name in _TWO_MEDIATOR_DRAWS if not name.startswith("kappa")}
    values.update({"aL_G": 1.5, "aE_G": 1.0, "b_L": 2.5, "b_E": 1.5})
    return _fake_trace(
        _TWO_MEDIATOR_DRAWS,
        positive=("kappa_L", "kappa_E"),
        values=values,
        seed=seed,
    )


def test_decompose_two_mediator_per_leg_shift_attenuates_target(tmp_path):
    """A shift on the L outcome leg must attenuate NIE_L and the joint NIE."""
    _, med = _prepare_two_mediator(tmp_path)
    trace = _two_mediator_trace()
    base = decompose_two_mediator(trace, med).set_index("quantity")
    shifted = decompose_two_mediator(
        trace,
        med,
        b_m_shifts={"L": 2.0},
    ).set_index("quantity")
    assert abs(shifted.loc["NIE_L", "prob_median"]) < abs(base.loc["NIE_L", "prob_median"])
    assert abs(shifted.loc["NIE_joint", "prob_median"]) < abs(base.loc["NIE_joint", "prob_median"])


def test_sensitivity_sweep_two_mediator_reports_each_leg_and_joint(tmp_path):
    """Each one-dimensional sweep carries its path NIE and NIE_joint robustness."""
    _, med = _prepare_two_mediator(tmp_path)
    sweep, summary = sensitivity_sweep_two_mediator(
        _two_mediator_trace(),
        med,
        n_deltas=6,
    )
    assert set(sweep["mediator"]) == {"L", "E"}
    assert (sweep.groupby("mediator")["delta"].first() == 0.0).all()
    assert {
        "nie_median",
        "nie_lo",
        "nie_hi",
        "nie_joint_median",
        "nie_joint_lo",
        "nie_joint_hi",
        "delta_frac_of_effective_slope",
    } <= set(sweep.columns)
    assert set(summary["mediator"]) == {"L", "E"}
    assert {
        "tipping_delta",
        "already_null_at_zero",
        "robust_over_full_sweep",
        "joint_tipping_delta",
        "joint_already_null_at_zero",
        "joint_robust_over_full_sweep",
    } <= set(summary.columns)


def test_two_mediator_sweep_generalises_to_blending_and_chain(tmp_path):
    """MED-066 and chained MED-075 use B-labelled variables, not the E defaults."""
    p = _write_synthetic(tmp_path, n_children=30)
    prep = load_and_prepare(path=p, phase_mode="itt")
    names = [
        "b0",
        "b_G",
        "b_L",
        "b_B",
        "b_GL",
        "b_GB",
        "b_W",
        "b_A",
        "b_R",
        "aL0",
        "aL_G",
        "aL_L",
        "aL_A",
        "aL_R",
        "kappa_L",
        "aB0",
        "aB_G",
        "aB_B",
        "aB_A",
        "aB_R",
        "kappa_B",
    ]
    for chain in (False, True):
        _, med = build_two_mediator_model(
            prep,
            outcome_symbol="W",
            mediator_symbols=("L", "B"),
            confounder_symbols=("R",),
            chain=chain,
        )
        chain_names = [*names]
        if chain:
            chain_names.append("aB_L")
        values = {name: 0.0 for name in chain_names if not name.startswith("kappa")}
        values.update({"aL_G": 1.2, "aB_G": 0.8, "b_L": 2.0, "b_B": 1.0})
        trace = _fake_trace(
            chain_names,
            positive=("kappa_L", "kappa_B"),
            values=values,
            seed=23,
        )
        sweep, summary = sensitivity_sweep_two_mediator(
            trace,
            med,
            n_deltas=3,
            order=("L", "B"),
        )
        assert set(sweep["mediator"]) == {"L", "B"}
        assert set(summary["quantity"]) == {"NIE_L", "NIE_B"}


def test_session_calibration_returns_one_computed_row_per_leg(tmp_path):
    """The named IS benchmark is treated-arm only and produces both leg readouts."""
    prepared, med = _prepare_two_mediator(tmp_path, n_children=40)
    _, summary = sensitivity_sweep_two_mediator(
        _two_mediator_trace(seed=19),
        med,
        n_deltas=5,
    )
    calibration = calibrate_session_confounding(
        prepared,
        med,
        summary,
        n_bootstrap=80,
        seed=4,
    )
    assert set(calibration["mediator"]) == {"L", "E"}
    assert (calibration["n_treated"] >= 8).all()
    assert {
        "delta_is",
        "delta_is_lo",
        "delta_is_hi",
        "tipping_delta",
        "mediator_is_slope",
        "outcome_is_slope",
        "is_band_reaches_tipping",
        "conclusion",
    } <= set(calibration.columns)
    assert calibration["conclusion"].str.contains("NIE_").all()


# --- MED-092: period-stacked g-formula on the gain-factor scaffold (#229) ----

_PS_SCALARS = [
    "a0",
    "a_trt",
    "a_L",
    "a_A",
    "a_E",
    "a_R",
    "kappa_M",
    "b0",
    "b_trt",
    "b_M",
    "b_trtM",
    "b_W",
    "b_A",
    "b_E",
    "b_R",
    "kappa_Y",
]


def _prepare_stacked(tmp_path, n_children: int = 15):
    p = _write_synthetic(tmp_path, n_children=n_children)
    return load_and_prepare(path=p, phase_mode="all")


def _fake_trace_stacked(med, *, chains: int = 2, draws: int = 20, seed: int = 0, values=None):
    """A synthetic posterior for :func:`decompose_period_stacked`: the scalar
    coefficients plus the vector parameters the stacked design adds (per-phase
    intercepts and the per-leg child random-intercept deterministics)."""
    rng = np.random.default_rng(seed)
    values = values or {}
    data = {}
    for name in _PS_SCALARS:
        if name in values:
            arr = float(values[name]) + rng.normal(0.0, 1e-3, size=(chains, draws))
        elif name.startswith("kappa"):
            arr = np.abs(rng.normal(0.0, 0.2, size=(chains, draws))) + 5.0
        else:
            arr = rng.normal(0.0, 0.2, size=(chains, draws))
        data[name] = (("chain", "draw"), arr)
    for name, dim, size in (
        ("a_phase", "phase", med.n_phases),
        ("b_phase", "phase", med.n_phases),
        ("u_child_M", "child", med.n_children),
        ("u_child_Y", "child", med.n_children),
    ):
        data[name] = (
            ("chain", "draw", dim),
            rng.normal(0.0, 0.1, size=(chains, draws, size)),
        )
    return SimpleNamespace(posterior=xr.Dataset(data))


def test_period_stacked_factory_builds(tmp_path):
    """MED-092: both legs get the gain-factor machinery (phase intercepts,
    per-leg child random intercepts) and the exposure is the on-intervention
    indicator, not the randomised group."""
    prep = _prepare_stacked(tmp_path)
    built, med = build_period_stacked_mediation_model(prep, confounder_symbols=("E", "R"))
    names = {v.name for v in built.model.free_RVs}
    assert {
        "a_trt",
        "a_L",
        "kappa_M",
        "sigma_child_M",
        "b_trt",
        "b_M",
        "b_trtM",
        "b_W",
        "kappa_Y",
        "sigma_child_Y",
        "a_phase",
        "b_phase",
    }.issubset(names)
    det = {v.name for v in built.model.deterministics}
    assert {"u_child_M", "u_child_Y", "mu_M", "eta"}.issubset(det)
    # Stacked rows: several phases, and the exposure varies (waitlist period 1 off).
    assert med.n_phases > 1
    assert set(np.unique(med.trt)) == {0.0, 1.0}
    assert med.trt.shape == med.phase_idx.shape == med.child_idx.shape
    import pymc as pm

    with built.model:
        pp = pm.sample_prior_predictive(draws=5, random_seed=1)
    assert pp.prior_predictive["y_post"].shape[-1] == built.prepared.n_obs


def test_period_stacked_factory_requires_all_phase_mode(tmp_path):
    p = _write_synthetic(tmp_path, n_children=15)
    prep_itt = load_and_prepare(path=p, phase_mode="itt")
    import pytest

    with pytest.raises(ValueError, match="phase_mode='all'"):
        build_period_stacked_mediation_model(prep_itt)


def test_period_stacked_factory_rejects_ungraded_denominator(tmp_path):
    """Graded-only contract: an outcome with a unit denominator would make the
    g-formula's "words" scale a risk difference while off_floor stays False, so
    the factory must fail fast (reviewer #333)."""
    import dataclasses

    import pytest

    prep = _prepare_stacked(tmp_path)
    # Nonword N has n_trials = 6; force it to 1 to trip the guard without needing
    # a floored measure with a real unit denominator.
    prep_bad = dataclasses.replace(prep, n_trials={**prep.n_trials, "W": 1})
    with pytest.raises(ValueError, match="graded-only"):
        build_period_stacked_mediation_model(prep_bad, confounder_symbols=("E", "R"))


def test_decompose_period_stacked_all_rows_and_p1_mask(tmp_path):
    """The stacked g-formula returns the standard quantity set, and the period-1
    row restriction (the LRP59-comparable readout) runs off the same posterior."""
    prep = _prepare_stacked(tmp_path)
    _, med = build_period_stacked_mediation_model(prep, confounder_symbols=("E", "R"))
    trace = _fake_trace_stacked(med)
    df = decompose_period_stacked(trace, med)
    assert set(df["quantity"]) == _QUANTITIES
    effects = df[df["quantity"].isin(["total", "NDE", "NIE"])]
    assert effects[["prob_mean", "words_mean"]].notna().all().all()
    df_p1 = decompose_period_stacked(trace, med, row_mask=med.phase_idx == 0)
    assert set(df_p1["quantity"]) == _QUANTITIES


def test_decompose_period_stacked_positive_exposure_effect(tmp_path):
    """A pinned-posterior sanity direction check: exposure raises the mediator
    (a_trt >> 0) and the mediator raises the outcome (b_M >> 0), everything else
    0 — so the NIE and total must come out positive."""
    prep = _prepare_stacked(tmp_path)
    _, med = build_period_stacked_mediation_model(prep, confounder_symbols=("E", "R"))
    vals = {n: 0.0 for n in _PS_SCALARS if not n.startswith("kappa")}
    vals.update({"a_trt": 2.0, "b_M": 2.0})
    trace = _fake_trace_stacked(med, values=vals, seed=5)
    df = decompose_period_stacked(trace, med).set_index("quantity")
    assert df.loc["NIE", "prob_mean"] > 0
    assert df.loc["total", "prob_mean"] > 0


def test_sensitivity_sweep_period_stacked(tmp_path):
    """The #230 sweep generalises to the stacked design via ``decompose_fn`` +
    ``interaction_name`` (its exposure x mediator coefficient is b_trtM)."""
    prep = _prepare_stacked(tmp_path)
    _, med = build_period_stacked_mediation_model(prep, confounder_symbols=("E", "R"))
    trace = _fake_trace_stacked(med, seed=2)
    sweep, summary = sensitivity_sweep(
        trace,
        med,
        n_deltas=4,
        decompose_fn=decompose_period_stacked,
        interaction_name="b_trtM",
    )
    assert sweep["delta"].iloc[0] == 0.0
    assert {"tipping_delta", "already_null_at_zero", "robust_over_full_sweep"} <= set(summary)


def test_integration_settings_are_recorded_for_every_mediation_entry_point():
    import inspect
    from language_reading_predictors.statistical_models.pipelines import mediation as pipeline
    from language_reading_predictors.statistical_models.mediation_integration import (
        NORMAL_INTEGRATION_ORDERS,
        NORMAL_INTEGRATION_TOLERANCE,
    )

    assert inspect.getsource(pipeline).count('"integration": _integration_record()') == 3
    record = pipeline._integration_record()
    assert record["count_mediators"] == "exact finite-support summation"
    assert record["normal_node_counts"] == list(NORMAL_INTEGRATION_ORDERS)
    assert record["normal_cell_tolerance"] == NORMAL_INTEGRATION_TOLERANCE
    assert "does not measure integration error" in record["posterior_mcse"]
