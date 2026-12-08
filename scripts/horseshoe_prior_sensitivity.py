# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Horseshoe global-shrinkage prior sensitivity for the ranking cross-checks (#382).

Refit each ranking model at four alternatives to its registered prior. Vary
the global scale (tau0 = 0.05 or 0.2) or the slab scale (1 or 4) one at a time.
Use the same data for every cell and calculate the reference ranking from its
verified reporting trace. Compare the full predictor ranks, the top three
predictors and the probability that each coefficient exceeds the registered
threshold in absolute value. Kendall's tau-b accounts for ties. The top three
include every predictor tied at the cutoff. The primary fit and each usable cell must pass
the project's convergence checks.

Write the rankings and cell summaries under statistical_models/horseshoe_prior_sensitivity.
A reporting sweep also copies each model's summary beside its primary fit.

Usage::

    python scripts/horseshoe_prior_sensitivity.py                    # dev (fast)
    python scripts/horseshoe_prior_sensitivity.py --config reporting
    python scripts/horseshoe_prior_sensitivity.py --models lrp-rli-hs-001
"""

from __future__ import annotations

from language_reading_predictors.statistical_models.factories import horseshoe as _horseshoe_factory
from language_reading_predictors.statistical_models.summaries import horseshoe as _horseshoe_summary
from language_reading_predictors.statistical_models.convergence import convergence_gate_clean_passed
from language_reading_predictors.statistical_models.diagnostics import subfit_convergence
from language_reading_predictors.statistical_models.preprocessing import load_and_prepare, load_rlm_span_frame
from language_reading_predictors.statistical_models.registry import discover_models
from language_reading_predictors.statistical_models.run_metadata import (
    archived_data_path,
    require_matching_reconstruction,
    require_matching_trace,
)
from language_reading_predictors.statistical_models.sensitivity import sha256_file


import argparse
import json
from pathlib import Path

import arviz as az
import pandas as pd
import pymc as pm

import dse_research_utils.statistics.models.sampling as _sampling
from language_reading_predictors import paths as _paths


from language_reading_predictors.statistical_models.context import (
    spec_target_accept,
)
from language_reading_predictors.statistical_models.horseshoe import (
    HorseshoeRunPlan,
    resolve_horseshoe_run_plan,
)

DEFAULT_MODELS = tuple(model_id for model_id in discover_models() if model_id.split("-")[2] == "hs")
TAU0_GRID = (0.05, 0.2)
SLAB_GRID = (1.0, 4.0)


def _build(plan: HorseshoeRunPlan, prepared, tau0: float, slab_scale: float):
    """Use the primary factory and the same source rows for every prior."""
    if plan.port == "rlm":
        kwargs = plan.rlm_factory_kwargs(predictors=list(prepared.predictors))
        factory = _horseshoe_factory.build_rlm_horseshoe_model
    else:
        kwargs = plan.rli_factory_kwargs()
        factory = _horseshoe_factory.build_horseshoe_model
    kwargs.update(tau0=tau0, slab_scale=slab_scale)
    return factory(prepared, **kwargs)


def _reference(plan: HorseshoeRunPlan, directory: Path):
    config_path = directory / "config.json"
    metadata = json.loads(config_path.read_text(encoding="utf-8"))
    if metadata.get("model_id") != plan.model_id or metadata.get("config_name") != "reporting":
        raise ValueError(f"{directory} does not contain the expected reporting fit")
    diagnostics = json.loads((directory / "diagnostics_summary.json").read_text(encoding="utf-8"))
    if not convergence_gate_clean_passed(diagnostics):
        raise ValueError(f"{directory}: primary fit failed its convergence gate")
    data_path = archived_data_path(metadata)
    prepared = (
        load_rlm_span_frame(path=data_path, **plan.rlm_prepare_kwargs())
        if plan.port == "rlm"
        else load_and_prepare(path=data_path, **plan.rli_prepare_kwargs())
    )
    built = _build(plan, prepared, plan.tau0, plan.slab_scale)
    require_matching_reconstruction(metadata, plan, built)
    trace_path = directory / "trace.nc"
    binding = {
        "primary_config_sha256": sha256_file(config_path),
        "primary_trace_sha256": require_matching_trace(metadata, trace_path),
    }
    with az.from_netcdf(trace_path) as trace:
        ranking = _horseshoe_summary.horseshoe_ranking(trace, delta=plan.delta)
    return prepared, ranking, binding


def _ranking_agreement(reference: pd.DataFrame, cell: pd.DataFrame) -> dict[str, float]:
    """Compare probabilities for the same predictors, including ties at third place."""
    ref = _horseshoe_summary.rank_horseshoe_probabilities(reference).set_index("predictor")
    fit = _horseshoe_summary.rank_horseshoe_probabilities(cell).set_index("predictor")
    if set(ref.index) != set(fit.index):
        raise ValueError("Sensitivity fit and reference have different predictors")
    fit = fit.loc[ref.index]
    ref_p, fit_p = ref["p_abs_gt_delta"], fit["p_abs_gt_delta"]
    ref_top = set(ref.index[ref["rank"] <= 3])
    fit_top = set(fit.index[fit["rank"] <= 3])
    # Tau-b is undefined if either model gives every predictor the same score.
    tau = ref_p.corr(fit_p, method="kendall") if ref_p.nunique() > 1 and fit_p.nunique() > 1 else float("nan")
    return {
        "kendall_tau_vs_reference": float(tau),
        "top3_jaccard_vs_reference": len(ref_top & fit_top) / len(ref_top | fit_top),
        "max_abs_delta_p_vs_reference": float((fit_p - ref_p).abs().max()),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="dev")
    ap.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    ap.add_argument(
        "--target-accept",
        type=float,
        default=None,
        help=(
            "Override target_accept for every cell. The horseshoe funnel edge "
            "throws occasional single boundary divergences at the family's 0.99 "
            "(the zero-divergence gate then rejects an otherwise-perfect cell); "
            "0.999 clears them, as the registered hs-001 fit already documents."
        ),
    )
    args = ap.parse_args()

    sampling = _sampling.get_sampling_configuration(args.config, random_seed=20260701)
    out_root = Path(_paths.stat_dir())
    out_dir = out_root / "horseshoe_prior_sensitivity"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output: {out_dir}  config={args.config}")

    long_rows: list[dict] = []
    cell_rows: list[dict] = []
    for model_id in args.models:
        spec = discover_models()[model_id].SPEC
        plan = resolve_horseshoe_run_plan(spec)
        delta = plan.delta
        ref_tau0 = plan.tau0
        ref_slab = plan.slab_scale
        # Reference = the model's existing reporting fit, bound by hashes.
        ref_dir = out_root / "models" / f"{model_id}-reporting"
        if not ref_dir.is_dir():
            print(f"  {model_id}: no reporting fit in {ref_dir}")
            continue
        prepared, ref, binding = _reference(plan, ref_dir)
        # target_accept: CLI override > registered spec override (hs-001 needs
        # 0.999) > family default.
        target_accept = (
            float(args.target_accept) if args.target_accept is not None else spec_target_accept(spec) or 0.99
        )

        cells = [(t, ref_slab) for t in TAU0_GRID] + [(ref_tau0, s) for s in SLAB_GRID]
        for tau0, slab in cells:
            print(f"  fitting {model_id}  tau0={tau0} slab_scale={slab} ...")
            built = _build(plan, prepared, tau0, slab)
            with built.model:
                idata = pm.sample(
                    draws=sampling.draws,
                    tune=sampling.tune,
                    chains=sampling.chains,
                    target_accept=target_accept,
                    nuts_sampler="nutpie",
                    random_seed=20260701,
                    progressbar=False,
                )
            names = [rv.name for rv in built.model.free_RVs]
            gate = subfit_convergence(idata, label=f"{model_id} tau0={tau0} slab={slab}", var_names=names)
            ok = gate["converged"] is True
            # Preserve the separate bulk and tail ESS columns from earlier sweeps.
            ess = az.summary(idata, var_names=names, kind="diagnostics", round_to="none")
            stats = {
                "divergences": gate["n_divergences"],
                "max_r_hat": gate["max_rhat"],
                "min_ess_bulk": ess["ess_bulk"].min(),
                "min_ess_tail": ess["ess_tail"].min(),
                "min_bfmi": gate["min_bfmi"],
                "unassessable_parameters": gate["unassessable_parameters"],
            }
            ranking = _horseshoe_summary.horseshoe_ranking(idata, delta=delta)
            cell_rows.append(
                {
                    "model_id": model_id,
                    "outcome": spec.outcome_symbol,
                    "delta": delta,
                    "tau0": tau0,
                    "slab_scale": slab,
                    "reference_tau0": ref_tau0,
                    "reference_slab_scale": ref_slab,
                    "converged": ok,
                    **stats,
                    **_ranking_agreement(ref, ranking),
                    "sampling_draws": sampling.draws,
                    "sampling_tune": sampling.tune,
                    "sampling_chains": sampling.chains,
                    "sampling_target_accept": target_accept,
                    "config": args.config,
                    **binding,
                }
            )
            for _, r in ranking.iterrows():
                long_rows.append(
                    {
                        "model_id": model_id,
                        "tau0": tau0,
                        "slab_scale": slab,
                        "rank": int(r["rank"]),
                        "predictor": r["predictor"],
                        "p_abs_gt_delta": float(r["p_abs_gt_delta"]),
                        "beta_median": float(r["beta_median"]),
                        "converged": ok,
                    }
                )
            del idata

    if not cell_rows:
        print("No requested model has a reference reporting fit.")
        return 1
    cells_df = pd.DataFrame(cell_rows)
    long_df = pd.DataFrame(long_rows)
    cells_df.to_csv(out_dir / "horseshoe_prior_sensitivity.csv", index=False)
    long_df.to_csv(out_dir / "horseshoe_prior_sensitivity_rankings.csv", index=False)
    with open(out_dir / "manifest.json", "w") as fh:
        json.dump(
            {
                "config": args.config,
                "models": list(args.models),
                "tau0_grid": list(TAU0_GRID),
                "slab_grid": list(SLAB_GRID),
                "n_cells": len(cells_df),
            },
            fh,
            indent=2,
        )
    # Report-local copies beside each reference fit (reporting runs only —
    # a dev sweep must not sit beside a reporting fit looking authoritative).
    if args.config == "reporting":
        for model_id in cells_df["model_id"].unique():
            dst = out_root / "models" / f"{model_id}-reporting"
            if dst.is_dir():
                cells_df[cells_df["model_id"] == model_id].to_csv(dst / "horseshoe_prior_sensitivity.csv", index=False)
                print(f"Wrote report-local sensitivity: {dst}")
    print(cells_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
