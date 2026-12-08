# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Compare concentration and dispersion-scale priors for graded ITT outcomes.

The Beta-Binomial variance multiplier is ``(n + kappa) / (1 + kappa)``. Being
within 10% of Binomial variance requires ``kappa >= 10*(n - 1) - 1``. A
``HalfNormal(50)`` prior on kappa assigns negligible probability near that limit
for large tests; it favours extra variation without imposing a strict floor.
The alternative ``1/sqrt(kappa) ~ HalfNormal(sigma)`` assigns appreciable
probability to large kappa values.

Refits W (79 items), R/E (170) and EI (80) under the concentration-scale reference
and two dispersion-scale widths. The reference is a comparison cell, not
necessarily the current registered prior. The floor-rule P headline is excluded
because its Bernoulli likelihood has no kappa.

Writes ``dispersion_prior_sensitivity.csv`` under
``output/statistical_models/dispersion_prior_sensitivity/``. This separate
analysis does not supply the standard treatment-prior release sweep.

Usage::

    uv run python scripts/dispersion_prior_sensitivity.py --config reporting
"""

from __future__ import annotations

from language_reading_predictors.statistical_models import predictive_checks as _predictive
from language_reading_predictors.statistical_models.summaries import itt as _itt_summary


import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pymc as pm
from rich.console import Console

import dse_research_utils.statistics.models.sampling as _sampling
from language_reading_predictors import paths as _paths

from language_reading_predictors.statistical_models import priors
from language_reading_predictors.statistical_models.diagnostics import subfit_convergence
from language_reading_predictors.statistical_models.registry import discover_models
from language_reading_predictors.statistical_models.itt import (
    build_itt_from_plan,
    prepare_itt_data,
    resolve_itt_run_plan,
)
from language_reading_predictors.statistical_models.measures import MEASURES
from language_reading_predictors.statistical_models.pipelines.itt import load_and_prepare

_console = Console()

OUTPUT_SUBDIR = "dispersion_prior_sensitivity"
FILENAME = "dispersion_prior_sensitivity.csv"

#: High-denominator graded outcomes, with the primary model for each comparison.
DISPERSION_SENSITIVITY_MODEL_IDS = {
    "W": "lrp-rli-itt-010",
    "R": "lrp-rli-itt-005",
    "E": "lrp-rli-itt-006",
    "EI": "lrp-rli-itt-029",
}

#: (family, sigma). Refit all cells under one sampling configuration.
DISPERSION_SENSITIVITY_CELLS = (
    ("halfnormal_concentration", 50.0),
    ("halfnormal_inverse_sqrt", 0.25),
    ("halfnormal_inverse_sqrt", 0.5),
)


def _registered_spec(symbol: str):
    return discover_models()[DISPERSION_SENSITIVITY_MODEL_IDS[symbol]].SPEC


def _registered_prior(plan):
    family = plan.kappa_prior_family
    default = priors.inv_sqrt_kappa_prior if family == "halfnormal_inverse_sqrt" else priors.kappa_prior
    return family, plan.kappa_sigma if plan.kappa_sigma is not None else default().sigma


def _variance_inflation(kappa: np.ndarray, n_trials: int) -> np.ndarray:
    """Beta-Binomial variance as a multiple of the Binomial variance."""
    return (n_trials + kappa) / (1.0 + kappa)


def _fit_cell(prepared, plan, adjustment, family, sigma, sampling, seed):
    cell_plan = replace(plan, kappa_prior_family=family, kappa_sigma=sigma)
    built = build_itt_from_plan(cell_plan, prepared, effective_adjustment=adjustment)
    with built.model:
        trace = pm.sample(
            draws=sampling.draws,
            tune=sampling.tune,
            chains=sampling.chains,
            cores=sampling.cores,
            target_accept=sampling.target_accept,
            random_seed=seed,
            nuts_sampler="nutpie",
            progressbar=False,
        )
        trace = pm.sample_posterior_predictive(
            trace,
            extend_inferencedata=True,
            random_seed=seed,
            progressbar=False,
        )
    return built, trace


def _row(plan, family, sigma, built, trace, ci_prob):
    symbol = plan.outcome_symbol
    n_trials = MEASURES[symbol].n_trials
    G = np.asarray(built.prepared.G, dtype=float)
    _tau, ame = _itt_summary._itt_ame_draws(trace, G=G, score_mean_link=plan.score_mean_link)
    kappa = np.asarray(trace.posterior["kappa"].values, dtype=float).ravel()
    inflation = _variance_inflation(kappa, n_trials)
    lo_q, hi_q = (1 - ci_prob) / 2, 1 - (1 - ci_prob) / 2
    gate = subfit_convergence(trace, label=f"{symbol} {family} {sigma}", var_names=[rv.name for rv in built.model.free_RVs])

    # The suite's own coverage statistic, so a cell is comparable with the
    # ``ppc_summary.csv`` the primary fits publish rather than a hand-rolled
    # variant that could differ in its interval convention.
    cov = _predictive.ppc_interval_coverage(trace, node="y_post")
    by_level = {int(round(float(r.level) * 100)): (int(r.n_inside), int(r.n_total)) for r in cov.itertuples()}
    inside50, total50 = by_level.get(50, (0, 0))
    inside90, total90 = by_level.get(90, (0, 0))

    return {
        "outcome": symbol,
        "primary_model_id": DISPERSION_SENSITIVITY_MODEL_IDS[symbol],
        "n_trials": n_trials,
        "n_obs": int(built.prepared.n_obs),
        "kappa_prior_family": family,
        "kappa_prior_sigma": sigma,
        "is_registered_prior": (family, sigma) == _registered_prior(plan),
        "ame_prob_median": float(np.median(ame)),
        "ame_prob_lo": float(np.quantile(ame, lo_q)),
        "ame_prob_hi": float(np.quantile(ame, hi_q)),
        "ame_items_median": float(np.median(ame) * n_trials),
        "prob_ame_pos": float(np.mean(ame > 0)),
        "kappa_median": float(np.median(kappa)),
        "kappa_lo": float(np.quantile(kappa, lo_q)),
        "kappa_hi": float(np.quantile(kappa, hi_q)),
        "variance_inflation_median": float(np.median(inflation)),
        "prob_within_10pct_of_binomial": float(np.mean(inflation <= 1.1)),
        "ppc_coverage_50": (inside50 / total50) if total50 else float("nan"),
        "ppc_coverage_90": (inside90 / total90) if total90 else float("nan"),
        "ppc_n_inside_90": inside90,
        "ppc_n_total_90": total90,
        "converged": gate["converged"] is True,
        "max_rhat": gate["max_rhat"],
        "min_ess": gate["min_ess"],
        "min_bfmi": gate["min_bfmi"],
        "n_divergences": gate["n_divergences"],
        "unassessable_parameters": gate["unassessable_parameters"],
        "ci_prob": ci_prob,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="dev", choices=["dev", "test", "rep-lite", "reporting"])
    parser.add_argument("--outcomes", nargs="*", default=list(DISPERSION_SENSITIVITY_MODEL_IDS))
    parser.add_argument("--ci-prob", type=float, default=0.89)
    parser.add_argument("--seed", type=int, default=20260822)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    if args.output_dir:
        _paths.set_output_root(args.output_dir)

    unknown = [o for o in args.outcomes if o not in DISPERSION_SENSITIVITY_MODEL_IDS]
    if unknown:
        raise SystemExit(
            f"unknown outcome(s): {', '.join(unknown)}; registered: {', '.join(DISPERSION_SENSITIVITY_MODEL_IDS)}"
        )

    sampling = _sampling.get_sampling_configuration(args.config, random_seed=args.seed)
    out_dir = Path(_paths.stat_models_dir()).parent / OUTPUT_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)
    _console.print(f"Output root: {_paths.describe_output_root()}")
    _console.print(f"Writing to: {out_dir}")

    rows: list[dict] = []
    for symbol in args.outcomes:
        spec = _registered_spec(symbol)
        plan = resolve_itt_run_plan(spec)
        prepared, adjustment = prepare_itt_data(plan, loader=load_and_prepare)
        for index, (family, sigma) in enumerate(DISPERSION_SENSITIVITY_CELLS):
            label = f"{symbol}: {family} sigma={sigma}"
            _console.print(f"  fitting {label} ...")
            built, trace = _fit_cell(prepared, plan, adjustment, family, sigma, sampling, args.seed + index)
            row = _row(plan, family, sigma, built, trace, args.ci_prob)
            rows.append(row)
            _console.print(
                f"    AME {row['ame_items_median']:+.2f} items "
                f"[{row['ame_prob_lo'] * row['n_trials']:+.2f}, "
                f"{row['ame_prob_hi'] * row['n_trials']:+.2f}], "
                f"kappa {row['kappa_median']:.1f}, "
                f"inflation {row['variance_inflation_median']:.2f}x, "
                f"PPC90 {row['ppc_coverage_90']:.2f}, "
                f"converged={row['converged']}"
            )

    frame = pd.DataFrame(rows)
    frame.to_csv(out_dir / FILENAME, index=False)
    (out_dir / "run_settings.json").write_text(
        json.dumps(
            {
                "config": args.config,
                "seed": args.seed,
                "ci_prob": args.ci_prob,
                "cells": [list(c) for c in DISPERSION_SENSITIVITY_CELLS],
                "model_ids": DISPERSION_SENSITIVITY_MODEL_IDS,
                "sampling": {
                    "draws": sampling.draws,
                    "tune": sampling.tune,
                    "chains": sampling.chains,
                    "target_accept": sampling.target_accept,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _console.print(f"\nWrote {len(frame)} cells to {out_dir / FILENAME}")


if __name__ == "__main__":
    main()
