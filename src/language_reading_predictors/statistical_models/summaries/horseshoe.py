# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Horseshoe calculations and summaries."""

from __future__ import annotations
import arviz as az
import numpy as np
import pandas as pd
import xarray as xr


def rank_horseshoe_probabilities(table: pd.DataFrame) -> pd.DataFrame:
    """Give equal probabilities the same rank, ordered by name within ties."""
    if not {"predictor", "p_abs_gt_delta"}.issubset(table.columns):
        raise ValueError("The horseshoe ranking is missing its predictor or probability column")
    result = table.drop(columns="rank", errors="ignore").copy()
    if result.empty or result["predictor"].isna().any() or result["predictor"].duplicated().any():
        raise ValueError("A horseshoe ranking needs one row per named predictor")
    p = pd.to_numeric(result["p_abs_gt_delta"], errors="coerce")
    if p.isna().any() or not p.between(0, 1).all():
        raise ValueError("Each horseshoe ranking probability must be finite and between zero and one")
    result["p_abs_gt_delta"] = p
    result.insert(0, "rank", p.rank(ascending=False, method="min").astype(int))
    return result.sort_values(["rank", "predictor"], ignore_index=True)


def horseshoe_ranking(trace: xr.DataTree, *, delta: float = 0.1) -> pd.DataFrame:
    """Per-predictor ranking from a horseshoe fit (LRPHS, #116 Phase E).

    One row per predictor: ``p_abs_gt_delta`` = posterior ``P(|beta_k| > delta)``
    (the ranking key), the posterior median/mean/sd and 89% HDI (``beta_hdi_lo`` /
    ``beta_hdi_hi``, an actual highest-density interval via :func:`arviz.hdi`, not
    equal-tailed percentiles) of the standardised coefficient, its ``sign``, and
    ``lambda_mean`` (mean local shrinkage — small ⇒ shrunk toward zero). ``delta``
    is on the logit / per-SD scale (the minimally-interesting coefficient). Ranked
    by ``p_abs_gt_delta`` descending — the horseshoe analogue of the GB
    permutation-importance order.
    """
    if not np.isfinite(delta) or delta < 0:
        raise ValueError("The coefficient threshold must be finite and non-negative")
    posterior = trace.posterior
    beta = posterior["beta"]  # (chain, draw, predictor)
    predictors = [str(p) for p in beta.coords["predictor"].values]
    lam = posterior["hs_lambda"] if "hs_lambda" in posterior else None
    rows = []
    for i, name in enumerate(predictors):
        b = beta.isel(predictor=i).stack(sample=("chain", "draw")).values  # (S,)
        if not b.size or not np.isfinite(b).all():
            raise ValueError(f"{name}: horseshoe coefficient draws must be non-empty and finite")
        mean = float(np.mean(b))
        median = float(np.median(b))
        hdi = np.asarray(az.hdi(b, prob=0.89))  # 89% highest-density interval
        row = {
            "predictor": name,
            "p_abs_gt_delta": float(np.mean(np.abs(b) > delta)),
            "beta_median": median,
            "beta_mean": mean,
            "beta_sd": float(np.std(b)),
            "beta_hdi_lo": float(hdi[0]),
            "beta_hdi_hi": float(hdi[1]),
            # Direction from the median — the house lead statistic, and the same
            # statistic the key-findings box reads, so the CSV and the box cannot
            # disagree on a shrinkage posterior whose mean and median
            # straddle zero (2026-08-21 review, finding 10).
            "sign": "+" if median > 0 else ("-" if median < 0 else "0"),
        }
        if lam is not None:
            local_scale = lam.sel(predictor=name).values
            if not np.isfinite(local_scale).all():
                raise ValueError(f"{name}: horseshoe shrinkage draws must be finite")
            row["lambda_mean"] = float(local_scale.mean())
        rows.append(row)
    return rank_horseshoe_probabilities(pd.DataFrame(rows))
