# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Describe score floors, ceilings and movement in the randomised RLI window.

For each bounded-count outcome, report scale use, floor and ceiling fractions,
between-child spread and paired t1-to-t2 changes. Count and exclude observed
values outside the registered whole-count scale before computing these summaries.
A project heuristic labels observed score patterns as detection-limited or adequate. These labels
are screening summaries, not validated estimates of reliability, statistical
power or ability to detect a treatment effect. They cannot distinguish a true
null effect from measurement limitations or establish a mediator's suitability.

Write ``outcome_properties.csv`` and ``detectability_verdict.csv`` under
``output/measurement_audit/``. No posterior is sampled.

Run::

    python scripts/measurement_audit.py"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rich import print

from language_reading_predictors import paths as _paths
from language_reading_predictors.data_variables import Variables as V
from language_reading_predictors.statistical_models.measures import MEASURES
from language_reading_predictors.statistical_models.preprocessing import add_apt_derived_scores

# Timepoints in the long format (1 = baseline/screening, 2 = post phase-0, ...).
TIMEPOINTS: tuple[int, ...] = (1, 2, 3, 4)

# Candidate phonics-route mediators for the LRP62 composite (need pre + post in
# the randomised window). Reported first in the console summary.
ROUTE_SYMBOLS: tuple[str, ...] = ("L", "B", "P")

# --- Detectability rule (heuristic, documented) ----------------------------
# A measure is flagged "detection-limited" for the t1 -> t2 window if ANY hold:
#   * many scores sit at the floor or ceiling at t2;
#   * scores at t2 occupy only a tiny band of the scale; or
#   * the measure is heavily floored at baseline AND few children move at all.
CEILING_LIMIT = 0.40  # fraction at the test maximum
MIN_SCALE_USED = 0.25  # observed range as a fraction of the test maximum
FLOOR_LIMIT = 0.40  # fraction at zero
MIN_MOVERS = 0.40  # fraction of children with a non-zero t1 -> t2 change

def _output_dir() -> Path:
    return _paths.output_root() / "measurement_audit"


def _timepoint_stats(values: np.ndarray, n_trials: int) -> dict[str, float]:
    """Distribution + scale-use statistics for one measure at one timepoint."""
    vals = np.asarray(values, dtype=float)
    vals = vals[~np.isnan(vals)]
    n = int(vals.size)
    if n == 0:
        return {
            "n": 0,
            "obs_min": np.nan,
            "obs_max": np.nan,
            "mean": np.nan,
            "sd": np.nan,
            "floor_pct": np.nan,
            "ceiling_pct": np.nan,
            "frac_scale_used": np.nan,
            "sd_rel": np.nan,
        }
    obs_min = float(vals.min())
    obs_max = float(vals.max())
    sd = float(vals.std(ddof=1)) if n > 1 else float("nan")
    return {
        "n": n,
        "obs_min": obs_min,
        "obs_max": obs_max,
        "mean": float(vals.mean()),
        "sd": sd,
        "floor_pct": float((vals <= 0).mean()),
        "ceiling_pct": float((vals >= n_trials).mean()),
        "frac_scale_used": (obs_max - obs_min) / n_trials,
        "sd_rel": sd / n_trials,
    }


def _change_stats(df: pd.DataFrame, column: str, t_pre: int = 1, t_post: int = 2) -> dict[str, float]:
    """Per-child t_pre -> t_post movement for one measure."""
    pre = (
        df.loc[df[V.TIME] == t_pre, [V.SUBJECT_ID, column]]
        .rename(columns={column: "pre"})
    )
    post = (
        df.loc[df[V.TIME] == t_post, [V.SUBJECT_ID, column]]
        .rename(columns={column: "post"})
    )
    merged = pre.merge(post, on=V.SUBJECT_ID, how="inner", validate="one_to_one").dropna(subset=["pre", "post"])
    n_pairs = int(len(merged))
    if n_pairs == 0:
        return {
            "n_pairs": 0,
            "frac_nonzero_change": np.nan,
            "frac_improved": np.nan,
            "mean_change": np.nan,
        }
    delta = (merged["post"] - merged["pre"]).to_numpy(dtype=float)
    return {
        "n_pairs": n_pairs,
        "frac_nonzero_change": float((delta != 0).mean()),
        "frac_improved": float((delta > 0).mean()),
        "mean_change": float(delta.mean()),
    }


def _verdict(t1: dict[str, float], t2: dict[str, float], change: dict[str, float]) -> tuple[str, str]:
    """Apply the documented detectability rule; return (verdict, reason)."""
    if change["n_pairs"] == 0:
        return "unavailable", "no child has observed scores at both t1 and t2"

    reasons: list[str] = []
    ceiling_t2 = t2.get("ceiling_pct", np.nan)
    scale_t2 = t2.get("frac_scale_used", np.nan)
    floor_t1 = t1.get("floor_pct", np.nan)
    floor_t2 = t2.get("floor_pct", np.nan)
    movers = change.get("frac_nonzero_change", np.nan)

    if np.isfinite(ceiling_t2) and ceiling_t2 >= CEILING_LIMIT:
        reasons.append(f"ceiling at t2 ({ceiling_t2:.0%} at max)")
    if np.isfinite(scale_t2) and scale_t2 < MIN_SCALE_USED:
        reasons.append(f"narrow range at t2 ({scale_t2:.0%} of scale)")
    if np.isfinite(floor_t2) and floor_t2 >= FLOOR_LIMIT:
        reasons.append(f"floored at t2 ({floor_t2:.0%} at zero post-window)")
    if (
        np.isfinite(floor_t1)
        and np.isfinite(movers)
        and floor_t1 >= FLOOR_LIMIT
        and movers < MIN_MOVERS
    ):
        reasons.append(f"floored at t1 ({floor_t1:.0%} at zero) with few movers ({movers:.0%})")

    if reasons:
        return "detection-limited", "; ".join(reasons)
    if not np.isfinite([ceiling_t2, scale_t2, floor_t1, floor_t2, movers]).all():
        return "unavailable", "insufficient observed scores to assess range and movement"
    return "adequate", "none of the specified floor, ceiling, range or movement thresholds was met"


def build_audit(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (per-timepoint properties, per-measure verdicts)."""
    property_rows: list[dict[str, object]] = []
    verdict_rows: list[dict[str, object]] = []

    df = add_apt_derived_scores(df).copy()
    for symbol, measure in MEASURES.items():
        scores = df[measure.column]
        invalid = scores.notna() & (~scores.between(0, measure.n_trials) | (scores != scores.round()))
        df.loc[invalid, measure.column] = np.nan
        per_tp: dict[int, dict[str, float]] = {}
        for t in TIMEPOINTS:
            stats = _timepoint_stats(
                df.loc[df[V.TIME] == t, measure.column].to_numpy(), measure.n_trials
            )
            per_tp[t] = stats
            property_rows.append(
                {
                    "symbol": symbol,
                    "label": measure.label,
                    "column": measure.column,
                    "n_trials": measure.n_trials,
                    "n_trials_confirmed": measure.n_trials_confirmed,
                    "timepoint": t,
                    "n_invalid": int((invalid & (df[V.TIME] == t)).sum()),
                    **stats,
                }
            )

        change = _change_stats(df, measure.column, t_pre=1, t_post=2)
        verdict, reason = _verdict(per_tp[1], per_tp[2], change)
        verdict_rows.append(
            {
                "symbol": symbol,
                "label": measure.label,
                "n_trials": measure.n_trials,
                "n_trials_confirmed": measure.n_trials_confirmed,
                "floor_t1": per_tp[1]["floor_pct"],
                "ceiling_t1": per_tp[1]["ceiling_pct"],
                "frac_scale_used_t1": per_tp[1]["frac_scale_used"],
                "floor_t2": per_tp[2]["floor_pct"],
                "ceiling_t2": per_tp[2]["ceiling_pct"],
                "frac_scale_used_t2": per_tp[2]["frac_scale_used"],
                "n_pairs_t1t2": change["n_pairs"],
                "frac_nonzero_change": change["frac_nonzero_change"],
                "frac_improved": change["frac_improved"],
                "mean_change": change["mean_change"],
                "verdict": verdict,
                "reason": reason,
            }
        )

    return pd.DataFrame(property_rows), pd.DataFrame(verdict_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help=(
            "Override the output root for this run (highest precedence, above "
            "DSE_LRP_OUTPUT_DIR). Default: repo-local output/."
        ),
    )
    args = parser.parse_args()
    _paths.set_output_root(args.output_dir)
    print(f"[bold]Output root:[/bold] {_paths.describe_output_root()}")

    csv_path = _paths.DATA_DIR / "rli_data_long.csv"
    df = pd.read_csv(csv_path)

    properties, verdicts = build_audit(df)

    output_dir = _output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)
    properties_path = output_dir / "outcome_properties.csv"
    verdict_path = output_dir / "detectability_verdict.csv"
    properties.round(4).to_csv(properties_path, index=False)
    verdicts.round(4).to_csv(verdict_path, index=False)

    print(f"[bold]Measurement-sensitivity audit[/bold] (n={df[V.SUBJECT_ID].nunique()} children)")
    print(f"Wrote {properties_path}")
    print(f"Wrote {verdict_path}\n")

    summary = verdicts.set_index("symbol")[
        ["label", "floor_t1", "floor_t2", "ceiling_t2", "frac_scale_used_t2", "frac_nonzero_change", "verdict"]
    ]
    route = summary.loc[[s for s in ROUTE_SYMBOLS if s in summary.index]]
    print("[bold]Phonics-route candidates (LRP62 composite):[/bold]")
    print(route.to_string())
    print("\n[bold]All measures:[/bold]")
    print(summary.to_string())


if __name__ == "__main__":
    main()
