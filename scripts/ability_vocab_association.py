# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
# Interval guidance updated by a LLM-based AI tool (Codex/GPT-6).

"""Summarise adjusted block-design associations across six vocabulary outcomes.

The ability-adjusted available-case modified ITT models fit ``gamma_blocks``
conditional on own baseline vocabulary, linear age and assigned arm. Block design
is an observed ability measure; adjustment does not remove confounding by latent
general ability. The coefficient describes an adjusted association, not a causal
effect or a tested improvement in held-out prediction.

This exploratory check retains the original interval conventions. The CSV
includes 50%, 90% and 95% intervals for logit coefficients. The plot shows
the 50% and 95% intervals. When ``eta`` is available, the CSV also gives a 90%
interval for the change in expected post-score after adding one SD of block
design to each fitted profile. Use the fitted reports and METHODS.md for
publication.

Usage::

    uv run python scripts/ability_vocab_association.py --config dev
"""

from __future__ import annotations

import argparse
import os

import arviz as az
import numpy as np
import pandas as pd
from dse_research_utils.statistics.intervals import eti_1d, eti_bands
from scipy.special import expit

from language_reading_predictors import figure_io, model_ids, paths
from language_reading_predictors.statistical_models.measures import MEASURES
from language_reading_predictors.statistical_models.registry import discover_models
from dse_research_utils.statistics.evidence import evidence_label, favoured_direction

# The ability-adjusted available-case modified ITT family (LRPITT17-24), restricted to the six vocabulary
# outcomes (LRPITT23/24 are the L/W reading companions -- add them with --models
# for prognostic context).
DEFAULT_MODELS = (
    "lrp-rli-itt-017",  # TR - taught receptive vocabulary (b1retau)
    "lrp-rli-itt-018",  # TE - taught expressive vocabulary (b1extau)
    "lrp-rli-itt-019",  # UR - not-taught receptive vocabulary (b1rent)
    "lrp-rli-itt-020",  # UE - not-taught expressive vocabulary (b1exnt)
    "lrp-rli-itt-021",  # R  - standardised receptive vocabulary (rowpvt)
    "lrp-rli-itt-022",  # E  - standardised expressive vocabulary (eowpvt)
)
ADJUSTER = "gamma_blocks"
MODELS = discover_models()


def summarise_gamma(g: np.ndarray, eta: np.ndarray | None, n_trials: int) -> dict[str, object]:
    """Summarise a standardised-covariate coefficient's adjusted association.

    ``g`` is the posterior draws ``(S,)`` of the coefficient on ``z(blocks)`` (per
    +1 SD block design, logit scale). ``eta`` is the per-observation linear
    predictor draws ``(n_obs, S)`` (or ``None`` to skip the items-scale AME).
    Returns the logit summary (median, 50/90/95% equal-tailed intervals, ``P>0``,
    round-odds evidence + favoured-direction labels) and, when ``eta`` is given, the
    items-scale average marginal effect of a +1 SD shift: since ``eta`` already
    carries ``g * z(blocks)``, a +1 SD shift adds ``g`` to the linear predictor, so
    the per-draw AME is ``mean_i[expit(eta_i + g) - expit(eta_i)] * n_trials`` (the
    same AME logic the available-case modified ITT/ROPE reporting uses for tau).
    """
    g = np.asarray(g, dtype=float).reshape(-1)
    prob_pos = float((g > 0).mean())
    fav = favoured_direction(prob_pos)
    out: dict[str, object] = {
        "n_trials": int(n_trials),
        "gamma_logit_median": float(np.median(g)),
        "prob_positive": prob_pos,
        "evidence_label": evidence_label(prob_pos),
        "favoured_direction": fav["favoured_direction"],
        "favoured_label": fav["favoured_direction_label"],
    }
    # The three coverages are eti_bands' default probs, keyed lo50/hi50/...
    out.update({f"gamma_logit_{k}": v for k, v in eti_bands(g).items()})
    if eta is not None:
        eta = np.asarray(eta, dtype=float)
        ame = (expit(eta + g[None, :]) - expit(eta)).mean(axis=0) * int(n_trials)  # (S,)
        out["items_ame_median"] = float(np.median(ame))
        out["items_ame_lo90"], out["items_ame_hi90"] = eti_1d(ame, eti_prob=0.90)
    return out


def read_model(model_id: str, config: str) -> dict[str, object]:
    """Extract the ``gamma_blocks`` adjusted-association summary for one model."""
    model_id = model_ids.parse_canonical(model_id).cli
    symbol = MODELS[model_id].SPEC.outcome_symbol
    measure = MEASURES[symbol]
    trace_path = paths.stat_models_dir() / f"{model_id}-{config}" / "trace.nc"
    with az.from_netcdf(trace_path) as trace:
        post = trace.posterior
        if ADJUSTER not in post:
            raise KeyError(
                f"{model_id}: {ADJUSTER!r} not in posterior -- is this an ability-adjusted (adjust_for=('blocks',)) model?"
            )
        g = post[ADJUSTER].stack(sample=("chain", "draw")).values  # (S,)
        eta = None
        if "eta" in post:
            eta = post["eta"].stack(sample=("chain", "draw")).transpose("obs_id", "sample").values  # (n_obs, S)
    return {
        "config": config,
        "model_id": model_id,
        "outcome": symbol,
        "label": getattr(measure, "label", symbol),
        **summarise_gamma(g, eta, int(measure.n_trials)),
    }


def _forest(df: pd.DataFrame, path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_io.use_house_fonts()

    y = np.arange(len(df))[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(df) + 1.5))
    med = df["gamma_logit_median"].to_numpy()
    ax.hlines(y, df["gamma_logit_lo95"], df["gamma_logit_hi95"], color="0.7", lw=1.5)
    ax.hlines(y, df["gamma_logit_lo50"], df["gamma_logit_hi50"], color="C0", lw=4)
    ax.plot(med, y, "o", color="C0", zorder=3)
    ax.axvline(0.0, ls="--", lw=1, color="grey")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r.outcome} — {r.label}" for r in df.itertuples()])
    ax.set_xlabel("gamma_blocks (logit, per +1 SD block design) — adjusted association")
    ax.set_title("Baseline non-verbal ability → vocabulary (adjusted for own baseline, age, arm)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    fig.savefig(os.path.splitext(path)[0] + ".svg")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Q4 read-out: baseline non-verbal ability -> vocabulary adjusted association (#186)."
    )
    ap.add_argument("--config", default="dev", help="Sampling config the models were fit at.")
    ap.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    ap.add_argument(
        "--out",
        default=None,
        help="CSV path (default: <output_root>/statistical_models/comparison/ability_vocab_association.csv).",
    )
    args = ap.parse_args()

    df = pd.DataFrame([read_model(m, args.config) for m in args.models])
    out = args.out or os.path.join(
        str(paths.stat_comparison_dir()),
        "ability_vocab_association.csv",
    )
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    df.to_csv(out, index=False)
    _forest(df, os.path.splitext(out)[0] + ".png")

    cols = [
        "outcome",
        "label",
        "gamma_logit_median",
        "gamma_logit_lo90",
        "gamma_logit_hi90",
        "prob_positive",
        "evidence_label",
    ]
    if "items_ame_median" in df.columns:
        cols += ["items_ame_median"]
    print(df[cols].to_string(index=False))
    print(f"\n[written] {out}")
    print(f"[written] {os.path.splitext(out)[0]}.png / .svg")


if __name__ == "__main__":
    main()
