# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Plain-language findings for the horseshoe family."""

from __future__ import annotations

from pathlib import Path
from collections.abc import Mapping
from language_reading_predictors.statistical_models.summaries.horseshoe import rank_horseshoe_probabilities
from language_reading_predictors.statistical_models.findings.common import (
    _KeyFindingsUnavailable,
    _kf_csv,
    _kf_float,
    _kf_pct,
    _kf_plain_label,
    _kf_sentence,
)


def _kf_build_horseshoe(output_dir: str | Path, config: Mapping) -> list[dict[str, str]]:
    """Regularised-horseshoe predictor-ranking sensitivity analysis."""
    df = _kf_csv(output_dir, "predictor_ranking.csv")
    if df is None:
        raise _KeyFindingsUnavailable("predictor_ranking.csv is not present")
    try:
        ranked = rank_horseshoe_probabilities(df)
    except ValueError as exc:
        raise _KeyFindingsUnavailable(str(exc)) from exc
    top = ranked.loc[ranked["rank"] == 1]
    row = top.iloc[0].to_dict()
    if len(top) > 1:
        labels = [_kf_plain_label(name) for name in top["predictor"]]
        headline = f"{', '.join(labels[:-1])} and {labels[-1]} tied for the highest rank."
        probability = "Each had a"
    else:
        label = _kf_plain_label(row["predictor"])
        direction = "positive" if _kf_float(row["beta_median"]) >= 0 else "negative"
        headline = (
            f"The top-ranked predictor was {label}, with a standardised "
            f"{direction} association of **{_kf_float(row['beta_median']):+.2f} "
            f"logit units** (89% highest-density interval "
            f"{_kf_float(row['beta_hdi_lo']):+.2f} to "
            f"{_kf_float(row['beta_hdi_hi']):+.2f})."
        )
        probability = "It had a"
    return [
        _kf_sentence(headline, "headline"),
        _kf_sentence(
            f"{probability} {_kf_pct(row['p_abs_gt_delta'])}% posterior probability of exceeding "
            "the model's worth-noticing coefficient threshold in absolute value.",
            "confidence",
        ),
        _kf_sentence(
            "The ranking is an adjusted predictive sensitivity check, not a list "
            "of causal drivers; closely ranked predictors should not be treated as "
            "meaningfully ordered.",
            "causal",
        ),
    ]
