# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
# Statistical reporting text edited by a LLM-based AI tool (Codex/GPT-6).

"""Summarise cross-validation performance and predictor direction for a gain model.

Read the saved metrics, out-of-fold predictions, permutation importance and SHAP
direction tables. Score the stored predictions against each fold's training
mean. Refit only when removing period-related predictors or when a ranking CSV
supplies a different predictor set.

Pooled R-squared is the proportional reduction in squared prediction error
against each fold's training-mean prediction. It is not a causal measure of
explained variation. These scores use internal cross-validation; predictor or
hyperparameter choices made using the same data can affect their interpretation.

Write ``calibration.png`` and ``predictability_readout.json`` beside the fit and
print a Markdown readout. The original fitted model is not replaced.

Run::

    python scripts/predictability_readout.py lrp-rli-gbg-012 --top-n 6"""

from __future__ import annotations

import argparse
import json
from builtins import print as print_markdown
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rich import print
from sklearn.model_selection import GroupKFold, cross_val_predict

import language_reading_predictors.data_utils as data_utils
from language_reading_predictors import model_ids
from language_reading_predictors import figure_io
from language_reading_predictors import paths as _paths
from language_reading_predictors.data_variables import Variables as V
from language_reading_predictors.models.common import RunConfig
from language_reading_predictors.models.lgbm_log_pipeline import LGBMLogPipeline
from language_reading_predictors.models.lgbm_pipeline import LGBMPipeline
from language_reading_predictors.models.lgbm_signed_log_pipeline import LGBMSignedLogPipeline
from language_reading_predictors.models.registry import MODELS

_DEFAULT_MODELS = ["lrp-rli-gbg-012"]


def _display_path(path: Path) -> str:
    """Prefer repo-relative display, but support redirected output roots."""
    try:
        return str(path.relative_to(_paths.ROOT_DIR))
    except ValueError:
        return str(path)


def _read_json(path: Path) -> dict:
    if not path.exists():
        msg = (
            f"missing {path.name} at {path} — fit the model first "
            f"(e.g. `python scripts/fit_model.py {path.parent.name} "
            "--config reporting`)"
        )
        raise FileNotFoundError(msg)
    return json.loads(path.read_text())


def _pooled_metrics(
    y_true: np.ndarray,
    oof_pred: np.ndarray,
    train_means: np.ndarray,
) -> dict[str, float]:
    """Pooled out-of-fold RMSE and R² against the per-fold training mean.

    ``train_means`` holds, for each observation, the mean of the *training*
    target in the fold where that observation was held out — the same
    baseline ``base_pipeline.cross_validate`` uses, so the numbers line up
    with ``metrics.json``.
    """
    resid = y_true - oof_pred
    ss_res = float(np.sum(resid**2))
    ss_tot = float(np.sum((y_true - train_means) ** 2))
    return {
        "pooled_rmse": float(np.sqrt(np.mean(resid**2))),
        "pooled_r2": (1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
    }


def _score_predictor_sets(
    model_id: str, config: dict, full_predictors: list[str], saved_oof: pd.DataFrame
) -> tuple[dict, dict, dict | None, list[str]]:
    """Compare predictor sets on the saved fit's children, outcomes and folds."""
    target = config["target_var"]
    prohibited = {target, V.SUBJECT_ID, *V.GAINS, *V.NEXTS}.intersection(full_predictors)
    if prohibited:
        raise ValueError(f"Invalid predictors for {target}: {sorted(prohibited)}")
    frame, X, y, groups = data_utils.load_and_filter(
        target, full_predictors, config["outlier_threshold"]
    )
    if config.get("data_sha256") and config["data_sha256"] != frame.attrs.get("data_sha256"):
        raise ValueError("The source data have changed since this model was fitted.")
    y_true = y.to_numpy(dtype=float)
    if not (
        np.array_equal(saved_oof[V.SUBJECT_ID].astype(str), groups.astype(str))
        and np.array_equal(saved_oof["y_true"], y_true)
    ):
        raise ValueError("Saved out-of-fold predictions do not match the current child and outcome rows.")

    cv = GroupKFold(n_splits=int(config["cv_splits"]))
    splits = list(cv.split(X, y, groups))
    train_means = np.empty_like(y_true)
    for train, held_out in splits:
        train_means[held_out] = y_true[train].mean()
    mean_scores = _pooled_metrics(y_true, train_means, train_means)
    base_rmse = mean_scores["pooled_rmse"]
    baseline = {
        "n_observations": len(y),
        "target_sd": float(np.std(y_true, ddof=1)),
        "baseline_pooled_rmse": base_rmse,
        "baseline_pooled_r2": mean_scores["pooled_r2"],
    }

    def score(predictors: list[str]) -> dict:
        if predictors == config["predictor_vars"]:
            predictions = saved_oof["y_pred_oof"].to_numpy(dtype=float)
        else:
            registered = MODELS[model_id]
            pipeline_classes = {
                cls.__name__: cls for cls in (LGBMPipeline, LGBMLogPipeline, LGBMSignedLogPipeline)
            }
            pipeline_name = config.get("pipeline_cls", registered.pipeline_cls.__name__)
            if pipeline_name not in pipeline_classes:
                raise ValueError(f"Cannot reproduce saved pipeline {pipeline_name!r}.")
            pipeline_cls = pipeline_classes[pipeline_name]
            fit = replace(
                registered, target_var=target, predictor_vars=predictors,
                model_params=config["model_params"], random_seed=int(config["random_seed"]),
                cv_splits=int(config["cv_splits"]),
            )
            # Saved parameters already include any cap from the original run preset.
            pipe = pipeline_cls(fit, RunConfig(name="readout"))
            pipe.context.y = y
            pipe.configure_model()
            predictions = cross_val_predict(pipe.context.pipeline, X[predictors], y, cv=splits)
        pooled = _pooled_metrics(y_true, predictions, train_means)
        return {
            "n_predictors": len(predictors),
            **pooled,
            "baseline_pooled_rmse": base_rmse,
            "rmse_reduction_pct": (1.0 - pooled["pooled_rmse"] / base_rmse) * 100.0 if base_rmse else float("nan"),
        }

    dropped = [p for p in full_predictors if p in V.PERIOD_RELATED]
    baseline_predictors = [p for p in full_predictors if p not in dropped]
    reduced = score(baseline_predictors) if dropped and baseline_predictors else None
    return baseline, score(full_predictors), reduced, dropped


def _calibration_plot(target: str, out_dir: Path, oof: pd.DataFrame, pooled_r2: float | None) -> Path:
    """Predicted-vs-actual calibration scatter from ``oof_predictions.csv``."""
    y_true = oof["y_true"].to_numpy(dtype=float)
    y_pred = oof["y_pred_oof"].to_numpy(dtype=float)

    lo = float(min(y_true.min(), y_pred.min()))
    hi = float(max(y_true.max(), y_pred.max()))
    pad = 0.05 * (hi - lo if hi > lo else 1.0)
    lims = (lo - pad, hi + pad)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(lims, lims, color="black", linestyle="--", linewidth=1, label="y = x (perfect)")
    ax.scatter(y_pred, y_true, s=28, alpha=0.7, edgecolor="C0", facecolor="none")

    # A slope below one indicates that prediction differences are too large
    # relative to observed differences in this sample. It does not identify why.
    if np.ptp(y_pred) > 0:
        slope, intercept = np.polyfit(y_pred, y_true, 1)
        xs = np.array(lims)
        ax.plot(xs, slope * xs + intercept, color="C3", linewidth=1.5,
                label=f"observed~predicted fit (slope {slope:.2f})")

    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Held-out prediction")
    ax.set_ylabel("Observed outcome")
    title = f"Saved fit: predicted and observed {target}"
    if pooled_r2 is not None and not np.isnan(pooled_r2):
        title += f"\npooled out-of-fold R² = {pooled_r2:.3f}"
    ax.set_title(title)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    fig.tight_layout()

    path = out_dir / "calibration.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def _direction_table(out_dir: Path, top_n: int, members: list[str] | None = None) -> pd.DataFrame:
    """Top predictors by permutation importance, paired with SHAP direction.

    ``members`` (when given) restricts the table to that predictor set — used by the
    ``--from-ranking`` fallback so the table never describes predictors outside the set
    actually used.
    """
    perm = pd.read_csv(out_dir / "permutation_importance.csv")
    if members is not None:
        perm = perm[perm["feature"].isin(members)]
    perm = perm.dropna(subset=["importance_mean"]).sort_values("importance_mean", ascending=False).reset_index(drop=True)
    perm["rank"] = perm.index + 1

    diag_path = out_dir / "shap_direction_diagnostics.csv"
    if diag_path.exists():
        diag = pd.read_csv(diag_path)[
            ["feature", "feature_shap_spearman", "shape_flag"]
        ]
        merged = perm.merge(diag, on="feature", how="left")
    else:
        merged = perm.copy()
        merged["feature_shap_spearman"] = np.nan
        merged["shape_flag"] = "—"

    return merged.head(top_n)


def _direction_table_from_ranking(
    member_file: Path, members: list[str], top_n: int
) -> pd.DataFrame:
    """Direction table sourced from the ranking's per-member artefact.

    For ``--from-ranking`` the printed/JSON top-predictor table must describe the
    predictors actually used, not the committed fitted model's subset.
    ``predictor_ranking.csv`` carries per-member ``perm_imp_mean`` and a SHAP ``sign``
    and, in newer tables, the Spearman correlation. Returns the same columns as
    :func:`_direction_table`.
    """
    rk = pd.read_csv(member_file)
    rk = rk[rk["member"].isin(members)].copy()
    rk = rk.dropna(subset=["perm_imp_mean"]).sort_values("perm_imp_mean", ascending=False).reset_index(drop=True)
    out = pd.DataFrame(
        {
            "feature": rk["member"],
            "importance_mean": rk["perm_imp_mean"],
            "feature_shap_spearman": rk.get("feature_shap_spearman", np.nan),
            "shape_flag": rk["sign"].fillna("undefined") if "sign" in rk.columns else "undefined",
        }
    )
    out["rank"] = out.index + 1
    return out.head(top_n)


_FLAG_DIRECTION = {
    "strong_+": "strong positive rank correlation",
    "strong_-": "strong negative rank correlation",
    "moderate_+": "moderate positive rank correlation",
    "moderate_-": "moderate negative rank correlation",
    "weak": "weak rank correlation",
    "undefined": "direction unavailable",
    # Archived diagnostic and ranking tables.
    "monotonic_+": "strong positive rank correlation",
    "monotonic_-": "strong negative rank correlation",
    "noisy_+": "moderate positive rank correlation",
    "noisy_-": "moderate negative rank correlation",
    "non_monotonic": "weak or undefined rank correlation",
    "+": "positive rank correlation",
    "-": "negative rank correlation",
    "0": "zero or unavailable rank correlation",
}


def _markdown_summary(
    model_id: str,
    metrics: dict,
    baseline: dict,
    full_skill: dict,
    base_skill: dict | None,
    dropped: list[str],
    directions: pd.DataFrame,
    direction_source: str = "committed_model",
) -> str:
    r2 = metrics.get("cv_pooled_r2")
    rmse = metrics.get("cv_pooled_rmse")
    base_rmse = baseline["baseline_pooled_rmse"]
    rmse_reduction = (
        (1.0 - rmse / base_rmse) * 100.0
        if rmse is not None and base_rmse
        else float("nan")
    )

    # Optional metrics may be absent from an older metrics.json — format each only
    # when present, so a missing key degrades to "n/a" rather than raising a
    # TypeError after the expensive baseline CV has already run.
    def _fmt(value: object, spec: str) -> str:
        return "n/a" if value is None else format(value, spec)

    r2_line = f"- **Skill vs predict-the-mean (pooled out-of-fold R²): {_fmt(r2, '.3f')}**"
    if r2 is not None:
        r2_line += (
            f" ({abs(r2) * 100:.0f}% {'less' if r2 >= 0 else 'more'} squared error than the training-mean prediction)"
        )

    cv_rmse_mean = metrics.get("cv_rmse_mean")
    cv_rmse_std = metrics.get("cv_rmse_std")
    cv_mae_mean = metrics.get("cv_mae_mean")
    cv_mae_std = metrics.get("cv_mae_std")

    lines = [
        "> [!NOTE]",
        "> Readout text drafted by a LLM-based AI tool (Codex/GPT-6).",
        "",
        f"### Predictive performance of the saved fit {model_id}",
        "",
        f"- n = {baseline['n_observations']}, target SD = {baseline['target_sd']:.2f}",
        r2_line,
        f"- Pooled OOF RMSE {_fmt(rmse, '.2f')} vs mean-baseline RMSE "
        f"{base_rmse:.2f} → {_fmt(rmse_reduction, '.0f')}% RMSE reduction",
        f"- Training-mean baseline pooled R² = "
        f"{baseline['baseline_pooled_r2']:.3f} (zero when the outcome varies)",
        f"- CV RMSE {_fmt(cv_rmse_mean, '.2f')} ± "
        f"{_fmt(cv_rmse_std, '.2f')}; CV MAE "
        f"{_fmt(cv_mae_mean, '.2f')} ± {_fmt(cv_mae_std, '.2f')}",
        "",
        "**Skill by predictor set**",
        "",
        "| predictor set | n predictors | pooled OOF R² | RMSE reduction vs mean |",
        "|---|---:|---:|---:|",
        "| Selected predictors "
        f"| {full_skill['n_predictors']} | {full_skill['pooled_r2']:.3f} "
        f"| {full_skill['rmse_reduction_pct']:.0f}% |",
    ]
    if base_skill is not None:
        lines.append(
            f"| **baseline-only (no `{'`, `'.join(dropped)}`)** "
            f"| {base_skill['n_predictors']} | **{base_skill['pooled_r2']:.3f}** "
            f"| {base_skill['rmse_reduction_pct']:.0f}% |"
        )
        lines.append(
            f"\nIncluding the period-related predictors changed pooled R² by "
            f"{(full_skill['pooled_r2'] - base_skill['pooled_r2']) * 100:+.0f} percentage points."
        )
    lines += [
        "",
        f"**Top predictors** (importance/direction source: {direction_source})",
        "",
        "| rank | predictor | perm. importance | SHAP–feature ρ | direction |",
        "|---:|---|---:|---:|---|",
    ]
    for r in directions.itertuples():
        rho = getattr(r, "feature_shap_spearman", float("nan"))
        rho_s = "—" if pd.isna(rho) else f"{rho:+.2f}"
        flag = getattr(r, "shape_flag", "—")
        direction = _FLAG_DIRECTION.get(flag, flag)
        lines.append(
            f"| {r.rank} | `{r.feature}` | {r.importance_mean:.3f} | "
            f"{rho_s} | {direction} |"
        )
    lines.append("")
    return "\n".join(lines)


def _truthy(s: pd.Series) -> pd.Series:
    """Coerce a possibly-string CSV column to bool.

    ``pd.read_csv`` can load a written boolean column as strings ("True"/"False"); a
    plain ``.astype(bool)`` then treats the non-empty "False" as ``True``. Map the
    common textual/numeric truthy spellings explicitly instead.
    """
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().isin({"true", "1", "1.0", "yes"})


def _predictors_from_ranking(
    path: str,
    *,
    mode: str = "cluster-reps",
    top_k: int | None = None,
    exclude_same_skill: bool = False,
) -> list[str]:
    """Derive a predictor list from a ranking CSV produced by ``scripts/rank_predictors.py``.

    This is the issue #116 consumer seam: instead of the committed ``predictor_vars``
    subset, feed the readout the ranking's cluster representatives (default) or its
    top-k members. ``exclude_same_skill`` drops predictors the ranking flags as a
    concurrent restatement of the outcome (``same_skill_of_outcome`` / the
    ``representative_excl_same_skill`` column), so a cluster's representative is never
    a restatement of the outcome.
    """
    df = pd.read_csv(path)
    cols = set(df.columns)
    if mode == "cluster-reps":
        if "representative" in cols:  # cluster_ranking.csv (primary artefact)
            repcol = (
                "representative_excl_same_skill"
                if exclude_same_skill and "representative_excl_same_skill" in cols
                else "representative"
            )
            representatives = df.dropna(subset=["cluster_rank", repcol]).sort_values("cluster_rank")[repcol]
            preds = (representatives.head(top_k) if top_k else representatives).tolist()
        elif {"member", "cluster_rank"} <= cols:  # predictor_ranking.csv
            d = df.dropna(subset=["perm_imp_mean"])
            if exclude_same_skill and "same_skill_of_outcome" in cols:
                d = d[~_truthy(d["same_skill_of_outcome"])]
            d = d.sort_values(["cluster_rank", "perm_imp_mean"], ascending=[True, False])
            reps = d.groupby("cluster_rank", sort=True).head(1)
            preds = (reps.head(top_k) if top_k else reps)["member"].tolist()
        else:
            raise SystemExit(f"{path}: unrecognised ranking columns for cluster-reps mode")
    elif mode == "top-k":
        if "member" not in cols:
            raise SystemExit(f"{path}: top-k mode needs a per-member ranking (predictor_ranking.csv)")
        d = df.dropna(subset=["perm_imp_mean"])
        if exclude_same_skill and "same_skill_of_outcome" in cols:
            d = d[~_truthy(d["same_skill_of_outcome"])]
        d = d.sort_values("perm_imp_mean", ascending=False)
        preds = (d.head(top_k) if top_k else d)["member"].tolist()
    else:
        raise SystemExit(f"unknown rank mode {mode!r}")
    if not preds:
        raise SystemExit(f"{path}: ranking yielded no predictors (mode={mode})")
    return preds


def _readout(
    model_id: str,
    top_n: int,
    *,
    ranking_path: str | None = None,
    rank_mode: str = "cluster-reps",
    rank_top_k: int | None = None,
    rank_exclude_same_skill: bool = False,
) -> str:
    out_dir = _paths.gb_models_dir() / model_id
    if not out_dir.exists():
        msg = (
            f"no output for {model_id!r} at {out_dir} — fit it first: "
            f"`python scripts/fit_model.py {model_id} --config reporting`"
        )
        raise FileNotFoundError(msg)

    metrics = _read_json(out_dir / "metrics.json")
    config = _read_json(out_dir / "config.json")
    saved_oof = pd.read_csv(out_dir / "oof_predictions.csv", converters={"y_true": float, "y_pred_oof": float})

    if ranking_path is not None:
        # issue #116 seam: take the predictor list from the ranking artefact rather
        # than the committed ``predictor_vars`` subset. The model's hyperparameters,
        # target, seed and CV splits still come from ``config.json``.
        full_predictors = _predictors_from_ranking(
            ranking_path, mode=rank_mode, top_k=rank_top_k,
            exclude_same_skill=rank_exclude_same_skill,
        )
        print(
            f"[cyan]Predictors from ranking[/cyan] {ranking_path} "
            f"(mode={rank_mode}, top_k={rank_top_k}, "
            f"exclude_same_skill={rank_exclude_same_skill}): {full_predictors}"
        )
    else:
        full_predictors = config["predictor_vars"]
    baseline, full_skill, base_skill, dropped = _score_predictor_sets(
        model_id, config, full_predictors, saved_oof
    )
    calib_path = _calibration_plot(config["target_var"], out_dir, saved_oof, metrics.get("cv_pooled_r2"))
    if ranking_path is not None:
        # Source the direction table from the ranking so it describes the predictors
        # actually used, not the committed fitted model's subset. predictor_ranking.csv
        # (the per-member detail) sits beside whichever ranking CSV was passed.
        rp = Path(ranking_path)
        member_file = (
            rp if rp.name == "predictor_ranking.csv"
            else rp.parent / "predictor_ranking.csv"
        )
        if member_file.exists():
            directions = _direction_table_from_ranking(member_file, full_predictors, top_n)
            direction_source = f"ranking:{member_file.name}"
        else:
            directions = _direction_table(out_dir, top_n, members=full_predictors)
            direction_source = (
                "committed_model (per-member ranking not found; filtered to predictors used)"
            )
    else:
        directions = _direction_table(out_dir, top_n)
        direction_source = "committed_model"
    md = _markdown_summary(
        model_id, metrics, baseline, full_skill, base_skill, dropped, directions,
        direction_source,
    )

    summary = {
        "model_id": model_id,
        "n_observations": baseline["n_observations"],
        "target_sd": baseline["target_sd"],
        "cv_pooled_r2": metrics.get("cv_pooled_r2"),
        "cv_pooled_rmse": metrics.get("cv_pooled_rmse"),
        "cv_rmse_mean": metrics.get("cv_rmse_mean"),
        "cv_rmse_std": metrics.get("cv_rmse_std"),
        "cv_mae_mean": metrics.get("cv_mae_mean"),
        "cv_mae_std": metrics.get("cv_mae_std"),
        "baseline_pooled_rmse": baseline["baseline_pooled_rmse"],
        "baseline_pooled_r2": baseline["baseline_pooled_r2"],
        "predictor_source": str(ranking_path) if ranking_path else "config.predictor_vars",
        "direction_source": direction_source,
        "predictors_used": full_predictors,
        "full_set_skill": full_skill,
        "baseline_only_skill": base_skill,
        "dropped_period_related": dropped,
        "top_predictors": directions[
            ["rank", "feature", "importance_mean", "feature_shap_spearman", "shape_flag"]
        ].to_dict(orient="records"),
    }
    # A missing correlation or score must be valid JSON for downstream tools.
    pd.Series(summary, dtype=object).to_json(
        out_dir / "predictability_readout.json", orient="index", indent=2, double_precision=15
    )
    print(f"[green]Wrote[/green] {_display_path(calib_path)}")
    print(
        f"[green]Wrote[/green] "
        f"{_display_path(out_dir / 'predictability_readout.json')}"
    )
    return md


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predictability readout from a fitted gain model's CV artifacts."
    )
    parser.add_argument(
        "models",
        nargs="*",
        default=_DEFAULT_MODELS,
        help=f"Model ids. Default: {_DEFAULT_MODELS}.",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=6,
        help="Number of top predictors to show in the direction table. Default: 6.",
    )
    parser.add_argument(
        "--from-ranking",
        type=str,
        default=None,
        help="Path to a ranking CSV (cluster_ranking.csv or predictor_ranking.csv from "
        "scripts/rank_predictors.py). If set, the predictor list is taken from the ranking "
        "instead of config.json's committed subset (issue #116 seam). Single model only.",
    )
    parser.add_argument(
        "--rank-mode",
        choices=["cluster-reps", "top-k"],
        default="cluster-reps",
        help="How to derive predictors from --from-ranking. Default: cluster representatives.",
    )
    parser.add_argument(
        "--rank-top-k",
        type=int,
        default=None,
        help="Keep only the top-k clusters (cluster-reps) or members (top-k). Default: all.",
    )
    parser.add_argument(
        "--rank-exclude-same-skill",
        action="store_true",
        help="Drop predictors the ranking flags as same_skill_of_outcome.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help=(
            "Override the output root to read/write (highest precedence, above "
            "DSE_LRP_OUTPUT_DIR). Default: repo-local output/."
        ),
    )
    args = parser.parse_args()
    _paths.set_output_root(args.output_dir)
    print(f"[bold]Output root:[/bold] {_paths.describe_output_root()}")
    figure_io.use_house_fonts()

    # Resolve legacy/canonical CLI ids forward to the canonical registry key.
    models = [model_ids.resolve_to_canonical(m.strip().lower()) for m in args.models]

    for model_id in models:
        if model_id not in MODELS:
            print(f"[bold red]Unknown model: {model_id}[/bold red]")
            raise SystemExit(1)

    if args.from_ranking is not None and len(models) != 1:
        print("[bold red]--from-ranking applies to a single model id.[/bold red]")
        raise SystemExit(1)

    blocks = [
        _readout(
            model_id,
            args.top_n,
            ranking_path=args.from_ranking,
            rank_mode=args.rank_mode,
            rank_top_k=args.rank_top_k,
            rank_exclude_same_skill=args.rank_exclude_same_skill,
        )
        for model_id in models
    ]
    print_markdown("\n" + "\n\n".join(blocks))


if __name__ == "__main__":
    main()
