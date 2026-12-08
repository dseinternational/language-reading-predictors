---
name: lrp-tune
description: Tune LightGBM hyperparameters with Optuna for one model, a family or all models. Review and promote tuned parameters into the model registry.
---

> [!NOTE]
> Batch reuse guidance updated by a LLM-based AI tool (Codex/GPT-6).
>
> pnpm check commands updated by a LLM-based AI tool (Codex/GPT-6).
>
> Clarity and currency edits by a LLM-based AI tool (Codex/GPT-6).
>
> Trial-count and review guidance corrected by a LLM-based AI tool (Codex/GPT-6).

# Tune GB hyperparameters (Optuna)

Run `uv sync --locked` from the repository root. The registered gain and level models use `LGBMPipeline` with an untransformed target and the Huber objective.

## The reviewed policy (Huber, 2026-09-22)

Both scripts default to RMSE scoring, Huber loss, `--alpha-rule robust-mad`, seed 47 and each model's grouped fold count. The [methods](../../../METHODS.md#1-gradient-boosting-models) explain the threshold, early stopping and choice of `n_estimators`. The tuner records the threshold derivation as `alpha_derivation` in `best_params.json`.

The reviewed budget is 150 trials per model. The batch script uses 150 by default. The single-model script defaults to 50, so specify the budget explicitly:

```bash
uv run python scripts/tune_model.py lrp-rli-gbg-012 --n-trials 150
```

Record the reason for any policy change in a dated `notes/` entry.

## Single model or batch

The single-model command writes `best_params.json` to `output/tuning/<model_id>/`. The batch command runs one process per model in sequence and records enough information to resume. Each trial uses LightGBM `n_jobs=-1`, so concurrent tuning can compete for the same cores.

```bash
uv run python scripts/tune_models_batch.py --dry-run                    # list planned actions
uv run python scripts/tune_models_batch.py --family all                 # gain|level|core|exploratory|all
uv run python scripts/tune_models_batch.py --models lrp-rli-gbg-012 lrp-rli-gbl-012
uv run python scripts/tune_models_batch.py --force                      # re-tune models already complete
```

The batch skips a completed study when its validation method, model settings and trial budget match the request. A shorter study can qualify if it ran under the same time cap and allowed at least the requested number of trials. Use `--force` to replace a matching study. If any model fails, the batch records the failures and exits with a non-zero status.

## Outputs

- `output/tuning/<model_id>/best_params.json` records the tuned parameters and cross-validation metrics.
- `output/tuning/retune169_manifest.json` records each model's command, Git commit, elapsed time, status and headline metric. It is rewritten after each model.
- `output/tuning/_logs/<model_id>.log` records the model's tuning log.
- Build a review table (`output/tuning/review_*.csv`): old and new cross-validation RMSE and variation across folds, `n_estimators`, boundary/pathology flags, verdict.

## Review before promoting

Compare the old and new settings using the same grouped evaluation and record mean error, variation across folds and model complexity. Fold-to-fold variation is descriptive; it is not a confidence interval or a formal acceptance threshold. Hyperparameter selection on these folds makes the comparison internal to the tuning process.

Check whether the search reached the iteration limit or a parameter boundary. Explain any extreme setting before applying it. A model with very few trees may have little predictive signal; changing the search until it finds more trees does not establish better prediction.

## Promotion (manual)

Only after review: copy the tuned values (including `alpha`) into `_LGBM_HUBER_PARAMS` in each `models/lrp_rli_gbg_*.py` / `models/lrp_rli_gbl_*.py` module. **Preserve each module's existing key schema** (some carry `random_state`, some don't). Edit values only. Remove any stale `retune-pending`/borrowed prose. Guard retired borrowing with `tests/test_borrowed_params.py`.

## After promoting

Validate, then hand off to the GB reporting fit (see the `lrp-fit-gb` skill):

```bash
uv run pytest tests/test_models.py tests/test_borrowed_params.py
uv run python scripts/fit_model.py all --config dev        # smoke test
```

Record the policy, duration, verdicts and exceptions in a dated note. Follow the [pre-commit checks](../../../AGENTS.md#pre-commit-checks).
