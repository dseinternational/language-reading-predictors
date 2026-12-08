---
name: lrp-fit-gb
description: Fit, check and render LightGBM models for gains and levels. Use the project methods for predictive interpretation and the runbook for publication.
---

> [!NOTE]
> Fit completion guidance corrected by a LLM-based AI tool (Codex/GPT-6).
>
> Clarity and currency edits by a LLM-based AI tool (Codex/GPT-6).
>
> Fit checks and interpretation guidance consolidated by a LLM-based AI tool (Codex/GPT-6).
>
> Report-index step added by a LLM-based AI tool (Claude Code/Opus 5).

# Fit gradient-boosting models

Find gain and concurrent-level models in the [catalogue](../../../docs/models/README.md). Use [METHODS.md](../../../METHODS.md) to interpret their predictive associations.

## Fit and render

From the repository root:

```bash
uv sync --locked
uv run python scripts/fit_model.py lrp-rli-gbg-012 --config dev
uv run python scripts/fit_model.py lrp-rli-gbg-012 --config reporting --render
uv run python scripts/fit_model.py all --config reporting --render
```

`all` skips registered variants unless passed `--include-variants`. Development fits omit the extended ranking and SHAP-interaction analyses. Use `reporting` for the full outputs, and inspect the final failure count and process exit status.

Results go to `output/models/<model_id>/` by default. Use `--output-dir` or `DSE_LRP_OUTPUT_DIR` to change the root. The command option takes precedence. Check `fit_complete` in `metrics.json`. Read the source commit, data checksum and environment identity from `config.json`.

Use `scripts/run_refit_sweep.py --help` for resumable batches. Estimate duration from a comparable run on the same host and configuration.

After a sweep, run `uv run python scripts/build_gb_index.py` with the same output root. It builds `output/models/index.html` from stored artefacts and flags fits that lack a completion record or a clean source commit. The index links rendered reports with held-out R² and leading predictors.

## Read the outputs

Read `config.json`, `metrics.json`, `predictor_ranking.csv`, `cluster_ranking.csv` and the SHAP beeswarm together.

- `cv_pooled_r2` pools held-out predictions across the child-grouped folds used for tuning. Describe it as internal performance after tuning.
- Check the permutation design version and `permutation_schedule_support.csv` before interpreting saved rankings. Interpret importance conditional on each child's observed-wave schedule. The shuffles cannot move `time`.
- SHAP values show the direction of a predictor's contribution to the fitted prediction. Importance alone has no direction.
- The permutation, SHAP bar and SHAP scatter figures show the ten leading predictors; the CSV tables keep every predictor. Three extra waterfalls explain the observations nearest the 25th, 50th and 75th percentiles of the outcome (`shap_waterfall_observations.csv` names them).
- Same-skill predictors can restate a concurrent level outcome. Gain models include baseline scores, so negative baseline associations can reflect score limits or regression to the mean.

Read R², ranks and directions from the fit being reported. Describe importance in terms of prediction.

## Publish and record

The built-in `--upload` option publishes to the public research container and requires working credentials on the current host. A private archive uses a separate destination. Use the [publication runbook](../../../docs/runbooks/full-statistical-model-refit.md) for destination and provenance checks within the user's authorised scope. GB fits have no posterior trace to upload.

Record configuration, fitted and failed models, validation metrics, interpretation limits and output or publication location in a dated note. Label AI-authored prose and run the repository's required checks before a commit or pull request.
