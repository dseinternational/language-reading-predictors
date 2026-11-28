---
name: lrp-fit-statistical
description: Fit, check and render the Bayesian statistical models. Use the project methods and full refit runbook for interpretation, sensitivity evidence, resumption and publication.
---

> [!NOTE]
> Clarity and currency edits by a LLM-based AI tool (Codex/GPT-6).
>
> Fit, release and interpretation guidance consolidated by a LLM-based AI tool (Codex/GPT-6).

> Available-case modified ITT terminology updated by a LLM-based AI tool (Codex/GPT-5).
>
> Divergent-transition gate guidance, credible-interval standard, causal-term guidance, architecture, model/family counts and sweep figures corrected against `METHODS.md`, the registry and stored artefacts by a LLM-based AI tool (Claude Code/Opus 5).
>
> Substantially corrected by a LLM-based AI tool (Codex/GPT-5).

# Fit statistical models

Find the model in the [catalogue](../../../docs/models/README.md). Use the [methods](../../../METHODS.md) for interpretation and the [full refit runbook](../../../docs/runbooks/full-statistical-model-refit.md) for publication runs.

## Fit and render

From the repository root:

```bash
uv sync --locked
uv run python scripts/fit_statistical_model.py lrp-rli-itt-001 --config dev
uv run python scripts/fit_statistical_model.py lrp-rli-itt-001 --config reporting --render
uv run python scripts/fit_statistical_model.py all --config reporting --render
```

Use `--output-dir` or `DSE_LRP_OUTPUT_DIR` to select the output root; the command option takes precedence. Publication runs use a fresh root and a committed, clean checkout. Individual fits publish a completed staging directory, so a failed refit preserves the previous successful directory.

Sampling presets come from the locked shared library. `rep-lite` uses 4 chains × 4,000 draws and `reporting` uses 6 × 6,000. Both presets use `target_accept=0.95`. A command override takes precedence over the model default and then the preset. Verify the resolved settings in `config.json`.

`all --render` renders after the full sweep. For resumable batches, use `scripts/run_refit_sweep.py --help`. Resume checks require matching source, data, environment and sampling settings. The runbook explains how to render completed fits after an interruption.

## Check before interpreting

Each fit writes to `output/statistical_models/models/<model_id>-<config>/` unless redirected. Read `config.json`, `diagnostics_summary.json`, `release_decision.json`, the family result tables and the rendered report together.

A clean computational pass requires zero divergences, R-hat ≤ 1.01, bulk and tail effective sample size ≥ 400, and minimum per-chain BFMI ≥ 0.3. Use `statistical_models.sampling_quality.sampling_quality(...)` for unrounded diagnostics. Do not recreate the gate from rounded `az.summary()` output.

Investigate divergences before changing sampling settings. Apply the trace- and estimand-specific qualification policy in `METHODS.md`. Check input provenance, required artefacts, sensitivity refits and paired phoneme-blending fits before reporting. The runbook lists the evidence and final release checks.

## Interpret and report

Calculate natural-scale effects within each posterior draw. Report the named estimand's median, inner 50% and outer 89% equal-tailed credible intervals, tail probability and evidence label for the named direction or practical threshold. Use the catalogue for the family-specific scale and reference population. State prior dependence and missing-data restrictions. Follow the methods for causal interpretation of each contrast.

## Publish and record

Follow the runbook's upload procedure within the user's authorised scope. Verify the destination, current identity's write access and trace-inclusion choice. Public research reports are anonymously readable.

Record the configuration, source and data identities, convergence and release results, remaining failures, output location and any published URL in a dated note. Apply the AI-authorship label and run the repository's required checks before a commit or pull request.
