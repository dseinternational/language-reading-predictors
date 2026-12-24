> [!NOTE]
> Command example and module guidance corrected by a LLM-based AI tool (Codex/GPT-6).
>
> Shared Quarto theme and font integration by a LLM-based AI tool (Codex/GPT-6).
>
> Node.js 26 requirements updated by a LLM-based AI tool (Codex/GPT-6).
>
> pnpm setup updated by a LLM-based AI tool (Codex/GPT-6).
>
> Statistical review corrections prepared by a LLM-based AI tool (Codex/GPT-6).

> [!NOTE]
> Contributor guidance reorganised by a LLM-based AI tool (Codex/GPT-6).
>
> Conciseness edits by a LLM-based AI tool (Codex/GPT-6).
>
> Substantially edited by a LLM-based AI tool (Codex/GPT-5).
>
> Divergent-transition qualification policy updated by a LLM-based AI tool (Codex/GPT-5).
>
> Phoneme-blending link-sensitivity policy updated by a LLM-based AI tool (Codex/GPT-5).
>
> Available-case modified ITT terminology updated by a LLM-based AI tool (Codex/GPT-5).
>
> conda-to-uv environment migration updated by a LLM-based AI tool (Claude Code/Opus 5).
>
> Mediation integration and gain-factor holdout wording updated by a LLM-based AI tool (Claude Code/Opus 5).
>
> Assessment-interval wording updated by a LLM-based AI tool (Claude Code/Opus 5).
>
> Font requirements updated by a LLM-based AI tool (Claude Code/Opus 5.5).
>
> Windows Numba workaround added by a LLM-based AI tool (Claude Code/Opus 5.5).
>
> Type checking moved to ty by a LLM-based AI tool (Claude Code/Opus 5.5).
>
> Helper-module and registry guidance updated by a LLM-based AI tool (Claude Code/Opus 5.6).

# Contributor instructions

Keep `AGENTS.md`, `CLAUDE.md` and `.github/copilot-instructions.md` identical. All paths in these instructions are relative to the repository root.

## Start here

- `README.md` covers environment setup, common commands and report prerequisites.
- `METHODS.md` governs estimands, causal interpretation, diagnostics and reporting. Read it and the model catalogue (`docs/models/README.md`) before changing a scientific specification or interpreting results.
- `docs/runbooks/full-statistical-model-refit.md` covers full publication runs, evidence checks, interrupted sweeps and upload. `notes/README.md` indexes dated evidence and standing decisions.

The study uses LightGBM to rank predictors of language and reading outcomes in children with Down syndrome, and Bayesian PyMC models to estimate treatment contrasts and adjusted associations. All results are preliminary.

## Working environment

Run `uv sync --locked` and prefix Python commands with `uv run`. The project installs in editable mode under `src/language_reading_predictors/`. `pyproject.toml` declares supported platforms, shared-library extras and the pinned Git source. Use the sibling path source there only when developing the shared library locally.

Runs default to `output/`. Select another root with `--output-dir` or `DSE_LRP_OUTPUT_DIR`, in that order. `paths.py` resolves the root. Fit commands print and record it in `config.json`. Preserve artefacts from ephemeral disks before teardown.

If Windows Numba reports `ran out of registers during register allocation`, set `NUMBA_CPU_NAME=sandybridge` before sampling and record it in the run note. Fit metadata omits this setting. Tested CPU targets are in `notes/20261001-full-rebuild-both-layers.md`.

## Architecture

### Data and notebooks

Change column names, types and categories in `data_variables.py` first. `Variables` defines names and groups, and `Categories` maps codes to labels. `data_utils.load_data()` applies the schema to `data/rli_data_long.csv`. RLI has four assessment waves per child (`subject_id`). Derived columns use `_GAIN` for changes and `_NEXT` for next-wave values. Keep each child's observations in one machine-learning cross-validation fold.

`stats_utils.py` handles standardisation, descriptive statistics and dependence measures. `plot_utils.py` saves figures to the chosen output root. The notebooks use Jupytext (`.ipynb` and `.py:percent`) and include historical Random Forest analyses. Use the current fit pipelines for new results.

### Gradient-boosting models (`models/`)

Gain and level models use the `lrp_rli_gbg_NNN.py` and `lrp_rli_gbl_NNN.py` naming patterns. Concrete `ModelDefinition` subclasses register by `model_id`. Import them through `models.registry`. Shared dataclasses live in `models/common.py`.

Use `Predictors.DEFAULT_GAIN` or `DEFAULT_LEVEL` as the starting predictor set. Each fit ranks its predictors together. `variant_of` marks companion models, which `fit_model.py all` includes only with `--include-variants`.

`EstimatorPipeline` owns the shared fit steps. Subclasses override `configure_model()` or `_wrap_estimator()`. `LGBMPipeline` is the default. Results go to `output/models/{model_id}/`. The `dev` preset skips extended diagnostics, SHAP interactions and clustered rankings. Reports use `docs/models/{model_id}/index.qmd`, falling back to the parent template for variants. Review `output/tuning/{model_id}/best_params.json` before manually promoting tuned parameters.

### Statistical models (`statistical_models/`)

Declare immutable typed `model_settings` on `SPEC = ModelSpec(...)` and keep `extra` empty. `from_legacy_extra` adapters support archived configurations. Set a model-specific `target_accept` on `ModelSpec`. The CLI override takes precedence, then the model default, then the shared-library preset.

Resolve each family's run plan before loading data or resetting output. Put settings-only constraints in `resolve_<family>_run_plan()` and share construction constraints where needed, as in `mechanism_design.py`. Use `settings_validation.py` to reject values such as `include_group="false"`. Use the same plan for primary fits, ITT/joint influence refits and mechanism exact-LOO refits. Save `resolved_run_plan` in `config.json` and write `model_recipe.md` with the question, rows, likelihood, terms and checks. Record both declared and active settings when the data remove a term.

`definitions.KINDS` lists the families and `definitions.MODEL_REGISTRY` supplies the registered RLI specifications. `registry.discover_models` finds every model module, including the Byrne `lrp-rlm-*` models. Derive family lookups from `family_registry.py`. Each model's `fit(config)` imports its owning pipeline directly. Mediation shares one pipeline module, with settings in `mediation_settings.py` and g-formula algorithms in `mediation.py`.

Keep model construction in `factories/` and orchestration in `pipelines/`. Use ITT as the reference. The tests in `tests/statistical_models/test_pipeline_boundaries.py` enforce these boundaries.

- Family factories depend on `factories/base.py`. Preserve package exports for compatibility.
- Run primary fits through `stages.run_primary_fit()` and `PrimaryFitPlan`. Declare power-scaling timing and hooks in the plan, including `psense_timing="after_trace"` and `after_trace_audit` where needed. Preserve family-specific order and record executed stages in `ctx.lifecycle_stages`.
- Sample secondary and sensitivity fits through `subfits.run_subfit()`. Its `SubfitResult` records convergence, sampling settings, fitted-data identity, trace and structured failure. Pipelines must delegate sampling to these shared entry points.
- Put posterior operations in `posteriors.py`, calculations in `summaries/` and findings prose in `findings/`. `key_findings.py` assembles the output. Preserve compatibility imports in `estimands.py` and `reporting.py`. `predictive_checks.py` handles prior pushforwards and predictive coverage.
- `convergence.py` owns the sampling gate. `release/` checks inputs, computation, artefacts and robustness in order before findings are generated. Use `release.evaluate_publication` to re-evaluate stored fits.

Record a `PriorDescriptor` for every free random variable at construction, with its constructor, role, rationale, panel and provenance. Use `to_pymc(role=..., rationale=...)` to override named-prior roles and `priors.declare` for inline priors. `priors.EXTERNAL_PRIORS` describes the shared HSGP variables. Missing descriptors stop the fit.

For every registered `outcome_symbol="B"`, follow the guessing-floor pairing or dated-exemption policy in `METHODS.md`. For `joint`, `joint_mechanism` and `historical_joint`, declare every child-level latent variable integrated by `new_child_predictive.py`. Follow the methods for new-child PSIS and grouped K-fold checks. Record K-fold refits as `cross_validation` subfits through `new_child_kfold.py`. Use `--reuse-trace` to re-score compatible saved folds.

### Fit artefacts and reports

Statistical fits write to `output/statistical_models/models/{model_id}-{config}/`. Preserve the prior, prior-predictive and log-prior groups in `trace.nc`. Compare persisted `reuse_contract` fields when checking compatibility and retain duplicated top-level fields for existing consumers. `run_metadata.py` records fit identity and reuse requirements.

Write pipeline tables through `artifacts.save_table` so `artifact_manifest.json` can reconcile writes and skips. Record secondary fits in `subfit_provenance.csv`. Use `scripts/regenerate_key_findings.py` and `scripts/regenerate_psense.py` to rebuild their outputs from saved fits.

Check `release_decision.json`, `diagnostics_summary.json` and the required companion and sensitivity evidence before reporting a result. Follow `METHODS.md` for the fitted population, direction, assumptions, median, inner 50% and outer 89% equal-tailed credible intervals and named tail probability. Read boosting importance with SHAP direction and held-out performance.

Use this order in statistical reports. `_header` → `_setup` → `_gate_badge` → `_key_findings` → collapsed `_reading_guide` → model prose → `_priors` → `_prior_predictive` → family results → collapsed `_technical` → `_footer`. Validate with `scripts/restructure_statistical_reports.py`. Copy the shared partials and theme beside each fitted report so includes resolve. Keep `theme: [theme/dse.scss, theme/project.scss]` and `html-math-method: mathml` in model report front matter. The Quarto book uses the same theme layers and freezes computational outputs.

## Conventions

- Start source files with `# SPDX-License-Identifier: AGPL-3.0-or-later`.
- Apply `figure_io.use_house_style()` for fit figures and redraws. Standalone scripts with their own layout use `figure_io.use_house_fonts()`. Use the shared installed-font fallback list so maths and symbols render on every host.
- Run `uv run ty check` for package-wide type checking. Ruff's `ANN` rules require annotated function signatures in the package. Keep temporary exemptions in the `[[tool.ty.overrides]]` list and the Ruff `ANN` per-file ignores in `pyproject.toml`, which `tests/test_type_coverage.py` checks. The shared VS Code settings run the same ty as the editor's language server.
- Write in British English and keep each Markdown paragraph on one source line. Prettier preserves prose wrapping.
- Write notes, issues and PRs for science readers who may be new to Bayesian statistics. Explain intervals in plain words, verify references, include available DOIs and record substantive decisions in dated notes.

## AI-authored content labelling

Label AI-drafted or substantially edited prose before the substantive text. Name the actual tool and model, and preserve existing labels. This applies to documentation, notes, PRs, issues, review comments, release notes and discussion posts.

For Markdown, use a GitHub alert:

```markdown
> [!NOTE]
> Drafted by a LLM-based AI tool (<tool>/<model>).
```

For Quarto, use a callout:

```markdown
::: {.callout-note}
Drafted by a LLM-based AI tool (<tool>/<model>).
:::
```

For plain text, use `Note: Drafted by a LLM-based AI tool (<tool>/<model>).`

## Pre-commit checks

Stage new Markdown before the formatting check, which selects tracked files. Before committing or opening a PR, run all three checks:

```bash
uv run ruff check src/ scripts/
pnpm run format:check
pnpm run spellcheck
```

Fix lint findings without blanket suppressions. Correct spelling errors and add valid missing terms to `config/spellcheck/allow-en.txt`. Resolve tooling problems and run the checks in this working tree. Keep hooks and CI enabled.

Use Conventional Commits (`<type>(optional scope): <imperative summary>`). Put the rationale and any closing issue reference (`Closes #123`) in the commit body or PR description.

## Licensing

Code is AGPL-3.0-or-later. Documentation and data are CC BY 4.0.
