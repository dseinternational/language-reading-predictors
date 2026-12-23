> [!NOTE]
> Drafted by a LLM-based AI tool (Claude Code/Opus 5.6).

# Housekeeping, 23 December 2026

This cleanup removes unused code, retired scripts and superseded notes, and corrects references that no longer matched the code. It started from `ddcb40617e0b2662c7dd7ede986a4731b3b6873b`. It does not change any model specification, prior, dataset or report chunk, and no models were refitted.

## Removed files

| File                                                                                                                                                                                                               | Reason                                                                                                                                                           |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [src/language_reading_predictors/ml_utils.py](https://github.com/dseinternational/language-reading-predictors/blob/ddcb40617e0b2662c7dd7ede986a4731b3b6873b/src/language_reading_predictors/ml_utils.py)           | No notebook, script or package module imported it. Its only caller was its own test, which is also removed                                                       |
| [notebooks/0000-temp.py](https://github.com/dseinternational/language-reading-predictors/blob/ddcb40617e0b2662c7dd7ede986a4731b3b6873b/notebooks/0000-temp.py)                                                     | Scratch notebook with no references                                                                                                                              |
| [scripts/pooled_moderation.py](https://github.com/dseinternational/language-reading-predictors/blob/ddcb40617e0b2662c7dd7ede986a4731b3b6873b/scripts/pooled_moderation.py)                                         | Placeholder that only printed a retirement message. The [retirement note](20260912-pooled-moderation-retirement.md) keeps the decision. Its test is also removed |
| [docs/report/apa-numeric-superscript-brackets.csl](https://github.com/dseinternational/language-reading-predictors/blob/ddcb40617e0b2662c7dd7ede986a4731b3b6873b/docs/report/apa-numeric-superscript-brackets.csl) | Citation style that nothing used. The report uses `apa.csl`                                                                                                      |

## Removed notes

These ten notes list package versions that have since changed or describe completed work. Each link opens the last version before removal. The third column says where to read about current practice.

| Historical record                                                                                                                                                                              | Reason for removal                                                                                | Current reading route                                   |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------- | ------------------------------------------------------- |
| [20261021-dependency-update.md](https://github.com/dseinternational/language-reading-predictors/blob/ddcb40617e0b2662c7dd7ede986a4731b3b6873b/notes/20261021-dependency-update.md)             | Superseded package-version inventory                                                              | [docs/shared-utilities.md](../docs/shared-utilities.md) |
| [20261021-documentation-review.md](https://github.com/dseinternational/language-reading-predictors/blob/ddcb40617e0b2662c7dd7ede986a4731b3b6873b/notes/20261021-documentation-review.md)       | Completed earlier documentation review                                                            | This note                                               |
| [20261026-dependency-update.md](https://github.com/dseinternational/language-reading-predictors/blob/ddcb40617e0b2662c7dd7ede986a4731b3b6873b/notes/20261026-dependency-update.md)             | Superseded package-version inventory                                                              | [docs/shared-utilities.md](../docs/shared-utilities.md) |
| [20261026-shared-quarto-theme-714.md](https://github.com/dseinternational/language-reading-predictors/blob/ddcb40617e0b2662c7dd7ede986a4731b3b6873b/notes/20261026-shared-quarto-theme-714.md) | Completed theme and font migration                                                                | [docs/README.md](../docs/README.md)                     |
| [20261028-dependency-update.md](https://github.com/dseinternational/language-reading-predictors/blob/ddcb40617e0b2662c7dd7ede986a4731b3b6873b/notes/20261028-dependency-update.md)             | Superseded package-version inventory                                                              | [docs/shared-utilities.md](../docs/shared-utilities.md) |
| [20261103-dependency-update.md](https://github.com/dseinternational/language-reading-predictors/blob/ddcb40617e0b2662c7dd7ede986a4731b3b6873b/notes/20261103-dependency-update.md)             | Superseded package-version inventory. Its LKJ prior correction is covered by the later refit note | [LKJ refit](20261221-lkj-refit-729.md)                  |
| [20261111-dependency-update.md](https://github.com/dseinternational/language-reading-predictors/blob/ddcb40617e0b2662c7dd7ede986a4731b3b6873b/notes/20261111-dependency-update.md)             | Superseded package-version inventory                                                              | [docs/shared-utilities.md](../docs/shared-utilities.md) |
| [20261118-dependency-update.md](https://github.com/dseinternational/language-reading-predictors/blob/ddcb40617e0b2662c7dd7ede986a4731b3b6873b/notes/20261118-dependency-update.md)             | Superseded package-version inventory                                                              | [docs/shared-utilities.md](../docs/shared-utilities.md) |
| [20261202-dependency-update.md](https://github.com/dseinternational/language-reading-predictors/blob/ddcb40617e0b2662c7dd7ede986a4731b3b6873b/notes/20261202-dependency-update.md)             | Superseded package-version inventory                                                              | [docs/shared-utilities.md](../docs/shared-utilities.md) |
| [20261205-dependency-update.md](https://github.com/dseinternational/language-reading-predictors/blob/ddcb40617e0b2662c7dd7ede986a4731b3b6873b/notes/20261205-dependency-update.md)             | Superseded package-version inventory                                                              | [docs/shared-utilities.md](../docs/shared-utilities.md) |

The 12, 20 and 22 December dependency notes remain because current guidance cites them. Notes kept by the [7 October review](20261007-documentation-review.md) were not reassessed.

## Removed code

A symbol was removed only when an exact-name search found no use in the package, scripts, tests, notebooks or report templates, or only a test written for that symbol.

- `plot_utils.py`: the violin, categorical scatter and dendrogram helpers, and ten re-exported plotting functions.
- `data_utils.py`: `configure_data_categories`.
- `priors.py`: `save_shared_prior_panel` and `empirical_bayes_rationale`. Each factory now states in its own prior description when a prior mean comes from the observed outcomes. The four families that do this (waitlist crossover, level factors, growth and latent change) were checked before the helper was removed.
- Other statistical modules: `models_by_status`, `settings_class_for_kind`, `psense_has_prior_data_conflict`, `TAU_PSENSE_STATUSES`, `RLI_AVAILABLE_T1_BY_G`, `_PRIOR_ATTENUATION_NOTE`, `abandon_output_dir`, unused path constants in `environment.py`, and unused model-ID properties.
- Tests: two helper functions that no test called.

## Corrected references

- The [refit runbook](../docs/runbooks/full-statistical-model-refit.md) now lists result files for the seven model families its table omitted, and names the current outcome-code table.
- The [descriptive scripts guide](../scripts/descriptive/README.md) now covers `pooled_periods.py` and `floor_sitters.py`. `run_all.sh` uses `uv run`, so it works without an activated environment.
- Source comments no longer cite deleted files or functions that have been renamed.
- The three instruction files no longer describe `ml_utils.py`, and say where the Byrne models are registered.

## Kept on purpose

- The compatibility exports in `estimands.py`, `reporting.py` and the `factories` package, which the contributor instructions protect.
- `scripts/lrp_rli_gbl_012_weight_sensitivity.py`. No note cites it, but it is a complete sensitivity analysis of a registered model.
- The phrase "`release.py` does not gate publication" in the generated dose-response recipe. The file is now a package, but `--reuse-trace` compares the saved recipe text. Changing the wording would stop stored dose-response fits from being reused.

## Validation

The full test suite passed on macOS: 4,396 tests passed and two were skipped. Ruff, ty, Markdown formatting, spelling, the registry-count check and the theme-integrity check also passed.

`run_all.sh`, `pooled_periods.py`, `floor_sitters.py` and the retained weighting script all ran to completion with output sent to a scratch directory. The remaining notebooks' imports from this package resolve, but the notebooks were not run in full. A search of the live documents found no broken links or paths. Each removed file exists at its linked revision.
