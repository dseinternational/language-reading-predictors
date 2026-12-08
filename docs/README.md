> [!NOTE]
> Drafted by a LLM-based AI tool (Codex/GPT-6).
>
> Documentation routes and report guidance updated by a LLM-based AI tool (Codex/GPT-6).

# Documentation guide

All analyses are preliminary. Start with the document that matches your question.

| Question                                              | Read                                                                                             |
| ----------------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| What does the project study, and how do I install it? | [Project introduction](../README.md)                                                             |
| How are the analyses designed and interpreted?        | [Methods and reporting rules](../METHODS.md)                                                     |
| How does one Bayesian model work?                     | [Worked example with synthetic data](learning/itt-model-walkthrough.md)                          |
| Which analyses are registered?                        | [Model catalogue](models/README.md)                                                              |
| What do the priors mean?                              | [Priors guide](models/PRIORS.md)                                                                 |
| Which causal assumptions do the models use?           | [DAG guide](../dag/README.md)                                                                    |
| Where did the data come from?                         | [RLI data](../data/readme.md) and [historical cohort](../data/reading-language-memory/README.md) |
| How do I refit and publish the model reports?         | [Refit runbook](runbooks/full-statistical-model-refit.md)                                        |
| Why was a method chosen or changed?                   | [Notes and decision records](../notes/README.md)                                                 |
| How are shared dependencies managed?                  | [Shared research utilities](shared-utilities.md)                                                 |
| How is the code organised?                            | [Contributor instructions](../AGENTS.md)                                                         |

The repository also includes task guides for [fitting LightGBM models](../.claude/skills/lrp-fit-gb/SKILL.md), [tuning LightGBM](../.claude/skills/lrp-tune/SKILL.md) and [fitting Bayesian models](../.claude/skills/lrp-fit-statistical/SKILL.md).

## Reports and dated findings

Model report templates live at `docs/models/<model_id>/index.qmd`. A fit copies the template and shared sections alongside the artefacts needed to render it. For Bayesian results, read the rendered report with its `config.json`, diagnostics and `release_decision.json`.

The [integrated study report](report/index.qmd) remains a draft. Several chapters, including the evidence table, are placeholders. The shared table helper checks publication eligibility against the fitted evidence. Use the fitted model reports for results while the integrated report is completed.

Check stored fits against current release rules before citing their results. The [notes guide](../notes/README.md) dates earlier rebuilds and indexes standing decisions.

### Report theme and fonts

HTML reports apply the shared `docs/theme/dse.scss` theme, then `docs/theme/project.scss` for scrolling equations. The shared theme loads Noto Sans and Noto Sans Mono from DSE's CDN. MathML uses installed Noto Sans Math or the browser's maths font. The book's PDF uses LuaLaTeX with the fonts bundled in `docs/fonts/`.

`docs/theme/design-tokens.pin.json` records the upstream release and hashes for the shared theme, fonts and licences. Check them offline with `uv run python scripts/check_design_token_pin.py`. Change shared tokens upstream, then update the local copies and pin together.

## Maintaining the documentation

Keep scientific rules in `METHODS.md`, model-specific detail in the catalogue and templates, and commands in the runbook. A dated note should record a decision, its evidence or a reproducible run. Avoid copying changing model counts, full prior inventories or machine-specific credentials into several guides.

Describe a model's specification in its template and source comments. Read sample sizes, target distributions, performance and scientific conclusions from the completed fit. Copied summaries can otherwise describe a different row set or tuning policy.

When a note is superseded, retain any decision or evidence still needed to explain the current analysis. Remove duplicate findings and completed plans once their useful content has a clear home. Historical citations can link to the exact version in Git history so a newer result is not mistaken for the evidence originally cited.
