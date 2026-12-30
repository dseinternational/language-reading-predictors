> [!NOTE]
> Catalogue and script review entry added by a LLM-based AI tool (Codex/GPT-6).
>
> December review entry added by a LLM-based AI tool (Codex/GPT-6).
>
> Drafted by a LLM-based AI tool (Codex/GPT-6).
>
> Boosting-refit link added by a LLM-based AI tool (Claude Code/Opus 5).
>
> September-rebuild link added by a LLM-based AI tool (Claude Code/Opus 5.5).
>
> Type-checking decision link added by a LLM-based AI tool (Claude Code/Opus 5.5).
>
> LKJ refit link added by a LLM-based AI tool (Claude Code/Opus 5.5).
>
> Publication-plan link added by a LLM-based AI tool (Claude Code/Opus 5.6).
>
> Housekeeping link added by a LLM-based AI tool (Claude Code/Opus 5.6).
>
> .NET trial link added by a LLM-based AI tool (Claude Code/Opus 5.6).
>
> Causal graph check link added by a LLM-based AI tool (Claude Code/Opus 5.6).

# Notes and decision records

Notes record what was known or decided on their stated date. They are not all current instructions. Use [METHODS.md](../METHODS.md), the [model catalogue](../docs/models/README.md) and the [refit runbook](../docs/runbooks/full-statistical-model-refit.md) for current practice.

## Findings and rebuilds

Choose the record for the question you need to answer:

- [8 December repository review](20261208-repository-review.md) records corrections to child-level validation, boosting, model comparisons and reporting, with the scope of the verification.
- [1 October rebuild](20261001-full-rebuild-both-layers.md) records the latest full rebuild retained here. It includes the Windows Numba workaround, convergence remediation and comparisons with the preceding run.
- [21 December LKJ refit](20261221-lkj-refit-729.md) lists the nine models affected by the PyMC correction to LKJ correlation priors and compares six of them before and after it. The three `lrp-rlm-jc` models still need refitting.
- [4 October corrections](20261004-statistical-review-corrections.md) changed mediation sensitivity, pooled-level row identity, interpretation and new-child K-fold validation after that rebuild. A stored result must meet the current requirements before reuse.
- [September statistical findings](202609011800-findings-00-overview.md) and [boosting findings](202609012030-gb-findings-review.md) are the latest full narrative series, but their numbers describe older fits. The boosting series used MAE. The [Huber decision and retune](202609221800-gb-huber-retune-refit.md) changed that policy.
- [August findings by question](202608182200-findings-by-question.md) retains cross-model questions and author decisions. Its numerical evidence is historical.
- [Publication plan, version 3](20261222-publication-plan-v3.md) proposes a paper, a technical report and a plain-language summary, with a model shortlist for the paper. One author has agreed the shortlist's source models. The other decisions are open.
- [Mechanism models against the causal graph](20261230-mechanism-causal-graph-check.md) lists the six models that condition on an effect of the exposure, and an open question about the exposure's earlier score.
- [September report plan](202609071300-technical-report-plan-v2.md) was never approved. It still holds the chapter-by-chapter detail for the report. Version 3 corrects some of its claims.

The [30 December .NET trial](20261230-dotnet-did-012.md) reproduces `lrp-rli-did-012` without Python and writes its report from the run. It changes no published result.

The [8 December descriptive review](20261208-descriptive-analyses.md) records the corrected RLI follow-up counts and the Byrne correlations based on shared assessment waves.

Earlier rebuilds remain evidence of their own runs. Check each fit's configuration, data and environment identities, diagnostics and current publication decision before citing a numerical result. The presence of a trace, table or report page does not establish that the result remains eligible for publication.

## Decisions that govern current work

| Topic                        | Decision record                                                                                                                                                                                                                                  |
| ---------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Causal graph                 | [Team revision](202607101100-dag-revision-team-decisions.md), [RLI time-lagged graph](202607131200-time-lagged-dag.md) and [Byrne time-lagged graph](202608141700-byrne-lagged-dag-decision.md)                                                  |
| Credible intervals           | [Median, inner 50% and outer 89% intervals](202607172359-credible-interval-standard.md)                                                                                                                                                          |
| Practical differences        | [Standing threshold rule](202608191130-practical-difference-rule-confirmed.md) and [Action Picture Test thresholds](202608182015-apt-delta-threshold-ratification.md)                                                                            |
| Divergences                  | [Trace- and estimand-specific qualification policy](202608021625-divergence-qualification-policy.md)                                                                                                                                             |
| Phoneme-blending comparisons | [Scope](202608242000-blending-guessing-floor-scope-608.md), [evidence requirements](202608252100-blending-pair-binding-608-decision-2.md) and [gain-model exemptions](202608251100-gain-blending-guessing-floor-596.md)                          |
| Gain-factor interpretation   | [Primary and moderation specifications](202608071500-gf-391-findings-2-3-respec.md) and [later corrections](202608261200-gain-factors-575-decisions.md)                                                                                          |
| Crossover contrasts          | [t2 arm-gap estimand](202608241100-did-t2-estimand-signoff.md) and [later randomised schedule contrasts](202608262110-did-lf-estimand-label-sync-631.md)                                                                                         |
| Mediation                    | [Common baseline adjustment](202608231500-mediation-585-remediation.md)                                                                                                                                                                          |
| Prediction for new children  | [Prediction target](202609011600-joint-new-child-prediction-target-626.md), [PSIS validation](20260923-statistical-review-corrections.md) and [K-fold batch validation](20261004-statistical-review-corrections.md)                              |
| Priors and release           | [Prior descriptors](202608311600-prior-descriptor-findings-637.md) and [missing prior-evidence policy](202608311200-prior-evidence-release-policy-637.md)                                                                                        |
| Data provenance              | [Trial archive](202609071500-incorporate-deposited-trial-archive.md), [Byrne source reconciliation](202608161340-byrne-source-provenance-reconciliation.md) and [word-repetition quarantine](202608262120-erb-word-repetition-quarantine-631.md) |
| Assessment intervals         | [Unequal intervals, t2 timing scenarios and `lcsm-167`](202609212100-assessment-interval-lengths.md)                                                                                                                                             |
| Retired analysis             | [Pooled-moderation command](20260912-pooled-moderation-retirement.md)                                                                                                                                                                            |
| Leading result in findings   | [Tie-break for equally clear results](20261221-clearest-result-tie-break.md)                                                                                                                                                                     |
| Type checking                | [ty and Ruff annotation rules](20261202-ty-type-checking.md)                                                                                                                                                                                     |

Other retained design notes, source audits and reviews provide the evidence behind these decisions. A proposal is not an approved method. A completed audit's list of open issues describes its date; check later remediation notes and current code before treating those issues as unresolved.

## Removed or superseded records

The [26 December catalogue and script checks](20261226-model-catalogue-and-scripts.md) cover a retired comparison, missing catalogue entries and two scripts that could no longer load their models.

The [23 December housekeeping note](20261223-housekeeping.md) lists the dependency, theme and documentation-review notes removed since October, with the unused code and scripts removed at the same time.

The [18 November housekeeping note](20261118-boosting-variant-comparison.md) records why the boosting variant comparison script was retired and links to the version used to compare archived fold scores.

The [7 October documentation review](20261007-documentation-review.md) lists the removed migration plans, completed repair logs, old tuning records and duplicate review notes. Their exact versions remain in Git history. References to their evidence must point to those versions rather than to a newer document with different results.

The 17 September cleanup removed earlier repeated findings and run summaries. Those files remain in [the notes directory before that cleanup](https://github.com/dseinternational/language-reading-predictors/tree/b62fd6ce093c2cb81e5c842cf96ff11ffa6e4d95/notes). To recover a historical file locally, name its commit and original path:

```bash
git show b62fd6ce093c2cb81e5c842cf96ff11ffa6e4d95:notes/202607161800-findings-gain_factors.md
```

Use removed files to reconstruct the earlier analysis. Their intervals, causal labels, samples and release rules can have been superseded.
