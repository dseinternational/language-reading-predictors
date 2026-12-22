<!-- SPDX-License-Identifier: CC-BY-4.0 -->

# Publication plan, version 3: paper, technical report and plain-language summary

> [!NOTE]
> Drafted by a LLM-based AI tool (Claude Code/Opus 5.6).

Date: 2026-12-22. **Status: PROPOSAL for the authors, Frank Buckley and Sue Buckley.** Frank Buckley agreed the 11 source models in section 3.3 on 22 December 2026. Sue Buckley has yet to review them, and every other decision is open. No model was fitted for this note, and every result it quotes is preliminary.

## What this plan proposes

1. Publish three connected outputs: a journal paper, a technical report that serves as its supplement, and a separate plain-language summary.
2. Write one paper about progress in word reading. The randomised comparisons come first, followed by which children progressed and how letter-sound knowledge relates to reading. Leave the historical (Byrne) cohort out of the paper.
3. Agree which models supply the paper's results **before** the planned full run of every model. Section 3 proposes 11 of the 277.
4. Track that run in an issue, from one recorded commit, with a checklist.
5. Start the background, data and causal-model chapters now. They do not depend on new fits.

The [version 2 plan](202609071300-technical-report-plan-v2.md) covered the technical report only. If approved, this plan replaces its audience design (§4), production plan (§9) and decision list (§10). It corrects part of its claims register (§7) in section 5 below and changes its structure (§5) as set out in section 4. Its chapter contents (§6), presentation rules (§8), sources map (§11) and candidate decision register remain the working detail for the report.

## 1. What has changed since version 2

| Topic                      | Version 2, 7 September                                                        | Now                                                                                                                                                                                             |
| -------------------------- | ----------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Registered Bayesian models | 269                                                                           | 277: 252 for the Reading and Language Intervention (RLI) trial and 25 for the historical cohort                                                                                                 |
| Latest full run            | 1 September                                                                   | [1 October](20261001-full-rebuild-both-layers.md). All 277 passed the convergence checks and 271 were publishable under the rules at that time                                                  |
| Boosting models            | Fitted with mean absolute error                                               | Retuned and refitted with [Huber loss](202609221800-gb-huber-retune-refit.md), so version 2's boosting statements need checking again                                                           |
| Corrections since that run | None                                                                          | At least eight models need new fits: `pl-001`–`004` and `pl-101` ([October](20261004-statistical-review-corrections.md)); `rlm-jc-001`, `002` and `102` ([December](20261221-lkj-refit-729.md)) |
| Validation rules           | Earlier versions                                                              | Stored new-child predictive checks need re-scoring ([8 December review](20261208-repository-review.md))                                                                                         |
| Report software            | Results chapters could not find the chosen output folder or check eligibility | Both fixed                                                                                                                                                                                      |
| Report text                | Mostly placeholders                                                           | Unchanged. Only the statistical-methods chapter and the glossary have substantial text                                                                                                          |

The study owner decided on 21 December that every registered model will be run again. That run will replace the stored results, so no result should be written into the paper or report until it is complete.

The repository calls this a "full replication run". It repeats the analysis on the same children's data. It tests whether the computation is reproducible, and it does not provide independent evidence that the findings are true. The paper should call it a re-run.

## 2. The three outputs

| Output                          | Readers                                       | Contents                                                                                    | Depends on                      |
| ------------------------------- | --------------------------------------------- | ------------------------------------------------------------------------------------------- | ------------------------------- |
| Journal paper                   | Researchers and research-minded professionals | Three questions, the shortlisted models, and their limits                                   | Shortlist, full run             |
| Technical report (PDF and HTML) | Methods reviewers and researchers             | Full methods, all model families, sensitivity analyses, diagnostics and the model catalogue | Full run                        |
| Plain-language summary          | Families, teachers and professionals          | What was tested, what changed, what remains unknown, and what the results do not support    | Claims agreed under decision 15 |

The technical report is submitted with the paper as its supplement. The paper can then be short, and a reviewer can see every model that was fitted, including those that did not support the main account. The [vocabulary-growth project](https://github.com/dseinternational/vocabulary-growth/blob/main/docs/models/reporting-plan.md) uses the same arrangement.

This returns to the June decision that the report has a technical audience. Version 2 proposed placing accessible material inside it. A separate summary serves those readers better and shortens the report.

## 3. The paper

### 3.1 Scope

The trial was published in 2012 (Burgoyne et al., DOI [10.1111/j.1469-7610.2012.02557.x](https://doi.org/10.1111/j.1469-7610.2012.02557.x)). The paper must state in its abstract that it is an exploratory re-analysis of those data. Its second question is not new. The 2012 paper also examined predictors of growth in reading over 40 weeks. It found that younger age, better receptive language and more sessions attended went with more growth, and that letter knowledge did so when it replaced receptive language in the model. The paper must report those findings and compare its own with them. What it adds is a longer follow-up to the fourth assessment, more starting measures, a Bayesian account of uncertainty, and an explicit separation of three kinds of evidence:

- **Randomised:** a comparison created by random assignment, which supports a cause-and-effect reading under stated assumptions.
- **Associational:** a description of which children progressed. It does not show what would change their progress.
- **Model-based allocation:** a division of an effect between routes that rests on assumptions these data cannot check.

### 3.2 Questions

1. **What did the intervention change?** After the first teaching period, how did children assigned to start at once compare with children assigned to wait?
2. **Which children made more progress in word reading?** Which measures taken at the start go with more progress over the whole study?
3. **How does letter-sound knowledge relate to word reading?** Is the relationship between children, within a child over time, or both? Are the results compatible with a route through letter sounds?

### 3.3 Proposed shortlist

**Approval:** Frank Buckley agreed all 11 source models on 22 December 2026, without changes. Sue Buckley's review is pending. The shortlist is fixed once both have agreed, and that must happen before the full run.

Model names omit the `lrp-rli-` prefix. "Source" models supply the estimates in the paper's text and main tables.

| Question                       | Source model            | What it estimates                                                                                   | Evidence               | Main limit                                                                                                             |
| ------------------------------ | ----------------------- | --------------------------------------------------------------------------------------------------- | ---------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| 1. Main result                 | `itt-010`               | Word reading after the first period, by assigned arm                                                | Randomised             | Four of 57 children have no score. If extreme values are assumed for them, the direction can reverse                   |
| 1. Other 2012 primary outcomes | `itt-007`               | Letter-sound knowledge                                                                              | Randomised             | Analyses the 54 children with data                                                                                     |
|                                | `itt-008` and `itt-108` | Phoneme blending, without and with an allowance for guessing                                        | Randomised             | The size depends on how guessing is handled, so both are always reported                                               |
|                                | `itt-002`               | Taught expressive vocabulary                                                                        | Randomised             | Tests only words the programme taught                                                                                  |
| 1. Reach of the effect         | `itt-001`               | Taught receptive vocabulary                                                                         | Randomised             | Tests only words the programme taught                                                                                  |
|                                | `itt-005` and `itt-006` | Broad receptive and expressive vocabulary                                                           | Randomised             | Intervals several items wide, so a small effect is not ruled out                                                       |
| 2. Predictors                  | `adj-065`               | Start-of-study measures and word reading at the end of the study, given the starting score          | Associational          | 51 children and many correlated predictors                                                                             |
| 3. Letter sounds               | `mech-301`              | The letter-sound and word-reading relationship, separated into between-child and within-child parts | Associational          | Both skills are measured at the same assessments. The within-child part is imprecise                                   |
| 3. Possible route              | `med-059`               | How a fitted model divides the word-reading effect between letter sounds and everything else        | Model-based allocation | Letter-sound knowledge was not randomised. The project's causal diagram implies that the division cannot be identified |

That is 11 source models. The paper names their checks in one table and the report presents them in full. The two blending models check each other:

| Question | Checks                                                                                                                                                                                                                                                                                                                                                                                                                     |
| -------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1        | Missing-outcome analyses in `itt-010`; adjustment for ability (`itt-017`, `itt-018`, `itt-021` and `itt-022` for vocabulary, `itt-023` and `itt-024` for letter sounds and word reading); adjustment of the letter-sound and word-reading models for family background (`itt-013`, `itt-113`, with `itt-014` and `itt-114` on the same children) and site (`itt-027`, `itt-028`); crossover models `did-001` and `did-002` |
| 2        | A sceptical prior that shrinks weak predictors (`hs-001`); period-by-period gains (`gf-001`); prediction for held-out children (`gbg-012`)                                                                                                                                                                                                                                                                                 |
| 3        | The unseparated version (`mech-101`); outcomes with no expected decoding route from letter sounds (`mech-097`–`100`); the nonword and word contrast (`jm-002`); the same separation for levels (`pl-001`, needs a new fit); an implausible route through grammar (`med-079`); the same division using all three periods (`med-092`); and the reverse route from reading to letter sounds (`med-176`, `med-276`)            |

The question 2 checks do not cover every predictor in `adj-065`. `hs-001` and `gf-001` leave out hearing, speech production and phonological memory, and `gf-001` also leaves out behaviour. Only `gbg-012` includes hearing, so the hearing result in section 5 has not been tested under a sceptical prior, and the paper must say so.

The crossover models use the same children as `itt-010`. Agreement between them shows that the answer does not depend on one model. It is not replication.

### 3.4 Why these models

- **`itt-010` as the single main result.** The project already designates word reading as its primary outcome. The 2012 trial had four, so the paper must state both hierarchies.
- **`adj-065` for predictors.** It uses one row per child, with predictors measured before the outcome. That matches the question more directly than `gf-001`, which stacks three periods. The two are reported together because they need not agree.
- **`mech-301` for letter sounds.** A model with one slope mixes two questions: whether children who know more letter sounds read more, and whether a child's reading moves with their own letter sounds. In the September fits these had very different answers (section 5). Leading with the mixed slope from `mech-101`, or the curve from `mech-058`, would hide that.
- **`med-059` with limited prominence.** Readers will ask how the reading gain arose. One paragraph should report the allocation beside its checks, including the one that disagrees. In the September fits `med-059` assigned 2.1 of 2.3 words to letter sounds, but `med-092`, which uses all three periods, assigned 0.6 of 2.6. Reporting it only in the supplement is a reasonable alternative (decision 4).

### 3.5 What is left out, and where it goes

| Material                                                                               | Reason                                                                                                                                                                           | Where it goes                                                                                               |
| -------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| Historical cohort (25 models)                                                          | A different study and question. Six models are withheld because test maxima are unconfirmed ([#338](https://github.com/dseinternational/language-reading-predictors/issues/338)) | Report appendix                                                                                             |
| Sessions attended (`dose-*`, `mech-191`)                                               | Attendance was not randomised and the two analyses differ (section 5). The 2012 paper reported that children who attended more sessions made more progress                       | Report. The paper's discussion states the 2012 finding and why this re-analysis draws no conclusion from it |
| Nonword reading and phonetic spelling effects                                          | Most children scored zero at the start                                                                                                                                           | Report, named in the paper's limitations                                                                    |
| Letter-sound curves and thresholds                                                     | No stored curve in the September fits located a threshold                                                                                                                        | Report                                                                                                      |
| Remaining intervention outcomes, moderation, survival, growth and latent-change models | Secondary to the three questions                                                                                                                                                 | Report                                                                                                      |

### 3.6 Rules for the shortlist

1. Fix the shortlist before anyone reads the results of the full run. Record the approval date in this note.
2. Do not swap a source model because its new estimate is weaker, stronger or less convenient.
3. If a source model fails a release check, apply the documented remedy. If it still fails, report that and leave the estimate out. Do not substitute another model without a dated note giving the reason.
4. Report every named check, including those that disagree.
5. State plainly that this is not pre-registration. All of these models have been fitted before and their results informed this choice. The rule stops further selection after the new run; it cannot undo the earlier exposure.

## 4. Changes to the technical report

Version 2's structure stands, with these changes:

- **Audience.** Technical throughout. Each results chapter keeps a short opening statement of what was found and what it does not show.
- **Plain-language summary.** Moves out of the report. The version in v2 §12 should not be reused as written (section 5).
- **Chapter 13, the historical cohort.** Becomes an appendix that names the six withheld models.
- **Chapter 14, practical meaning.** Shortened to the claims agreed under decision 15.
- **Chapter 15, comparison with 2012.** Folded into the discussion, because the paper carries that argument.
- **Chapter 5, methods.** Describes Huber loss for the boosting models, 277 registered models and the current validation rules.
- **Appendix B, model catalogue.** Marks the shortlisted models and their checks.

I have not re-estimated the length. Version 2 estimated about 160 pages, and these changes reduce it.

## 5. Corrections to the claims in version 2

Version 2's claims register (§7) and sample summary (§12) contain statements that conflict with each other or with the project's own results. "Credible interval" below means the 89% range: given the model and its assumptions, there is an 89% probability that the value lies inside it. P is the probability that the value is in the stated direction. Unless marked otherwise, figures come from the 1 September fits and will be replaced.

The table corrects rows 4 to 8 and row 12 of the register. Rows 1 to 3 (what the intervention changed) and rows 9 to 11 (tests that were too hard, blending and speech) are not replaced. They remain candidates for the authors to review under decision 15, once their figures have been checked against the new fits.

| Version 2 said                                                                     | Problem                                                                                                                                                                                                                                                                                                                                                                | Proposed wording                                                                                                                                                                              |
| ---------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Hearing did not predict progress (§12)                                             | In `adj-065`, children flagged for impaired hearing or repeated ear infections gained **more** words: +2.2 per standard deviation of the flag (0.3 to 4.2, P = 0.97). A few of the flagged children have normal recorded hearing. The October boosting model ranks second a different measure, which records impaired hearing alone                                    | "Children with impaired hearing or repeated ear infections made somewhat more progress in some analyses. We cannot explain this, and it does not mean that hearing difficulty helps reading." |
| Behaviour did not predict progress (§7 row 6, §12)                                 | In `adj-065` the behaviour rating went with less progress: −1.9 words per standard deviation (−3.5 to −0.1, P = 0.96)                                                                                                                                                                                                                                                  | Report the association and its uncertainty. Check the boosting result under Huber loss before saying that no background measure matters                                                       |
| Children with hearing difficulty or less clear speech "did not benefit less" (§12) | The register itself says that a difference of 3 to 4 words either way cannot be excluded (§7 row 7)                                                                                                                                                                                                                                                                    | "The trial was too small to tell whether these children benefited more, less or the same."                                                                                                    |
| Letter sounds are the most plausible route to better reading (§7 row 4)            | In `mech-301` the between-child slope was +0.44 (0.30 to 0.60) and the within-child slope +0.03 (−0.11 to 0.18). Both are per standard deviation of letter-sound knowledge, on the log-odds scale. The between-child pattern fits a shared cause as well as a direct influence. The reverse models also attribute part of a later letter-sound gain to earlier reading | "Children who knew more letter sounds read more words. We could not establish whether improving a child's letter sounds, on its own, improves their reading."                                 |
| Starting early is supported (§7 row 5)                                             | Younger children gained more words from the same starting score, but age was not randomised and test limits may contribute. This also does not hold for every outcome                                                                                                                                                                                                  | "Among children with the same starting score, younger children gained more words. This does not show that starting the programme earlier would increase gains."                               |
| More sessions went with more progress (§7 row 8)                                   | `dose-077` gave +1.9 words (0.0 to 4.0, P = 0.95) for about 24 more sessions. `mech-191` gave +0.2 (−0.8 to 1.4, P = 0.64) once rows without recorded attendance were excluded. The two define their samples differently                                                                                                                                               | "The analyses disagree about attendance, and attendance was not randomised. We draw no conclusion about the number of sessions."                                                              |
| Longer treatment probably helps (§7 row 12)                                        | The register adds that the design cannot separate duration from timing                                                                                                                                                                                                                                                                                                 | Remove the sentence                                                                                                                                                                           |
| Only the 20-week comparison is cause and effect (§12)                              | Later comparisons of the two arms are also randomised. They compare an earlier with a later start, not teaching with no teaching                                                                                                                                                                                                                                       | State what each comparison compares                                                                                                                                                           |
| "In 2012 a trial … tested" (§12)                                                   | 2012 is the publication year. The project was advertised to families in spring 2009                                                                                                                                                                                                                                                                                    | "A trial advertised to families in spring 2009, and published in 2012, tested …"                                                                                                              |

Two further points apply to every statement of the main effect. The first two assessments were about seven months apart, not 20 weeks. The children who started at once were also assessed about two weeks later than the waiting children, which could account for a small part of the difference ([interval note](202609212100-assessment-interval-lengths.md)).

In the 1 October fits, `itt-010` gave about 2.4 more words out of 79 for children assigned to start at once. On the probability scale this is 0.030 (89% credible interval 0.009 to 0.051, P = 0.986). This estimate uses the 53 children with a score, and it should always be reported with its missing-outcome analyses. In the September fits, the estimate for all 57 children was +2.0 words (0.0 to 4.0) if the missing scores depend only on what was recorded. If the four missing scores could take any value, the raw difference between the arms, before adjustment, could lie anywhere from −6.3 to +4.9 words.

## 6. Before the full run

Open an issue for the run and work through this list. The Bayesian fits follow the [refit runbook](../docs/runbooks/full-statistical-model-refit.md). It does not cover the boosting models, which have their own [instructions](../.claude/skills/lrp-fit-gb/SKILL.md).

**Decisions**

- [ ] Both authors approve the shortlist. Frank Buckley agreed the 11 source models on 22 December 2026; Sue Buckley's review is pending.
- [ ] Decide whether to retune the boosting models first. The 8 December review corrected the tuning code but did not run a new 150-trial tuning. If the current parameters are kept, record why.
- [ ] Decide whether to add a version of `adj-065` that includes trial arm (section 9). If so, register it before the run.
- [ ] Decide where the run's outputs will be kept and whether they will be published. The 1 October outputs are not on the machine used for this plan, which prevented a check against them.

**Code and data**

- [ ] Merge any planned changes to models, summaries or reports first. A change part-way through leaves results from different versions.
- [ ] Run from a clean checkout of one commit, with a new output folder. Consider a tag such as `fits/YYYY-MM-DD`, as the vocabulary project does. This repository has no tags yet.
- [ ] Record the processor setting (`NUMBA_CPU_NAME`) in the run note if the Windows host is used.
- [ ] Record a data checksum for the 14 models that lack one, or explain the gap.

**During the run**

- [ ] Refit all 50 boosting models from the same commit and into the same output folder. `gbg-012` is a named check, and the boosting code changed on 8 December.
- [ ] Rebuild the boosting rankings that the horseshoe comparisons read (`gbg-009`, `gbg-012`, `gbl-009` and `gbl-012`).

**After the run**

- [ ] Compare the three `rlm-jc` models with the 1 October fits.
- [ ] Re-evaluate every model under the current release rules. A completed fit is not necessarily a publishable one.
- [ ] Write a dated run note before drafting results, listing any shortlisted model that failed a check.

On 1 October the Bayesian fits took 7 hours 16 minutes on the Windows host, plus the supporting checks. The boosting fits took 2 hours 46 minutes alongside them, without retuning. Allow several more hours for each `rlm-jc` model.

## 7. Order of work

| Step | Work                                                                                                                                          | Can start                      |
| ---- | --------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------ |
| A    | Approve the shortlist, and settle decisions 1 to 4 and 13 and the decisions in section 6                                                      | Now                            |
| B    | Report chapters 1–4: background, questions, data and measures, causal model. Paper introduction and methods                                   | Now                            |
| C    | Bibliography. `references.bib` has 11 entries; the [literature review](202606281600-literature-review.md) has verified references to transfer | Now                            |
| D    | Resolve the evidence questions in section 9                                                                                                   | Now                            |
| E    | Full run, release checks and run note                                                                                                         | After A and the section 6 list |
| F    | Report tables, figures and results chapters                                                                                                   | After E                        |
| G    | Paper results and discussion                                                                                                                  | After E, alongside F           |
| H    | Agree the final claims, then write the plain-language summary                                                                                 | After F and G                  |
| I    | Independent methods review and practitioner read; final checks; submit the paper with the report                                              | After H                        |

The other section 8 decisions do not hold up the run. Settle 5 to 9, 12, 14 and 16 before steps F and G. Decision 10 and the paper's title (decision 11) wait for the results, and decision 15 must be settled in step H, before the summary is written.

Version 2 estimated 29–38 person-days for the technical report. Some of its preparatory work is now done, but I have not re-estimated the rest. **That figure excludes the paper, the plain-language summary, the full run and journal revisions.** None of the three outputs has a target date. The authors should set one for the paper after step A, since the other work follows from it.

## 8. Decisions for the authors

| #   | Decision                                                                              | Recommendation                                                                                                                        | Version 2 item |
| --- | ------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- | -------------- |
| 1   | Three outputs, with the report as the paper's supplement                              | Yes                                                                                                                                   | 1, new         |
| 2   | One paper, on the three questions in section 3.2                                      | Yes                                                                                                                                   | New            |
| 3   | The 11 source models and their checks                                                 | Approve before the full run. Frank Buckley has agreed the source models; Sue Buckley to review                                        | 6, new         |
| 4   | Mediation (`med-059`) in the paper's main text                                        | One paragraph with its checks                                                                                                         | New            |
| 5   | Historical cohort                                                                     | Report appendix only                                                                                                                  | 3              |
| 6   | Report organised by question                                                          | Yes                                                                                                                                   | 2              |
| 7   | Report formats                                                                        | PDF as the version of record and HTML for reading. Drop DOCX unless a journal or co-author needs it                                   | 4              |
| 8   | Worked example of a Bayesian model                                                    | Report appendix                                                                                                                       | 5              |
| 9   | Treated-only and moderation models                                                    | Report only, as associations                                                                                                          | 7              |
| 10  | Report length                                                                         | No fixed target. Apply the section 4 changes, then review                                                                             | 8              |
| 11  | Titles                                                                                | Keep the report title and add a subtitle naming the trial and the exploratory re-analysis. Choose the paper's title after the results | 9              |
| 12  | Authorship, acknowledgements and the statement on AI use                              | Authors to decide, including whether original trial authors should be invited or consulted                                            | 10             |
| 13  | Publish the run's outputs so that the paper can link to them                          | Yes for reports and tables. Decide separately on the large posterior sample files                                                     | 11             |
| 14  | "Further analyses" material                                                           | Keep open items in the report's limitations chapter; drop closed ones                                                                 | 12             |
| 15  | Wording of the claims: section 5, and rows 1 to 3 and 9 to 11 of version 2's register | Sue Buckley to review before the summary is drafted                                                                                   | 13             |
| 16  | Target journal and target submission date                                             | Authors to decide. The journal sets length, format and supplement rules                                                               | New            |

## 9. Open evidence questions

- **The fourth assessment.** Both arms attended sessions between the third and fourth assessments. No document yet confirms what teaching the plan intended for that period. `adj-065` uses the fourth assessment as its outcome, so this now affects the paper.
- **Assigned arm in `adj-065`.** The model leaves out which arm each child was assigned to. Its report gives the reason: arm was randomised, so it should not be related to the starting measures, and the largest chance imbalance is 0.22 standard deviations. A reviewer may still ask for it. A check that includes the arm would be a new model, so decide before the run whether to add one.
- **Archived trial figures.** `papers/burgoyne-2012-figure-2.png` and `burgoyne-2012-figure-3.png` are the same image, so one figure is missing.
- **One quarantined score.** A phonological-memory value from the fourth assessment is [treated as missing](202608262120-erb-word-repetition-quarantine-631.md) until someone checks the source archive. `adj-065` uses only first-assessment predictors, so this value does not enter it. It does affect other models in the report.
- **Historical test maxima.** [#338](https://github.com/dseinternational/language-reading-predictors/issues/338) blocks six historical models. It does not affect the paper.

## 10. How this plan was prepared

The plan draws on the two earlier plans, the September findings series, the run and review notes linked above, `METHODS.md`, the model catalogue and the registered model definitions. The outcome of each shortlisted Bayesian model was checked against its module. The 1 October output files were not available, so October figures come from the run note and not from the files themselves.
