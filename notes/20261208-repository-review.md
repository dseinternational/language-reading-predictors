> [!NOTE]
> Drafted by a LLM-based AI tool (Codex/GPT-6).

# Repository review, 8 December 2026

We reviewed the analysis code, its tests, the model catalogue, the reports and the dated decision records against the repository at commit `1c852069`. We used the two archived cohorts to check the data paths and synthetic examples to test cases the archives do not contain. The plan was to check who entered each fit, what each estimate measured, how held-out observations were scored, and whether the reports could support the claims they made. We tested the changes through the command-line tools as well as their underlying functions.

## Prediction for children held out of fitting

A single-wave joint model can store its observed scores in source-row order while its validation folds identify children in sorted order. Those orders coincide in the current first-wave RLI data. Reordering the same rows exposed a case where the fold withheld one child and scored another. The scorer now translates row positions into fitted child identifiers. It also checks the order of the coefficient coordinates before scoring from a saved fold. The fold allocator distributes small groups across folds. Existing new-child PSIS and K-fold summaries need fresh scores under schemas 4 and 2 respectively. A saved K-fold fit can be rescored if the held-out children, partition and sampling settings still match.

Paired leave-one-out comparisons now check the observed outcomes and the pointwise scores computed from the actual traces. For the comparison of the two latent change-score models, the fitted data identify each observed cell by child, wave and measure. Equal score values alone cannot establish that two models held out the same observations. If that identity is unavailable or the importance-sampling diagnostics fail, the comparison reports the models separately. Exact mechanism refits require usable energy diagnostics for every chain.

## Analyses based on saved fits

Several sensitivity and regeneration scripts could combine a saved posterior with data from the current checkout after checking only the row count. The affected scripts now verify the available evidence for the source data, fitted rows, model settings and saved trace before combining them. The mediation calibration also checks that the attendance data and companion dose fits use the same source. The latent change-score report recovers the coupling terms declared for the saved fit. The horseshoe sensitivity analysis compares the posterior probabilities for each named predictor and includes all predictors tied for third place. Reordering tied predictors leaves the reported agreement unchanged.

The dispersion sensitivity script previously labelled a half-normal prior on concentration as the registered reference for expressive vocabulary. A development run on all 54 available children verified that the script now identifies the registered half-normal prior on inverse square-root concentration, with scale 0.25. The development runs check model construction and labelling. Consult each cell's convergence record before interpreting its estimate.

## Boosting

The old tuner derived its Huber threshold from all outcomes and scored a model that had trained on only the inner training split. Future tuning estimates that threshold from the transformed targets used in each fit. After choosing the tree count by early stopping, it refits on all children in the outer training fold. The threshold saved for fitting the full dataset uses the full target. Batch tuning checks the recorded dataset, predictors, validation settings and trial budget before reusing a study. Published rankings still describe internal performance after model selection.

Predictors tied on importance now share the available ranks and places above a reporting cutoff. The findings distinguish undefined direction from a measured association and avoid naming a leading positive contribution when all held-out importances are zero or negative. The prediction readout uses the stored predictions and checks row identity before comparing predictor sets. Development reports list optional figures their preset omitted. Registered model parameters and the archived source data were retained.

## Output and interpretation

The fitting and tuning commands stage output beside the final directory. They replace the previous result after the pipeline has produced the new files. Tests cover a failed replacement, two concurrent writers and a long-running fit whose staging directory would otherwise look abandoned.

The reports now distinguish the sum of a child's conditional log likelihoods from prediction after averaging over an unseen child's latent effects. Survival reports distinguish odds ratios from hazard ratios according to the fitted link. Growth reports identify the age at which the intercept is defined. The integrated report's shared table reader now checks whether the fit is eligible for scientific publication. The book's planned evidence table still awaits implementation.

## Verification and limits

All 50 registered boosting models completed development fits. All 50 report templates rendered against those fits. We checked that each model's folds covered its scoring rows once and kept every child's observations together. All five notebook scripts ran on the archive. We exercised a real tuning study, the grouped ranking and prediction commands, a Bayesian development fit and Quarto renders. The statistical catalogue contains 277 models in 23 families. We checked their specifications and report templates. The test suite includes posterior sampling, held-out prediction, report rendering and checks of the release decision.

The development runs verify the software paths. A full Bayesian publication refit, a 150-trial retune of every boosting model and an independent reproduction of the historical effect sizes were outside this review. Existing estimates remain tied to their recorded run, dataset and methods. Consult the [methods](../METHODS.md) and [publication runbook](../docs/runbooks/full-statistical-model-refit.md) when choosing evidence for a scientific report.
