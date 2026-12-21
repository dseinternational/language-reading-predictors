> [!NOTE]
> Drafted by a LLM-based AI tool (Claude Code/Opus 5.5).

# Choosing the "clearest" result when several are equally clear

**Decision record, 21 December 2026.** No model was refitted and no estimate changed. This note concerns which row of a results table the generated findings quote first.

## The problem

Several findings boxes name the "clearest" result in a table. They choose the row whose direction is most certain, meaning the posterior probability of a positive value, P(>0), is furthest from 0.5. When nearly every posterior draw is positive, that probability is 1 or almost 1 for every row and no longer separates them.

In `lrp-rli-mm-001` the headline moved from vocabulary and grammar (median correlation 0.83) to vocabulary and code (0.76) between two fits because one draw in 36,000 changed sign. The two pairs then tied exactly and the first one in the file won. In `lrp-rlm-mm-001` all six pairs have P(>0) = 1, so file order alone chose the headline.

## The rule

For tables whose rows share one scale, P(>0) is now compared to the nearest 1%. Rows that agree at that precision are ordered by absolute size. An exact tie on both keeps file order. A result that is less certain by a full percentage point or more does not overtake a clearer one, however large it is.

Rounding moves the point at which rows stop being tied; it does not remove it. Two rows with P(>0) of 0.994 and 0.996 still round to different values. The leading row remains an exploratory choice made after seeing the table.

## Which findings changed

| Findings                                      | Changed | Reason                                                                                                                            |
| --------------------------------------------- | ------- | --------------------------------------------------------------------------------------------------------------------------------- |
| `corr_factor` latent correlations             | Yes     | Correlations share one scale and P(>0) is at or near 1 throughout                                                                 |
| `historical_joint` between-child correlations | Yes     | Same scale; the stored intervals are far from zero for all three pairs                                                            |
| `historical_joint` within-child correlations  | Yes     | Same scale and the same published selection note. No pair has yet met the resolution rule, so nothing currently published changes |
| `historical_growth` contrasts between groups  | Yes     | Items on one test over one common window, with more than one contrast far from zero in `lrp-rlm-hg-001`                           |
| `historical_growth` changes within groups     | No      | P(>0) is often 1, but intervals differ in length, so size would favour the longest interval                                       |
| `long_corr_factor` item slopes                | No      | P(>0) is 1 in all 12 rows, but an item of one test per item of another is a different unit in each row                            |
| `lcsm` couplings                              | No      | Several have P(>0) of 1, but each is per unit of a different source skill, and those spreads differ about threefold               |
| `lcsm` window-1 check                         | No      | Used only when the focal outcome is missing; rows are different outcomes                                                          |
| `joint` clearest outcome                      | No      | Rows are different tests, and two of them carry qualifications that rule out ranking by size                                      |
| `growth` ability and interaction slopes       | No      | Rows are different outcomes, and P(>0) is not at its limit                                                                        |
| `corr_factor` structural slopes               | No      | The slopes are comparable, but P(>0) is not at its limit (0.64 to 0.995)                                                          |
| `adjusted` predictors                         | No      | The rows are comparable, but the recorded fits have at most one predictor near the limit                                          |
| `survival` covariates                         | No      | Used only when there is no treatment term; rows are different covariates                                                          |
| `concurrent` predictors                       | Already | Rounds to 1%, then prefers the earliest wave and the larger items contrast                                                        |

The unchanged saturated tables (`historical_growth` within groups, `long_corr_factor` and `lcsm`) can still change headline after a refit without a change in the evidence. Read their full tables before reporting such a change. A stable rule there needs a decision about the quantity, such as using the standardised `lcsm` couplings or a fixed interval.

In `lrp-rli-mm-001` the grammar and code slopes are close (P(>0) 0.823 and 0.822), so the structural-slope sentence can also change between fits.

## Check against stored fits

Applying the rule to the stored 21 December fits, before and after the LKJ correction, gives the same leading pair in both sets. It is vocabulary and grammar in all four `lrp-rli-mm` models and language and ability in `lrp-rlm-mm-001`. Stored findings files were left as they were. The full replication run will regenerate them.
