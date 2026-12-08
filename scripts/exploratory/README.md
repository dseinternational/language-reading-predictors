> [!NOTE]
> Clarity, currency and paired-wave methods edited by a LLM-based AI tool (Codex/GPT-6).

# Exploratory analysis scripts

> [!NOTE]
> Drafted by an LLM-based AI tool (Claude Code/Opus 4.8).

> [!NOTE]
> Cross-cohort replication section drafted by a LLM-based AI tool (Codex/GPT-5).

Exploratory passes that inform the gated modelling decisions. These are descriptive analyses or deliberately simple matched association checks — **no causal estimation or causal language.** Each script loads a study's data directly and writes one figure per file (PNG + SVG + CSV) under `output/exploratory/` (gitignored), so commit the scripts, not the generated figures.

## `rlm_associations.py` — Byrne reading-language-memory descriptive pass (#409 item A)

Mirrors the RLI descriptive work for the observational Byrne, MacDonald & Buckley (2002) cohort (`study_id="rlm"`). It describes associations alongside the registered Byrne models. Run:

```bash
uv run python scripts/exploratory/rlm_associations.py
```

Writes to `output/exploratory/rlm/`:

- **Per-wave level correlations** (`per_wave_corr_w{1..5}`): a cross-sectional
  correlation matrix over the battery plus age at each wave (pooled across groups).
- **Between-child and within-child correlations** (`between_child_corr`, `within_child_corr`, `reading_between_vs_within`). For each pair of measures, both calculations use waves 1 to 3 where the child has both scores. The between-child correlation compares children's mean scores. The within-child correlation compares departures from each child's means among children with at least two paired waves. Children with more paired waves contribute more observations to the within-child correlation. The table `between_within_pair_counts.csv` gives the number of children and rows for each pair.
- **Baseline-adjusted gain correlations** (`rtm_partial_{pooled,group1,group2,group3}` and `raw_baseline_gain_*`). Each cell relates a predictor's wave-1 level to the outcome's change from wave 1 to wave 3. The adjusted calculation removes the linear association of the outcome's wave-1 level from both variables. The diagonal is undefined because this adjustment removes all variation in the predictor. Baseline adjustment cannot eliminate measurement error or unmeasured confounding.
- **Age and word-reading gain** (`age_within_group_check`). The plot compares correlations before and after adjustment for baseline word reading in each study group and across groups. With the archived data, 77 children contribute to the pooled estimate. The registered model `lrp-rlm-adj-001` uses additional covariates and a different set of children.

The catalogue labels the groups Down syndrome (1), Average readers (2) and Reading-matched (3). The script uses Pearson correlations for these descriptive associations. Group composition, differences in measurement and other sources of confounding can affect the estimates.

## `cross_cohort_replication.py` — matched RLI/Byrne replication (#409)

Runs the same deliberately simple estimator in both cohorts for three exploratory questions: baseline age and verbal memory as predictors of baseline-adjusted later word reading, and the stable child-level receptive-vocabulary–word-reading correlation after removing group-by-wave means. It re-estimates each association rather than combining coefficients from cohort-specific Bayesian models with different adjustment sets and scales.

```bash
uv run python scripts/exploratory/cross_cohort_replication.py
```

Writes a tidy audit table plus separate PNG, SVG and CSV forest artefacts under `output/exploratory/cross_cohort/`. Regression variables are standardised within cohort; bounded scores receive a Haldane–Anscombe corrected logit; uncertainty is an 89% equal-tailed percentile interval from 2,000 child bootstraps stratified by study group. The stable-correlation analysis uses balanced waves 1–3 in each cohort.

The directions can be compared, but the magnitudes must not be pooled: RLI and Byrne use different reading and memory instruments, different follow-up spans and study groups with different meanings. The Byrne source lineage was reconciled on 2026-08-16, so fresh outputs clear that input gate and record the checksum-bound source note. These remain adjusted or descriptive associations, not causal estimates, and input confirmation does not remove the design and comparability limits.
