> [!NOTE]
> Drafted by a LLM-based AI tool (Codex/GPT-6).

# Model catalogue and script checks, 26 December 2026

The [model catalogue](../docs/models/README.md) listed the comparison without an age interaction for `lrp-rli-mech-073` after its [retirement in July](202607251500-mech-hsgp-reparameterisation.md). A test now checks that the retired number and alias stay unavailable. The catalogue also covers the missing growth and mediation companions, the block 2 vocabulary models, the ranking and measurement checks and all RLI score limits.

Two scripts tried to import Python modules by their hyphenated command-line names. Both now look up the registered specifications. The vocabulary check reads saved fits. The design analysis refits the nine outcomes used in the [original note](202606261304-evidence-strength-and-rope-reporting.md). Its console summary now labels the outer interval as 89% and shows the inner 50% interval. The old 95% label described the wrong coverage for the values returned by the summary helper.

The checks used temporary NetCDF files for the vocabulary models and synthetic posterior draws for the design analysis. They exercise lookup and reporting without producing new study estimates. The Windows test run used `NUMBA_CPU_NAME=sandybridge`. No model specification, data file, stored fit or historical figure was changed.
