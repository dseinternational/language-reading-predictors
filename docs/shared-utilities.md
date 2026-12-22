> [!NOTE]
> Drafted by a LLM-based AI tool (Codex/GPT-6).
>
> Figure colour guidance added by a LLM-based AI tool (Claude Code/Opus 5.5).
>
> December dependency guidance added by a LLM-based AI tool (Codex/GPT-6).
>
> ArviZ 1.4 guidance added by a LLM-based AI tool (Claude Code/Opus 5.6).

# Shared research utilities

`dse-research-utils` supplies the scientific dependencies and shared sampling, diagnostic, figure and file helpers. [pyproject.toml](../pyproject.toml) declares the selected Git tag and extras. `uv.lock` records the resolved environment. Install that environment with `uv sync --locked`.

For local library development, use the sibling path source described in `pyproject.toml`. Restore the published source and regenerate the lock before proposing a release dependency change.

When upgrading the library, read its release and migration notes for the selected tag. The [0.17 migration guide](https://github.com/dseinternational/research/blob/v0.17.0/docs/migrating-to-0.17.md) covers public diagnostics and file-permission helpers used by this project. Check the installed distribution against the lock, run the affected tests and record any change that can affect saved-fit reuse.

The [0.19.5 migration guide](https://github.com/dseinternational/research/blob/v0.19.5/docs/migrating-to-0.19.md) covers changes to numeric types in PyTensor 3.4, periodic Gaussian processes in PyMC 6.5 and feature selection in scikit-learn 1.10. See the [12 December checks](../notes/20261212-dependency-update.md) for the models we compared and the limits on reusing saved fits.

The 0.19.6 update moves to PyMC 6.5.1 and h5netcdf 1.9.0. PyMC removed its `drop_first` argument for Hilbert-space Gaussian processes (HSGPs). This repository calls the shared library, whose factory retains that argument and the associated coefficient layout. See the [upstream upgrade notes](https://github.com/dseinternational/research/blob/v0.19.6/docs/migrating-to-0.19.md) and the [20 December dependency record](../notes/20261220-dependency-update.md).

The lock selects ArviZ 1.4, which computes tail effective sample size at the ends of the reported 89% interval. Compare tail values only between fits made with the same ArviZ version. dse-research-utils 0.19.7 makes ArviZ 1.4 its minimum and does not change the library's own code. Version 1.4 also corrects row labels in summaries of variables with different dimension orders, which affected some saved diagnostic tables. See the [22 December checks](../notes/20261222-dependency-update.md).

Version 0.18.0 takes figure colours from the DSE design tokens ([dseinternational/research#121](https://github.com/dseinternational/research/pull/121)); its [migration guide](https://github.com/dseinternational/research/blob/v0.18.0/docs/migrating-to-0.18.md) lists the changes. Take colours from `dse_research_utils.plot.styles` and name them by role in each module, such as `_INTERVENTION_COLOR = CHART_COLOURS[0]`. This project draws the immediate intervention arm in `CHART_COLOURS[0]` (blue) and the wait-list control arm in `CHART_COLOURS[1]` (orange) in every figure. Model and posterior summaries are blue and observed values drawn over them are `CHART_COLOURS[2]` (green), with their own marker. Harm, negligible and benefit take `diverging_palette(3)`, low end first: orange, grey and blue. Signed matrices, such as Spearman correlations, use the diverging scale centred on zero (`plot_heatmap(..., centre=0.0)`); non-negative ones use the sequential scale. The design language allows six categorical series, so `categorical_palette(n)` raises an error for more than six unless a matplotlib `palette` is named. Draw text in `TEXT_COLOUR` or `MUTED_TEXT_COLOUR`, never in a chart colour. The `COLOUR_*` names are deprecated.

Keep historical fit manifests and recorded environments intact. An environment upgrade does not certify old fits under current methods or release rules. Follow the [refit runbook](runbooks/full-statistical-model-refit.md) when new sampling or revalidation is required.
