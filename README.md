> [!NOTE]
> Setup and contributor guidance reorganised by a LLM-based AI tool (Codex/GPT-6).
>
> Shared report theme and font setup updated by a LLM-based AI tool (Codex/GPT-6).
>
> pnpm setup updated by a LLM-based AI tool (Codex/GPT-6).
>
> Conciseness edits by a LLM-based AI tool (Codex/GPT-6).

> [!NOTE]
> Font requirements added by a LLM-based AI tool (Claude Code/Opus 5.5).
>
> Type-checking and editor setup added by a LLM-based AI tool (Claude Code/Opus 5.5).

# Predictors of progress in language and reading skills for children with Down syndrome

> [!WARNING]
> This is work in progress. All data and models are preliminary.

## About this study

Children with Down syndrome experience delays in language and reading development. Understanding the factors associated with better outcomes may help families and practitioners choose teaching strategies and interventions.

We analyse language, reading and related measures from the [Reading and Language Intervention (RLI) trial](https://www.down-syndrome.org/resources/reading-language-intervention/). Earlier publications report the [randomised trial](https://doi.org/10.1111/j.1469-7610.2012.02557.x), [speech production accuracy](https://doi.org/10.1111/jir.12890) and [teaching of blending skills](https://doi.org/10.1177/0265659012474674).

We first use gradient boosting, which combines decision trees, to identify variables that help predict gains and achievement levels. Bayesian models then estimate treatment contrasts and adjusted associations, with probability distributions that describe their uncertainty. [METHODS.md](METHODS.md) explains the methods and limits on causal interpretation.

## Documentation

Use the [documentation guide](docs/README.md) to find the model catalogue, a worked example, the publication runbook and dated decisions.

## Getting started

### Install the Python environment

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), which also provides Python. Clone the repository and install the locked environment:

```bash
git clone https://github.com/dseinternational/language-reading-predictors.git
cd language-reading-predictors
uv sync --locked
```

The lock fetches `dse-research-utils` from GitHub. For local development of that library, use the sibling path source described in `pyproject.toml`.

Supported platforms are Linux (x86-64 and arm64), Apple Silicon macOS, and Windows (x86-64). The platform constraints are in `pyproject.toml`.

### Fitting models

Run Python commands with `uv run` from the repository root. These examples fit one model in each analysis layer and show the reviewed single-model tuning budget:

```bash
uv run python scripts/fit_model.py lrp-rli-gbg-001 --config dev
uv run python scripts/fit_statistical_model.py lrp-rli-itt-001 --config dev
uv run python scripts/tune_model.py lrp-rli-gbg-001 --n-trials 150
```

Fits write under `output/` by default. Override the root with `--output-dir` or `DSE_LRP_OUTPUT_DIR`. The command option takes precedence. For publication fits, follow the [full refit runbook](docs/runbooks/full-statistical-model-refit.md).

Install the system [Graphviz](https://graphviz.org/) `dot` binary to draw model graphs. Use `brew install graphviz`, `apt install graphviz` or `winget install Graphviz.Graphviz`.

Figures and model graphs use [Noto Sans](https://fonts.google.com/noto/specimen/Noto+Sans) and [Noto Sans Math](https://fonts.google.com/noto/specimen/Noto+Sans+Math). Install them with `brew install --cask font-noto-sans font-noto-sans-math`, `sudo apt install fonts-noto-core`, or from Google Fonts on Windows. Refresh matplotlib's font list by deleting `fontlist-*.json` from its cache directory, which `uv run python -c "import matplotlib; print(matplotlib.get_cachedir())"` prints. Figures fall back to available system fonts.

### Creating reports

Install [Quarto](https://quarto.org/docs/get-started/). Add `--render` to a fit command to render its model report. For the draft integrated report, use `quarto preview docs/report/` or `quarto render docs/report/`. The book renders to HTML, DOCX and PDF. The PDF build uses LuaLaTeX and bundles its fonts. See the [report and theme guide](docs/README.md#reports-and-dated-findings).

## Contributing

We welcome collaborators to develop models, interpret findings, contribute data and explore further datasets or methods. Read the [contributor instructions](AGENTS.md) for code ownership, documentation conventions and pre-commit checks.

Use [fnm](https://github.com/Schniz/fnm) for the Node.js version in `.nvmrc` and install [pnpm](https://pnpm.io/installation). `packageManager` in `package.json` pins pnpm.

```bash
fnm install
fnm use
pnpm install --frozen-lockfile
uv run pytest
```

Check types with `uv run ty check`, which CI also runs. [ty](https://docs.astral.sh/ty/) reads its settings and exemptions from `pyproject.toml`. In VS Code, install the recommended ty and Ruff extensions. The workspace settings run ty from `.venv` as the language server, so the editor reports the same problems as CI.

## License

- Code uses the GNU Affero General Public License, version 3 or later (`AGPL-3.0-or-later`). See the [package metadata](pyproject.toml) and source-file headers.
- Documentation, reports and papers use Creative Commons Attribution 4.0 International (`CC BY 4.0`). See [docs/LICENSE](docs/LICENSE).
- Data use Creative Commons Attribution 4.0 International (`CC BY 4.0`). See [data/LICENSE](data/LICENSE).
