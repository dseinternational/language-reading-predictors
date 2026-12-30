> [!NOTE]
> Drafted by a LLM-based AI tool (Claude Code/Opus 5.6).

# A model in .NET

This folder holds a .NET version of one model, `lrp-rli-did-012`. It uses the [Axiotypic](https://github.com/axiotypic/axiotypic-dotnet) libraries to prepare the data, fit the model and write the report in one run. There is no separate render step and it needs neither Python nor Quarto.

It is a trial. The [Python version](../../docs/models/README.md) remains the one to cite. The [note of 30 December 2026](../../notes/20261230-dotnet-did-012.md) compares the two.

## Run it

Install the .NET SDK that [global.json](global.json) names. Then, from this folder:

```bash
dotnet run -c Release --project src/LanguageReadingPredictors
```

The report appears in the terminal as the run proceeds. The run also writes these files to `output/dotnet/lrp-rli-did-012/`:

| File                    | Contents                                                        |
| ----------------------- | --------------------------------------------------------------- |
| `report.html`           | The report as one file, with its figures inside                 |
| `report.md`, `images/`  | The same report in Markdown, with its figures beside it         |
| `quantities.csv`        | The estimate and intervals of every reported quantity           |
| `predictive_checks.csv` | The observed and simulated value of each predictive check       |
| `key_findings.json`     | The sentences under "Key findings"                              |
| `run.json`              | The data, settings and versions, and how much the priors matter |
| `fit.axiotypic`         | Every draw, to write the report again without another fit       |

The report gives no results if a sampling check fails, or if the prior drives the effect at t2 and the scores do not. It says why. The run then removes the results and figures of any earlier run and ends with exit code 2.

Add options after `--`:

- `--quick` uses fewer draws, to check a change to the program. It writes to `output/dotnet/lrp-rli-did-012-quick/`. Do not cite its results.
- `--report-only` writes the report again from the saved draws. It stops if the data file has changed. The draws do not record the model, so fit again after you change `CrossoverModel.cs`.
- `--compare <file>` compares the estimates with the saved Python fit. Use `test/LanguageReadingPredictors.Tests/python-reference.csv`.

## Test it

```bash
dotnet test --solution LanguageReadingPredictors.slnx -c Release
```

One test fits the model in full and compares 179 values with the Python fit. Continuous integration runs every test on Linux with an Arm processor.

## Change the report

`CrossoverReport.cs` sets the order of the sections and writes their text, tables and figures. Sections appear in the order in which the code creates them, but the code can fill them in any order. This is how the key findings come first although they need the results.

`CrossoverModel.cs` defines every reported quantity by name. The prior, the posterior and the sampling checks all use that one definition.
