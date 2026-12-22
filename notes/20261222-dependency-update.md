> [!NOTE]
> Drafted by a LLM-based AI tool (Claude Code/Opus 5.6).

# Dependency update, 22 December 2026

The Python lock moves seven packages. [ArviZ](https://github.com/arviz-devs/arviz/releases/tag/v1.4.0) and its base, plots and stats packages go to 1.4.0, PyArrow to 27.0.0, [pyreadstat](https://github.com/Roche/pyreadstat/releases/tag/v1.3.9) to 1.3.9 and [XGBoost](https://xgboost.readthedocs.io/en/latest/changes/v3.5.0.html) to 3.5.0. The pyreadstat release includes a security fix for files that declare a very large number of rows. PyMC, PyTensor, Numba and nutpie are unchanged, so sampling is unaffected.

## Tail effective sample size

Effective sample size (ESS) estimates how many independent draws would carry the same information as the correlated draws from the sampler. Tail ESS applies this to the outer parts of the posterior distribution, which set the limits of a credible interval. The convergence gate requires a tail ESS of at least 400.

ArviZ takes the smaller ESS at two quantiles. Version 1.3.3 used the 11% and 89% quantiles, because it read the configured interval width of 0.89 as a quantile. [Version 1.4 uses the ends of the interval](https://github.com/arviz-devs/arviz-stats/pull/498), which are the 5.5% and 94.5% quantiles. These match the limits we report, so the gate now checks the intended part of the distribution. The threshold stays at 400. [METHODS.md](../METHODS.md) described the quantiles as 5% and 95%, which matched neither version, and is corrected.

## Mislabelled rows in earlier diagnostic tables

ArviZ 1.3.3 could attach values to the wrong row labels when it summarised several variables whose shared dimensions came in different orders. [Version 1.4 stacks each variable in its own order](https://github.com/arviz-devs/arviz-base/pull/238), which fixes this. We compared the means in the saved tables with means calculated directly from the traces.

Of the 276 saved reporting fits, 20 have mislabelled rows in `diagnostics_deterministics.csv`. One of these, `lrp-rli-jm-002`, also has four mislabelled `alpha_phase` rows in `diagnostics.csv`. The affected rows are mostly child-level terms, such as `theta`, `x_latent` and `u_child`. The other affected fits are:

- `lrp-rli-gc-069`, `lrp-rli-gc-070` and `lrp-rli-gc-085`
- `lrp-rli-itt-215`, `lrp-rli-itt-216` and `lrp-rli-itt-315`
- `lrp-rli-jm-001` and `lrp-rli-lcf-001`
- `lrp-rli-lcsm-081`, `lrp-rli-lcsm-082`, `lrp-rli-lcsm-091` and `lrp-rli-lcsm-181`
- `lrp-rli-mm-001`, `lrp-rli-mm-002`, `lrp-rli-mm-101` and `lrp-rli-mm-102`
- `lrp-rlm-jc-001`, `lrp-rlm-jc-002` and `lrp-rlm-jc-102`

Reports show these tables in their technical diagnostics. The traces are correct. The convergence gate uses the largest R-hat and smallest ESS, which do not depend on row labels, so its verdicts stand. We left the saved tables unchanged. They can be rebuilt from the saved traces without refitting. A new test checks that summary labels match their values.

## Checks

We recalculated diagnostics from stored traces with the old and new versions, without changing the stored files.

- The first check used 48 reporting fits, taking up to two of the smallest traces from each model family. It covered variables with at most 30 elements. R-hat and bulk ESS matched in 46 fits. In the other two, version 1.3.3 had attached some values to the wrong rows, as described above. The count of high Pareto k values matched in every fit. Leave-one-out predictive scores matched to rounding error. Power-scaling results matched in the 39 fits where the check ran. No variable fell below 400 for bulk or tail ESS under either version.
- The second check used the 16 fits with the lowest saved ESS among the 276 that record one. Bulk ESS matched. Tail ESS rose in 15 fits and fell from 1,856 to 759 in `lrp-rli-itt-215`. All stayed above 400.
- We ran `lrp-rli-itt-007` and `lrp-rli-mech-058` with the `dev` preset in both environments on Windows, using `NUMBA_CPU_NAME=sandybridge`. Each pair wrote the same set of files. Tail ESS was the only result that changed beyond rounding. The short `dev` run of `lrp-rli-mech-058` failed the convergence gate in both environments, with the same R-hat.

We did not recalculate tail ESS for every stored fit. Saved diagnostics keep the values from the version that produced them. The [trace reuse check](../src/language_reading_predictors/statistical_models/run_metadata.py) compares the `uv.lock` checksum, so fits saved under the previous lock require a compatible environment for trace reuse.

ArviZ 1.4 also warns when the importance weights behind a power-scaling result are unreliable. The warning appears in the fit log and leaves the reported values unchanged.

## Shared library

A second update on the same day moves dse-research-utils from 0.19.6 to [0.19.7](https://github.com/dseinternational/research/releases/tag/v0.19.7). Its minimum versions now match the packages described above. The library's code is unchanged apart from its version number, and no other package in the lock moves, so the checks above still apply. The `uv.lock` checksum changes again, so fits saved between the two updates also need a compatible environment for trace reuse.

## Versions retained

The Node.js packages, Node.js 26.15.1, pnpm 12.30.1, the four GitHub Actions and the shared Quarto theme are current. Python stays on the 3.14 series. PyMC requires Cachetools below 8. The latest `numpy-typing-compat` requires NumPy 2.6, while the locked Numba requires NumPy below 2.6. The current scipy-stubs release requires a version of the `optype` package below 0.20.
