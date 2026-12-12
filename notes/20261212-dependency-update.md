> [!NOTE]
> Drafted by a LLM-based AI tool (Codex/GPT-6).

# Dependency update, 12 December 2026

The Python lockfile updates 16 packages, including [dse-research-utils 0.19.5](https://github.com/dseinternational/research/releases/tag/v0.19.5), PyMC 6.5.0, PyTensor 3.4.1, Numba 0.68.1 and scikit-learn 1.10.0. The installed library and its package metadata both report version 0.19.5 at commit `0fe01c3ed15ff543db2c3ee9aae9e472ed6e04b8`. The Node.js pin moves to the [26.15.0 security release](https://nodejs.org/en/blog/release/v26.15.0) and pnpm to 12.29.0.

## Checks on model outputs

The [migration guide](https://github.com/dseinternational/research/blob/v0.19.5/docs/migrating-to-0.19.md) flags changes to calculations with 32-bit floating-point numbers. PyTensor used 64-bit floating-point numbers by default in the test environment. The fit pipelines do not use the other affected features, which include PyMC's periodic Gaussian process approximation and scikit-learn's histogram gradient boosting and quantile transformer.

We ran two development fits before and after the update on the same Mac with Python 3.14.10. All eight CSV files for the LightGBM model `lrp-rli-gbg-001` matched byte for byte, including predictions for children held out of training.

Both runs of the statistical model `lrp-rli-itt-007` passed the sampling checks with zero divergent transitions. Fourteen of 21 CSV files matched byte for byte, including the rows used for analysis. Only numbers differed in the other seven files. The largest absolute difference in the predicted effect table was less than 0.000001 score points.

These checks cover two development fits. The [trace reuse check](../src/language_reading_predictors/statistical_models/run_metadata.py) compares the saved environment with the current one. The environment record includes the checksum of `uv.lock`, so a trace from the previous environment fails that check after the update. We left stored fits and their environment records unchanged.

## Versions retained

Python stays at 3.14. A trial resolution for Python 3.15 with source builds disabled found no compatible prebuilt h5py 3.16.0 package for Linux x86-64. PyMC requires Cachetools below 8. The latest `numpy-typing-compat` requires NumPy 2.6 or its release candidate, while the shared library requires NumPy below 2.6.

In the Node.js lockfile, `global-directory` requires `ini` 6.0.0 and `chalk-template` requires Chalk 5. Version 1.0.1 of `@streetsidesoftware/auto-resolve-map` was less than a day old when pnpm checked for updates.
