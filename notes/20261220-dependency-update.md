> [!NOTE]
> Drafted by a LLM-based AI tool (Codex/GPT-6).

# Dependency update, 20 December 2026

The Python lock selects [dse-research-utils 0.19.6](https://github.com/dseinternational/research/releases/tag/v0.19.6), PyMC 6.5.1 and h5netcdf 1.9.0. It also updates Filelock, Ruff and ty. The notebook stack moves to JupyterLab 4.7.0 and Notebook 7.7.0, which bring in HTTPX2 and HTTPCore2 through their dependencies. The upgraded JupyterLab and Notebook commands both reported the expected versions. The installed research library reports version 0.19.6 at the commit in the lockfile, `e2eb0a1d0134b4f42c01317c4ea709e209197fc0`.

The Markdown tools move to [Node.js 26.15.1](https://nodejs.org/en/blog/release/v26.15.1), [pnpm 12.30.1](https://github.com/pnpm/pnpm/releases/tag/v12.30.1) and [Prettier 3.10.3](https://github.com/prettier/prettier/releases/tag/3.10.3). The CSpell package is current at 10.7.0. The lockfile updates its dictionaries and other indirect dependencies. All four GitHub Actions and the shared Quarto theme and font release are current.

## Compatibility

The project constructs Hilbert-space Gaussian processes through the shared library, which handles the [PyMC 6.5.1 API change](https://github.com/pymc-devs/pymc/releases/tag/v6.5.1). PyTensor reported 64-bit floating-point precision in the test environment. The [trace reuse check](../src/language_reading_predictors/statistical_models/run_metadata.py) compares the saved environment with the current one, including the `uv.lock` checksum. Fits saved under the previous lock require a compatible environment for trace reuse.

Python stays on the 3.14 series. The current h5py 3.16.0 distribution still has no Python 3.15 wheels. PyMC requires Cachetools below 8. The latest `numpy-typing-compat` requires NumPy 2.6 or its release candidate, while the locked Numba requires NumPy below 2.6.
