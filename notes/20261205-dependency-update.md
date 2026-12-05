> [!NOTE]
> Drafted by a LLM-based AI tool (Codex/GPT-6).

# Dependency update, 5 December 2026

The Python lockfile advances 12 packages, including xarray 2026.12.0, JupyterLab 4.6.7, Notebook 7.6.6, pandas-stubs 3.1.2.261202 and ty 1.2.0. The new pandas type declarations flag `DataFrame.iterrows()` as deprecated. The affected report builders now read each row as a dictionary of column names and values. The reporting and type-coverage tests passed. [xarray release notes](https://docs.xarray.dev/en/stable/whats-new.html#v2026-12-0-dec-3-2026).

The lockfile updates to CSpell 10.7.0, Prettier 3.10.2 and pnpm 12.26.0. CI updates the uv setup action to 10.4.2. The two APA citation styles incorporate the latest upstream revision and retain the local comment typo fix. Both styles passed a Pandoc citation and bibliography check with an entry from the report. [Citation style revision](https://github.com/citation-style-language/styles/commit/3c6698d791a83016d699f50cbbea857f6ee3d2f8).

PyMC and the shared research library require PyTensor below 3.4. The selected PyTensor release caps Numba at 0.68.0. PyMC requires Cachetools below 7, and the Microsoft Authentication Library requires Cryptography below 51. The project stays on Python 3.14 because PyMC and the selected PyTensor release both declare support below 3.15. In an isolated Python 3.15 install on macOS, uv tried to build nutpie from source and the build failed with the installed Rust compiler. [PyMC metadata](https://pypi.org/pypi/pymc/6.4.0/json), [PyTensor metadata](https://pypi.org/pypi/pytensor/3.3.8/json).

In the Node lockfile, `chalk-template` requires Chalk 5 and `global-directory` pins Ini to 6.0.0. Flatted 3.6.1 was less than one day old when pnpm refreshed the lockfile, so the lockfile selects 3.6.0 under pnpm's default minimum release age. [pnpm dependency resolution settings](https://pnpm.io/settings#dependency-resolution).
