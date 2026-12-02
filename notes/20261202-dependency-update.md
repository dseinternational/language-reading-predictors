> [!NOTE]
> Drafted by a LLM-based AI tool (Codex/GPT-6).

# Dependency update, 2 December 2026

The Python lockfile updates 24 packages, including pandas 3.1.2, Polars 2.2.0 and Ruff 0.17.6. The Node.js pin advances to 26.14.0, pnpm to 12.25.1 and CSpell to 10.6.0. CI updates the Node and uv setup actions. The shared research library and the copied Quarto theme, fonts and licences are already on the latest published tags. [Pandas release notes](https://pandas.pydata.org/docs/whatsnew/v3.1.2.html), [Polars release notes](https://github.com/pola-rs/polars/releases/tag/py-2.2.0), [Node.js release notes](https://nodejs.org/en/blog/release/v26.14.0).

PyMC and the shared research library require PyTensor below 3.4, so the analysis environment stays on Python 3.14. PyTensor 3.3.8 caps Numba at 0.68.0, PyMC requires Cachetools below 7, and the Microsoft Authentication Library requires Cryptography below 51. In the Node lockfile, `global-directory` pins `ini` to 6.0.0. CSpell 10.7.0 and `fast-equals` 6.4.3 were inside pnpm's one-day minimum release age when the lockfile was refreshed. [pnpm dependency resolution settings](https://pnpm.io/settings#dependency-resolution).

The study data loader produced identical values, data types, categories and missing-value counts with pandas 3.1.1 and 3.1.2 across all 216 rows and 146 columns.
