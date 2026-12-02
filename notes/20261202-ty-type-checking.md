> [!NOTE]
> Drafted by a LLM-based AI tool (Claude Code/Opus 5.5).

# Type checking moves from mypy to ty, 2 December 2026

A type checker reads the code without running it and reports calls that pass the wrong kind of value, such as text where a number is expected or a possibly missing value where one is required. These checks do not change any model, estimate or report. They catch mistakes in the analysis code before a fit runs.

## Decision

[ty](https://docs.astral.sh/ty/) 1.0.0 from Astral replaces mypy 2.4.1 as the package type checker. Run `uv run ty check`. CI runs the same command, and the shared VS Code settings run the same ty as the editor's language server. Editor and CI therefore report the same problems.

Three reasons support the change:

- mypy skipped imported modules (`follow_imports = "skip"`) and treated everything a module imported as unknown. ty reads the imported code, so it checks values that cross module boundaries. It found 26 problems in 14 modules that mypy had passed.
- ty checks the package in under half a second on the Windows development machine, so the editor can check as code is typed.
- ty, uv and Ruff come from the same developer and read their settings from `pyproject.toml`.

## Annotation requirement

mypy also required every function to declare the types of its parameters and return value (`disallow_untyped_defs` and `disallow_incomplete_defs`). ty has no such rule. Ruff's `ANN0` and `ANN2` rules now enforce it in the package, and `mypy-init-return` keeps mypy's allowance for `__init__`. The existing CI lint step runs them. Before the switch, these rules found unannotated functions only in modules that mypy already exempted, so the requirement is unchanged for every other module.

## Exemptions

The single mypy list switched off every check for 95 modules. It is now split into two lists in `pyproject.toml`:

- 69 modules with type errors are exempt from ty through one `[[tool.ty.overrides]]` entry.
- 47 modules with unannotated functions are exempt from the Ruff `ANN` rules through `[tool.ruff.lint.per-file-ignores]`.

A module in only one list is still checked by the other tool. Of the 95 modules, 11 are now fully checked and 15 more are now type-checked. `tests/test_type_coverage.py` runs each tool with its exemptions disabled. It fails if a listed module has become clean or if an unlisted module fails, so both lists can only shrink. Without exemptions, ty reports 651 problems in the 69 exempt modules. Most are arguments whose type does not match the declared parameter (394) or attributes read from values that may be missing (144).

## Fixes in previously checked modules

The 26 problems in the 14 newly failing modules were fixed rather than exempted. None changes a model graph or a reported value.

- PyMC types `pm.Data` as a generic shared variable, which cannot be indexed. The growth and latent change score factories now call `_tensor_data` in `factories/base.py`, which records the tensor type that PyMC returns for array data.
- The leave-one-out refit wrapper now uses the parameter names of ArviZ's `SamplingWrapper`, so calls that pass arguments by name reach its methods.
- The ITT treatment-effect summaries declared numeric values only but also return direction labels. Their return types now include text.
- Six other fixes narrow possibly missing values or correct annotations: `level_factors`, `new_child_predictive`, `model_identity`, `summaries/did`, `summaries/readiness` and `findings/common`.
- Context-manager functions now declare `Generator`, as the standard library type stubs now require. Matplotlib's settings keys and the HSGP basis-version marker are typed explicitly.

Three `# type: ignore` comments used mypy error codes. ty ignores those codes, so two now use ty's syntax and one that ty does not need was removed.

## Settings

`python-platform = "all"` checks code for every supported platform at once. Linux, Windows and macOS targets gave the same number of diagnostics. Warnings fail the check (`error-on-warning`), including unused suppression comments, redundant casts and deprecated calls. The VS Code settings disable Pylance's language server, run ty from `.venv` and report diagnostics for the whole workspace. The `.gitignore` rule for `.vscode/` previously stopped Git from tracking the shared settings and extension files.
