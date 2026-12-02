# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""The type-checking exemption lists can only shrink (#637 stage 4).

ty checks the whole package (``[tool.ty.src]``), so a new module is checked
without anyone adding it to a list, and it resolves what each module imports
rather than treating it as ``Any``. ty does not require annotations, so Ruff's
``ANN0``/``ANN2`` rules do: every function in the package declares its parameter
and return types, as mypy's ``disallow_untyped_defs`` and
``disallow_incomplete_defs`` required before ty replaced mypy.

Modules that are not yet clean are named in two lists in ``pyproject.toml``:

* the ``[[tool.ty.overrides]]`` entry that switches every ty rule off, for
  modules with type errors;
* ``[tool.ruff.lint.per-file-ignores]``, for modules with unannotated functions.

A module in only one list is still checked by the other tool.

An exemption list rots in one direction: a module gets cleaned up as a side effect
of other work and nobody removes its entry, so the list stops describing anything.
These tests run each tool with its exemptions disabled and require the set of
modules that still fail to be exactly the set declared. An entry that has become
clean is a failure, not a harmless leftover.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[1]
PYPROJECT = REPO / "pyproject.toml"
PACKAGE = "src/language_reading_predictors"

#: The one ty override shape that exempts a module.
_EXEMPT_RULES = {"all": "ignore"}


def _tool() -> dict[str, Any]:
    with open(PYPROJECT, "rb") as handle:
        return tomllib.load(handle)["tool"]


def _module(path: str) -> str:
    """Map a source path, relative or absolute and with either separator, to its module."""
    candidate = Path(path.replace("\\", "/"))
    if candidate.is_absolute():
        try:
            candidate = candidate.resolve().relative_to(REPO)
        except ValueError:
            return path
    return (
        candidate.as_posix()
        .removeprefix("src/")
        .removesuffix(".py")
        .replace("/", ".")
        .removesuffix(".__init__")
    )


def _type_exemption_paths() -> list[str]:
    paths: list[str] = []
    for override in _tool()["ty"].get("overrides", []):
        if override.get("rules") == _EXEMPT_RULES:
            paths.extend(override["include"])
    return paths


def _annotation_exemption_paths() -> list[str]:
    ignores = _tool()["ruff"]["lint"].get("per-file-ignores", {})
    return [path for path, codes in ignores.items() if path.startswith(f"{PACKAGE}/") and "ANN" in codes]


def _declared_type_exemptions() -> set[str]:
    return {_module(path) for path in _type_exemption_paths()}


def _declared_annotation_exemptions() -> set[str]:
    return {_module(path) for path in _annotation_exemption_paths()}


def _toml(config: dict[str, Any]) -> str:
    """Write ty settings (top-level values and one level of tables) as TOML.

    JSON scalars and arrays of scalars are valid TOML values, so ``json.dumps``
    writes each value. Anything nested deeper fails loudly rather than being
    dropped from the probe.
    """
    scalars = [f"{json.dumps(k)} = {json.dumps(v)}" for k, v in config.items() if not isinstance(v, dict)]
    tables: list[str] = []
    for section, table in config.items():
        if not isinstance(table, dict):
            continue
        tables.append(f"[{json.dumps(section)}]")
        for key, value in table.items():
            if isinstance(value, dict) or (isinstance(value, list) and any(isinstance(v, dict) for v in value)):
                raise AssertionError(f"the probe cannot copy nested ty setting {section}.{key}")
            tables.append(f"{json.dumps(key)} = {json.dumps(value)}")
    return "\n".join([*scalars, *tables]) + "\n"


def _attributed(reported: list[str]) -> set[str]:
    """Modules named by diagnostics, refusing a parse that names none.

    Both callers compare against this set, and both read an empty set as good
    news: one reports every exemption stale, the other passes having checked
    nothing. So diagnostics that name no package module mean a broken probe,
    not a clean package.
    """
    package = _module(PACKAGE)
    failing = {module for module in map(_module, reported) if module.split(".")[0] == package}
    if reported and not failing:
        raise AssertionError(
            "the probe reported diagnostics it could not attribute to a package module, "
            f"so the exemption checks would be vacuous; first path: {reported[0]}"
        )
    return failing


def _run(args: list[str], *, ok: tuple[int, ...]) -> str:
    result = subprocess.run(args, cwd=REPO, capture_output=True, text=True, check=False)
    # Any other exit code is the tool failing to run, whose empty stdout would
    # otherwise read as "every module is clean".
    if result.returncode not in ok:
        raise AssertionError(
            f"{args[2]} could not run (exit {result.returncode}):\n{result.stdout[-2000:]}\n{result.stderr[-2000:]}"
        )
    return result.stdout


@pytest.fixture(scope="module")
def ty_failing(tmp_path_factory: pytest.TempPathFactory) -> set[str]:
    """Modules ty still reports, with every exemption disabled.

    ty reads a standalone ``ty.toml`` instead of ``pyproject.toml`` when given
    ``--config-file``, so the probe copies every ty setting except the overrides.
    """
    settings = {key: value for key, value in _tool()["ty"].items() if key != "overrides"}
    probe = tmp_path_factory.mktemp("ty-probe") / "ty.toml"
    probe.write_text(_toml(settings), encoding="utf-8")
    # 0 = no diagnostics, 1 = diagnostics.
    stdout = _run(
        [
            sys.executable, "-m", "ty", "check",
            "--config-file", str(probe),
            "--output-format", "gitlab",
            "--no-progress",
        ],
        ok=(0, 1),
    )
    return _attributed([item["location"]["path"] for item in json.loads(stdout)])


@pytest.fixture(scope="module")
def annotation_failing() -> set[str]:
    """Modules with unannotated functions, with every per-file exemption disabled."""
    selectors = [code for code in _tool()["ruff"]["lint"]["select"] if code.startswith("ANN")]
    stdout = _run(
        [
            sys.executable, "-m", "ruff", "check", PACKAGE,
            "--select", ",".join(selectors),
            "--config", "lint.per-file-ignores = {}",
            "--output-format", "json",
            "--no-cache",
            "--exit-zero",
        ],
        ok=(0,),
    )
    return _attributed([item["filename"] for item in json.loads(stdout) if item["code"].startswith("ANN")])


def test_the_package_is_checked_whole_not_by_a_hand_maintained_file_list():
    ty = _tool()["ty"]
    assert ty["src"]["include"] == [PACKAGE]
    # Rules are switched off per module, through the exemption list, never globally.
    assert "ignore" not in ty.get("rules", {}).values()
    # Unused suppressions, redundant casts and deprecated calls fail the check too.
    assert ty["terminal"]["error-on-warning"] is True
    # Every override is a whole-module exemption of a named file. A glob would
    # exempt modules nobody listed.
    for override in ty.get("overrides", []):
        assert override.get("rules") == _EXEMPT_RULES, override
        assert set(override) == {"include", "rules"}, override

    lint = _tool()["ruff"]["lint"]
    assert {"ANN0", "ANN2"} <= set(lint["select"])
    # mypy accepted ``__init__`` without ``-> None`` when its parameters are annotated.
    assert lint["flake8-annotations"]["mypy-init-return"] is True
    # Outside the package the annotation rules are off; inside it, only named files.
    package_wide = {path for path in lint.get("per-file-ignores", {}) if not path.startswith(f"{PACKAGE}/")}
    assert package_wide == {f"!{PACKAGE}/**"}

    for path in [*_type_exemption_paths(), *_annotation_exemption_paths()]:
        assert not re.search(r"[*?\[\]{}]", path), f"exemptions name files, not patterns: {path}"
        assert (REPO / path).is_file(), f"exempted file does not exist: {path}"


def test_ty_passes_as_configured():
    result = subprocess.run(
        [sys.executable, "-m", "ty", "check", "--no-progress"],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-2000:]


def test_every_type_exemption_is_still_needed(ty_failing: set[str]):
    """No entry may outlive the work it stands for."""
    declared = _declared_type_exemptions()
    assert declared, "the ty exemption list is empty — delete the override instead"
    now_clean = sorted(declared - ty_failing)
    assert now_clean == [], (
        "these modules now pass ty; remove them from the [[tool.ty.overrides]] "
        f"exemption list in pyproject.toml: {now_clean}"
    )


def test_nothing_fails_ty_without_being_declared(ty_failing: set[str]):
    """The converse: a failing module must be named, not silently tolerated."""
    undeclared = sorted(ty_failing - _declared_type_exemptions())
    assert undeclared == [], (
        "these modules fail ty but are not exempt — fix them or add them to the "
        f"[[tool.ty.overrides]] exemption list: {undeclared}"
    )


def test_every_annotation_exemption_is_still_needed(annotation_failing: set[str]):
    declared = _declared_annotation_exemptions()
    assert declared, "the annotation exemption list is empty — delete the per-file ignores instead"
    now_clean = sorted(declared - annotation_failing)
    assert now_clean == [], (
        "these modules are now fully annotated; remove their ANN entries from "
        f"[tool.ruff.lint.per-file-ignores] in pyproject.toml: {now_clean}"
    )


def test_nothing_lacks_annotations_without_being_declared(annotation_failing: set[str]):
    undeclared = sorted(annotation_failing - _declared_annotation_exemptions())
    assert undeclared == [], (
        "these modules have unannotated functions but are not exempt — annotate "
        f"them or add them to [tool.ruff.lint.per-file-ignores]: {undeclared}"
    )


def test_registered_model_modules_are_not_exempt():
    """269 of them were unchecked; annotating one delegating call each fixed that.

    Checking them is what caught five specs passing a list where the family
    declares a tuple, and four companions reusing a parent's settings without
    checking the type they narrowed to.
    """
    exempt = _declared_type_exemptions() | _declared_annotation_exemptions()
    exempt_models = sorted(m for m in exempt if ".lrp_" in m)
    assert exempt_models == [], exempt_models
