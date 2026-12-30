# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Check what each mechanism model adjusts for against the causal graph.

Each test builds the model and reads the inputs that its outcome depends on, so a
covariate that was declared but never reached the model shows up. No model is fitted.

A pass means that the adjustment is right if ``dag/dag-language-reading.dagitty`` is
right and latent general ability (``GA``) does not confound the effect. The models
make no such claim: they report adjusted associations.

``notes/20261230-mechanism-causal-graph-check.md`` explains the six models that fail.
"""

from __future__ import annotations

import dataclasses
import warnings
from pathlib import Path

import pytest
from axiotypic.causal import CausalGraph, Check, Code
from axiotypic.causal.pymc import model_inputs

from language_reading_predictors.statistical_models.context import ModelSpec
from language_reading_predictors.statistical_models.measures import DAG_SYMBOL
from language_reading_predictors.statistical_models.mechanism import (
    MechanismRunPlan,
    build_mechanism_for_plan,
    resolve_mechanism_plan,
)
from language_reading_predictors.statistical_models.registry import discover_models

DAG = Path(__file__).resolve().parents[2] / "dag" / "dag-language-reading.dagitty"
GRAPH = CausalGraph.from_dagitty(DAG.read_text(encoding="utf-8")).without_latent("GA")

# Modelling symbol or covariate -> graph variable.
VARIABLES = DAG_SYMBOL | {
    "TE": "TE",
    "TR": "TR",
    "A": "A",
    "G": "IG",
    "hs": "HS",
    "attend": "IS",
    "erbto": "RW",
    "deapp_c": "SP",
}

# Inputs with no variable in the one-wave graph.
NOT_IN_GRAPH = {
    "own_pre_logit",  # the outcome's own earlier score
    "phase_idx",
    "child_idx",
    "blocks_adj",  # measured ability, which is a proxy for GA and not GA itself
    "objass_c_adj",
}

# The moderator is a skill that the exposure affects, so holding it fixed removes part
# of the effect. It also opens paths through the moderator's other causes.
DOWNSTREAM_MODERATOR = {
    "lrp-rli-mech-061": "PA",
    "lrp-rli-mech-063": "NW",
    "lrp-rli-mech-072": "PA",
    "lrp-rli-mech-161": "PA",
    "lrp-rli-mech-163": "NW",
    "lrp-rli-mech-172": "PA",
}

# Negative controls: the graph has no path from letter sounds to oral language.
ORAL_LANGUAGE = {"R", "E", "T", "F"}

SPECS: dict[str, ModelSpec] = {
    model_id: module.SPEC
    for model_id, module in discover_models().items()
    if isinstance(getattr(module, "SPEC", None), ModelSpec) and module.SPEC.kind == "mechanism"
}


def _variable(name: str, plan: MechanismRunPlan) -> str:
    """The graph variable that a model input holds, or the input's own name if there is none."""
    symbols = {
        "f_mech": plan.mechanism_symbol,
        "z_mech_logit": plan.mechanism_symbol,
        "mech_child_mean": plan.mechanism_symbol,
        "mech_within_dev": plan.mechanism_symbol,
        "z_moderator": plan.moderator_symbol,
        "A_std": "A",
    }
    symbol = symbols.get(name) or name.removesuffix("_post_logit").removesuffix("_adj").removesuffix("_missing")
    return VARIABLES.get(symbol, name)


def _check(spec: ModelSpec) -> Check:
    plan = resolve_mechanism_plan(spec)
    run = plan.run_plan
    model = build_mechanism_for_plan(plan).model
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        names = model_inputs(model, run.observation_node)

    # An HSGP curve holds its exposure in an unnamed basis array, not in pm.Data. So
    # model_inputs warns about one array, and the exposure is named here instead.
    curve = "f_mech" in model.named_vars
    assert ["depends on 1 array(s)" in str(w.message) for w in caught] == [True] * curve
    inputs = {name: _variable(name, run) for name in (*names, *["f_mech"] * curve)}

    planned = [s for s in (*run.confounders, *run.adjust_for, run.moderator_symbol) if s]
    return GRAPH.total_effect(VARIABLES[run.mechanism_symbol], VARIABLES[run.outcome_symbol]).check_model(
        inputs,
        declared={VARIABLES[s.removesuffix("_missing")] for s in planned},
        other=NOT_IN_GRAPH & set(inputs),
    )


@pytest.mark.parametrize("model_id", SPECS)
def test_the_adjustment_matches_the_graph(model_id: str) -> None:
    spec = SPECS[model_id]
    if model_id in DOWNSTREAM_MODERATOR:
        expected = {Code.BLOCKED_CAUSAL_PATH, Code.OPENED_COLLIDER}
    elif spec.mechanism_symbol == "L" and spec.outcome_symbol in ORAL_LANGUAGE:
        expected = {Code.NO_CAUSAL_PATH}
    else:
        expected = set()

    check = _check(spec)

    assert check.codes == expected, str(check)
    assert check.passed == (model_id not in DOWNSTREAM_MODERATOR)


def test_the_exceptions_name_registered_models() -> None:
    assert DOWNSTREAM_MODERATOR.keys() <= SPECS.keys()


@pytest.mark.parametrize("model_id", DOWNSTREAM_MODERATOR)
def test_a_downstream_moderator_is_the_reason_for_a_failure(model_id: str) -> None:
    blocked = next(f for f in _check(SPECS[model_id]).findings if f.code == Code.BLOCKED_CAUSAL_PATH)
    assert blocked.variables == (DOWNSTREAM_MODERATOR[model_id],)


def test_a_missing_confounder_fails_and_names_the_path() -> None:
    spec = SPECS["lrp-rli-mech-056"]
    without_memory = dataclasses.replace(spec.model_settings, adjust_for=("hs", "hs_missing"))

    check = _check(dataclasses.replace(spec, model_settings=without_memory))

    assert not check.passed
    back_door = next(f for f in check.findings if f.code == Code.OPEN_BACK_DOOR)
    assert back_door.path == "RV <- RW -> TE -> WR"
    assert "RW" in back_door.variables
