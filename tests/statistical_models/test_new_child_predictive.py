# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""New-child prediction target and its two estimators (#626).

The joint families declared ``loo_unit="child"`` long before anything checked that a
child-aggregated PSIS-LOO actually answered a new-child question. Where a model carries
a child-level latent it does not: the importance weights reweight a posterior in which
the held-out child's own random effect is still fitted to its own data.

These tests require every joint family to declare a target and every child latent
variable. They also require predictive estimates to be withheld when Pareto-k or
split-batch stability checks fail. Agreement between batches does not bound
integration error.
"""

from __future__ import annotations

from language_reading_predictors.statistical_models.factories import historical as _historical_factory
from language_reading_predictors.statistical_models.factories import joint as _joint_factory
from language_reading_predictors.statistical_models.factories import joint_mechanism as _joint_mechanism_factory


import math
import types

import numpy as np
import pandas as pd
import pymc as pm
import pytest
import xarray as xr

from language_reading_predictors.statistical_models.family_registry import (
    descriptor_for,
)
from language_reading_predictors.statistical_models.new_child_kfold import (
    KFoldPlan,
    _child_groups,
    _fold_assignment,
    _transplant,
)
from language_reading_predictors.statistical_models.new_child_predictive import (
    PREDICTION_TARGET_NEW_CHILD,
    NewChildEvidenceUnavailable,
    NewChildPlan,
    NewChildValidation,
    child_row_maps,
    verify_child_latents,
)
from language_reading_predictors.statistical_models.registry import discover_models

#: Families whose fits carry a child unit and therefore must declare a target.
JOINT_KINDS = ("joint", "joint_mechanism", "historical_joint")


def _plan_for(model_id: str):
    spec = discover_models()[model_id].load().SPEC
    return descriptor_for(spec.kind).resolver()(spec)


def _registered(kind: str) -> list[str]:
    out = []
    for model_id, lazy in discover_models().items():
        spec = getattr(lazy.load(), "SPEC", None)
        if spec is not None and spec.kind == kind:
            out.append(model_id)
    return out


# --------------------------------------------------------------------------------
# The declaration
# --------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", JOINT_KINDS)
def test_every_joint_family_model_declares_a_prediction_target(kind):
    """No registered joint fit may leave its out-of-sample target implicit.

    ``historical_joint`` used to record the target as
    ``undeclared_prediction_target_not_implemented``; that is the state this forbids
    coming back, for any of the three families.
    """
    model_ids = _registered(kind)
    assert model_ids, f"no registered {kind} models to check"
    for model_id in model_ids:
        plan = _plan_for(model_id)
        assert plan.prediction_target == PREDICTION_TARGET_NEW_CHILD, model_id
        declared = plan.new_child_plan()
        assert declared.child_dims, f"{model_id} declares no child dimension"
        assert declared.observed_nodes, f"{model_id} declares no likelihood node"


def test_an_unimplemented_target_is_refused_rather_than_relabelled():
    """Declaring the other target must fail, not quietly reuse the new-child engine."""
    with pytest.raises(ValueError, match="not implemented"):
        NewChildPlan(prediction_target="new_occasion_known_child", child_dims=("obs_id",))


def test_an_unknown_target_is_refused():
    with pytest.raises(ValueError, match="prediction_target must be one of"):
        NewChildPlan(prediction_target="whatever", child_dims=("obs_id",))


def test_a_plan_must_name_a_child_dimension():
    with pytest.raises(ValueError, match="child_dims"):
        NewChildPlan()


def test_the_recipe_records_the_target():
    """``model_recipe.md`` is where a reader looks; the target has to be in it."""
    plan = _plan_for("lrp-rli-itt-012")
    recipe = plan.recipe_markdown(title="x")
    assert "prediction target: new_child" in recipe.lower()


# --------------------------------------------------------------------------------
# Failing closed on the latent declaration
# --------------------------------------------------------------------------------


def _toy_model(with_child_latent: bool) -> pm.Model:
    coords = {"obs_id": np.arange(4), "outcome": ["A"]}
    with pm.Model(coords=coords) as model:
        alpha = pm.Normal("alpha", 0.0, 1.0, dims="outcome")
        eta = alpha[None, :] * np.ones((4, 1))
        if with_child_latent:
            u = pm.Normal("u_z", 0.0, 1.0, dims=("obs_id", "outcome"))
            eta = eta + u
        pm.Binomial(
            "y_post",
            n=10,
            p=pm.math.sigmoid(eta).ravel(),
            observed=np.array([3, 4, 5, 6]),
            dims="obs_id",
        )
    return model


def test_an_undeclared_child_latent_fails_the_run():
    """The defect #626 is about: a child effect left at its fitted value.

    Silence here is what turns a new-child label into a conditional number, so the
    check refuses rather than warning.
    """
    model = _toy_model(with_child_latent=True)
    plan = NewChildPlan(child_dims=("obs_id",), latent_vars=())
    with pytest.raises(ValueError, match="not declared child latents"):
        verify_child_latents(model, plan)


def test_a_declared_latent_that_is_not_a_free_variable_fails():
    model = _toy_model(with_child_latent=False)
    plan = NewChildPlan(child_dims=("obs_id",), latent_vars=("u_z",))
    with pytest.raises(ValueError, match="not free random variables"):
        verify_child_latents(model, plan)


def test_a_model_with_no_child_latent_declares_none_and_passes():
    """The identity case: no child latent means conditional and marginal coincide."""
    model = _toy_model(with_child_latent=False)
    plan = NewChildPlan(child_dims=("obs_id",), latent_vars=())
    assert verify_child_latents(model, plan) == ()


def test_the_joint_family_declares_its_residual_block_exactly_when_it_is_on():
    """``u_z`` exists only with the LKJ block; the declaration has to track it."""
    off = _plan_for("lrp-rli-itt-012").new_child_plan()
    on = _plan_for("lrp-rli-itt-215").new_child_plan()
    assert off.latent_vars == ()
    assert on.latent_vars == ("u_z",)


def test_the_historical_joint_family_declares_both_latent_levels():
    """The within-child block adds a second latent; a design carrying it redraws both."""
    stable = _plan_for("lrp-rlm-jc-001").new_child_plan()
    within = _plan_for("lrp-rlm-jc-002").new_child_plan()
    assert stable.latent_vars == ("z_subject",)
    assert within.latent_vars == ("z_subject", "z_within")


# --------------------------------------------------------------------------------
# Withholding an estimate that cannot be published
# --------------------------------------------------------------------------------


def _validation(*, pareto_k, mc_error, elpd_se=10.0, n_children=50) -> NewChildValidation:
    return NewChildValidation(
        plan=NewChildPlan(child_dims=("obs_id",), latent_vars=("u_z",)),
        n_children=n_children,
        posterior_draws_used=1000,
        elpd=-100.0,
        elpd_se=elpd_se,
        p_loo=5.0,
        pointwise_elpd=np.zeros(n_children),
        pareto_k=np.pad(np.asarray(pareto_k, dtype=float), (0, n_children - len(pareto_k)), constant_values=0.1),
        good_k=0.7,
        latents_redrawn=("u_z",),
        observed_nodes=("y_post",),
        latent_mc_error=mc_error,
        latent_mc_elpd_error=0.0,
        integration_batches_reliable=True,
    )


def test_a_clean_estimate_is_publishable():
    assert _validation(pareto_k=[0.1, 0.5, 0.69], mc_error=0.001).reliable


def test_an_unacceptable_pareto_k_withholds_the_estimate():
    """#626: naive PSIS is not published where Pareto-k is unacceptable."""
    result = _validation(pareto_k=[0.1, 0.9], mc_error=0.001)
    assert not result.reliable
    assert result.n_unreliable == 1


def test_a_rough_latent_integral_withholds_the_estimate_even_with_clean_k():
    """Withhold when split-score disagreement exceeds the ELPD standard error.

    A clean Pareto-k check does not establish numerical stability. This comparison
    is a stability check, not a bound on integration error.
    """
    from dataclasses import replace

    result = replace(_validation(pareto_k=[0.1, 0.2], mc_error=1.0, elpd_se=5.0, n_children=50), latent_mc_elpd_error=6.0)
    assert result.n_unreliable == 0
    assert not result.integration_reliable
    assert not result.reliable


def test_raw_likelihood_maximum_does_not_stand_in_for_score_error():
    from dataclasses import replace

    result = replace(_validation(pareto_k=[0.1], mc_error=20.0), latent_mc_elpd_error=0.1)
    assert result.reliable
    assert replace(result, posterior_draws_used=100_000, latent_mc_error=40.0).reliable
    assert not replace(result, latent_mc_elpd_error=11.0).reliable


def test_no_latent_means_no_integration_error_to_gate_on():
    result = NewChildValidation(
        plan=NewChildPlan(child_dims=("obs_id",), latent_vars=()),
        n_children=10,
        posterior_draws_used=1000,
        elpd=-10.0,
        elpd_se=2.0,
        p_loo=1.0,
        pointwise_elpd=np.zeros(10),
        pareto_k=np.full(10, 0.2),
        good_k=0.7,
        latents_redrawn=(),
        observed_nodes=("y_post",),
        latent_mc_error=0.0,
    )
    assert result.integration_reliable and result.reliable


def test_a_non_finite_integration_error_withholds_the_estimate():
    assert not _validation(pareto_k=[0.1], mc_error=math.nan).reliable


@pytest.mark.parametrize("field,value", [
    ("pareto_k", np.array([np.nan] * 50)),
    ("pareto_k", np.zeros(49)),
    ("pointwise_elpd", np.array([np.inf] * 50)),
    ("pointwise_elpd", np.zeros(49)),
    ("elpd", np.nan), ("elpd_se", np.nan), ("elpd_se", -1.0),
    ("p_loo", np.inf), ("good_k", np.nan), ("good_k", 0.0),
    ("n_children", 0), ("latent_mc_error", -1.0),
    ("latent_mc_elpd_error", np.nan), ("latent_mc_elpd_error", 20.0),
    ("integration_batches_reliable", False),
])
def test_incomplete_or_invalid_diagnostics_cannot_pass(field, value):
    from dataclasses import replace

    result = replace(_validation(pareto_k=[0.1], mc_error=0.001), **{field: value})
    assert not result.reliable


def test_half_split_disagreement_cannot_cancel_across_posterior_draws():
    from language_reading_predictors.statistical_models.new_child_predictive import _half_split_error

    left = np.array([[[-1.0], [-9.0]]])
    right = np.array([[[-5.0], [-5.0]]])
    assert left.mean() == right.mean()
    assert _half_split_error([left, right], [1, 1], ("z",)) == 4.0


def test_split_score_check_cannot_cancel_between_children():
    from language_reading_predictors.statistical_models.new_child_predictive import _integration_score_stability

    def score(values, k=(0.1, 0.1)):
        return types.SimpleNamespace(elpd_i=values, pareto_k=k, good_k=0.7, elpd=sum(values), se=1.0, p=0.1)

    full, left, right = score([-5, -5]), score([-1, -9]), score([-9, -1])
    error, valid = _integration_score_stability([full, left, right], 2)
    assert valid and error == 16
    error, valid = _integration_score_stability([full, left, score([-9, -1], k=(np.nan, 0.1))], 2)
    assert not valid and np.isnan(error)


def test_the_summary_row_publishes_both_verdicts():
    row = _validation(pareto_k=[0.1, 0.9], mc_error=0.001).summary_row()
    assert row["prediction_target"] == PREDICTION_TARGET_NEW_CHILD
    assert row["holdout_unit"] == "child"
    assert row["reliable"] is False
    assert row["integration_reliable"] is True


# --------------------------------------------------------------------------------
# The child map
# --------------------------------------------------------------------------------


def _trace_with(constant: dict | None, observed: dict) -> xr.DataTree:
    tree = xr.DataTree()
    tree["observed_data"] = xr.DataTree(xr.Dataset({k: ("row", np.asarray(v)) for k, v in observed.items()}))
    if constant is not None:
        tree["constant_data"] = xr.DataTree(xr.Dataset({k: ("cell", np.asarray(v)) for k, v in constant.items()}))
    return tree


def test_the_child_map_reuses_the_persisted_joint_cell_map():
    """The new-child unit must be the unit the stored PSIS-LOO already uses."""
    ctx = types.SimpleNamespace(
        trace=_trace_with({"y_post_cell_row": [0, 0, 1, 1]}, {"y_post": [1, 2, 3, 4]}),
        prepared=None,
    )
    maps, n_children = child_row_maps(ctx, ("y_post",))
    assert n_children == 2
    np.testing.assert_array_equal(maps["y_post"], [0, 0, 1, 1])


def test_a_missing_child_map_is_expected_absence_not_a_crash():
    ctx = types.SimpleNamespace(trace=_trace_with(None, {"y_post": [1, 2]}), prepared=None)
    with pytest.raises(NewChildEvidenceUnavailable):
        child_row_maps(ctx, ("y_post",))


def test_scoring_withholds_the_same_children_when_source_rows_are_reordered():
    from language_reading_predictors.statistical_models.new_child_predictive import _subject_ids

    prepared = types.SimpleNamespace(child_idx=np.array([1, 0]), subject_ids=["C2", "C1"], n_children=2)
    ctx = types.SimpleNamespace(
        trace=_trace_with({"y_post_cell_row": [0, 0, 1]}, {"y_post": [1, 2, 3]}),
        prepared=prepared,
    )
    maps, n_children = child_row_maps(ctx, ("y_post",))
    np.testing.assert_array_equal(maps["y_post"], [1, 1, 0])
    assert _subject_ids(ctx, n_children) == ["C1", "C2"]


def test_child_indices_keep_real_identifiers_with_repeated_rows():
    from language_reading_predictors.statistical_models.new_child_predictive import _subject_ids

    prepared = types.SimpleNamespace(child_idx=np.array([1, 0, 1]), subject_ids=["C2", "C1", "C2"])
    assert _subject_ids(types.SimpleNamespace(prepared=prepared), 2) == ["C1", "C2"]


@pytest.mark.parametrize("indices", [[0, 2], [0, 1]])
def test_every_fitted_child_needs_an_observed_likelihood_cell(indices):
    ctx = types.SimpleNamespace(
        trace=_trace_with({"loo_child_idx": indices}, {"y_post": [2, 3]}),
        prepared=types.SimpleNamespace(n_children=3),
    )
    with pytest.raises(ValueError, match="Every fitted child"):
        child_row_maps(ctx, ("y_post",))


def test_a_map_that_aligns_with_no_node_is_refused():
    ctx = types.SimpleNamespace(
        trace=_trace_with({"loo_child_idx": [0, 1]}, {"y_post": [1, 2, 3, 4]}),
        prepared=None,
    )
    with pytest.raises(NewChildEvidenceUnavailable, match="no child map aligns"):
        child_row_maps(ctx, ("y_post",))


# --------------------------------------------------------------------------------
# K-fold
# --------------------------------------------------------------------------------


def test_folds_are_balanced_within_group():
    """A fold that held out most of one cohort would not be comparable to the others."""
    groups = np.array([0] * 30 + [1] * 20 + [2] * 10)
    folds = _fold_assignment(groups.size, groups, KFoldPlan(n_folds=5))
    for value in np.unique(groups):
        counts = np.bincount(folds[groups == value], minlength=5)
        assert counts.max() - counts.min() <= 1


def test_fold_assignment_is_deterministic():
    plan = KFoldPlan(n_folds=4, stratify=False)
    first = _fold_assignment(40, None, plan)
    second = _fold_assignment(40, None, plan)
    np.testing.assert_array_equal(first, second)


def test_small_strata_collectively_fill_every_fold():
    groups = np.repeat([0, 1, 2], 2)
    folds = _fold_assignment(len(groups), groups, KFoldPlan(n_folds=5))
    np.testing.assert_array_equal(np.bincount(folds), [2, 1, 1, 1, 1])
    for group in np.unique(groups):
        assert len(np.unique(folds[groups == group])) == 2


def test_every_child_lands_in_exactly_one_fold():
    folds = _fold_assignment(37, None, KFoldPlan(n_folds=5, stratify=False))
    assert folds.shape == (37,)
    assert set(folds.tolist()) == {0, 1, 2, 3, 4}


@pytest.mark.parametrize("shuffle", [False, True])
def test_child_groups_recover_unequal_stacked_rows(shuffle):
    expected = np.array([0] * 25 + [1] * 28)
    child_idx = np.repeat(np.arange(expected.size), 1 + np.arange(expected.size) % 4)
    if shuffle:
        np.random.default_rng(719).shuffle(child_idx)
    ctx = types.SimpleNamespace(prepared=types.SimpleNamespace(G=expected[child_idx], child_idx=child_idx))
    groups = _child_groups(ctx, expected.size)
    np.testing.assert_array_equal(groups, expected)
    folds = _fold_assignment(expected.size, groups, KFoldPlan(n_folds=5))
    for group in (0, 1):
        counts = np.bincount(folds[expected == group], minlength=5)
        assert counts.max() - counts.min() <= 1


def test_child_group_mapping_controls_even_one_row_per_child():
    ctx = types.SimpleNamespace(prepared=types.SimpleNamespace(G=np.array([1, 0]), child_idx=np.array([1, 0])))
    np.testing.assert_array_equal(_child_groups(ctx, 2), [0, 1])


@pytest.mark.parametrize(
    "groups,child_idx",
    [([0, 1, 1], [0, 0, 1]), ([0, np.nan, 1], [0, 0, 1]), ([0, 1], [0, 2]), ([0, 0], [0, 0])],
)
def test_invalid_child_group_mapping_is_rejected(groups, child_idx):
    ctx = types.SimpleNamespace(prepared=types.SimpleNamespace(G=np.asarray(groups), child_idx=np.asarray(child_idx)))
    with pytest.raises(ValueError, match="child|group"):
        _child_groups(ctx, 2)


def test_long_panel_group_inventory_is_not_a_child_mapping():
    panel = types.SimpleNamespace(
        group_codes=[1, 2],
        subject_ids=["b", "a"],
        dataset=types.SimpleNamespace(subject_col="sid", group_col="group"),
        long=pd.DataFrame({"sid": ["a", "b", "a", "b"], "group": [1, 2, 1, 2]}),
    )
    ctx = types.SimpleNamespace(prepared=panel)
    np.testing.assert_array_equal(_child_groups(ctx, 2), [2, 1])
    panel.long.loc[3, "group"] = 1
    with pytest.raises(ValueError, match="group"):
        _child_groups(ctx, 2)


@pytest.mark.parametrize(
    "groups",
    [
        None,
        np.array([0]),
        np.array([0, np.nan]),
        np.array([0, np.inf]),
        np.array([0, np.inf], dtype=object),
        np.array([0, -np.inf], dtype=object),
    ],
)
def test_stratification_requires_one_valid_group_per_child(groups):
    with pytest.raises(ValueError, match="[Gg]roup"):
        _fold_assignment(2, groups, KFoldPlan(n_folds=2))


@pytest.mark.parametrize("labels", [(0, 1), ("inf", "control")])
def test_object_group_labels_preserve_balanced_stratification(labels):
    groups = np.repeat(np.asarray(labels, dtype=object), 6)
    folds = _fold_assignment(12, groups, KFoldPlan(n_folds=3))
    for label in labels:
        np.testing.assert_array_equal(np.bincount(folds[groups == label], minlength=3), [2, 2, 2])


def test_the_transplant_carries_free_variables_and_leaves_deterministics_alone():
    """A Deterministic is the training cohort's shape, not a global to import.

    Transplanting ``subject_offset`` — one row per *training* child — into a model with
    a row per child is a shape error dressed as data, and it is what refused every fold
    of the first K-fold run.
    """
    model = _toy_model(with_child_latent=True)
    full = xr.Dataset(
        {
            "alpha": (("chain", "draw", "outcome"), np.zeros((1, 2, 1))),
            "u_z": (("chain", "draw", "obs_id", "outcome"), np.zeros((1, 2, 4, 1))),
            "subject_offset": (("chain", "draw", "obs_id"), np.zeros((1, 2, 4))),
        }
    )
    fold = xr.Dataset(
        {
            "alpha": (("chain", "draw", "outcome"), np.ones((1, 2, 1))),
            "u_z": (("chain", "draw", "obs_id", "outcome"), np.ones((1, 2, 3, 1))),
            "subject_offset": (("chain", "draw", "obs_id"), np.ones((1, 2, 3))),
        }
    )
    out = _transplant(model, full, fold, ("u_z",))
    assert set(out.data_vars) == {"alpha"}


def test_the_transplant_refuses_a_reshaped_global():
    model = _toy_model(with_child_latent=False)
    full = xr.Dataset({"alpha": (("chain", "draw", "outcome"), np.zeros((1, 2, 1)))})
    fold = xr.Dataset({"alpha": (("chain", "draw", "outcome"), np.zeros((1, 2, 3)))})
    with pytest.raises(ValueError, match="reshaped"):
        _transplant(model, full, fold, ())


def test_the_transplant_refuses_a_missing_global():
    model = _toy_model(with_child_latent=False)
    full = xr.Dataset({"alpha": (("chain", "draw", "outcome"), np.zeros((1, 2, 1)))})
    with pytest.raises(ValueError, match="missing the free variable"):
        _transplant(model, full, xr.Dataset(), ())


def test_the_transplant_refuses_reordered_outcome_labels():
    model = _toy_model(with_child_latent=False)
    full = xr.Dataset({"alpha": (("chain", "draw", "outcome"), np.zeros((1, 2, 2)))}, coords={"outcome": ["W", "N"]})
    with pytest.raises(ValueError, match="coordinates"):
        _transplant(model, full, full.sel(outcome=["N", "W"]), ())


def test_a_partial_kfold_is_not_reported_as_the_declared_estimate():
    """Which refits happened to work is a selection, not a smaller sample."""
    from language_reading_predictors.statistical_models.new_child_kfold import (
        KFoldValidation,
    )

    result = KFoldValidation(
        plan=NewChildPlan(child_dims=("subject",), latent_vars=("z_subject",)),
        kfold=KFoldPlan(n_folds=5),
        n_children=71,
        n_scored=57,
        elpd=-100.0,
        elpd_se=10.0,
        pointwise_elpd=np.zeros(71),
        fold_of_child=np.zeros(71, dtype=int),
        fold_converged={0: True, 1: True, 2: True, 3: True},
        latents_redrawn=("z_subject",),
        observed_nodes=("score_basread",),
        refused_folds={4: "rebuild failed"},
    )
    assert not result.complete
    assert result.summary_row()["n_folds_refused"] == 1


def test_a_complete_kfold_reports_as_complete():
    from language_reading_predictors.statistical_models.new_child_kfold import (
        KFoldValidation,
    )

    result = KFoldValidation(
        plan=NewChildPlan(child_dims=("subject",), latent_vars=("z_subject",)),
        kfold=KFoldPlan(n_folds=2),
        n_children=4,
        n_scored=4,
        elpd=-10.0,
        elpd_se=1.0,
        pointwise_elpd=np.zeros(4),
        fold_of_child=np.array([0, 0, 1, 1]),
        fold_converged={0: True, 1: True},
        latents_redrawn=("z_subject",),
        observed_nodes=("score_basread",),
        pointwise_batch_elpd=np.zeros((2, 4)),
        integration_diagnostics={0: {"stable": True, "n_latent_draws": 64}, 1: {"stable": True, "n_latent_draws": 64}},
    )
    assert result.complete


# --------------------------------------------------------------------------------
# Panel subsetting
# --------------------------------------------------------------------------------


def test_subsetting_a_panel_keeps_child_order_and_narrows_every_array():
    """Fold indices are positions in the full model's ordering; order has to survive."""
    from language_reading_predictors.statistical_models.new_child_kfold import (
        subset_panel_children,
    )

    dataset = types.SimpleNamespace(subject_col="sid", wave_col="w", group_col="g")

    class _Panel:
        def __init__(self):
            self.dataset = dataset
            self.subject_ids = ["a", "b", "c", "d"]
            self.n_subjects = 4
            self.long = pd.DataFrame({"sid": ["a", "a", "b", "c", "d"], "w": [1, 2, 1, 1, 1]})
            self.counts = {"m": np.arange(8).reshape(4, 2)}
            self.obs_mask = {"m": np.ones((4, 2), dtype=bool)}

        def __eq__(self, other):  # pragma: no cover - dataclasses.replace needs none
            return self is other

    panel = _Panel()
    # ``dataclasses.replace`` needs a real dataclass; use the family's own container.
    from language_reading_predictors.statistical_models.preprocessing import (
        LongitudinalPanel,
    )

    real = LongitudinalPanel(
        dataset=dataset,
        measures=("m",),
        long=panel.long,
        subject_ids=panel.subject_ids,
        group_codes=[1],
        group_labels=["g"],
        waves=(1, 2),
        counts=panel.counts,
        obs_mask=panel.obs_mask,
        n_trials={"m": 10},
        n_subjects=4,
        n_waves=2,
        dropped_subjects=0,
        group_label_col="g_label",
    )
    narrowed = subset_panel_children(real, [0, 2])
    assert narrowed.subject_ids == ["a", "c"]
    assert narrowed.n_subjects == 2
    assert set(narrowed.long["sid"]) == {"a", "c"}
    np.testing.assert_array_equal(narrowed.counts["m"], real.counts["m"][[0, 2]])
    assert narrowed.n_trials == real.n_trials


def test_subsetting_refuses_an_index_outside_the_panel():
    from language_reading_predictors.statistical_models.new_child_kfold import (
        subset_panel_children,
    )
    from language_reading_predictors.statistical_models.preprocessing import (
        LongitudinalPanel,
    )

    dataset = types.SimpleNamespace(subject_col="sid", wave_col="w", group_col="g")
    real = LongitudinalPanel(
        dataset=dataset,
        measures=("m",),
        long=pd.DataFrame({"sid": ["a"], "w": [1]}),
        subject_ids=["a"],
        group_codes=[1],
        group_labels=["g"],
        waves=(1,),
        counts={"m": np.zeros((1, 1))},
        obs_mask={"m": np.ones((1, 1), dtype=bool)},
        n_trials={"m": 10},
        n_subjects=1,
        n_waves=1,
        dropped_subjects=0,
        group_label_col="g_label",
    )
    with pytest.raises(ValueError, match="outside the panel"):
        subset_panel_children(real, [0, 5])


def test_every_declaration_survives_verification_against_its_built_model():
    """The declarations are checked against real models, not only against themselves.

    Building each registered joint fit and running the guard is the only thing that
    catches a declaration that has drifted from the factory — a renamed latent, or a
    child-indexed variable added on one branch of a design switch. It is the check that
    would have caught the defect #626 is about, so it runs over every registered fit
    rather than over a representative one.
    """
    from language_reading_predictors.statistical_models import datasets as _datasets
    from language_reading_predictors.statistical_models.preprocessing import (
        load_and_prepare,
        load_longitudinal_panel,
    )

    checked = 0
    for kind in JOINT_KINDS:
        for model_id in _registered(kind):
            plan = _plan_for(model_id)
            if kind == "historical_joint":
                dataset, measures = _datasets.resolve_dataset(plan.study_id)
                prepared = load_longitudinal_panel(
                    dataset,
                    [measures[m] for m in plan.measures],
                    **plan.prepare_kwargs(),
                )
                built = _historical_factory.build_rlm_joint_growth_model(prepared, **plan.factory_kwargs())
            elif kind == "joint":
                prepared = load_and_prepare(**plan.prepare_kwargs())
                built = _joint_factory.build_joint_model(prepared, **plan.factory_kwargs())
            else:
                # The joint-mechanism levels design needs a single-wave subset its
                # pipeline assembles; verifying the transition design is enough to
                # hold the declaration against a real model here.
                if plan.design == "levels":
                    continue
                prepared = load_and_prepare(**plan.prepare_kwargs())
                built = _joint_mechanism_factory.build_joint_mechanism_model(prepared, **plan.factory_kwargs())
            declared = plan.new_child_plan()
            assert verify_child_latents(built.model, declared) == declared.latent_vars
            checked += 1
    assert checked, "no joint model was actually built and verified"


def test_calibration_groups_never_pool_measures_with_different_denominators():
    """One PIT group per measure, whatever the family calls its outcome tuple.

    ``joint`` names it ``outcomes`` and ``joint_mechanism`` ``outcome_symbols``.
    Reading only the first produced a single group for the joint-mechanism node, which
    would have summed a 79-item word-reading count with a 6-item nonword one into one
    test quantity — the incompatible-denominator pooling every other predictive check
    in this repo refuses.
    """
    from language_reading_predictors.statistical_models.new_child_predictive import (
        _pit_groups,
    )

    trace = xr.DataTree()
    trace["constant_data"] = xr.DataTree(
        xr.Dataset(
            {
                "y_post_cell_row": ("cell", np.array([0, 0, 1, 1])),
                "y_post_cell_outcome": ("cell", np.array([0, 1, 0, 1])),
            }
        )
    )
    maps = {"y_post": np.array([0, 0, 1, 1])}

    for attribute in ("outcomes", "outcome_symbols"):
        ctx = types.SimpleNamespace(
            trace=trace,
            resolved_plan=types.SimpleNamespace(**{attribute: ("W", "N")}),
        )
        groups = _pit_groups(ctx, ("y_post",), maps)
        assert [label for label, _node, _mask in groups] == ["W", "N"], attribute


def test_a_node_with_no_outcome_map_stays_one_group():
    """One likelihood node per measure needs no split — its name is the label."""
    from language_reading_predictors.statistical_models.new_child_predictive import (
        _pit_groups,
    )

    trace = xr.DataTree()
    ctx = types.SimpleNamespace(trace=trace, resolved_plan=None)
    groups = _pit_groups(ctx, ("score_basread",), {"score_basread": np.array([0, 1])})
    assert [label for label, _node, _mask in groups] == ["basread"]


def test_the_half_split_error_normalises_each_half_by_its_own_count():
    """An odd number of re-draws splits unevenly; each half divides by what it holds.

    Deriving the two counts from the total got them the wrong way round for an odd
    ``n_latent_draws`` — the even-indexed half holds the extra draw, not the odd one —
    which biased the diagnostic that decides whether an ELPD may be published.
    """
    from language_reading_predictors.statistical_models.new_child_predictive import (
        _half_split_error,
    )

    # Two halves holding the same *mean* per-draw likelihood must disagree by zero,
    # whatever their sizes: log(3 * exp(x)) - log(3) == log(2 * exp(x)) - log(2).
    value = -1.5
    first = np.full((1, 1, 4), value + math.log(3))  # three re-draws
    second = np.full((1, 1, 4), value + math.log(2))  # two re-draws
    assert _half_split_error([first, second], [3, 2], ("z",)) == pytest.approx(0.0)

    # Swapping the counts is the defect, and it must show up as a non-zero error.
    assert _half_split_error([first, second], [2, 3], ("z",)) > 0.3


def test_the_half_split_error_is_zero_without_a_latent_to_integrate():
    from language_reading_predictors.statistical_models.new_child_predictive import (
        _half_split_error,
    )

    assert _half_split_error([None, None], [0, 0], ()) == 0.0


def test_the_half_split_error_is_not_a_number_when_a_half_is_empty():
    from language_reading_predictors.statistical_models.new_child_predictive import (
        _half_split_error,
    )

    value = _half_split_error([np.zeros((1, 1, 2)), None], [1, 0], ("z",))
    assert math.isnan(value)


def _toy_trace(n_chain: int, n_draw: int, with_latent: bool) -> xr.DataTree:
    """A trace shaped like the toy model's, with enough draws to be worth thinning."""
    rng = np.random.default_rng(7)
    variables = {"alpha": (("chain", "draw", "outcome"), rng.normal(size=(n_chain, n_draw, 1)))}
    if with_latent:
        variables["u_z"] = (
            ("chain", "draw", "obs_id", "outcome"),
            rng.normal(size=(n_chain, n_draw, 4, 1)),
        )
    tree = xr.DataTree()
    tree["posterior"] = xr.DataTree(xr.Dataset(variables, coords={"outcome": ["A"], "obs_id": np.arange(4)}))
    tree["observed_data"] = xr.DataTree(xr.Dataset({"y_post": ("obs_id", np.array([3, 4, 5, 6]))}))
    tree["constant_data"] = xr.DataTree(xr.Dataset({"loo_child_idx": ("obs_id", np.arange(4))}))
    return tree


def test_a_latent_free_design_uses_the_whole_posterior():
    """No latent means one pass, so thinning would only cost precision.

    It costs something specific: the Pareto shape estimate is a tail quantity, so a
    thinned run reported a *different* k for what is, with no latent, literally the
    same estimator as the fit's stored conditional PSIS-LOO — 0.769 against 0.701 on
    `lrp-rli-itt-012`, two numbers for one quantity in one report. The identity this
    module claims for such a design has to hold in the artefacts, not only in prose.
    """
    from language_reading_predictors.statistical_models.new_child_predictive import (
        run_new_child_validation,
    )

    ctx = types.SimpleNamespace(
        model=_toy_model(with_child_latent=False),
        trace=_toy_trace(2, 500, with_latent=False),
        prepared=None,
        resolved_plan=None,
        output_dir="/tmp",
    )
    plan = NewChildPlan(
        child_dims=("obs_id",),
        latent_vars=(),
        observed_nodes=("y_post",),
        max_posterior_draws=100,  # would thin 1000 draws to ~100 if it applied
    )
    result = run_new_child_validation(ctx, plan)
    assert result.posterior_draws_used == 1000
    assert result.latent_mc_error == 0.0


def test_a_design_with_a_latent_still_respects_the_draw_budget():
    """The budget is real where the integral repeats: passes x draws is the cost."""
    from language_reading_predictors.statistical_models.new_child_predictive import (
        run_new_child_validation,
    )

    ctx = types.SimpleNamespace(
        model=_toy_model(with_child_latent=True),
        trace=_toy_trace(2, 500, with_latent=True),
        prepared=None,
        resolved_plan=None,
        output_dir="/tmp",
    )
    plan = NewChildPlan(
        child_dims=("obs_id",),
        latent_vars=("u_z",),
        observed_nodes=("y_post",),
        n_latent_draws=2,
        max_posterior_draws=200,
    )
    result = run_new_child_validation(ctx, plan)
    assert result.posterior_draws_used < 1000


# --------------------------------------------------------------------------------
# Holding a child out of a factory that re-standardises
# --------------------------------------------------------------------------------


class _FakePrepared:
    """Enough of ``PreparedData`` for the masking helper, as a real dataclass."""

    def __init__(self):
        import dataclasses

        @dataclasses.dataclass
        class P:
            child_idx: np.ndarray
            post_counts: dict
            n_obs: int
            n_children: int

        self.cls = P
        self.value = P(
            child_idx=np.array([0, 0, 1, 1, 2, 2]),
            post_counts={
                "W": np.array([1.0, 2, 3, 4, 5, 6]),
                "N": np.array([1.0, 1, 2, 2, 3, 3]),
                "L": np.array([9.0, 9, 8, 8, 7, 7]),
            },
            n_obs=6,
            n_children=3,
        )


def test_masking_removes_only_the_held_out_children_s_outcomes():
    """A held-out child keeps its rows and its predictors, and loses its outcomes.

    Dropping its rows instead would be wrong for this family: the joint-mechanism
    factory re-standardises its exposure on the rows it receives, so a fold fitted on
    a subset would estimate `beta_mech` per *fold* standard deviation and the
    transplant would compare two different scales.
    """
    from language_reading_predictors.statistical_models.new_child_kfold import (
        mask_prepared_children,
    )

    prepared = _FakePrepared().value
    masked = mask_prepared_children(prepared, [1], ("W", "N"))

    assert masked.n_obs == prepared.n_obs
    assert masked.n_children == prepared.n_children
    for symbol in ("W", "N"):
        values = masked.post_counts[symbol]
        assert np.isnan(values[[2, 3]]).all(), symbol
        assert np.isfinite(values[[0, 1, 4, 5]]).all(), symbol
    # The exposure is a predictor, not something the child is scored on.
    np.testing.assert_array_equal(masked.post_counts["L"], prepared.post_counts["L"])


def test_masking_does_not_mutate_the_original():
    """A fold must not quietly consume the next fold's data."""
    from language_reading_predictors.statistical_models.new_child_kfold import (
        mask_prepared_children,
    )

    prepared = _FakePrepared().value
    before = prepared.post_counts["W"].copy()
    mask_prepared_children(prepared, [0, 2], ("W", "N"))
    np.testing.assert_array_equal(prepared.post_counts["W"], before)


def test_masking_nothing_is_a_no_op():
    from language_reading_predictors.statistical_models.new_child_kfold import (
        mask_prepared_children,
    )

    prepared = _FakePrepared().value
    assert mask_prepared_children(prepared, [], ("W", "N")) is prepared


def test_masking_refuses_a_child_index_outside_the_range():
    from language_reading_predictors.statistical_models.new_child_kfold import (
        mask_prepared_children,
    )

    with pytest.raises(ValueError, match="outside the prepared child range"):
        mask_prepared_children(_FakePrepared().value, [9], ("W",))


def test_both_joint_mechanism_designs_declare_a_kfold_plan():
    """The refit route is what lets this family publish an ELPD at all (#626)."""
    for model_id in ("lrp-rli-jm-001", "lrp-rli-jm-002"):
        plan = _plan_for(model_id)
        kfold = plan.kfold_plan()
        assert kfold.n_folds >= 2
        assert kfold.stratify is True


def test_a_fold_replays_the_full_fit_s_exposure_scale():
    """A fold must not re-derive the standardisation it is spliced back into.

    The joint-mechanism factory filters to rows with an observed outcome and *then*
    standardises its exposure, so a fold that has withheld children derives the scale
    from a different row set: across the five `jm-002` folds the SD moves by up to
    4.2% and the mean by up to 0.2 logits. `beta_mech` would then be per *fold*
    standard deviation and `alpha` on a different centring, and the transplant would
    score held-out children against quantities that do not mean what the full fit's
    mean. `_transplant` cannot catch it — what changes is a scale, not a shape.

    The tell is unit variance: a fold that re-derived the scale has sd exactly 1, and
    one replaying the full fit's scale does not.
    """
    import importlib

    from language_reading_predictors.statistical_models.new_child_kfold import (
        mask_prepared_children,
    )
    from language_reading_predictors.statistical_models.preprocessing import (
        load_and_prepare,
    )

    spec = importlib.import_module("language_reading_predictors.statistical_models.lrp_rli_jm_002").SPEC
    plan = descriptor_for(spec.kind).resolver()(spec)
    prepared = load_and_prepare(**plan.prepare_kwargs())
    full = _joint_mechanism_factory.build_joint_mechanism_model(prepared, **plan.factory_kwargs())
    scale = full.payload.exposure_scale
    assert scale is not None and scale[1] > 0

    held_out = list(range(0, prepared.n_children, 5))
    masked = mask_prepared_children(prepared, held_out, plan.outcome_symbols)

    frozen = _joint_mechanism_factory.build_joint_mechanism_model(masked, exposure_scale=scale, **plan.factory_kwargs())
    rederived = _joint_mechanism_factory.build_joint_mechanism_model(masked, **plan.factory_kwargs())

    z_frozen = np.asarray(frozen.model["z_mech_logit"].get_value())
    z_rederived = np.asarray(rederived.model["z_mech_logit"].get_value())

    # Re-deriving always yields unit variance on the fold's own rows — the symptom.
    assert z_rederived.std(ddof=1) == pytest.approx(1.0, abs=1e-6)
    assert z_rederived.mean() == pytest.approx(0.0, abs=1e-6)
    # Replaying does not, because the fold's rows are not the full fit's rows.
    assert abs(z_frozen.std(ddof=1) - 1.0) > 1e-3
    assert frozen.payload.exposure_scale == scale


def test_the_factory_refuses_a_degenerate_exposure_scale():
    """A zero or non-finite scale would divide the exposure into nonsense."""
    import importlib

    from language_reading_predictors.statistical_models.preprocessing import (
        load_and_prepare,
    )

    spec = importlib.import_module("language_reading_predictors.statistical_models.lrp_rli_jm_002").SPEC
    plan = descriptor_for(spec.kind).resolver()(spec)
    prepared = load_and_prepare(**plan.prepare_kwargs())
    for bad in ((0.0, 0.0), (0.0, float("nan")), (float("inf"), 1.0)):
        with pytest.raises(ValueError, match="exposure_scale"):
            _joint_mechanism_factory.build_joint_mechanism_model(prepared, exposure_scale=bad, **plan.factory_kwargs())
