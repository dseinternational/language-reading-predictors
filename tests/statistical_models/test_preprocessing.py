# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Unit tests for :mod:`statistical_models.preprocessing`."""

from __future__ import annotations

import hashlib
import warnings

import numpy as np
import pandas as pd
import pytest

from language_reading_predictors.data_variables import Variables as V
from language_reading_predictors.statistical_models.measures import (
    ITT_OUTCOMES,
    MEASURES,
    unconfirmed_ceilings,
)
from language_reading_predictors.statistical_models.preprocessing import (
    add_apt_derived_scores,
    HEARING_STATUS_COVARIATES,
    INTERVAL_COVARIATES,
    _subset_prepared,
    _validate_bounded_counts,
    add_hearing_status,
    add_missing_indicator_covariates,
    filter_informative_covariates,
    logit_safe,
    standardise,
    load_and_prepare,
    load_and_prepare_aligned,
    load_and_prepare_lagged_outcome,
    split_covariates_by_wave,
)


def test_add_hearing_status_missing_indicator():
    """#244: hearing_c -> hs + hs_missing (missing-indicator; no NaN, no row loss).

    The stored composite is the fallback when the ``hearing`` / ``earinf``
    components are absent from the frame.
    """
    df = pd.DataFrame({V.HEARING_C: [1.0, 0.0, np.nan, 1.0, np.nan]})
    out = add_hearing_status(df)
    assert list(out["hs"]) == [1.0, 0.0, 0.0, 1.0, 0.0]  # unknown filled to clear ref
    assert list(out["hs_missing"]) == [0.0, 0.0, 1.0, 0.0, 1.0]  # unknown flagged
    assert int(out[["hs", "hs_missing"]].isna().sum().sum()) == 0


def test_derive_hearing_composite_three_valued_or():
    """The composite is ``hearing OR earinf`` with three-valued logic: a known 1 in
    either component decides it, both-clear is 0, and only clear-with-unknown or
    unknown-with-unknown stays unknown (2026-08-19)."""
    from language_reading_predictors.statistical_models.preprocessing import (
        derive_hearing_composite,
    )

    df = pd.DataFrame(
        {
            V.HEARING: [1.0, np.nan, 0.0, 0.0, np.nan, 1.0, 0.0],
            V.EARINF: [np.nan, 1.0, np.nan, 0.0, np.nan, 1.0, 1.0],
        }
    )
    hc = derive_hearing_composite(df)
    expected = [1.0, 1.0, np.nan, 0.0, np.nan, 1.0, 1.0]
    assert hc.isna().tolist() == [np.isnan(v) for v in expected]
    assert hc.fillna(-1.0).tolist() == [(-1.0 if np.isnan(v) else v) for v in expected]


def test_add_hearing_status_prefers_components_over_strict_stored_composite():
    """The upstream ``hearing_c`` was a strict both-known OR, so a child recorded as
    hearing-impaired with no ear-infection record was NaN - and the missing-indicator
    fill then coded a *known* impairment as the clear reference. The components win:
    that child is ``hs = 1, hs_missing = 0``; genuinely unknown children keep the
    stored value as a fallback; the stored column itself is left untouched."""
    df = pd.DataFrame(
        {
            V.HEARING: [1.0, 0.0, np.nan, np.nan],
            V.EARINF: [np.nan, np.nan, np.nan, np.nan],
            V.HEARING_C: [np.nan, np.nan, np.nan, 1.0],
        }
    )
    out = add_hearing_status(df)
    assert list(out["hs"]) == [1.0, 0.0, 0.0, 1.0]
    assert list(out["hs_missing"]) == [0.0, 1.0, 1.0, 0.0]
    assert out[V.HEARING_C].isna().tolist() == [True, True, True, False]  # untouched


def test_derive_hearing_composite_rejects_inconsistent_columns():
    """A stored composite that contradicts both-known components is a data fault,
    not a tie to break silently."""
    from language_reading_predictors.statistical_models.preprocessing import (
        derive_hearing_composite,
    )

    df = pd.DataFrame({V.HEARING: [1.0, 0.0], V.EARINF: [0.0, 0.0], V.HEARING_C: [1.0, 1.0]})
    with pytest.raises(ValueError, match="disagrees"):
        derive_hearing_composite(df)


def test_rli_hearing_status_split_after_three_valued_or():
    """Pin the corrected RLI split: 25 flagged / 20 clear / 9 unknown of 54 children
    (the stored strict-OR composite gives 24 / 20 / 10; the one child who moves is
    recorded hearing-impaired with no ear-infection record)."""
    from language_reading_predictors.statistical_models.preprocessing import (
        _default_data_path,
    )

    df = pd.read_csv(_default_data_path())
    t1 = add_hearing_status(df[df[V.TIME] == 1])
    stored = pd.to_numeric(t1[V.HEARING_C], errors="coerce")
    assert len(t1) == 54
    assert (int(stored.eq(1).sum()), int(stored.eq(0).sum()), int(stored.isna().sum())) == (
        24,
        20,
        10,
    )
    assert (
        int(t1["hs"].sum()),
        int(((t1["hs"] == 0) & (t1["hs_missing"] == 0)).sum()),
        int(t1["hs_missing"].sum()),
    ) == (25, 20, 9)
    moved = t1[(t1["hs"] == 1) & stored.isna()]
    assert len(moved) == 1
    assert moved[V.HEARING].item() == 1.0 and np.isnan(moved[V.EARINF].item())


def test_load_and_prepare_hearing_status_keeps_all_rows():
    """#244: adjusting for HS via the missing-indicator covariates drops no rows."""
    base = load_and_prepare(phase_mode="itt", outcomes=("W",))
    with_hs = load_and_prepare(phase_mode="itt", outcomes=("W",), covariates=HEARING_STATUS_COVARIATES)
    assert with_hs.n_obs == base.n_obs  # hearing missingness costs no children
    assert set(HEARING_STATUS_COVARIATES) <= set(with_hs.covariates)


def test_add_missing_indicator_covariates():
    """#245: deapp_c / erbto -> mean-filled value + {col}_missing (no NaN)."""
    from language_reading_predictors.statistical_models.preprocessing import (
        add_missing_indicator_covariates,
    )

    df = pd.DataFrame({"deapp_c": [2.0, 4.0, np.nan, 6.0], "erbto": [np.nan, 1.0, 3.0, 5.0]})
    out = add_missing_indicator_covariates(df)
    assert list(out["deapp_c_missing"]) == [0.0, 0.0, 1.0, 0.0]
    assert list(out["erbto_missing"]) == [1.0, 0.0, 0.0, 0.0]
    # unknown filled to the column mean (arm-blind; becomes 0 after standardisation)
    assert out["deapp_c"].iloc[2] == pytest.approx(np.nanmean([2.0, 4.0, 6.0]))
    assert out["erbto"].iloc[0] == pytest.approx(np.nanmean([1.0, 3.0, 5.0]))
    cols = ["deapp_c", "deapp_c_missing", "erbto", "erbto_missing"]
    assert int(out[cols].isna().sum().sum()) == 0


def test_load_and_prepare_missing_indicator_covariates_keep_rows():
    """#245/#246: requesting SP/RW as covariates exposes them without dropping rows
    (they are filled by add_missing_indicator_covariates)."""
    base = load_and_prepare(phase_mode="all", outcomes=("W",))
    with_cov = load_and_prepare(phase_mode="all", outcomes=("W",), covariates=("deapp_c", "erbto"))
    assert with_cov.n_obs == base.n_obs  # SP/RW missingness costs no rows
    assert {"deapp_c", "erbto"} <= set(with_cov.covariates)


def test_logit_safe_haldane_correction():
    # y=0 with N=10 -> log((0.5)/(10.5)) = log(1/21)
    assert logit_safe(np.array([0]), 10)[0] == pytest.approx(np.log(0.5 / 10.5))
    # y=N -> symmetric
    assert logit_safe(np.array([10]), 10)[0] == pytest.approx(np.log(10.5 / 0.5))
    # monotone increasing
    ys = np.arange(11)
    vals = logit_safe(ys, 10)
    assert np.all(np.diff(vals) > 0)


def test_standardise_roundtrip():
    rng = np.random.default_rng(0)
    x = rng.normal(loc=5, scale=3, size=200)
    z, scaler = standardise(x)
    assert z.mean() == pytest.approx(0.0, abs=1e-10)
    assert z.std(ddof=1) == pytest.approx(1.0, abs=1e-10)
    back = scaler.inverse(z)
    assert np.allclose(back, x)


def _make_synthetic_long(n_children: int = 30, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_children):
        sid = f"S{i:03d}"
        # integer age in months
        age_base = int(rng.integers(60, 110))
        mumedu = int(rng.integers(0, 8))
        dadedu = int(rng.integers(0, 8))
        agebooks = int(rng.integers(0, 48))
        for t in (1, 2, 3, 4):
            row = {
                V.SUBJECT_ID: sid,
                V.TIME: t,
                V.GROUP: int(rng.integers(1, 3)),
                V.AGE: age_base + 6 * (t - 1),
                V.MUMEDUPOST16: mumedu,
                V.DADEDUPOST16: dadedu,
                V.AGEBOOKS: agebooks,
            }
            for s in ITT_OUTCOMES:
                m = MEASURES[s]
                row[m.column] = int(rng.integers(0, m.n_trials + 1))
            row[V.NONWORD] = int(rng.integers(0, 7))
            rows.append(row)
    frame = pd.DataFrame(rows)
    # Randomised group is time-invariant per child (as in the real data); collapse
    # the per-row draws to each child's first-wave value so the fixture satisfies the
    # loader's source-key integrity check (#392). Done after the draws so the RNG
    # stream — and every other synthetic value — is unchanged.
    frame[V.GROUP] = frame.groupby(V.SUBJECT_ID)[V.GROUP].transform("first")
    return frame


def test_load_and_prepare_itt(tmp_path):
    df = _make_synthetic_long(n_children=20, seed=1)
    p = tmp_path / "rli.csv"
    df.to_csv(p, index=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no rows should be dropped
        prep = load_and_prepare(path=p, phase_mode="itt")
    assert prep.n_obs == 20
    assert prep.n_phases == 1
    assert set(prep.pre_logit) == set(ITT_OUTCOMES)
    for s in ITT_OUTCOMES:
        assert prep.pre_logit[s].shape == (20,)
        assert prep.post_counts[s].shape == (20,)
    assert np.issubdtype(prep.G.dtype, np.integer)
    assert set(np.unique(prep.G)).issubset({0, 1})
    assert prep.data_path == str(p.resolve())
    assert prep.data_sha256 == hashlib.sha256(p.read_bytes()).hexdigest()


def test_group_recode_intervention_is_positive(tmp_path):
    """Sign-convention guard (positive = intervention benefit).

    The immediate-intervention arm (``group == 1``) must recode to ``G == 1``
    and the wait-list control (``group == 2``) to ``G == 0``. A positive arm
    coefficient then raises the fitted immediate-arm outcome at the term's
    reference profile. Moderated marginal contrasts still require all active
    interactions. Guards the
    ``G = 2 - group`` recode in :func:`load_and_prepare` against silent
    reversal. See the "Sign convention" section of METHODS.md.
    """
    for group_code, expected_g in ((1, 1), (2, 0)):
        df = _make_synthetic_long(n_children=8, seed=group_code)
        df[V.GROUP] = group_code
        p = tmp_path / f"rli_group{group_code}.csv"
        df.to_csv(p, index=False)
        prep = load_and_prepare(path=p, phase_mode="itt")
        assert set(np.unique(prep.G)) == {expected_g}, (
            f"group=={group_code} must recode to G=={expected_g} (positive = intervention benefit)"
        )


def test_group_code_is_validated_before_integer_cast(tmp_path):
    """A fractional raw code must not be truncated into a valid arm."""
    df = _make_synthetic_long(n_children=8, seed=12)
    df[V.GROUP] = df[V.GROUP].astype(float)
    # All of S000's waves (a constant fractional code) so this isolates the
    # integer-cast validation, not the time-invariant-group check (#392).
    df.loc[df[V.SUBJECT_ID] == "S000", V.GROUP] = 1.5
    p = tmp_path / "rli_fractional_group.csv"
    df.to_csv(p, index=False)
    with pytest.raises(ValueError, match=r"exactly 1.*or 2.*1\.5"):
        load_and_prepare(path=p, phase_mode="itt")


def test_load_and_prepare_rejects_duplicate_subject_time(tmp_path):
    """#392: a duplicate (subject_id, time) row must fail loud, not be silently
    double-counted through the autoregressive pre/post merge."""
    df = _make_synthetic_long(n_children=8, seed=1)
    dupe = df[(df[V.SUBJECT_ID] == "S000") & (df[V.TIME] == 1)]
    df = pd.concat([df, dupe], ignore_index=True)
    p = tmp_path / "rli_dup.csv"
    df.to_csv(p, index=False)
    with pytest.raises(ValueError, match=r"duplicate \(subject_id, time\)"):
        load_and_prepare(path=p, phase_mode="itt")


def test_load_and_prepare_rejects_within_subject_group_change(tmp_path):
    """#392: a child whose randomised group changes across waves breaks the
    time-invariant assignment and must fail loud."""
    df = _make_synthetic_long(n_children=8, seed=2)
    orig = int(df.loc[df[V.SUBJECT_ID] == "S000", V.GROUP].iloc[0])
    df.loc[(df[V.SUBJECT_ID] == "S000") & (df[V.TIME] == 2), V.GROUP] = 2 if orig == 1 else 1
    p = tmp_path / "rli_grpchange.csv"
    df.to_csv(p, index=False)
    with pytest.raises(ValueError, match="group is not constant"):
        load_and_prepare(path=p, phase_mode="itt")


def test_load_and_prepare_all_phases(tmp_path):
    df = _make_synthetic_long(n_children=15, seed=2)
    p = tmp_path / "rli.csv"
    df.to_csv(p, index=False)
    prep = load_and_prepare(path=p, phase_mode="all")
    assert prep.n_phases == 3
    assert prep.n_obs == 15 * 3
    phase_counts = np.bincount(prep.phase, minlength=3)
    assert (phase_counts == 15).all()


def test_load_and_prepare_span_one_row_per_child(tmp_path):
    df = _make_synthetic_long(n_children=18, seed=5)
    # Block design is a t1-only baseline (NaN at later waves), like the real data.
    df[V.BLOCKS] = np.nan
    df.loc[df[V.TIME] == 1, V.BLOCKS] = np.arange(18, dtype=float)
    p = tmp_path / "rli.csv"
    df.to_csv(p, index=False)
    prep = load_and_prepare(path=p, phase_mode="span", post_time=4, covariates=(V.BLOCKS,))
    # One row per child; the t1-only block design survives (span pre = t1).
    assert prep.phase_mode == "span"
    assert prep.n_phases == 1
    assert prep.n_obs == 18
    assert prep.n_children == 18
    assert V.BLOCKS in prep.covariates
    assert prep.covariates[V.BLOCKS].shape == (18,)
    assert prep.covariates[V.BLOCKS].mean() == pytest.approx(0.0, abs=1e-9)


def test_load_and_prepare_drops_missing_pre(tmp_path):
    df = _make_synthetic_long(n_children=10, seed=3)
    # Introduce missing pre-score for one child at t=1.
    df.loc[(df[V.SUBJECT_ID] == "S000") & (df[V.TIME] == 1), V.EWRSWR] = np.nan
    p = tmp_path / "rli.csv"
    df.to_csv(p, index=False)
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        prep = load_and_prepare(path=p, phase_mode="itt")
    assert prep.n_obs == 9
    assert prep.dropped_rows == 1
    assert any("dropped" in str(w.message) for w in ws)


def test_load_and_prepare_can_keep_missing_outcome_row_for_baseline_recovery(tmp_path):
    """A factory may retain a phase-zero row, then mask its missing target itself."""
    df = _make_synthetic_long(n_children=10, seed=31)
    missing = (df[V.SUBJECT_ID] == "S000") & (df[V.TIME] == 1)
    df.loc[missing, V.EWRSWR] = np.nan
    p = tmp_path / "rli.csv"
    df.to_csv(p, index=False)

    default = load_and_prepare(path=p, phase_mode="levels", outcomes=("W",))
    retained = load_and_prepare(
        path=p,
        phase_mode="levels",
        outcomes=("W",),
        require_any_post=False,
    )

    assert default.n_obs == 39
    assert retained.n_obs == 40
    s0_t1 = (retained.subject_ids == "S000") & (retained.phase == 0)
    assert s0_t1.sum() == 1
    assert np.isnan(retained.post_counts["W"][s0_t1]).all()
    assert np.isfinite(retained.A_months[s0_t1]).all()


def test_load_and_prepare_covariates_are_standardised(tmp_path):
    df = _make_synthetic_long(n_children=10, seed=4)
    df.loc[(df[V.SUBJECT_ID] == "S000") & (df[V.TIME] == 1), V.AGEBOOKS] = np.nan
    p = tmp_path / "rli.csv"
    df.to_csv(p, index=False)

    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        prep = load_and_prepare(
            path=p,
            phase_mode="itt",
            covariates=(V.MUMEDUPOST16, V.DADEDUPOST16, V.AGEBOOKS),
        )

    assert prep.n_obs == 9
    assert prep.dropped_rows == 1
    assert set(prep.covariates) == {V.MUMEDUPOST16, V.DADEDUPOST16, V.AGEBOOKS}
    for z in prep.covariates.values():
        assert z.mean() == pytest.approx(0.0, abs=1e-10)
        assert z.std(ddof=1) == pytest.approx(1.0, abs=1e-10)
    assert any("dropped" in str(w.message) for w in ws)


def test_lagged_outcome_takes_outcome_from_later_wave(tmp_path):
    """The temporal-ordering sensitivity prep (issue #84): outcome post-counts
    come from the later wave, while baselines, treatment, and the mediator's
    post (t2) are exactly the ITT design."""
    df = _make_synthetic_long(n_children=20, seed=5)
    # Make the outcome (W = ewrswr) distinguishable by wave.
    df.loc[df[V.TIME] == 2, V.EWRSWR] = 10
    df.loc[df[V.TIME] == 3, V.EWRSWR] = 40
    p = tmp_path / "rli.csv"
    df.to_csv(p, index=False)

    itt = load_and_prepare(path=p, phase_mode="itt")
    lagged = load_and_prepare_lagged_outcome("W", outcome_time=3, path=p)

    assert np.all(itt.post_counts["W"] == 10)  # ITT outcome is t2
    assert np.all(lagged.post_counts["W"] == 40)  # sensitivity outcome is t3
    # Mediator post (L) stays at t2; baselines / treatment / age are unchanged.
    assert np.array_equal(lagged.post_counts["L"], itt.post_counts["L"])
    assert np.allclose(lagged.pre_logit["W"], itt.pre_logit["W"])
    assert np.array_equal(lagged.G, itt.G)
    assert np.allclose(lagged.A_std, itt.A_std)
    assert lagged.n_obs == itt.n_obs


def test_lagged_outcome_rejects_randomised_wave(tmp_path):
    df = _make_synthetic_long(n_children=8, seed=6)
    p = tmp_path / "rli.csv"
    df.to_csv(p, index=False)
    with pytest.raises(ValueError, match="post-RCT wave"):
        load_and_prepare_lagged_outcome("W", outcome_time=2, path=p)


def test_lagged_outcome_missing_later_wave_is_nan(tmp_path):
    """A subject present in the ITT base but missing the later-wave outcome gets
    a NaN post-count (the mediation factory then drops that row)."""
    df = _make_synthetic_long(n_children=10, seed=7)
    df.loc[(df[V.SUBJECT_ID] == "S000") & (df[V.TIME] == 3), V.EWRSWR] = np.nan
    p = tmp_path / "rli.csv"
    df.to_csv(p, index=False)
    lagged = load_and_prepare_lagged_outcome("W", outcome_time=3, path=p)
    assert np.isnan(lagged.post_counts["W"]).sum() == 1


@pytest.mark.parametrize(
    ("value", "match"),
    [
        (-1.0, r"t3.*lower bound 0"),
        (4.5, r"t3.*integer counts"),
        (np.inf, r"t3.*infinite"),
        (-np.inf, r"t3.*infinite"),
    ],
)
def test_lagged_outcome_rejects_invalid_replacement_count(tmp_path, value, match):
    """A later-wave replacement receives the same validation as t2 counts."""
    df = _make_synthetic_long(n_children=10, seed=14)
    df[V.EWRSWR] = df[V.EWRSWR].astype(float)
    df.loc[(df[V.SUBJECT_ID] == "S000") & (df[V.TIME] == 3), V.EWRSWR] = value
    p = tmp_path / f"rli_invalid_lagged_{value}.csv"
    df.to_csv(p, index=False)
    with pytest.raises(ValueError, match=match):
        load_and_prepare_lagged_outcome("W", outcome_time=3, path=p)


def test_measure_ceilings_documented():
    """#80: ITT-outcome ceilings are documented (W=79, P=92). Since #214 the block-1
    not-taught measures (UE/UR) are confirmed at 12 (the half-size 3x4 control set).
    The block-2 taught-vocabulary measures (TE2/TR2/UE2/UR2, #228 item 5) were
    confirmed against the block-2 word list (2026-07-14) at the same 24/12 denominators
    as block 1, so there are no unconfirmed ceilings."""
    assert set(unconfirmed_ceilings()) == set()
    assert MEASURES["W"].n_trials == 79
    assert MEASURES["P"].n_trials == 92


def test_load_and_prepare_rejects_count_above_ceiling(tmp_path):
    """#80: a count above n_trials raises a clear error naming the measure."""
    df = _make_synthetic_long(n_children=10, seed=5)
    over = MEASURES["W"].n_trials + 5
    df.loc[df[V.SUBJECT_ID] == "S000", V.EWRSWR] = over
    p = tmp_path / "rli.csv"
    df.to_csv(p, index=False)
    with pytest.raises(ValueError, match=r"ewrswr.*ceiling"):
        load_and_prepare(path=p, phase_mode="itt")


@pytest.mark.parametrize(
    ("time", "value", "match"),
    [
        (1, -1.0, r"ewrswr_pre.*lower bound 0"),
        (2, -1.0, r"ewrswr_post.*lower bound 0"),
        (1, 1.5, r"ewrswr_pre.*integer counts"),
        (2, 2.25, r"ewrswr_post.*integer counts"),
        (1, np.inf, r"ewrswr_pre.*infinite"),
        (2, -np.inf, r"ewrswr_post.*infinite"),
    ],
)
def test_load_and_prepare_rejects_negative_or_fractional_counts(tmp_path, time, value, match):
    """Invalid counts must fail before a factory can silently cast them to int."""
    df = _make_synthetic_long(n_children=10, seed=13)
    df[V.EWRSWR] = df[V.EWRSWR].astype(float)
    df.loc[(df[V.SUBJECT_ID] == "S000") & (df[V.TIME] == time), V.EWRSWR] = value
    p = tmp_path / f"rli_invalid_count_t{time}_{value}.csv"
    df.to_csv(p, index=False)
    with pytest.raises(ValueError, match=match):
        load_and_prepare(path=p, phase_mode="itt")


@pytest.mark.parametrize("value", [np.inf, -np.inf])
def test_shared_bounded_count_validator_rejects_infinity(value):
    with pytest.raises(ValueError, match="measure.*infinite"):
        _validate_bounded_counts([0, np.nan, value], 10, "measure")


def test_bounded_count_validator_keeps_missing_and_boundary_values():
    _validate_bounded_counts([np.nan, 0, 10], 10, "measure")


@pytest.mark.parametrize("time", [1, 2])
def test_finite_ceiling_quarantine_preserves_its_missing_cell_policy(tmp_path, time):
    df = _make_synthetic_long(n_children=10, seed=14)
    df.loc[(df[V.SUBJECT_ID] == "S000") & (df[V.TIME] == time), V.EWRSWR] = MEASURES["W"].n_trials + 1
    path = tmp_path / "finite_ceiling.csv"
    df.to_csv(path, index=False)
    with pytest.warns(UserWarning, match="setting to NaN"):
        prepared = load_and_prepare(path=path, outcomes=("W",), drop_ceiling_violations=("W",))
    assert prepared.n_obs == 10
    values = prepared.pre_counts["W"] if time == 1 else prepared.post_counts["W"]
    assert np.isnan(values[prepared.subject_ids == "S000"]).all()
    assert np.isfinite(values[prepared.subject_ids != "S000"]).all()


@pytest.mark.parametrize("value", [np.inf, -np.inf])
def test_aligned_counts_reject_infinity(tmp_path, value):
    df = _make_synthetic_long(n_children=10, seed=14)
    df[V.EWRSWR] = df[V.EWRSWR].astype(float)
    df.loc[df[V.TIME] == 3, V.EWRSWR] = value
    path = tmp_path / "invalid_aligned.csv"
    df.to_csv(path, index=False)
    with pytest.raises(ValueError, match="ewrswr_post.*infinite"):
        load_and_prepare_aligned(path=path, outcomes=("W",))


@pytest.mark.parametrize("value", [np.inf, -np.inf])
def test_ceiling_quarantine_still_rejects_infinity(tmp_path, value):
    df = _make_synthetic_long(n_children=10, seed=14)
    df[V.EWRSWR] = df[V.EWRSWR].astype(float)
    df.loc[df[V.TIME] == 2, V.EWRSWR] = value
    path = tmp_path / "invalid_quarantine.csv"
    df.to_csv(path, index=False)
    with pytest.raises(ValueError, match="ewrswr_post.*infinite"):
        load_and_prepare(path=path, outcomes=("W",), drop_ceiling_violations=("W",))


def test_load_and_prepare_levels(tmp_path):
    """``levels`` yields one row per (child, timepoint t1-t4): four phases, the
    score at each timepoint as the post outcome, and no autoregressive pre."""
    df = _make_synthetic_long(n_children=15, seed=6)
    p = tmp_path / "rli.csv"
    df.to_csv(p, index=False)
    prep = load_and_prepare(path=p, phase_mode="levels")
    assert prep.n_phases == 4
    assert prep.n_obs == 15 * 4
    assert (np.bincount(prep.phase, minlength=4) == 15).all()
    assert prep.pre_logit == {}  # levels has no pre-score
    assert set(prep.post_counts) == set(ITT_OUTCOMES)
    assert set(np.unique(prep.G)).issubset({0, 1})


def test_load_and_prepare_levels_rejects_pre_required(tmp_path):
    df = _make_synthetic_long(n_children=8, seed=7)
    p = tmp_path / "rli.csv"
    df.to_csv(p, index=False)
    with pytest.raises(ValueError, match="pre_required"):
        load_and_prepare(path=p, phase_mode="levels", pre_required=("W",))


def test_baseline_covariate_broadcast_from_t1(tmp_path):
    """A t1-only baseline (here AGEBOOKS, blanked at t2-t4) is broadcast across
    every row by subject merge — so no rows drop and the covariate is finite and
    standardised on every (child, phase) row. This is what lets the gain model
    use t1 ability/SES in ``all`` mode without collapsing to one phase."""
    for mode, n_phases in (("all", 3), ("levels", 4)):
        df = _make_synthetic_long(n_children=12, seed=8)
        df.loc[df[V.TIME] != 1, V.AGEBOOKS] = np.nan  # genuine t1-only baseline
        p = tmp_path / f"rli_{mode}.csv"
        df.to_csv(p, index=False)
        prep = load_and_prepare(path=p, phase_mode=mode, baseline_covariates=(V.AGEBOOKS,))
        assert prep.n_obs == 12 * n_phases  # broadcast -> no rows dropped
        z = prep.covariates[V.AGEBOOKS]
        assert np.all(np.isfinite(z))  # filled on every row
        assert z.mean() == pytest.approx(0.0, abs=1e-10)  # standardised
        assert z.std(ddof=1) == pytest.approx(1.0, abs=1e-10)


def test_load_and_prepare_rejects_covariate_baseline_overlap(tmp_path):
    """A column listed as both a per-row covariate and a t1 baseline_covariate is
    rejected up front (#127/#128): the baseline merge would suffix the duplicate
    (``_x``/``_y``) and the later lookup would ``KeyError``, so the loader fails fast
    with a clear message naming the offending column."""
    df = _make_synthetic_long(n_children=8, seed=9)
    p = tmp_path / "rli.csv"
    df.to_csv(p, index=False)
    with pytest.raises(ValueError, match="exactly one role"):
        load_and_prepare(
            path=p,
            phase_mode="all",
            covariates=(V.AGEBOOKS,),
            baseline_covariates=(V.AGEBOOKS,),
        )


# ---------------------------------------------------------------------------
# load_and_prepare_aligned: onset-aligned per-protocol single gain (LRPAL)
# ---------------------------------------------------------------------------


def test_load_and_prepare_aligned(tmp_path):
    """One row per child, no phases, group recoded to the intervention indicator."""
    df = _make_synthetic_long(n_children=20, seed=21)
    p = tmp_path / "rli.csv"
    df.to_csv(p, index=False)
    prep = load_and_prepare_aligned(path=p)
    assert prep.phase_mode == "aligned"
    assert prep.n_phases == 1
    assert prep.n_obs == prep.n_children == 20
    assert bool((prep.phase == 0).all())
    assert set(np.unique(prep.G)).issubset({0, 1})
    assert set(prep.post_counts) == set(ITT_OUTCOMES)
    assert set(prep.pre_logit) == set(ITT_OUTCOMES)


def test_load_and_prepare_aligned_onset_windows(tmp_path):
    """The crux: the immediate arm's aligned post is t3, the wait-list arm's is t4.

    With each score set equal to its wave index, the loaded post-count reveals
    which wave the aligned window ended on per arm.
    """
    rows = []
    for i in range(8):
        grp = 1 if i % 2 == 0 else 2  # alternate immediate / wait-list
        for t in (1, 2, 3, 4):
            row = {
                V.SUBJECT_ID: f"S{i:03d}",
                V.TIME: t,
                V.GROUP: grp,
                V.AGE: 80 + 6 * (t - 1),
            }
            for s in ITT_OUTCOMES:
                row[MEASURES[s].column] = t  # score == wave index
            rows.append(row)
    p = tmp_path / "rli.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    prep = load_and_prepare_aligned(path=p)
    post = prep.post_counts["W"]
    # G == 1 immediate -> aligned post from t3 (==3); G == 0 wait-list -> t4 (==4)
    assert set(post[prep.G == 1].astype(int)) == {3}
    assert set(post[prep.G == 0].astype(int)) == {4}


def test_aligned_windows_use_known_assignment_and_count_unavailable_children(tmp_path):
    frame = _make_synthetic_long(n_children=12, seed=21)
    frame[V.GROUP] = frame[V.GROUP].astype(float)
    frame.loc[(frame[V.SUBJECT_ID] == "S000") & (frame[V.TIME] == 1), V.GROUP] = np.nan
    frame.loc[frame[V.SUBJECT_ID] == "S001", V.GROUP] = np.nan
    frame = frame.loc[(frame[V.SUBJECT_ID] != "S002") | (frame[V.TIME] == 1)]
    path = tmp_path / "aligned.csv"
    frame.to_csv(path, index=False)
    with pytest.warns(UserWarning, match="dropped 2 of 12"):
        prepared = load_and_prepare_aligned(path=path)
    assert "S000" in prepared.subject_ids
    assert prepared.dropped_by_reason == {"loader": 2}


def test_load_and_prepare_aligned_ability_merged_from_t1(tmp_path):
    """Ability (a t1-only baseline) is merged from t1 for BOTH arms, so even the
    wait-list arm (onset t2) gets a finite, standardised value and no row drops."""
    df = _make_synthetic_long(n_children=12, seed=22)
    df[V.BLOCKS] = np.nan
    t1 = df[V.TIME] == 1
    df.loc[t1, V.BLOCKS] = np.linspace(10.0, 40.0, int(t1.sum()))  # t1-only, varying
    p = tmp_path / "rli.csv"
    df.to_csv(p, index=False)
    prep = load_and_prepare_aligned(path=p, ability_covariate=V.BLOCKS)
    assert prep.n_obs == 12  # nothing dropped despite blocks blank at t2-t4
    z = prep.covariates[V.BLOCKS]
    assert np.all(np.isfinite(z))  # filled for every child incl. wait-list onset rows
    assert z.mean() == pytest.approx(0.0, abs=1e-10)


def test_load_and_prepare_aligned_requires_dose_when_requested(tmp_path):
    """Dose variants drop rows with missing aligned-window cumulative sessions."""
    df = _make_synthetic_long(n_children=12, seed=23)
    dose_by_child = {sid: 80.0 + i for i, sid in enumerate(sorted(df[V.SUBJECT_ID].unique()))}
    df[V.ATTEND_CUMUL] = df[V.SUBJECT_ID].map(dose_by_child)
    sid = df[V.SUBJECT_ID].iloc[0]
    grp = int(df.loc[df[V.SUBJECT_ID] == sid, V.GROUP].iloc[0])
    aligned_post_t = 3 if grp == 1 else 4
    df.loc[
        (df[V.SUBJECT_ID] == sid) & (df[V.TIME] == aligned_post_t),
        V.ATTEND_CUMUL,
    ] = np.nan
    p = tmp_path / "rli.csv"
    df.to_csv(p, index=False)

    with pytest.warns(UserWarning, match="dropped 1"):
        prep = load_and_prepare_aligned(path=p, include_dose=True)

    assert prep.n_obs == 11
    assert "dose" in prep.covariates
    assert np.all(np.isfinite(prep.covariates["dose"]))


def test_load_and_prepare_aligned_rejects_fractional_group_code(tmp_path):
    """#631 finding 5: the aligned loader's per-child ``int(...)`` cast truncated
    a raw 1.5 into the immediate arm; the raw codes must be validated first.
    Constant within child so this isolates the raw-code validation."""
    df = _make_synthetic_long(n_children=10, seed=24)
    df[V.GROUP] = df[V.GROUP].astype(float)
    df.loc[df[V.SUBJECT_ID] == "S000", V.GROUP] = 1.5
    p = tmp_path / "rli_aligned_frac.csv"
    df.to_csv(p, index=False)
    with pytest.raises(ValueError, match=r"invalid group code\(s\).*1\.5"):
        load_and_prepare_aligned(path=p)


def test_load_and_prepare_aligned_rejects_group_flip_within_child(tmp_path):
    """#631 finding 5: the aligned window (t1->t3 vs t2->t4) is chosen by the
    child's arm, so a flipped code must fail loud rather than silently pairing
    the wrong waves. Mirrors the #392 guard in ``load_and_prepare``."""
    df = _make_synthetic_long(n_children=10, seed=25)
    orig = int(df.loc[df[V.SUBJECT_ID] == "S000", V.GROUP].iloc[0])
    df.loc[(df[V.SUBJECT_ID] == "S000") & (df[V.TIME] == 3), V.GROUP] = 3 - orig
    p = tmp_path / "rli_aligned_flip.csv"
    df.to_csv(p, index=False)
    with pytest.raises(ValueError, match="not constant"):
        load_and_prepare_aligned(path=p)


# ---------------------------------------------------------------------------
# #258 review: constant covariates, and the pre/post wave split
# ---------------------------------------------------------------------------


def _with_speech(df: pd.DataFrame, values) -> pd.DataFrame:
    """Attach a ``deapp_c`` (speech production, SP) column with the given values."""
    out = df.copy()
    out["deapp_c"] = values
    return add_missing_indicator_covariates(out)


def test_constant_missing_indicator_is_dropped_not_fatal_complete_column(tmp_path):
    """A COMPLETE column gives an all-zero ``_missing`` indicator (sd = 0).

    That previously raised ValueError("Standard deviation of x must be positive.")
    from inside the loader. It must instead be dropped, with a warning, and reported
    via ``dropped_covariates`` so callers can report the effective adjustment set.
    """
    df = _make_synthetic_long(n_children=16, seed=31)
    rng = np.random.default_rng(7)
    df = _with_speech(df, rng.normal(50.0, 8.0, size=len(df)))  # no NaNs at all
    assert (df["deapp_c_missing"] == 0.0).all()

    p = tmp_path / "rli.csv"
    df.to_csv(p, index=False)

    with pytest.warns(UserWarning, match="deapp_c_missing.*constant"):
        prep = load_and_prepare(
            path=p,
            phase_mode="all",
            outcomes=("W",),
            post_covariates=("deapp_c", "deapp_c_missing"),
        )

    assert "deapp_c_missing" in prep.dropped_covariates
    assert "deapp_c_missing" not in prep.covariates  # gets no coefficient
    assert "deapp_c" in prep.covariates  # the informative one survives
    assert np.all(np.isfinite(prep.covariates["deapp_c"]))


def test_constant_missing_indicator_is_dropped_not_fatal_wholly_missing_column(tmp_path):
    """A WHOLLY MISSING column gives an all-one ``_missing`` indicator (sd = 0).

    The filled value column is then constant too (every entry is the 0.0 fallback),
    so BOTH are dropped rather than crashing the loader.
    """
    df = _make_synthetic_long(n_children=16, seed=32)
    df = _with_speech(df, np.nan)  # nothing observed
    assert (df["deapp_c_missing"] == 1.0).all()

    p = tmp_path / "rli.csv"
    df.to_csv(p, index=False)

    with pytest.warns(UserWarning, match="constant"):
        prep = load_and_prepare(
            path=p,
            phase_mode="all",
            outcomes=("W",),
            post_covariates=("deapp_c", "deapp_c_missing"),
        )

    assert set(prep.dropped_covariates) == {"deapp_c", "deapp_c_missing"}
    assert "deapp_c" not in prep.covariates
    assert "deapp_c_missing" not in prep.covariates


def test_post_subset_filter_drops_wave_constant_indicator(tmp_path):
    """A flag can vary globally but alias the intercept after the final wave mask."""
    p = tmp_path / "rli.csv"
    _make_synthetic_long(n_children=16, seed=33).to_csv(p, index=False)
    prep = load_and_prepare(path=p, phase_mode="levels", outcomes=("W",))
    # The synthetic flag varies on the complete panel, but is exactly constant at t1.
    flag = np.where(prep.phase == 0, 0.123456789, prep.phase.astype(float))
    prep.covariates["test_missing"] = flag
    prep.covariate_time["test_missing"] = "baseline"

    wave = _subset_prepared(prep, prep.phase == 0)
    filtered, effective, dropped = filter_informative_covariates(wave, ("test_missing",))

    assert effective == ()
    assert dropped == ("test_missing",)
    assert "test_missing" not in filtered.covariates
    assert "test_missing" not in filtered.covariate_time
    assert "test_missing" in filtered.dropped_covariates


def test_post_subset_filter_drops_partly_nonfinite_covariate(tmp_path):
    p = tmp_path / "rli.csv"
    _make_synthetic_long(n_children=16, seed=34).to_csv(p, index=False)
    prep = load_and_prepare(path=p, phase_mode="levels", outcomes=("W",))
    wave = _subset_prepared(prep, prep.phase == 0)
    values = np.linspace(-1.0, 1.0, wave.n_obs)
    values[-1] = np.inf
    wave.covariates["partly_nonfinite"] = values

    filtered, effective, dropped = filter_informative_covariates(wave, ("partly_nonfinite",))

    assert effective == ()
    assert dropped == ("partly_nonfinite",)
    assert "partly_nonfinite" not in filtered.covariates


def test_split_covariates_by_wave_puts_sessions_pre_and_states_post():
    """Sessions span the following interval (pre row); states are contemporaneous."""
    pre, post = split_covariates_by_wave(("hs", "hs_missing", "attend", "deapp_c", "deapp_c_missing"))
    assert pre == ("attend",)
    assert post == ("hs", "hs_missing", "deapp_c", "deapp_c_missing")
    assert "attend" in INTERVAL_COVARIATES


def test_post_covariates_are_read_from_the_post_row(tmp_path):
    """A post covariate must take the transition's POST-wave value, not its pre one.

    The contemporaneous DAG puts the state confounders at the same wave as the
    exposure and outcome; loading them from the pre row fits a hybrid pre/post
    adjustment set (#258 review, P1).
    """
    df = _make_synthetic_long(n_children=14, seed=33)
    # Make speech a pure function of the wave, so pre and post values cannot coincide.
    df = _with_speech(df, df[V.TIME].astype(float) * 10.0)

    p = tmp_path / "rli.csv"
    df.to_csv(p, index=False)

    as_post = load_and_prepare(path=p, phase_mode="all", outcomes=("W",), post_covariates=("deapp_c",))
    as_pre = load_and_prepare(path=p, phase_mode="all", outcomes=("W",), covariates=("deapp_c",))

    assert as_post.covariate_time["deapp_c"] == "post"
    assert as_pre.covariate_time["deapp_c"] == "pre"

    # Transitions are (1,2), (2,3), (3,4): post waves are 2/3/4, pre waves 1/2/3.
    post_raw = as_post.covariate_scalers["deapp_c"].inverse(as_post.covariates["deapp_c"])
    pre_raw = as_pre.covariate_scalers["deapp_c"].inverse(as_pre.covariates["deapp_c"])
    phase = as_post.phase
    np.testing.assert_allclose(post_raw, (phase + 2) * 10.0)
    np.testing.assert_allclose(pre_raw, (phase + 1) * 10.0)


def test_covariate_cannot_be_requested_at_both_waves(tmp_path):
    df = _make_synthetic_long(n_children=8, seed=34)
    rng = np.random.default_rng(3)
    df = _with_speech(df, rng.normal(50.0, 8.0, size=len(df)))
    p = tmp_path / "rli.csv"
    df.to_csv(p, index=False)

    with pytest.raises(ValueError, match="both the pre and the post row"):
        load_and_prepare(
            path=p,
            phase_mode="all",
            outcomes=("W",),
            covariates=("deapp_c",),
            post_covariates=("deapp_c",),
        )


def _apt_frame(values):
    return pd.DataFrame({V.SUBJECT_ID: [f"S{i}" for i in range(len(values))], V.APTINFO: values})


def test_apt_information_doubling_is_exact_on_half_marks():
    """Half marks are the only fractional part, so x2 is a lossless integer count."""
    out = add_apt_derived_scores(_apt_frame([0.0, 3.5, 12.0, 37.5]))

    assert out[V.APTINFO_X2].tolist() == [0.0, 7.0, 24.0, 75.0]
    assert (out[V.APTINFO_X2].dropna() % 1 == 0).all()
    # the proportion is preserved, which is what keeps the logit mean structure intact
    assert (out[V.APTINFO_X2] / 80).round(6).tolist() == (out[V.APTINFO] / 40).round(6).tolist()


def test_apt_information_rounding_gives_a_whole_mark_comparator():
    out = add_apt_derived_scores(_apt_frame([0.0, 3.5, 12.0, 37.5]))

    # numpy/pandas round half to even; the comparator only has to be a valid count
    assert (out[V.APTINFO_R40].dropna() % 1 == 0).all()
    assert out[V.APTINFO_R40].max() <= 40


def test_apt_doubling_fails_loudly_on_unexpected_fractions():
    """A quarter mark would make the x2 mapping non-integer; fail rather than coerce."""
    with pytest.raises(ValueError, match="fractional parts other than 0.5"):
        add_apt_derived_scores(_apt_frame([1.0, 2.25]))


def test_apt_derivation_is_a_noop_without_the_source_column():
    frame = pd.DataFrame({V.SUBJECT_ID: ["S0"], "basread": [3.0]})

    assert add_apt_derived_scores(frame).equals(frame)


def test_apt_measures_are_within_their_confirmed_ceilings():
    """Renfrew (1997): grammar 37, information 40 (80 on the half-mark scale)."""
    for symbol, expected in (("EG", 37), ("EI", 80), ("EI40", 40)):
        measure = MEASURES[symbol]
        assert measure.n_trials == expected
        assert measure.n_trials_confirmed


def test_subset_helpers_slice_every_per_row_field_together(tmp_path):
    """Both subset helpers must slice every row-aligned field with the mask.

    ``preprocessing._subset_prepared`` (the floor-rule restriction path) left
    ``pre_counts`` full-length while every other array was subset — a latent
    misalignment found in the 2026-08-20 ITT code review (finding 4,
    ``notes/202608201205-itt-code-review-findings.md``). This test is
    structural: it discovers the per-row fields of :class:`PreparedData` from
    the loaded object itself, so a future field added to the dataclass but
    missed by either helper fails here rather than silently misaligning.
    """
    import dataclasses

    from language_reading_predictors.statistical_models.preprocessing import _subset
    from language_reading_predictors.statistical_models.preprocessing import (
        _subset_prepared,
    )

    df = _make_synthetic_long(n_children=20, seed=7)
    p = tmp_path / "rli.csv"
    df.to_csv(p, index=False)
    prep = load_and_prepare(path=p, phase_mode="itt", covariates=(V.MUMEDUPOST16,))
    assert prep.pre_counts, "fixture must exercise the pre_counts field"
    mask = np.zeros(prep.n_obs, dtype=bool)
    mask[::2] = True

    per_row: dict[str, dict[str | None, np.ndarray]] = {}
    for f in dataclasses.fields(prep):
        value = getattr(prep, f.name)
        if isinstance(value, np.ndarray) and value.shape[:1] == (prep.n_obs,):
            per_row[f.name] = {None: value}
        elif isinstance(value, dict):
            arrays = {key: v for key, v in value.items() if isinstance(v, np.ndarray) and v.shape[:1] == (prep.n_obs,)}
            if arrays:
                per_row[f.name] = arrays
    assert {
        "subject_ids",
        "G",
        "pre_logit",
        "pre_counts",
        "post_counts",
        "covariates",
    } <= set(per_row)

    for label, subset in (
        ("preprocessing._subset_prepared", _subset_prepared(prep, mask)),
        ("factories._subset", _subset(prep, mask)),
    ):
        assert subset.n_obs == int(mask.sum())
        for field_name, arrays in per_row.items():
            for key, parent in arrays.items():
                child = getattr(subset, field_name)
                if key is not None:
                    child = child[key]
                assert child.shape[:1] == (subset.n_obs,), (
                    f"{label}: {field_name}{'' if key is None else f'[{key}]'} was not sliced with the row mask"
                )
                if field_name == "child_idx":
                    continue  # re-derived densely on the kept subjects
                np.testing.assert_array_equal(child, parent[mask])
