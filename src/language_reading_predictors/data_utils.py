# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later


import hashlib
import io
import warnings

import numpy as np
import pandas as pd

from language_reading_predictors.paths import DATA_DIR

from language_reading_predictors.data_variables import Variables as vars
from language_reading_predictors.data_variables import Categories as cats

RLI_DATA_PATH = DATA_DIR / "rli_data_long.csv"
DEFAULT_GROUPKFOLD_SPLITS = 5

# Known-corrupt source cells quarantined to missing at load (#631 finding 3).
# Provenance: notes/202608262120-erb-word-repetition-quarantine-631.md.
#
# The t4 ERB word-repetition row for ID_FDCBDCF29AC0BF03 records erbword=28,
# erbnw=14, erbto=14 — the sole violation of the additivity identity
# erbto == erbword + erbnw, which holds exactly on the other 201 of 202
# complete rows, and erbword's maximum on every other row is 18. A word/total
# transposition (erbword=14, erbto=28) is plausible but cannot be verified from
# this checkout, so per the #631 decision rule the affected cells are recorded
# as missing pending source-archive verification — never guessed. erbnw=14 is
# consistent under both readings and is kept. The child's t3 row repeats the
# corrupt value through the derived erbword/erbto ``_next`` and ``_gain``
# columns, so those cells are quarantined with it.
#
# Each entry is (subject_id, time, columns-to-set-missing). This list is the
# single sanctioned bypass of :func:`validate_erb_consistency`.
KNOWN_BAD_CELLS: tuple[tuple[str, int, tuple[str, ...]], ...] = (
    ("ID_FDCBDCF29AC0BF03", 4, (vars.ERBWORD, vars.ERBTO)),
    (
        "ID_FDCBDCF29AC0BF03",
        3,
        (vars.ERBWORD_NEXT, vars.ERBWORD_GAIN, vars.ERBTO_NEXT, vars.ERBTO_GAIN),
    ),
)


def quarantine_known_bad_cells(df: pd.DataFrame) -> None:
    """Set the :data:`KNOWN_BAD_CELLS` entries to missing, in place.

    Emits a single warning naming the quarantined cells and the provenance note
    (notes/202608262120-erb-word-repetition-quarantine-631.md) so no analysis
    consumes the corrupt values silently.
    """
    quarantined: list[str] = []
    for subject, time, columns in KNOWN_BAD_CELLS:
        row_mask = (df[vars.SUBJECT_ID] == subject) & (df[vars.TIME] == time)
        for col in columns:
            if col not in df.columns:
                continue
            hit = row_mask & df[col].notna()
            if hit.any():
                df.loc[hit, col] = pd.NA
                quarantined.append(f"{col}@t{time}")
    if quarantined:
        warnings.warn(
            "quarantined known-bad cell(s) to missing pending "
            f"source-archive verification (#631 finding 3): {', '.join(quarantined)} "
            f"for {KNOWN_BAD_CELLS[0][0]}. See "
            "notes/202608262120-erb-word-repetition-quarantine-631.md.",
            stacklevel=3,
        )


def validate_erb_consistency(df: pd.DataFrame) -> None:
    """Check the observed ERB word and nonword repetition scores.

    Check each observed score against zero and its observed maximum
    (18 for each part, 36 for their sum). These maxima are provisional
    until the test ceilings can be verified. Also check additivity on
    complete rows. Only the raw cells listed in :data:`KNOWN_BAD_CELLS`
    are exempt. The loader has already set them to missing.
    """
    caps = {vars.ERBWORD: 18, vars.ERBNW: 18, vars.ERBTO: 36}
    present = [col for col in caps if col in df]
    if not present:
        return
    scores = df[present].copy()
    for subject, time, columns in KNOWN_BAD_CELLS:
        quarantined = [col for col in columns if col in scores]
        if quarantined:
            mask = (df[vars.SUBJECT_ID] == subject) & (df[vars.TIME] == time)
            scores.loc[mask, quarantined] = pd.NA
    scores = scores.apply(pd.to_numeric, errors="raise").astype("float64")
    violates = (scores.lt(0) | scores.gt(pd.Series(caps).loc[present])).any(axis=1)
    if len(present) == len(caps):
        complete = scores.notna().all(axis=1)
        violates |= complete & (scores[vars.ERBWORD] + scores[vars.ERBNW] != scores[vars.ERBTO])
    if violates.any():
        rows = df.loc[violates, [vars.SUBJECT_ID, vars.TIME]]
        pairs = ", ".join(f"{s}@t{t}" for s, t in rows.itertuples(index=False))
        raise ValueError(
            "ERB word/nonword repetition inconsistency (erbword + erbnw != "
            "erbto, a negative value, or a value above the observed-maximum "
            f"caps 18/18/36) at: {pairs}. Verify the cell(s) against the source "
            "archive; the single sanctioned bypass is data_utils.KNOWN_BAD_CELLS "
            "(see notes/202608262120-erb-word-repetition-quarantine-631.md)."
        )


def load_data() -> pd.DataFrame:
    data_path = RLI_DATA_PATH
    # Hash the exact bytes parsed, then carry their identity through filtering.
    source = data_path.read_bytes()
    df = pd.read_csv(io.BytesIO(source)).convert_dtypes()
    # Known-corrupt cells go to missing before any dtype/derivation step, and the
    # ERB integrity check then guards against any new violation slipping in
    # (#631 finding 3; notes/202608262120-erb-word-repetition-quarantine-631.md).
    quarantine_known_bad_cells(df)
    validate_erb_consistency(df)
    configure_data_types(df)
    add_intervention_schema(df)
    _broadcast_t1_only_baselines(df)
    df.attrs.update(data_path=str(data_path), data_sha256=hashlib.sha256(source).hexdigest())
    return df


#: Columns recorded once at t1 that the long format leaves null at every later
#: wave, and that are broadcast across a child's rows by
#: :func:`_broadcast_t1_only_baselines`. Both are WPPSI-III non-verbal subtests.
#: Kept as an explicit tuple rather than derived from
#: ``Variables.TIME_INVARIANT_BASELINES``: most entries in that list are already
#: replicated across waves in the source extract, so broadcasting them would be a
#: no-op at best, and the two that genuinely need it should be named.
_T1_ONLY_BASELINES: tuple[str, ...] = (vars.BLOCKS, vars.OBJASS)


def _broadcast_t1_only_baselines(df: pd.DataFrame) -> None:
    """Broadcast the t1-only non-verbal subtests across each child's rows.

    In the long format ``blocks`` and ``objass`` are present only on the t1 row,
    so broadcasting a child's single value to all their rows makes them usable as
    time-invariant baseline covariates (issue #186). Both are in
    ``Variables.DEFAULT_EXCLUDED``, so this changes no default predictor set — it
    only affects models that opt one in via ``include`` (it realises the intent
    documented by ``Variables.TIME_INVARIANT_BASELINES``).

    ``objass`` is handled here for the same reason ``blocks`` is: a t1-only column
    that is broadcast and one that is not would behave differently in any model
    that opted it in, which is exactly the kind of asymmetry that goes unnoticed.
    The statistical models do not depend on this — they pull the ability covariate
    from t1 themselves — so this is about the boosting/exploratory path.
    """
    baseline = df.loc[df[vars.TIME] == 1].set_index(vars.SUBJECT_ID)
    if not baseline.index.is_unique:
        raise ValueError("A child has more than one t1 row for the baseline subtests.")
    for column in _T1_ONLY_BASELINES:
        if column in baseline:
            df[column] = df[vars.SUBJECT_ID].map(baseline[column])


def add_intervention_schema(df: pd.DataFrame) -> None:
    """Derive the ``period`` index and ``on_intervention`` indicator in place.

    Single source of truth for the period-resolved / intervention-aligned
    analyses (#104). Both columns are derived from ``group`` and ``time`` so
    nothing downstream hard-codes the group x period mapping.

    - ``period`` indexes the gain interval starting at the current wave: a
      gain recorded at baseline wave ``t`` covers period ``t``
      (``t`` in {1, 2, 3}; ``*_gain`` columns are NaN at t4). It equals
      ``time``.
    - ``on_intervention`` is ``True`` when the child was receiving the
      intervention during that period. The immediate group (``group == 1``)
      is on from period 1; the waitlist group (``group == 2``) is off in
      period 1 only and on from period 2 (after crossover). So a row is off
      intervention iff ``(group == 2) & (period == 1)``.

    Must run after :func:`configure_data_types` (which casts ``group`` /
    ``time`` to integers) and before any call to
    :func:`configure_data_categories` (which would remap ``group`` to label
    strings).
    """
    # NOTE: ``period`` is set equal to ``time`` for every row, so t4 rows carry
    # ``period == 4`` and (via the rule below) ``on_intervention == True`` as a
    # byproduct — even though a gain interval only spans periods {1, 2, 3} and the
    # ``*_gain`` columns are NaN at t4. Those values are only meaningful on gain
    # rows (where t4 is NaN and so drops out anyway). Do NOT use ``period`` /
    # ``on_intervention`` to filter a *level* (per-timepoint) analysis without also
    # excluding ``time == 4``; otherwise the t4 wave would be mislabelled as a
    # fourth on-intervention period.
    df[vars.PERIOD] = df[vars.TIME]
    df[vars.ON_INTERVENTION] = (
        (df[vars.GROUP] == 1) | (df[vars.PERIOD] >= 2)
    ).astype("boolean")


def load_and_filter(
    target_var: str,
    predictor_vars: list[str],
    outlier_threshold: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load data, filter to rows with non-null target, and optionally exclude outliers.

    Returns (df, X, y, groups) where *X* has ``pd.NA`` replaced with
    ``np.nan`` and cast to ``float64``.  Missing values are left in place
    because LightGBM handles NaN natively.
    """
    df = load_data()
    df = df[df[target_var].notna()].copy()
    if outlier_threshold is not None:
        df = df[df[target_var] < outlier_threshold]
    X = df[predictor_vars].replace({pd.NA: np.nan}).astype("float64")
    y = df[target_var].astype("float64")
    groups = df[vars.SUBJECT_ID]
    return df, X, y, groups


def configure_data_types(df: pd.DataFrame) -> None:
    numeric = list(vars.NUMERIC)
    gains = list(vars.GAINS)
    nexts = list(vars.NEXTS)
    categorical = list(vars.CATEGORICAL)

    df[numeric] = df[numeric].astype("Float64")
    df[gains] = df[gains].astype("Float64")
    df[nexts] = df[nexts].astype("Float64")
    df[categorical] = df[categorical].astype("UInt8")


def configure_data_categories(df: pd.DataFrame):
    df[vars.TIME] = df[vars.TIME].map(cats.TIME).astype("category")
    df[vars.AREA] = df[vars.AREA].map(cats.AREA).astype("category")
    df[vars.GROUP] = df[vars.GROUP].map(cats.GROUP).astype("category")
    df[vars.GENDER] = df[vars.GENDER].map(cats.GENDER).astype("category")
    df[vars.HEARING] = df[vars.HEARING].map(cats.IMPAIRED).astype("category")
    df[vars.VISION] = df[vars.VISION].map(cats.IMPAIRED).astype("category")
    df[vars.EARINF] = df[vars.EARINF].map(cats.NO_YES).astype("category")
    df[vars.MUMOCC] = df[vars.MUMOCC].astype("category")
    df[vars.DADOCC] = df[vars.DADOCC].astype("category")
    df[vars.BEDTIMEREAD] = (
        df[vars.BEDTIMEREAD].map(cats.WEEKLY_READING).astype("category")
    )
    df[vars.OTHERTIMEREAD] = (
        df[vars.OTHERTIMEREAD].map(cats.WEEKLY_READING).astype("category")
    )
