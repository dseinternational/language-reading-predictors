# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
# Model ID documentation updated by a LLM-based AI tool (Codex/GPT-6).

"""Canonical model IDs and their legacy aliases (issue #168).

Both registries use ``<project>-<study>-<family>-<nnn>`` keys. The fit commands
accept the canonical forms below and the original IDs via :func:`registry_aliases`.

Three representations of the same id (numbers zero-padded to 3 digits in canonical
form; the legacy ids use 2 digits, which the transform accounts for):

===============  =================  =================
Use              Form               Example
===============  =================  =================
Display / docs   UPPER, hyphen      ``LRP-RLI-ITT-010``
CLI / paths      lower, hyphen      ``lrp-rli-itt-010``
Python module    lower, underscore  ``lrp_rli_itt_010``
===============  =================  =================

The :data:`_VARIANT_RENUMBER` table maps legacy suffixes to distinct numbers.
For example, ``lrpgf01b`` becomes ``lrp-rli-gf-101`` and ``lrpgf01m`` becomes
``lrp-rli-gf-201``. The inverse table recovers the original suffix.

Deliberately dependency-free (stdlib only): the family of a *bare* ``lrp##`` model
(e.g. ``lrp65``) is not visible in its id, so the caller supplies its ``kind``
(``ModelSpec`` has it; the GB models embed ``gbg``/``gbl`` so need none). This keeps
the module importable without the PyMC / model-building stack.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

PROJECT_CODE = "lrp"
"""The only project today; part of every canonical id."""

#: ``ModelSpec.kind`` -> canonical family code. Joint-outcome ITT models stay in the
#: ITT family (plan D-4; the joint structure is carried as ``variant_role``); both
#: mediation kinds share ``med``. ``growth`` (LRP69/70) and ``historical_growth``
#: (the RLM cohort's ``rlmhg``) were added after the plan note.
FAMILY_BY_KIND: dict[str, str] = {
    "itt": "itt",
    "joint": "itt",
    "gain_factors": "gf",
    "level_factors": "lf",
    "aligned": "al",
    "did": "did",
    "horseshoe": "hs",
    "corr_factor": "mm",
    "mechanism": "mech",
    "mediation": "med",
    "mediation_multi": "med",
    "adjusted": "adj",
    "lcsm": "lcsm",
    "dose_response": "dose",
    "growth": "gc",
    "historical_growth": "hg",
    "historical_joint": "jc",
    "survival": "surv",
    "block_exposure": "bx",
    "concurrent": "ca",
    "long_corr_factor": "lcf",
    "joint_mechanism": "jm",
    "pooled_levels": "pl",
}

#: Family codes that are embedded in the legacy id itself (so no ``kind`` is needed
#: to parse them), in the order the legacy id spells them.
_EMBEDDED_FAMILIES: tuple[str, ...] = (
    "itt", "gf", "lf", "al", "did", "hs", "mm", "gbg", "gbl", "hg", "jc", "surv", "bx", "ca", "lcf", "jm", "pl",
)

#: Legacy prefix -> (project, study). ``rlm`` is a *study* under the ``lrp`` project.
_STUDY_BY_PREFIX: dict[str, str] = {"lrp": "rli", "rlm": "rlm"}
_PREFIX_BY_STUDY: dict[str, str] = {"rli": "lrp", "rlm": "rlm"}

#: Controlled variant-suffix vocabulary -> the ``variant_role`` it denotes. The
#: suffix is not spelled in the canonical id (it is folded into the parent+100
#: number); it is recovered from the legacy id for ``variant_role`` metadata.
VARIANT_ROLE_BY_SUFFIX: dict[str, str] = {
    "b": "companion",
    "base": "comparator",
    "d": "dose_sensitivity",
    "a": "alternate",
    "m": "moderation",
    # The response-link sensitivity role (#596). The level and ITT families spell
    # their blending link companions ``b`` because 1xx was free there; in the gain
    # family 1xx is already the treated-only ``b`` companions and 2xx the ``m``
    # moderation variants, so the role needs its own suffix to keep the documented
    # "one suffix, one block" rule -- ``f`` (floor) in the 3xx block.
    "f": "link_sensitivity",
}
_LETTER_SUFFIXES: frozenset[str] = frozenset(
    s for s in VARIANT_ROLE_BY_SUFFIX if len(s) == 1
)
_WORD_SUFFIXES: frozenset[str] = frozenset(
    s for s in VARIANT_ROLE_BY_SUFFIX if len(s) > 1
)

#: Legacy variant ID to family code and canonical number.
_VARIANT_RENUMBER: dict[str, tuple[str, int]] = {
    "lrpgf01b": ("gf", 101),
    "lrpgf02b": ("gf", 102),
    "lrpgf03b": ("gf", 103),
    "lrpgf04b": ("gf", 104),
    "lrpgf05b": ("gf", 105),
    "lrpgf06b": ("gf", 106),
    "lrpgf07b": ("gf", 107),
    "lrpgf08b": ("gf", 108),
    # The gf ``m`` (moderation-variant, #391 finding 3) suffix takes the uniform
    # 2xx block — parent+200 — rather than per-parent alphabetical +100/+200:
    # gf-009..011 have no ``b`` companion, so mapping their ``m`` variants to 1xx
    # while gf-001..008's land at 2xx would scatter one family role across two
    # blocks. One suffix, one block.
    "lrpgf01m": ("gf", 201),
    "lrpgf02m": ("gf", 202),
    "lrpgf03m": ("gf", 203),
    "lrpgf04m": ("gf", 204),
    "lrpgf05m": ("gf", 205),
    "lrpgf06m": ("gf", 206),
    "lrpgf07m": ("gf", 207),
    "lrpgf08m": ("gf", 208),
    "lrpgf09m": ("gf", 209),
    "lrpgf10m": ("gf", 210),
    "lrpgf11m": ("gf", 211),
    # The level family's phoneme-blending response-link companion (#584 decision 2),
    # the same ``b`` role as the ITT pair below and in the same 1xx block.
    "lrplf06b": ("lf", 106),
    # The randomised-window comparators (#584 decision 3) take the uniform 2xx
    # block under the ``a`` (alternate) suffix, for the same reason the gf ``m``
    # variants do: one suffix, one block. They cannot take 1xx here — ``lf-106``
    # is the blending link companion, and scattering one family role across two
    # blocks is exactly what the gf note above rejects.
    "lrplf01a": ("lf", 201),
    "lrplf02a": ("lf", 202),
    "lrplf03a": ("lf", 203),
    "lrplf04a": ("lf", 204),
    "lrplf05a": ("lf", 205),
    "lrplf06a": ("lf", 206),
    "lrplf07a": ("lf", 207),
    "lrplf08a": ("lf", 208),
    "lrplf09a": ("lf", 209),
    "lrplf10a": ("lf", 210),
    "lrplf11a": ("lf", 211),
    # The phoneme-blending response-link companions (#596, #619). The ``f``
    # link-sensitivity suffix takes the **3xx block in every family**, so an id of
    # the form ``-3NN`` reads as "the link companion of -0NN" wherever it appears.
    # It opened at 3xx because the gain family's 1xx and 2xx were already the ``b``
    # and ``m`` roles; keeping one block for the suffix everywhere is the rule the
    # gf ``m`` note below states, applied from the start rather than retrofitted.
    "lrpgf06f": ("gf", 306),
    "lrpal06f": ("al", 306),
    "lrpca07f": ("ca", 307),
    "lrp84f": ("dose", 384),
    "lrp87f": ("med", 387),
    "lrpitt08b": ("itt", 108),
    "lrpitt13b": ("itt", 113),
    "lrpitt14b": ("itt", 114),
    "lrpitt15b": ("itt", 115),
    "lrpal01d": ("al", 101),
    "lrpdid07base": ("did", 107),
    "lrp72base": ("mech", 172),
    "lrp104base": ("mech", 204),
    "lrp77a": ("dose", 177),
    "lrp77base": ("dose", 277),
}

#: Inverse of :data:`_VARIANT_RENUMBER`: (family, canonical number) -> legacy id.
_VARIANT_LEGACY_ID: dict[tuple[str, int], str] = {
    (fam, num): legacy for legacy, (fam, num) in _VARIANT_RENUMBER.items()
}

#: Every valid canonical family code: the kind-mapped families plus the GB
#: gain/level codes. ``_CANONICAL_RE`` is restricted to these so an unknown family
#: (a typo like ``lrp-rli-zzz-010``) is not treated as canonical — and therefore
#: not silently remapped to a legacy id, which would risk running the wrong model.
_ALL_FAMILY_CODES: frozenset[str] = frozenset(FAMILY_BY_KIND.values()) | {"gbg", "gbl"}


def _alt(options: Iterable[str]) -> str:
    """Regex alternation, longest option first so no shorter code shadows a longer one."""
    return "|".join(sorted(options, key=lambda s: (-len(s), s)))


# The legacy regex derives its family + suffix sub-patterns from the declared maps
# above. Canonical IDs have no suffix.
_LETTER_SUFFIX_CLASS = "".join(sorted(_LETTER_SUFFIXES))

# The fam group accepts every family code so the ``rlm`` study can embed the
# bare-in-RLI families (adj/mm/jc/...) in its legacy ids; ``parse_legacy``
# still rejects a non-embedded family after the ``lrp`` prefix (no such legacy
# id was ever issued, e.g. ``lrpadj65`` — the RLI legacy form is ``lrp65``).
_LEGACY_RE = re.compile(
    r"^(?P<prefix>lrp|rlm)"
    rf"(?P<fam>{_alt(_ALL_FAMILY_CODES)})?"
    r"(?P<num>\d+)"
    rf"(?P<suffix>{_alt(_WORD_SUFFIXES)}|[{_LETTER_SUFFIX_CLASS}])?$"
)
_CANONICAL_RE = re.compile(
    r"^(?P<project>lrp)-(?P<study>rli|rlm)-"
    rf"(?P<family>{_alt(_ALL_FAMILY_CODES)})-(?P<num>\d+)$"
)


class ModelIdError(ValueError):
    """Raised when a model id cannot be parsed or a bare id lacks its ``kind``."""


@dataclass(frozen=True)
class ModelId:
    """A parsed canonical model id and its three rendered forms.

    ``number`` is the canonical number. ``suffix`` holds
    the original legacy suffix as metadata only (it drives ``variant_role`` and the
    exact legacy round-trip, and is **not** rendered into the canonical forms).
    """

    project: str
    study: str
    family: str
    number: int
    suffix: str | None = None

    @property
    def cli(self) -> str:
        """Lower-hyphen form used on the CLI and in output paths."""
        return f"{self.project}-{self.study}-{self.family}-{self.number:03d}"

    @property
    def display(self) -> str:
        """UPPER-hyphen form for docs / report titles."""
        return self.cli.upper()

    @property
    def module(self) -> str:
        """Lower-underscore form for the Python module name."""
        return self.cli.replace("-", "_")

    @property
    def variant_role(self) -> str | None:
        """The variant role denoted by the (legacy) suffix, if any."""
        return VARIANT_ROLE_BY_SUFFIX.get(self.suffix) if self.suffix else None

    @property
    def legacy(self) -> str:
        """The legacy id this canonical id maps back to (2-digit number)."""
        if self.suffix is not None:
            # Variant: recover the exact legacy id from the renumber table (the
            # number alone is lossy, so a table lookup is the reverse of truth).
            return _VARIANT_LEGACY_ID[(self.family, self.number)]
        n = f"{self.number:02d}"
        # The ``rlm`` study has no historical bare aliases to preserve, so its
        # legacy ids ALWAYS embed the family code (``rlmadj01``, ``rlmjc01``);
        # only the RLI study keeps the historical bare families (mech/med/adj/
        # lcsm/dose/gc), where the family is not spelled in the legacy id
        # (e.g. ``lrp65``).
        if self.family in _EMBEDDED_FAMILIES or self.study != "rli":
            return f"{_PREFIX_BY_STUDY[self.study]}{self.family}{n}"
        return f"{_PREFIX_BY_STUDY[self.study]}{n}"


def parse_legacy(legacy_id: str, *, kind: str | None = None, study: str | None = None) -> ModelId:
    """Parse a legacy id (``lrpitt10``, ``lrp65``, ``lrpgbg12``, ``rlmhg01`` ...).

    ``kind`` is required only for *bare* ``lrp##`` models whose family is not spelled
    in the id (``lrp65`` -> needs ``kind="adjusted"``); ids that embed their family
    (``lrpitt``/``lrpgf``/``lrpgbg`` ...) ignore it. ``study`` overrides the study
    otherwise inferred from the prefix (``lrp`` -> ``rli``, ``rlm`` -> ``rlm``).
    """
    m = _LEGACY_RE.match(legacy_id)
    if m is None:
        raise ModelIdError(f"Unrecognised legacy model id: {legacy_id!r}")
    embedded = m.group("fam")
    suffix = m.group("suffix")
    study_code = study or _STUDY_BY_PREFIX[m.group("prefix")]
    if (
        embedded is not None
        and m.group("prefix") == "lrp"
        and embedded not in _EMBEDDED_FAMILIES
    ):
        # The RLI legacy scheme never embedded the bare families (adj/mech/...):
        # ``lrpadj65`` was never issued and must not silently parse (only the
        # ``rlm`` study embeds every family code in its legacy ids).
        raise ModelIdError(f"Unrecognised legacy model id: {legacy_id!r}")
    if embedded is not None:
        family = embedded
    elif kind is not None:
        if kind not in FAMILY_BY_KIND:
            raise ModelIdError(f"No family code for kind {kind!r} (id {legacy_id!r})")
        family = FAMILY_BY_KIND[kind]
    else:
        raise ModelIdError(
            f"Bare id {legacy_id!r} needs its kind to resolve a family code."
        )
    if suffix is not None:
        entry = _VARIANT_RENUMBER.get(legacy_id.lower())
        if entry is None:
            raise ModelIdError(
                f"Variant id {legacy_id!r} is not in the variant renumber table."
            )
        family, number = entry
    else:
        number = int(m.group("num"))
    return ModelId(
        project=PROJECT_CODE,
        study=study_code,
        family=family,
        number=number,
        suffix=suffix,
    )


def to_canonical(
    legacy_id: str,
    *,
    kind: str | None = None,
    study: str | None = None,
    form: str = "cli",
) -> str:
    """Canonical id for a legacy id, in ``form`` = ``"cli"`` / ``"display"`` / ``"module"``."""
    mid = parse_legacy(legacy_id, kind=kind, study=study)
    try:
        return getattr(mid, form)
    except AttributeError as exc:  # pragma: no cover - guard against a typo'd form
        raise ModelIdError(f"Unknown id form {form!r}") from exc


def parse_canonical(canonical_id: str) -> ModelId:
    """Parse any canonical form (display / cli / module) into a :class:`ModelId`."""
    normalised = canonical_id.strip().lower().replace("_", "-")
    m = _CANONICAL_RE.match(normalised)
    if m is None:
        raise ModelIdError(f"Unrecognised canonical model id: {canonical_id!r}")
    family = m.group("family")
    number = int(m.group("num"))
    legacy = _VARIANT_LEGACY_ID.get((family, number))
    suffix = None
    if legacy is not None:
        match = _LEGACY_RE.fullmatch(legacy)
        if match is None:
            raise ModelIdError(f"Invalid legacy variant in renumber table: {legacy!r}")
        suffix = match.group("suffix")
    return ModelId(
        project=m.group("project"),
        study=m.group("study"),
        family=family,
        number=number,
        suffix=suffix,
    )


def registry_aliases(keys: Iterable[str]) -> dict[str, str]:
    """Index CLI, display, module and legacy IDs by their lower-case spelling.

    Starting from registered keys resolves bare aliases such as ``lrp65`` without
    importing model specifications. Custom keys remain usable by name.
    """
    aliases: dict[str, str] = {}
    for key in keys:
        aliases[key.lower()] = key
        try:
            mid = parse_canonical(key)
        except ModelIdError:
            continue
        for form in (mid.legacy, mid.cli, mid.module):
            aliases[form.lower()] = key
    return aliases


def to_legacy(canonical_id: str) -> str:
    """Legacy id for any canonical form (the reverse of :func:`to_canonical`)."""
    return parse_canonical(canonical_id).legacy


def looks_canonical(model_id: str) -> bool:
    """True if ``model_id`` is written in a canonical form (has the study segment)."""
    return _CANONICAL_RE.match(model_id.strip().lower().replace("_", "-")) is not None


def resolve_to_canonical(
    model_id: str, *, kind: str | None = None, study: str | None = None
) -> str:
    """Normalise any id (legacy or canonical, any form) to its canonical CLI id.

    A bare legacy ID such as ``lrp65`` needs its ``kind``. Callers without it
    can use :func:`registry_aliases` with the registered keys. Anything unrecognised is returned
    unchanged so the caller's own "unknown model" handling still fires.
    """
    stripped = model_id.strip()
    if looks_canonical(stripped):
        return parse_canonical(stripped).cli
    try:
        return parse_legacy(stripped, kind=kind, study=study).cli
    except ModelIdError:
        return model_id


def resolve_to_legacy(model_id: str) -> str:
    """Normalise a user-supplied id to its legacy form.

    A canonical id (any form) is mapped back to its legacy id; anything else
    (already-legacy, or unrecognised) is returned unchanged. Retained for
    back-compatibility and for callers that still key on legacy ids.
    """
    if looks_canonical(model_id):
        try:
            return to_legacy(model_id)
        except ModelIdError:
            return model_id
    return model_id
