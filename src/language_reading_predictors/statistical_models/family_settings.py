# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Validate registered models' typed family settings.

Each ``SPEC`` must declare an instance of its family's settings dataclass and
leave ``extra`` empty. Legacy ``from_legacy_extra`` adapters remain for archived
configurations. ``family_registry`` also describes resolvers and pipelines.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from language_reading_predictors.statistical_models.family_registry import FAMILIES

if TYPE_CHECKING:
    from language_reading_predictors.statistical_models.context import ModelSpec

__all__ = [
    "SETTINGS_CLASSES",
    "settings_class_for",
    "registered_settings_failures",
]

SETTINGS_CLASSES: dict[str, type] = {
    kind: descriptor.settings_class() for kind, descriptor in FAMILIES.items()
}


def settings_class_for(kind: str) -> type:
    """The settings class ``kind`` must declare, or ``KeyError`` naming the gap."""

    try:
        return SETTINGS_CLASSES[kind]
    except KeyError:
        raise KeyError(
            f"{kind!r} has no registered settings class; add it to "
            "family_registry.FAMILIES when the family is introduced"
        ) from None


def registered_settings_failures(spec: ModelSpec) -> list[str]:
    """Return failures of the settings-instance and empty-``extra`` requirements."""

    failures: list[str] = []
    try:
        expected = settings_class_for(spec.kind)
    except KeyError as exc:
        return [f"{spec.model_id}: {exc.args[0]}"]

    settings = spec.model_settings
    if settings is None:
        failures.append(f"{spec.model_id}: declares no model_settings; kind={spec.kind!r} requires {expected.__name__}")
    elif isinstance(settings, type) or not dataclasses.is_dataclass(settings):
        failures.append(f"{spec.model_id}: model_settings must be a settings *instance*, got {settings!r}")
    elif not isinstance(settings, expected):
        failures.append(
            f"{spec.model_id}: kind={spec.kind!r} requires {expected.__name__}, got {type(settings).__name__}"
        )

    if spec.extra:
        failures.append(
            f"{spec.model_id}: declares spec.extra keys "
            f"{sorted(spec.extra)}; scientific settings belong in "
            f"{expected.__name__} and target_accept in ModelSpec.target_accept"
        )
    return failures
