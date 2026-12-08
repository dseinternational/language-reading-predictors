# SPDX-License-Identifier: AGPL-3.0-or-later
"""Settings that identify a grouped boosting tuning study."""

from language_reading_predictors.models.common import ModelConfig

TUNING_CV_VERSION = 2
"""Version 2 refits each outer training fold and derives thresholds on its training targets."""

PIPELINE_TARGET_TRANSFORMS = {
    "LGBMPipeline": "none",
    "LGBMLogPipeline": "log1p",
    "LGBMSignedLogPipeline": "signed_log",
}

DEFAULT_STOPPING_ROUNDS = 50
DEFAULT_TREE_LIMIT = 2000
DEFAULT_STOPPING_FRACTION = 0.2


def tuning_design(
    cfg: ModelConfig,
    data_sha256: str,
    *,
    cv_splits: int | None = None,
    target_transform: str | None = None,
    early_stopping_rounds: int = DEFAULT_STOPPING_ROUNDS,
    max_n_estimators: int = DEFAULT_TREE_LIMIT,
    early_stopping_fraction: float = DEFAULT_STOPPING_FRACTION,
) -> dict[str, object]:
    """Record the rows, estimator and validation choices used to score each trial."""
    pipeline = cfg.pipeline_cls.__name__
    return {
        "tuning_cv_version": TUNING_CV_VERSION,
        "model_id": cfg.model_id,
        "target_var": cfg.target_var,
        "predictor_vars": list(cfg.predictor_vars),
        "outlier_threshold": cfg.outlier_threshold,
        "data_sha256": data_sha256,
        "cv_splits": cfg.cv_splits if cv_splits is None else cv_splits,
        "pipeline_cls": pipeline,
        "target_transform": PIPELINE_TARGET_TRANSFORMS[pipeline] if target_transform is None else target_transform,
        "early_stopping_rounds": early_stopping_rounds,
        "max_n_estimators": max_n_estimators,
        "early_stopping_fraction": early_stopping_fraction,
    }
