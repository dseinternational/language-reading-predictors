# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

import contextlib
from collections.abc import Iterator

import numpy as np
import matplotlib.axes as mpaxes
import matplotlib.pyplot as plt

from language_reading_predictors import paths as _paths

# Generic plotting helpers live in dse_research_utils.plot. The ones used by the
# notebooks, the boosting pipeline and the adjusted-model reports are re-exported here.
from dse_research_utils.plot.graphs import draw_causal_graph  # noqa: F401  (re-export)
from dse_research_utils.plot.grids import plot_histograms  # noqa: F401  (re-export)
from dse_research_utils.plot.heatmap import plot_heatmap  # noqa: F401  (re-export)
from dse_research_utils.plot.io import display_image as _shared_display_image
from dse_research_utils.plot.io import save_figure as _shared_save_figure

from pathlib import Path


SHAP_SCATTER_ALPHA = 0.5
"""Marker opacity for the SHAP scatters, so stacked observations show as darker."""

SHAP_SCATTER_X_JITTER = 0.6
"""
Horizontal jitter for the SHAP scatters, as SHAP defines it: a fraction of the
smallest gap between distinct feature values. 0.6 spreads each point uniformly
within ±0.3 of that gap, so points never reach a neighbouring value.
"""

SHAP_SCATTER_JITTER_SEED = 47


@contextlib.contextmanager
def seeded_shap_jitter(seed: int = SHAP_SCATTER_JITTER_SEED) -> Iterator[None]:
    """Make SHAP's jitter reproducible without disturbing the caller's generator.

    SHAP draws its jitter from NumPy's global generator. This seeds it for the
    duration of the block and restores the previous state afterwards.
    """
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)


def draw_shap_scatter(
    explanation_slice,
    ax: mpaxes.Axes,
    *,
    color=None,
    alpha: float = SHAP_SCATTER_ALPHA,
    x_jitter: float = SHAP_SCATTER_X_JITTER,
    seed: int = SHAP_SCATTER_JITTER_SEED,
) -> None:
    """Draw one ``shap.plots.scatter`` with overplotting made visible.

    Scores are whole numbers and a coarse tree ensemble gives a feature only a
    few distinct SHAP values, so many observations land on exactly the same
    point. SHAP's defaults (opaque markers; automatic jitter only from ten
    points per distinct value) then draw them as one dot: the 157 rows of
    ``lrp-rli-gbg-012`` showed as 57. Semi-transparent markers and a small
    horizontal jitter keep every observation visible. SHAP values are never
    jittered, and the jitter is seeded so the figure is reproducible.
    """
    import shap

    kwargs = {"color": color} if color is not None else {}
    with seeded_shap_jitter(seed):
        shap.plots.scatter(
            explanation_slice,
            ax=ax,
            alpha=alpha,
            x_jitter=x_jitter,
            show=False,
            **kwargs,
        )


def save_shap_scatter_plots(
    explanation,
    predictors: list[str],
    output_dir: Path,
    *,
    color=None,
    color_name: str | None = None,
    filename_prefix: str = "shap_scatter",
    filename_suffix: str | None = None,
    dpi: int = 300,
    alpha: float = SHAP_SCATTER_ALPHA,
    x_jitter: float = SHAP_SCATTER_X_JITTER,
) -> list[Path]:
    """Save one ``shap.plots.scatter`` per predictor as PNG and SVG.

    Points are semi-transparent and jittered horizontally so that observations
    sharing a feature value and a SHAP value stay visible; see
    :func:`draw_shap_scatter`.

    The saved filenames follow the pattern::

        {filename_prefix}_{feature}[_{filename_suffix}].{png,svg}

    so repeated calls with different ``color`` values (and different
    suffixes) can coexist in the same directory without clobbering.

    Parameters
    ----------
    explanation : shap.Explanation
        Full SHAP explanation (n_samples × n_features).
    predictors : list[str]
        Feature names to plot — one scatter per name. Must match feature
        names embedded in ``explanation``.
    output_dir : Path
        Directory where PNG and SVG files are written.
    color : shap.Explanation | array-like | None, optional
        How to colour each point.

        * ``None`` (default): SHAP's auto-colouring picks the strongest
          interaction feature.
        * ``shap.Explanation`` (e.g. ``explanation[:, "other_feature"]``):
          colour by another feature already in the explanation. This is the
          classical "SHAP dependence plot" form and surfaces interaction
          effects between two predictors.
        * array-like: colour by an external variable (one value per sample).
          Use ``color_name`` to label the colour bar.
    color_name : str, optional
        Colour-bar label. Required when ``color`` is an array-like;
        ignored when ``color`` is an Explanation (shap reads the name from
        the Explanation itself).
    filename_prefix : str
        Leading component of the output filename.
    filename_suffix : str, optional
        Trailing component (e.g. ``"by_ewrswr"``) appended before the file
        extension. Useful when generating multiple sets with different
        ``color`` values.
    dpi : int
        Resolution of the PNG (SVG is vector and ignores this).
    alpha : float
        Marker opacity. Pass 1.0 for SHAP's opaque default.
    x_jitter : float
        Horizontal jitter as a fraction of the smallest gap between distinct
        feature values. Pass 0.0 for none.

    Returns
    -------
    list of Path
        PNG paths written, in the same order as ``predictors``.
    """
    import shap

    resolved_color = None
    if color is not None:
        if isinstance(color, shap.Explanation):
            resolved_color = color
        else:
            if color_name is None:
                msg = "color_name must be provided when color is an array"
                raise ValueError(msg)
            arr = np.asarray(color, dtype=float)
            resolved_color = shap.Explanation(
                values=arr,
                base_values=None,
                data=arr,
                feature_names=color_name,
            )

    output_dir = Path(output_dir)
    suffix = f"_{filename_suffix}" if filename_suffix else ""
    written: list[Path] = []
    for feature in predictors:
        fig = plt.figure()
        ax = fig.gca()
        draw_shap_scatter(
            explanation[:, feature],
            ax,
            color=resolved_color,
            alpha=alpha,
            x_jitter=x_jitter,
        )
        base = output_dir / f"{filename_prefix}_{feature}{suffix}"
        png_path = Path(f"{base}.png")
        fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
        fig.savefig(f"{base}.svg", bbox_inches="tight")
        plt.close(fig)
        written.append(png_path)
    return written


def save_figure(
    filename: str,
    format: str = "png",
    dpi: int = 300,
    bbox_inches: str = "tight",
    output_dir: str | None = None,
):
    """Save the current figure under the configured output root.

    ``output_dir`` defaults to :func:`paths.output_root` resolved **at call time**,
    so a ``DSE_LRP_OUTPUT_DIR`` env var or a CLI ``--output-dir`` (``set_output_root``)
    is honoured (#180); pass an explicit directory to override.
    """
    root = str(output_dir) if output_dir is not None else str(_paths.output_root())
    return _shared_save_figure(
        filename, root, format=format, dpi=dpi, bbox_inches=bbox_inches
    )


def display_image(filename: str, width: int = 600, output_dir: str | None = None):
    """Display an image from the configured output root in a notebook.

    ``output_dir`` defaults to :func:`paths.output_root` resolved at call time (#180).
    """
    root = str(output_dir) if output_dir is not None else str(_paths.output_root())
    return _shared_display_image(filename, root, width=width)
