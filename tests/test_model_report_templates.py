# SPDX-License-Identifier: AGPL-3.0-or-later

"""Check the sections assembled beside each fit, including nested partials."""

import re
from pathlib import Path

import pytest

MODELS = Path(__file__).resolve().parents[1] / "docs/models"
TEMPLATES = sorted(MODELS.glob("*/index.qmd"))
INCLUDE = re.compile(r"^\{\{< include (\S+) >\}\}$", re.MULTILINE)


@pytest.mark.parametrize("template", TEMPLATES, ids=lambda path: path.parent.name)
def test_fit_report_sections(template: Path) -> None:
    boosting = "-gb" in template.parent.name
    copied = "_gb_partials" if boosting else "_partials"

    def expand(match: re.Match[str]) -> str:
        relative = Path(match[1])
        assert relative.parts[0] == copied
        return INCLUDE.sub(expand, (MODELS / relative).read_text(encoding="utf-8"))

    report = INCLUDE.sub(expand, template.read_text(encoding="utf-8"))
    assert "{{< include" not in report
    assert report.count('title="Report authorship"') == 1
    assert report.index("Codex/GPT-6") < report.index("## Model\n")
    if boosting:
        for section in ("## Validation", "### SHAP analysis", "## Predictor ranking and clustering"):
            assert report.count(f"\n{section}\n") == 1
    else:
        assert report.index("## Model\n") < report.index("## Priors\n")
        for section in ("## Prior-predictive check", "## Sampling diagnostics", "## Posterior-predictive check"):
            assert report.count(f"\n{section}\n") == 1
        assert "model_graph.png" in report
