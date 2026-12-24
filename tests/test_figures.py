"""Every figure and table can be drawn from the published reports, also when some are missing."""

import shutil
from pathlib import Path

import pytest

pytest.importorskip("matplotlib")

from variant_parallelism.figures import draw  # noqa: E402

RESULTS = Path(__file__).parent.parent / "results"
EXPECTED = {"vp": {"fig5", "fig6", "fig7"}, "vip": {"fig1", "fig2", "fig3", "fig4", "fig5"}}


@pytest.mark.parametrize("paper", ["vp", "vip"])
def test_all_figures_from_published_results(paper, tmp_path):
    out = draw(paper, RESULTS, tmp_path)
    assert {f.stem for f in out.glob("*.pdf")} == EXPECTED[paper]
    assert "| --- |" in (out / "tables.md").read_text()


@pytest.mark.parametrize("paper", ["vp", "vip"])
def test_missing_datasets_leave_empty_panels(paper, tmp_path):
    shutil.copytree(RESULTS / f"{paper}-cifar10", tmp_path / f"{paper}-cifar10")
    out = draw(paper, tmp_path, tmp_path / "out", note="partial")
    assert {f.stem for f in out.glob("*.png")} == EXPECTED[paper]
