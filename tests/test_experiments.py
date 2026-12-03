"""Every experiment page's figure builds from the committed result tables."""
import pytest

from physprobe.gui import experiments as X


@pytest.mark.parametrize("fn", X.FIGURES, ids=lambda f: f.__name__)
def test_figure_builds(fn):
    fig = fn()
    assert len(fig.data) > 0


def test_variants_build():
    assert len(X.fig_token_motion(target="speed").data) > 0
    assert len(X.fig_paper_renderer(target="speed").data) > 0
    for v in ("kubric ordinary", "kubric stepped"):
        for m in ("r2", "err"):
            assert len(X.fig_rotation(videos=v, metric=m).data) == (3 if v == "kubric ordinary" else 2)
    assert len(X.fig_steering_probe(stimuli="velocity_stepped").data) > 0
    t = X.steering_table()
    assert {"PASS", "FAIL"} >= set(t.verdict) and len(t) > 0


def test_pages_have_unique_paths():
    slugs = [s for s, _, _ in X.PAGES]
    assert len(slugs) == len(set(slugs))
