"""Protect the meaning of the paired-change review and its family outputs."""

import numpy as np
from matplotlib.image import imread

from benchmarks.standard_step.six_case_pairs import _method_row, write_pair_review


def _pair(error, *, direction, level=.5, family="split", status="ok"):
    return dict(
        family=family, method="ridge", strength_mkw=3, noise_percent=level,
        pair_status="ok" if error is not None else "incomplete_pair",
        direction_correct=direction, relative_change_shape_error=error,
        side_0_fit_status=status, side_1_fit_status=status,
    )


def test_change_table_distinguishes_incomplete_and_limited_pairs():
    rows = [
        _pair(0., direction=1, level=0.),
        _pair(.25, direction=1),
        _pair(2., direction=0, status="iteration_limit"),
        _pair(40., direction=0),
        _pair(None, direction=0),  # Both fits returned, but the pair lacks coverage.
        _pair(None, direction=0, level=1., status="failed"),
    ]
    cells, summary = _method_row(rows, [0., .5, 1.])

    # The median at 0.5% includes the limited pair and excludes missing scores.
    assert cells == [(0., False), (2., True), (None, False)]
    # Direction uses only scored pairs. Neither two limited fits nor two failed
    # fits in the same pair should double the count. The worst error is uncapped.
    assert summary == ("2/4", "2", "1", "40.00")


def test_pair_review_writes_only_present_families_even_without_a_score(tmp_path):
    pairs = [
        _pair(0., direction=1),
        _pair(None, direction=0, family="line_interface"),
    ]
    write_pair_review(tmp_path, "quick", pairs, ["ridge"])

    assert (tmp_path / "paired-changes.pdf").read_bytes().startswith(b"%PDF")
    images = sorted((tmp_path / "focus").glob("*.png"))
    assert [path.name for path in images] == ["line_interface-changes.png", "split-changes.png"]
    assert not np.array_equal(imread(images[0]), imread(images[1]))
