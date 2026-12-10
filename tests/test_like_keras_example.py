"""Rung D3, run: examples/plot_02_like_keras_component.py wraps the part in a like_keras component over the firmware
twin and changes the exposure 25 ms -> 10 ms through the component's ``configure`` port. Same scene, same depth; the
colour mean drops. The oracle for "same depth" is the scene itself (a plane 0.5 m away), never the twin's code.
"""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "plot_02_like_keras_component.py"


def test_an_exposure_change_through_the_configure_port_darkens_the_frame_and_keeps_the_depth():
    pytest.importorskip("like_keras", reason="like_keras is in the dev group (uv sync installs it)")
    summary = runpy.run_path(str(EXAMPLE), run_name="example")["summary"]

    assert summary["exposures_ms"] == [25.0, 10.0], summary["exposures_ms"]
    colour_means, depth_medians_m = summary["colour_means"], summary["depth_medians_m"]
    assert len(colour_means) >= 4, f"the viewer saw {len(colour_means)} frames in 0.2 s"
    first, last = colour_means[0], colour_means[-1]
    assert last < 0.8 * first, f"colour mean {first:.1f} -> {last:.1f}: the exposure change did not darken the frame"
    assert all(abs(median - 0.5) <= 0.002 for median in depth_medians_m), depth_medians_m
