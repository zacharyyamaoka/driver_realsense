"""A raw-depth capture: N consecutive metric depth frames of one camera, its intrinsics and depth scale, in one file RobotDx's depth
diagnostics read (io-diagnostics stock_diagnostics, depth.fill_rate / temporal_noise / plane_rms). Run on the MuJoCo twin: the capture
only reads the sensor contract (start, capture, description), so the real camera writes the same file."""

import json

import numpy as np
import pytest

from driver_realsense import RgbdConfig
from driver_realsense.depth_capture import SCHEMA, load_depth_capture, record_depth_capture

MANUAL = RgbdConfig().manual()


def test_a_capture_holds_n_consecutive_metric_depth_frames_with_the_intrinsics(twin, tmp_path):
    twin.start(MANUAL)
    path = record_depth_capture(twin, tmp_path, frames=5, clock=lambda: 1_793_000_000.0)
    assert path.parent == tmp_path and path.name == f"depth_{twin.serial}_20261026T073320Z.npz"
    with np.load(path) as archive:
        depth, meta = archive["depth_m"], json.loads(str(archive["meta"]))
        frame_numbers = archive["frame_number"]
    assert depth.dtype == np.float32 and depth.shape[0] == 5 and depth.ndim == 3
    assert np.all(np.diff(frame_numbers) == 1)  # consecutive frames: a temporal-noise statistic needs them
    assert (depth > 0).any()  # metric depth, metres; 0 = no data
    description = twin.description
    assert meta["schema"] == SCHEMA and meta["serial"] == twin.serial and meta["kind"] == description.kind
    assert meta["depth_scale_m"] == description.depth_scale_m
    intrinsics = description.color_intrinsics
    assert (meta["intrinsics"]["fx"], meta["intrinsics"]["ppy"]) == (intrinsics.fx, intrinsics.ppy)  # depth is aligned to colour
    assert (meta["intrinsics"]["width"], meta["intrinsics"]["height"]) == (depth.shape[2], depth.shape[1])
    assert meta["flat_target_mm"] is None  # untagged: any scene


def test_a_flat_target_capture_is_tagged_with_its_measured_distance(twin, tmp_path):
    twin.start(MANUAL)
    path = record_depth_capture(twin, tmp_path, frames=2, flat_target_mm=612.5, note="matte board, tape measure")
    capture = load_depth_capture(path)
    assert capture.flat_target_mm == 612.5 and capture.note == "matte board, tape measure"
    assert capture.depth_m.shape[0] == 2


@pytest.mark.parametrize("frames, distance", [(0, None), (1, None), (3, -5.0), (3, float("nan"))])
def test_a_capture_refuses_what_its_diagnostics_could_not_use(twin, tmp_path, frames, distance):
    twin.start(MANUAL)
    with pytest.raises(ValueError):
        record_depth_capture(twin, tmp_path, frames=frames, flat_target_mm=distance)
    assert not list(tmp_path.iterdir())  # nothing half-written
