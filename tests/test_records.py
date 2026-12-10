"""Record validation and immutability."""

import numpy as np
import pytest

from driver_realsense import ColorConfig, DepthConfig, RgbdConfig, RgbdFrame


def test_defaults_match_the_live_d435():
    color = ColorConfig()
    assert (color.exposure, color.gain, color.white_balance_k) == (166.0, 64.0, 4600.0)
    assert (color.contrast, color.gamma, color.saturation) == (50.0, 300.0, 64.0)
    depth = DepthConfig()
    assert (depth.exposure_us, depth.gain, depth.laser_power) == (8500.0, 16.0, 150.0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"exposure": 0.0},
        {"exposure": 20000.0},
        {"gain": -1.0},
        {"white_balance_k": 2500.0},
        {"brightness": 100.0},
        {"gamma": 50.0},
        {"hue_deg": 200.0},
        {"width": 0},
        {"fps": -5},
    ],
)
def test_color_config_rejects_out_of_range(kwargs):
    with pytest.raises(ValueError):
        ColorConfig(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [{"exposure_us": 0.0}, {"gain": 8.0}, {"laser_power": 400.0}, {"height": 0}],
)
def test_depth_config_rejects_out_of_range(kwargs):
    with pytest.raises(ValueError):
        DepthConfig(**kwargs)


def test_with_helpers_and_manual():
    config = RgbdConfig().manual().with_color(exposure=80.0).with_depth(laser_power=330.0)
    assert config.color.auto_exposure is False
    assert config.color.auto_white_balance is False
    assert config.depth.auto_exposure is False
    assert config.color.exposure == 80.0
    assert config.depth.laser_power == 330.0
    # The original default is untouched (records are immutable copies).
    assert RgbdConfig().color.auto_exposure is True


def test_frame_requires_aligned_pixel_grids():
    rgb = np.zeros((4, 6, 3), dtype=np.uint8)
    good = RgbdFrame(rgb=rgb, depth_m=np.zeros((4, 6), dtype=np.float32))
    assert good.valid_depth_fraction == 0.0
    with pytest.raises(ValueError):
        RgbdFrame(rgb=rgb, depth_m=np.zeros((5, 6), dtype=np.float32))
    with pytest.raises(ValueError):
        RgbdFrame(rgb=rgb.astype(np.float32), depth_m=np.zeros((4, 6), dtype=np.float32))
    with pytest.raises(ValueError):
        RgbdFrame(rgb=rgb, depth_m=np.zeros((4, 6), dtype=np.float64))


def test_frame_arrays_are_owned_and_read_only():
    source = np.full((4, 6, 3), 7, dtype=np.uint8)
    frame = RgbdFrame(rgb=source, depth_m=np.ones((4, 6), dtype=np.float32))
    source[:] = 0
    assert int(frame.rgb[0, 0, 0]) == 7
    with pytest.raises(ValueError):
        frame.rgb[0, 0, 0] = 1
