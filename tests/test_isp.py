"""Pure ISP model properties: no camera, no renderer, no randomness."""

import numpy as np
import pytest

from driver_realsense.isp import (
    auto_exposure_step,
    color_pipeline,
    depth_pipeline,
    estimate_white_balance_k,
    hue_saturation_matrix,
    white_balance_gains,
)
from driver_realsense.records import ColorConfig, DepthConfig

MID_GRAY = np.full((24, 32, 3), 0.18, dtype=np.float32)
DEFAULTS = ColorConfig()


def _mean(image):
    return float(image.astype(np.float64).mean())


def test_white_balance_gains_identity_at_reference():
    assert np.allclose(white_balance_gains(4600.0), 1.0, atol=1e-6)


def test_low_kelvin_setting_boosts_blue_over_red():
    gains = white_balance_gains(2800.0)
    assert gains[2] > gains[0]
    gains = white_balance_gains(6500.0)
    assert gains[0] > gains[2]


def test_gray_world_estimate_recovers_the_cast():
    # An image lit warm needs the correction a low-Kelvin setting applies.
    warm = MID_GRAY / np.maximum(white_balance_gains(3200.0), 1e-6)
    estimate = estimate_white_balance_k(warm.astype(np.float32))
    assert abs(estimate - 3200.0) <= 150.0
    assert abs(estimate_white_balance_k(MID_GRAY) - 4600.0) <= 150.0


def test_pipeline_is_identity_shaped_at_defaults():
    out = color_pipeline(MID_GRAY, DEFAULTS)
    expected = (0.18 ** (1 / 2.2)) * 255.0
    assert abs(_mean(out) - expected) < 3.0


def test_exposure_is_monotone():
    low = color_pipeline(MID_GRAY, DEFAULTS, exposure=40.0)
    mid = color_pipeline(MID_GRAY, DEFAULTS, exposure=166.0)
    high = color_pipeline(MID_GRAY, DEFAULTS, exposure=600.0)
    assert _mean(low) < _mean(mid) < _mean(high)


def test_gain_scales_like_exposure():
    via_gain = color_pipeline(MID_GRAY, ColorConfig(gain=128.0, auto_exposure=False))
    via_exposure = color_pipeline(MID_GRAY, DEFAULTS, exposure=332.0)
    assert abs(_mean(via_gain) - _mean(via_exposure)) < 3.0


def test_gamma_control_direction_matches_uvc():
    brighter = color_pipeline(MID_GRAY, ColorConfig(gamma=500.0))
    darker = color_pipeline(MID_GRAY, ColorConfig(gamma=100.0))
    baseline = color_pipeline(MID_GRAY, DEFAULTS)
    assert _mean(darker) < _mean(baseline) < _mean(brighter)


def test_brightness_and_contrast_act_in_encoded_space():
    brighter = color_pipeline(MID_GRAY, ColorConfig(brightness=50.0))
    darker = color_pipeline(MID_GRAY, ColorConfig(brightness=-50.0))
    baseline = color_pipeline(MID_GRAY, DEFAULTS)
    assert _mean(darker) < _mean(baseline) < _mean(brighter)

    two_tone = np.zeros((8, 8, 3), dtype=np.float32)
    two_tone[:, 4:] = 0.7
    flat = color_pipeline(two_tone, ColorConfig(contrast=10.0)).astype(np.float64)
    punchy = color_pipeline(two_tone, ColorConfig(contrast=95.0)).astype(np.float64)
    assert punchy.max() - punchy.min() > flat.max() - flat.min()


def test_saturation_zero_is_grayscale():
    colorful = np.zeros((4, 4, 3), dtype=np.float32)
    colorful[..., 0] = 0.6
    out = color_pipeline(colorful, ColorConfig(saturation=0.0)).astype(np.float64)
    assert np.allclose(out[..., 0], out[..., 1], atol=2.0)
    assert np.allclose(out[..., 1], out[..., 2], atol=2.0)


def test_hue_saturation_matrix_identity_at_defaults():
    assert np.allclose(hue_saturation_matrix(0.0, 64.0), np.eye(3), atol=1e-6)


def test_auto_exposure_converges_and_respects_frame_budget():
    exposure = 166.0
    for _ in range(40):
        # Scene whose linear luma at reference exposure is very dark.
        exposure = auto_exposure_step(exposure, 0.01 * (exposure / 166.0), fps=30)
    assert exposure == pytest.approx((1 / 30) / 100e-6, rel=0.01)

    bright = auto_exposure_step(200.0, 0.9, fps=30)
    assert bright < 200.0


def test_depth_pipeline_range_and_quantization():
    controls = DepthConfig()
    ideal = np.array([[0.1, 0.5], [1.23456, 20.0]], dtype=np.float32)
    out = depth_pipeline(ideal, controls, intrinsics_fx=420.0)
    assert out[0, 0] == 0.0  # below min-Z
    assert out[1, 1] == 0.0  # beyond max range
    assert out[0, 1] == pytest.approx(0.5, abs=1e-6)
    assert out[1, 0] == pytest.approx(1.235, abs=1e-6)  # millimeter grid


def test_depth_noise_grows_with_distance_and_low_laser():
    rng = np.random.default_rng(7)
    near = np.full((64, 64), 0.6, dtype=np.float32)
    far = np.full((64, 64), 4.0, dtype=np.float32)
    controls = DepthConfig()
    near_err = np.abs(depth_pipeline(near, controls, 420.0, rng=rng) - 0.6)
    far_err = np.abs(depth_pipeline(far, controls, 420.0, rng=rng) - 4.0)
    assert far_err[far_err < 1.0].std() > near_err[near_err < 1.0].std()

    rng = np.random.default_rng(7)
    strong = depth_pipeline(far, DepthConfig(laser_power=360.0), 420.0, rng=rng)
    rng = np.random.default_rng(7)
    off = depth_pipeline(far, DepthConfig(emitter_enabled=False), 420.0, rng=rng)
    assert (off == 0.0).mean() > (strong == 0.0).mean()
