"""The shared sensor contract, verified against the twin AND the real D435.

Every test here receives ``sensor`` twice: once as the MuJoCo-backed
digital twin and once as the physical camera (skipped when unplugged).
This suite *is* the definition of "the twin functions basically the same".
"""

import numpy as np
import pytest

from driver_realsense import RgbdConfig, SensorNotStartedError, measure_fps, settle

pytestmark = pytest.mark.contract

MANUAL = RgbdConfig().manual()


def _luma_after(sensor, config, frames=8):
    sensor.apply(config)
    return settle(sensor, frames=frames).mean_luma


def _guard_scene_visible(luma, sensor):
    if luma < 0.02:
        pytest.skip(f"{sensor.description.kind} sees a nearly black scene; point it at something")


def test_streams_configured_resolution_and_alignment(sensor):
    sensor.start(MANUAL)
    frame = sensor.capture()
    assert frame.rgb.shape == (480, 640, 3)
    assert frame.depth_m.shape == (480, 640)
    assert frame.rgb.dtype == np.uint8
    assert frame.depth_m.dtype == np.float32
    actual = sensor.read_back()
    assert (actual.color.width, actual.color.height) == (640, 480)


def test_configured_frame_rate_is_delivered(sensor):
    sensor.start(MANUAL)
    assert sensor.read_back().color.fps == 30
    fps = measure_fps(sensor, frames=20, warmup=5)
    assert 24.0 < fps < 36.0, f"configured 30 fps, measured {fps:.1f}"


def test_manual_exposure_gain_white_balance_read_back_exactly(sensor):
    sensor.start(
        MANUAL.with_color(exposure=250.0, gain=32.0, white_balance_k=3000.0)
    )
    actual = sensor.read_back()
    assert actual.color.auto_exposure is False
    assert actual.color.auto_white_balance is False
    assert actual.color.exposure == 250.0
    assert actual.color.gain == 32.0
    assert actual.color.white_balance_k == 3000.0


def test_every_image_control_reads_back_exactly(sensor):
    requested = MANUAL.with_color(
        brightness=-30.0,
        contrast=70.0,
        gamma=400.0,
        saturation=90.0,
        sharpness=80.0,
        hue_deg=45.0,
    ).with_depth(exposure_us=12000.0, gain=48.0, laser_power=300.0, emitter_enabled=False)
    sensor.start(requested)
    actual = sensor.read_back()
    assert actual.color.brightness == -30.0
    assert actual.color.contrast == 70.0
    assert actual.color.gamma == 400.0
    assert actual.color.saturation == 90.0
    assert actual.color.sharpness == 80.0
    assert actual.color.hue_deg == 45.0
    assert actual.depth.auto_exposure is False
    assert actual.depth.exposure_us == 12000.0
    assert actual.depth.gain == 48.0
    assert actual.depth.laser_power == 300.0
    assert actual.depth.emitter_enabled is False


def test_off_grid_values_quantize_like_the_device(sensor):
    sensor.start(MANUAL.with_color(white_balance_k=3005.0).with_depth(laser_power=200.0))
    actual = sensor.read_back()
    assert actual.color.white_balance_k == 3000.0
    assert actual.depth.laser_power == 210.0


def test_lower_exposure_darkens_the_image(sensor):
    sensor.start(MANUAL.with_color(exposure=300.0))
    bright = settle(sensor, frames=8).mean_luma
    _guard_scene_visible(bright, sensor)
    dark = _luma_after(sensor, MANUAL.with_color(exposure=40.0))
    assert dark < bright * 0.85, f"exposure 40 luma {dark:.3f} vs 300 luma {bright:.3f}"


def test_higher_gain_brightens_the_image(sensor):
    sensor.start(MANUAL.with_color(exposure=80.0, gain=16.0))
    low = settle(sensor, frames=8).mean_luma
    high = _luma_after(sensor, MANUAL.with_color(exposure=80.0, gain=128.0))
    _guard_scene_visible(high, sensor)
    assert high > low * 1.15, f"gain 128 luma {high:.3f} vs gain 16 luma {low:.3f}"


def test_white_balance_setting_shifts_blue_red_ratio(sensor):
    def blue_red_ratio(config):
        sensor.apply(config)
        frame = settle(sensor, frames=8)
        means = frame.rgb.reshape(-1, 3).mean(axis=0)
        return (means[2] + 1.0) / (means[0] + 1.0)

    sensor.start(MANUAL.with_color(exposure=300.0))
    _guard_scene_visible(settle(sensor, frames=4).mean_luma, sensor)
    cool_setting = blue_red_ratio(MANUAL.with_color(exposure=300.0, white_balance_k=2800.0))
    warm_setting = blue_red_ratio(MANUAL.with_color(exposure=300.0, white_balance_k=6500.0))
    assert cool_setting > warm_setting * 1.05, (
        f"B/R at 2800K {cool_setting:.3f} should exceed B/R at 6500K {warm_setting:.3f}"
    )


def test_auto_exposure_is_active_and_produces_a_usable_image(sensor):
    # The D435's firmware attaches actual_exposure metadata only in manual
    # mode, so the cross-backend AE contract is behavioral: the auto flag
    # reads back on, and the image is neither crushed nor blown out.
    sensor.start(RgbdConfig())
    frame = settle(sensor, frames=15)
    assert sensor.read_back().color.auto_exposure is True
    _guard_scene_visible(frame.mean_luma, sensor)
    assert 0.02 < frame.mean_luma < 0.92


def test_manual_exposure_keeps_scaling_past_the_frame_budget(sensor):
    # Measured on the real camera: at 30 fps a manual exposure of 700
    # (~70 ms) still brightens ~2x over 333 (~33 ms) — the color sensor
    # keeps integrating while aligned framesets hold the configured rate.
    sensor.start(MANUAL.with_color(exposure=333.0))
    at_budget = settle(sensor, frames=8).mean_luma
    _guard_scene_visible(at_budget, sensor)
    if at_budget > 0.7:
        pytest.skip("scene too bright to observe growth beyond the frame budget")
    beyond = _luma_after(sensor, MANUAL.with_color(exposure=700.0))
    assert beyond > at_budget * 1.3


def test_apply_changes_options_while_streaming(sensor):
    sensor.start(MANUAL.with_color(exposure=100.0))
    assert sensor.read_back().color.exposure == 100.0
    sensor.apply(MANUAL.with_color(exposure=400.0))
    assert sensor.read_back().color.exposure == 400.0
    frame = settle(sensor, frames=6)
    assert frame.actual_exposure is None or frame.actual_exposure == 400.0


def test_depth_is_metric_and_mostly_valid(sensor):
    sensor.start(MANUAL)
    frame = settle(sensor, frames=6)
    assert frame.valid_depth_fraction > 0.05
    valid = frame.depth_m[frame.depth_m > 0.0]
    median = float(np.median(valid))
    assert 0.1 < median < 10.0, f"median depth {median:.2f} m is outside the sensor range"


def test_capture_before_start_raises(sensor):
    with pytest.raises(SensorNotStartedError):
        sensor.capture()


def test_hardware_reset_recovers_and_streams_again(sensor):
    sensor.start(MANUAL)
    sensor.capture()
    sensor.hardware_reset()
    with pytest.raises(SensorNotStartedError):
        sensor.capture()
    sensor.start(MANUAL.with_color(exposure=250.0))
    frame = sensor.capture()
    assert frame.rgb.shape == (480, 640, 3)
    assert sensor.read_back().color.exposure == 250.0
