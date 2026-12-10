"""conf_get / conf_set: one conformance suite over BOTH backends (the ``sensor`` fixture: twin always, real only with
``DRIVER_REALSENSE_REAL=1``).

The expected numbers are the D435's verified rows (options.py, read from the live rack D435, fw 5.15.1), so the real
half asserts the twin's table against the device: a mismatch there is a table row to fix, never a test to loosen.
Real half on a model other than the D435 skips (its expectations are D435 numbers).
"""

from __future__ import annotations

import pytest

from driver_realsense import (
    OptionAmbiguousError,
    OptionNotSupportedError,
    OptionOutOfRangeError,
    OptionReadOnlyError,
    RealsenseConfig,
    RgbdConfig,
    SensorNotStartedError,
)
from driver_realsense.options import MODELS

pytestmark = pytest.mark.contract

MANUAL = RealsenseConfig().manual()


@pytest.fixture
def camera(sensor):
    """The ``sensor`` fixture, started manual, D435 only."""

    sensor.start(MANUAL)
    if (sensor.model or "D435") not in ("D435", "D435I", "D435F", "D435IF"):
        pytest.skip(f"these expectations are the D435's; this camera is a {sensor.model}")
    return sensor


def test_conf_before_start_is_refused(sensor):
    with pytest.raises(SensorNotStartedError):
        sensor.conf_get("color.gain")
    with pytest.raises(SensorNotStartedError):
        sensor.conf_set("color.gain", 40)


def test_after_start_conf_get_reads_what_read_back_reads(camera):
    camera.apply(MANUAL.with_color(exposure=250.0, gain=32.0, white_balance_k=3000.0, brightness=-10.0,
                                   hue_deg=20.0).with_depth(exposure_us=12000.0, gain=48.0, laser_power=300.0))
    actual = camera.read_back()
    assert camera.conf_get("color.exposure") == actual.color.exposure == 250.0
    assert camera.conf_get("color.gain") == actual.color.gain == 32.0
    assert camera.conf_get("color.white_balance") == actual.color.white_balance_k == 3000.0
    assert camera.conf_get("color.brightness") == actual.color.brightness == -10.0
    assert camera.conf_get("color.hue") == actual.color.hue_deg == 20.0
    assert camera.conf_get("color.enable_auto_exposure") == 0.0
    assert camera.conf_get("depth.exposure") == actual.depth.exposure_us == 12000.0
    assert camera.conf_get("depth.gain") == actual.depth.gain == 48.0
    assert camera.conf_get("laser_power") == actual.depth.laser_power == 300.0


def test_conf_set_in_range_is_held_and_read_back_follows(camera):
    assert camera.conf_set("color.gain", 40) == 40.0
    assert camera.conf_get("color.gain") == 40.0
    assert camera.read_back().color.gain == 40.0
    assert camera.conf_set("depth.exposure", 20000) == 20000.0
    assert camera.read_back().depth.exposure_us == 20000.0


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("color.gain", 129.0),
        ("color.gain", -1.0),
        ("color.exposure", 0.0),
        ("color.exposure", 10001.0),
        ("color.white_balance", 2790.0),
        ("color.white_balance", 6510.0),
        ("color.hue", 181.0),
        ("depth.gain", 15.0),
        ("depth.exposure", 165001.0),
        ("laser_power", 361.0),
        ("laser_power", -30.0),
        ("color.gain", float("nan")),
    ],
)
def test_out_of_range_is_refused_and_changes_nothing(camera, option, value):
    before = camera.conf_get(option)
    with pytest.raises(OptionOutOfRangeError):
        camera.conf_set(option, value)
    assert camera.conf_get(option) == before


@pytest.mark.parametrize(
    ("option", "value", "held"),
    [
        ("color.white_balance", 3005.0, 3000.0),
        ("color.white_balance", 3006.0, 3010.0),
        ("laser_power", 200.0, 210.0),
        ("laser_power", 14.0, 0.0),
        ("color.gain", 40.4, 40.0),
        ("color.exposure", 99.6, 100.0),
    ],
)
def test_off_step_values_snap_to_the_device_grid(camera, option, value, held):
    assert camera.conf_set(option, value) == held
    assert camera.conf_get(option) == held


def test_read_only_option_reads_but_refuses_a_write(camera):
    assert isinstance(camera.conf_get("depth.asic_temperature"), float)
    with pytest.raises(OptionReadOnlyError):
        camera.conf_set("depth.asic_temperature", 40.0)


def test_names_unknown_ambiguous_and_bare(camera):
    with pytest.raises(OptionNotSupportedError):
        camera.conf_get("color.no_such_option")
    with pytest.raises(OptionNotSupportedError):
        camera.conf_set("color.laser_power", 150)  # the projector is on the stereo module, not the colour sensor
    with pytest.raises(OptionAmbiguousError):
        camera.conf_get("exposure")  # colour AND depth have one
    assert camera.conf_get("laser_power") == camera.conf_get("depth.laser_power")


def test_writing_laser_power_re_enables_the_emitter(camera):
    # measured on the D435, fw 5.15.1: the reason the driver writes emitter_enabled last
    camera.conf_set("depth.emitter_enabled", 0)
    assert camera.conf_get("depth.emitter_enabled") == 0.0
    camera.conf_set("depth.laser_power", 300)
    assert camera.conf_get("depth.emitter_enabled") == 1.0
    assert camera.read_back().depth.emitter_enabled is True


def test_start_writes_emitter_last_so_off_stays_off(camera):
    camera.start(MANUAL.with_depth(laser_power=240.0, emitter_enabled=False))
    assert camera.conf_get("depth.laser_power") == 240.0
    assert camera.conf_get("depth.emitter_enabled") == 0.0


def test_hardware_reset_reverts_every_option(camera):
    camera.conf_set("color.exposure", 400)
    camera.conf_set("color.backlight_compensation", 1)
    camera.hardware_reset()
    with pytest.raises(SensorNotStartedError):
        camera.conf_get("color.exposure")
    camera.start(RgbdConfig())  # auto on: start pushes no manual exposure, so the defaults show
    assert camera.conf_get("color.exposure") == 166.0  # measured: 250 -> 166 after a reset
    assert camera.conf_get("color.enable_auto_exposure") == 1.0
    assert camera.conf_get("color.backlight_compensation") == 0.0


def test_verified_rows_match_the_device_table(camera):
    """On the twin this checks the table against itself; with DRIVER_REALSENSE_REAL=1 against the camera."""

    table = camera.conf_options()
    for row in MODELS["D435"].rows:
        if not row.verified or row.name == "depth_units":
            continue
        key = f"{row.sensor}.{row.name}"
        assert key in table, key
        got = table[key]
        assert (got.minimum, got.maximum) == (row.minimum, row.maximum), key
        if row.name not in ("enable_auto_exposure", "enable_auto_white_balance"):
            assert got.step == row.step, key
        assert got.default == row.default, key
