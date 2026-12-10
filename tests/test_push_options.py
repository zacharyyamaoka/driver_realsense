"""Option pushes write only what the device does not already hold.

Measured 2026-11-10 on the rack D435 (fw 5.15.1, 1920x1080@15): a redundant
``enable_auto_exposure=0`` resets colour exposure to 166, and racing the exposure write after it
freezes the frames' ``actual_exposure`` metadata at 166 while the pixels use the new value.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

rs = pytest.importorskip("pyrealsense2")

from driver_realsense import RgbdConfig  # noqa: E402
from driver_realsense.real import RealSenseCamera  # noqa: E402


class FakeSensor:
    def __init__(self, values: dict):
        self.values = dict(values)
        self.writes: list[tuple[str, float]] = []

    def supports(self, option):
        return option in self.values

    def get_option_range(self, option):
        return SimpleNamespace(min=0.0, max=10000.0, step=1.0)

    def get_option(self, option):
        return self.values[option]

    def set_option(self, option, value):
        self.writes.append((option.name, value))
        self.values[option] = value


def camera_with(sensor: FakeSensor) -> RealSenseCamera:
    camera = RealSenseCamera.__new__(RealSenseCamera)
    camera._rs = rs
    return camera


def test_a_value_the_device_already_holds_is_not_written_again():
    o = rs.option
    sensor = FakeSensor({o.enable_auto_exposure: 0.0, o.exposure: 400.0, o.gain: 64.0,
                         o.enable_auto_white_balance: 0.0, o.white_balance: 4600.0})
    config = RgbdConfig().manual().with_color(exposure=100.0, gain=64.0, white_balance_k=4600.0)
    camera_with(sensor)._push_sensor_options(sensor, config.color, RealSenseCamera._COLOR_OPTIONS)
    assert sensor.writes == [("exposure", 100.0)]


def test_after_a_reset_everything_that_differs_is_still_pushed():
    o = rs.option
    defaults = {o.enable_auto_exposure: 1.0, o.exposure: 166.0, o.gain: 64.0,
                o.enable_auto_white_balance: 1.0, o.white_balance: 4600.0}
    sensor = FakeSensor(defaults)
    config = RgbdConfig().manual().with_color(exposure=250.0, gain=32.0, white_balance_k=3000.0)
    camera_with(sensor)._push_sensor_options(sensor, config.color, RealSenseCamera._COLOR_OPTIONS)
    written = [name for name, _ in sensor.writes]
    assert written == ["enable_auto_exposure", "exposure", "gain", "enable_auto_white_balance",
                       "white_balance"]
