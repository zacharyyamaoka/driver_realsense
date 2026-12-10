"""Rung D1: the real driver reads what the vendor's own tool reads. The comparison half needs DRIVER_REALSENSE_REAL=1.

Without the flag only the parsers run, on a written sample (see driver_realsense.vendor_tool for why it is written).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from driver_realsense import vendor_tool

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _real_gate import DEVICE_SERIALS, SKIP_REASON  # noqa: E402

SHORT = """\
Device Name                   Serial Number       Firmware Version
Intel RealSense D435          044322072026        5.15.1.0
"""

OPTIONS = """\
Device info:
    Name                          : \tIntel RealSense D435
    Serial Number                 : \t044322072026

Options for Stereo Module
 Supported options:                                    min        max       step  default
    Exposure                                      : 1      ... 165000      1      8500
    Laser Power                                   : 0      ... 360         30     150
    Enable Auto Exposure                          : 0      ... 1           1      1

Options for RGB Camera
 Supported options:                                    min        max       step  default
    White Balance                                 : 2800   ... 6500        10     4600
    Hue                                           : -180   ... 180         1      0
"""


def test_parse_short():
    assert vendor_tool.parse_short(SHORT) == [
        vendor_tool.ToolDevice("Intel RealSense D435", "044322072026", "5.15.1.0")]


def test_parse_options_maps_sensors_and_names_onto_the_drivers():
    options = vendor_tool.parse_options(OPTIONS)
    assert set(options) == {"depth.exposure", "depth.laser_power", "depth.enable_auto_exposure",
                            "color.white_balance", "color.hue"}
    assert options["depth.laser_power"] == vendor_tool.ToolOption("depth", "laser_power", 0, 360, 30, 150)
    assert options["color.hue"].minimum == -180


def test_nothing_parsed_from_unknown_text_is_empty_not_a_guess():
    assert vendor_tool.parse_options("garbage") == {} and vendor_tool.parse_short("garbage") == []


@pytest.mark.skipif(not DEVICE_SERIALS, reason=SKIP_REASON)
def test_d1_real_driver_reads_equal_the_vendor_tool():
    from driver_realsense import RealSenseCamera, RealsenseConfig

    serial = DEVICE_SERIALS[0]
    tool_devices = {device.serial: device for device in vendor_tool.parse_short(vendor_tool.run("-s"))}
    assert serial in tool_devices, f"rs-enumerate-devices -s lists {sorted(tool_devices)}, not {serial}"
    tool_options = vendor_tool.parse_options(vendor_tool.run("-o"))
    assert tool_options, "parsed no option from rs-enumerate-devices -o: the parser does not read this version"

    camera = RealSenseCamera(serial)
    camera.start(RealsenseConfig())
    try:
        description = camera.description
        assert tool_devices[serial].firmware.startswith(str(description.firmware))
        ours = camera.conf_options()
        compared = 0
        for key, row in ours.items():
            tool = tool_options.get(key)
            if tool is None:
                continue
            compared += 1
            assert (row.minimum, row.maximum, row.step, row.default) == pytest.approx(
                (tool.minimum, tool.maximum, tool.step, tool.default)), key
        assert compared >= 5, f"only {compared} options in common with the vendor tool"
    finally:
        camera.stop()
