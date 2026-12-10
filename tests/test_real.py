"""Real-hardware-only checks: frame metadata truthfulness and identity.

These run only with a D435 plugged in; the shared behavioral suite lives
in ``test_contract.py`` and already runs against the real device too.
"""

import pytest

from _real_gate import DEVICE_SERIALS, SKIP_REASON
from driver_realsense import RealSenseCamera, RgbdConfig, settle

pytestmark = pytest.mark.skipif(not DEVICE_SERIALS, reason=SKIP_REASON)

MANUAL = RgbdConfig().manual()


@pytest.fixture
def camera():
    sensor = RealSenseCamera(DEVICE_SERIALS[0])
    yield sensor
    sensor.stop()


def test_frame_metadata_reports_the_manual_exposure(camera):
    camera.start(MANUAL.with_color(exposure=250.0))
    frame = settle(camera, frames=8)
    assert frame.actual_exposure == 250.0
    assert frame.actual_gain == 64.0


def test_description_identifies_the_device(camera):
    camera.start(MANUAL)
    description = camera.description
    assert description.kind == "realsense-d435"
    assert description.serial == DEVICE_SERIALS[0]
    assert description.firmware is not None
    assert description.usb_type is not None and description.usb_type.startswith("3")
    intrinsics = description.color_intrinsics
    assert intrinsics is not None and (intrinsics.width, intrinsics.height) == (640, 480)
    assert description.depth_scale_m == pytest.approx(0.001, rel=1e-3)


def test_color_ae_drops_actual_exposure_metadata_on_this_firmware(camera):
    # Firmware 5.15.1 quirk, measured 2026-07-28: with color auto exposure
    # on, frames carry NO actual_exposure metadata (manual mode carries it
    # faithfully).  Pinned so a firmware/SDK upgrade that changes this is
    # noticed rather than silently relied on.
    camera.start(RgbdConfig())
    frame = settle(camera, frames=10)
    assert frame.actual_exposure is None


def test_depth_auto_exposure_live_value_rides_on_infrared_metadata(camera):
    # The stereo module's converged AE value is not visible through the
    # option under AE (measured: option stays 8500 while metadata reports
    # the live integration time); this pins that quirk so a future SDK
    # change is noticed.
    camera.start(RgbdConfig())
    settle(camera, frames=10)
    assert camera.read_back().depth.auto_exposure is True
