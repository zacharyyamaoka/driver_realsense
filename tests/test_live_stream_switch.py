"""Acceptance: a RealSense's streams switch on and off live through CameraConfig (robot_msgs 0.37 `color_enabled` /
`depth_enabled`), on the firmware twin, the streaming part, the plug-in (idle) owner and through robot_components'
RgbdCameraComponent. Frozen before the build (2026-12-11); the implementer does not edit it.

Zach, 2026-12-11: "verify this works ... try doing it on the RealSense camera and see like, can we turn on and off a port
streaming basically." The design he agreed to: ports never appear or disappear; a switched-off stream is a declared port
that sends nothing; current_config says it is off; diagnostics treat it as off on purpose; set_config turns it back on.

What this driver decides (docs/peps/0005): depth is aligned onto the colour image, so colour stays on while depth runs.
The streaming part (RealSenseCameraPart) refuses `color_enabled=False`; the plug-in owner (IdleRealSenseCamera) starts
with both off (idle, robot_drivers PEP 0006) and runs colour alone or colour + depth on request, never depth alone.
Turning a stream on or off restarts only this camera's pipeline ("restart" tier); exposure and the like are "live" on
the streaming part and "fixed" on the read-only plug-in owner.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pytest
from robot_msgs.sensor import CameraConfig, Image, RgbdFrame
from robot_msgs.std import Header

from test_diagnostics_plugin import host  # noqa: F401 - host is a fixture (a fake sysfs + /proc), as test_component uses

from driver_realsense.firmware_twin import FirmwareTwin
from driver_realsense.part import RealSenseCameraPart
from driver_realsense.records import RgbdConfig


def tiers(config: CameraConfig) -> dict[str, str]:
    return json.loads(config.header.meta["apply"])


# ── the driver (firmware twin): depth off is a pipeline without the depth stream ─────────────────────────────────────


def test_the_twin_streams_without_depth_when_depth_is_disabled():
    twin = FirmwareTwin()
    twin.start(RgbdConfig().manual().with_depth(enabled=False))
    frame = twin.capture()
    assert frame.depth_m is None and frame.rgb.ndim == 3
    assert twin.read_back().depth.enabled is False
    twin.stop()


def test_switching_depth_on_the_twin_restarts_its_stream_and_back():
    twin = FirmwareTwin()
    twin.start(RgbdConfig().manual())
    assert twin.capture().depth_m is not None
    twin.apply(twin.read_back().with_depth(enabled=False))
    assert twin.capture().depth_m is None and twin.read_back().depth.enabled is False
    twin.apply(twin.read_back().with_depth(enabled=True))
    assert twin.capture().depth_m is not None
    twin.stop()


# ── the streaming part ───────────────────────────────────────────────────────────────────────────────────────────────


def test_the_part_reports_its_streams_and_declares_its_tiers():
    part = RealSenseCameraPart("front")
    config = part.settings()
    assert config.color_enabled is True and config.depth_enabled is True
    declared = tiers(config)
    assert declared["depth_enabled"] == "restart" and declared["frame_rate"] == "restart"
    assert declared["color_enabled"] == "fixed"
    assert declared["exposure_time"] == "live" and declared["auto_exposure"] == "live"
    assert "realsense.depth.enabled" not in config.header.meta  # a field now, not a vendor knob
    part.close()


def test_the_part_turns_depth_off_and_on_and_its_read_follows():
    part = RealSenseCameraPart("front")
    assert isinstance(part.read(), RgbdFrame)
    back = part.configure(CameraConfig(depth_enabled=False))
    assert back.depth_enabled is False
    reading = part.read()
    assert isinstance(reading, Image) and reading.encoding == "rgb8"  # colour alone: no depth image at all
    back = part.configure(CameraConfig(depth_enabled=True))
    assert back.depth_enabled is True and isinstance(part.read(), RgbdFrame)
    part.close()


def test_the_part_refuses_colour_off_by_name_and_changes_nothing():
    part = RealSenseCameraPart("front")
    before = part.settings()
    with pytest.raises(ValueError, match="color_enabled"):
        part.configure(CameraConfig(color_enabled=False))
    assert part.settings().depth_enabled == before.depth_enabled and isinstance(part.read(), RgbdFrame)
    part.close()


def test_a_snapped_value_beside_a_stream_switch_changes_nothing_and_names_the_field():
    part = RealSenseCameraPart("front")
    with pytest.raises(ValueError, match="white_balance"):
        part.configure(CameraConfig(depth_enabled=False, white_balance=3005.0, auto_white_balance=False))
    assert part.settings().depth_enabled is True  # atomic: the stream switch did not happen either
    part.close()


# ── through robot_components' RgbdCameraComponent ────────────────────────────────────────────────────────────────────


def component_over(part):
    from robot_components import RgbdCameraComponent

    return RgbdCameraComponent(driver=part, config=RgbdCameraComponent.Config(dx_period_s=0.0))


def outcomes(response) -> list[list[str]]:
    return json.loads(response.header.meta["outcomes"])


def test_through_the_component_depth_off_restarts_sends_nothing_on_depth_and_comes_back():
    part = RealSenseCameraPart("front")
    camera = component_over(part)
    out = camera.update()
    assert out.depth is not None
    out = camera.update(set_config=CameraConfig(depth_enabled=False))
    assert outcomes(out.response) == [["depth_enabled", "restarted", ""]]
    assert out.current_config.depth_enabled is False
    assert json.loads(out.current_config.header.meta["apply"])["depth_enabled"] == "restart"
    for _ in range(3):
        out = camera.update()
        assert out.depth is None and out.current_state is not None
    out = camera.update(set_config=CameraConfig(depth_enabled=True))
    out = camera.update()
    assert out.depth is not None
    part.close()


def test_through_the_component_an_atomic_set_with_a_bad_field_changes_nothing_and_names_it():
    part = RealSenseCameraPart("front")
    camera = component_over(part)
    camera.update()
    out = camera.update(set_config=CameraConfig(depth_enabled=False, white_balance=3005.0, auto_white_balance=False))
    assert out.response.status == "refused"
    rows = {row[0]: row for row in outcomes(out.response)}
    assert rows["white_balance"][1] == "refused" and "3000" in rows["white_balance"][2]
    assert rows["depth_enabled"][1] == "refused"
    assert out.current_config.depth_enabled is True
    assert camera.update().depth is not None
    part.close()


# ── the plug-in owner (idle): streams on request ─────────────────────────────────────────────────────────────────────


class FakeStream:
    """What `idle.open_stream` returns on a real camera: frames at the profile it started, colour + aligned depth or
    colour alone; `stop()` ends it."""

    def __init__(self, depth: bool) -> None:
        self.depth, self.stopped, self.frames = depth, False, 0

    def poll(self):
        from driver_realsense.records import RgbdFrame as DriverRgbdFrame

        if self.stopped:
            raise RuntimeError("stopped")
        self.frames += 1
        depth = np.full((4, 6), 0.5, np.float32) if self.depth else None
        return DriverRgbdFrame(rgb=np.random.randint(0, 255, (4, 6, 3), np.uint8), depth_m=depth,
                               timestamp_s=time.time(), frame_number=self.frames)

    def camera_info(self):
        return None

    def stop(self) -> None:
        self.stopped = True


@pytest.fixture
def idle_part(host, monkeypatch):
    import driver_realsense.idle as idle
    from test_component import CAMERA_A, one_d405

    opened = []

    def open_stream(rs, sdk_serial, *, depth, **_):
        stream = FakeStream(depth)
        opened.append((sdk_serial, depth, stream))
        return stream

    monkeypatch.setattr(idle, "open_stream", open_stream)
    sdk, env = one_d405(host)
    part = idle.from_device(CAMERA_A["usb_serial"], env=env)
    part.read()  # identity read (the SDK serial a stream is opened by)
    yield part, opened, sdk
    part.close()


def test_the_plug_in_owner_starts_with_both_streams_off_and_says_so(idle_part):
    part, opened, sdk = idle_part
    config = part.settings()
    assert config.color_enabled is False and config.depth_enabled is False
    declared = tiers(config)
    assert declared["color_enabled"] == "restart" and declared["depth_enabled"] == "restart"
    assert declared["gain"] == "fixed"  # read-only owner: it never writes an option
    assert part.read().header.meta["stream"] == "idle" and opened == []


def test_the_plug_in_owner_streams_colour_and_depth_on_request_then_colour_alone_then_both(idle_part):
    part, opened, sdk = idle_part
    back = part.configure(CameraConfig(color_enabled=True, depth_enabled=True))
    assert back.color_enabled is True and back.depth_enabled is True
    frame = part.read()
    assert isinstance(frame, RgbdFrame) and frame.depth.data.shape == (4, 6)
    assert frame.header.meta["stream"] != "idle"
    back = part.configure(CameraConfig(depth_enabled=False))
    assert back.depth_enabled is False and back.color_enabled is True
    reading = part.read()
    assert isinstance(reading, Image)
    assert opened[0][2].stopped and [depth for _, depth, _ in opened] == [True, False]  # only this camera's stream restarted
    part.configure(CameraConfig(depth_enabled=True))
    assert isinstance(part.read(), RgbdFrame)
    part.configure(CameraConfig(color_enabled=False, depth_enabled=False))
    assert part.read().header.meta["stream"] == "idle" and all(stream.stopped for *_, stream in opened)
    assert all(sensor.writes == [] for sensor in sdk.devices[0].query_sensors())  # no option was ever written


def test_the_plug_in_owner_never_runs_depth_without_colour(idle_part):
    part, opened, _ = idle_part
    with pytest.raises(ValueError, match="color_enabled"):
        part.configure(CameraConfig(depth_enabled=True))
    assert opened == []


def test_the_plug_in_owner_refuses_an_option_write_by_name_and_switches_nothing(idle_part):
    part, opened, _ = idle_part
    with pytest.raises(ValueError, match="gain"):
        part.configure(CameraConfig(color_enabled=True, gain=20.0))
    assert opened == [] and part.settings().color_enabled is False


def test_the_plug_in_owner_through_its_component_switches_depth_live(idle_part):
    part, opened, _ = idle_part
    camera = component_over(part)
    camera.update()
    out = camera.update(set_config=CameraConfig(color_enabled=True, depth_enabled=True,
                                                header=Header(meta={"request_id": "on"})))
    assert out.response.request_id == "on" and out.response.status == "done"
    out = camera.update()
    assert out.depth is not None and out.current_state is not None
    out = camera.update(set_config=CameraConfig(depth_enabled=False))
    assert outcomes(out.response) == [["depth_enabled", "restarted", ""]]
    out = camera.update()
    assert out.depth is None and out.current_state is not None and out.current_state.data.shape == (4, 6, 3)
