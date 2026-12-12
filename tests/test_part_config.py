"""The plug-in owner (the deployment `lk start usb:8086:0b5b:<serial>` runs) builds its stream config from the camera's
robotparts part: frame rate checked against the part's maximum, the stream checked against its resolution, and the
part's limits (frame rate, resolution, depth range, field of view) in every `settings()` read.

The part here is a duck-typed stand-in with the D405's own numbers and canonical map (robotparts realsense-d405,
2026-12-12: datasheet None, parameter_mapping {}), so the tests never need robotparts installed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest
from robot_msgs.sensor import CameraConfig

from test_diagnostics_plugin import host  # noqa: F401 - host is a fixture (a fake sysfs + /proc)
from test_live_stream_switch import FakeStream


@dataclass(frozen=True)
class Spec:
    value: Any
    unit: str = ""


@dataclass
class Part:
    id: str
    specs: dict[str, Spec]
    canonical: dict[str, str] = field(default_factory=dict)
    parameter_mapping: dict[str, str] = field(default_factory=dict)
    datasheet: Any = None


def d405(**specs: Spec) -> Part:
    return Part(id="realsense-d405",
                specs={"fps_max": Spec(90, "fps"), "resolution_h_px": Spec(1280, "px"),
                       "resolution_v_px": Spec(800, "px"), "depth_range_min_m": Spec(0.07, "m"),
                       "depth_range_max_m": Spec(0.5, "m"), "fov_h_deg": Spec(84, "deg"), "fov_v_deg": Spec(58, "deg"),
                       **specs},
                canonical={"resolution_h": "resolution_h_px", "resolution_v": "resolution_v_px",
                           "frame_rate_max": "fps_max", "fov_h": "fov_h_deg", "fov_v": "fov_v_deg",
                           "depth_range_min": "depth_range_min_m", "depth_range_max": "depth_range_max_m"})


@pytest.fixture
def plugged(host, monkeypatch):
    import driver_realsense.idle as idle
    from test_component import CAMERA_A, one_d405

    opened: list[dict[str, Any]] = []

    def open_stream(rs, sdk_serial, *, depth, **profile):
        opened.append({"depth": depth, **profile})
        return FakeStream(depth)

    monkeypatch.setattr(idle, "open_stream", open_stream)
    sdk, env = one_d405(host)
    return idle, CAMERA_A["usb_serial"], env, opened


def test_the_deployment_streams_at_the_profile_its_part_allows(plugged):
    idle, serial, env, opened = plugged
    part = idle.from_device(serial, env=env, part=d405())
    part.read()
    back = part.configure(CameraConfig(color_enabled=True, depth_enabled=True))
    assert opened == [{"depth": True, "width": 640, "height": 480, "fps": 30}]
    assert back.frame_rate == 30.0
    meta = back.header.meta
    assert meta["part.id"] == "realsense-d405" and meta["part.frame_rate_max"] == "90"
    assert meta["part.depth_range_min"] == "0.07" and meta["part.depth_range_max"] == "0.5"
    assert meta["part.resolution_h"] == "1280" and meta["part.resolution_v"] == "800"
    part.close()


def test_idle_settings_carry_the_part_limits_too(plugged):
    idle, serial, env, _ = plugged
    part = idle.from_device(serial, env=env, part=d405())
    part.read()
    config = part.settings()
    assert config.frame_rate is None  # idle: nothing streams
    assert config.header.meta["part.depth_range_max"] == "0.5"
    part.close()


def test_a_slower_part_lowers_the_stream_rate(plugged):
    idle, serial, env, opened = plugged
    part = idle.from_device(serial, env=env, part=d405(fps_max=Spec(15, "fps")))
    part.read()
    assert part.configure(CameraConfig(color_enabled=True, depth_enabled=False)).frame_rate == 15.0
    assert opened == [{"depth": False, "width": 640, "height": 480, "fps": 15}]
    part.close()


def test_a_part_too_small_for_the_stream_refuses_at_build_naming_it(plugged):
    idle, serial, env, _ = plugged
    with pytest.raises(ValueError, match="realsense-d405.*640 x 480"):
        idle.from_device(serial, env=env, part=d405(resolution_h_px=Spec(424, "px")))


def test_from_device_finds_the_part_by_the_model_sysfs_reports(plugged, monkeypatch):
    idle, serial, env, _ = plugged
    asked = []
    monkeypatch.setattr(idle, "load_part", lambda model_id: asked.append(model_id) or d405())
    part = idle.from_device(serial, env=env)
    assert asked == ["realsense-d405"]
    part.read()
    assert part.settings().header.meta["part.id"] == "realsense-d405"
    part.close()


def test_without_robotparts_it_streams_as_before_and_says_where_the_limits_came_from(plugged, monkeypatch):
    idle, serial, env, opened = plugged
    monkeypatch.setattr(idle, "load_part", lambda model_id: None)
    part = idle.from_device(serial, env=env)
    part.read()
    back = part.configure(CameraConfig(color_enabled=True, depth_enabled=True))
    assert opened == [{"depth": True, "width": 640, "height": 480, "fps": 30}] and back.frame_rate == 30.0
    assert back.header.meta["part.id"] == "" and "part.frame_rate_max" not in back.header.meta
    part.close()


def test_load_part_is_none_when_robotparts_does_not_import(monkeypatch):
    import builtins

    import driver_realsense.idle as idle

    real_import = builtins.__import__

    def no_robotparts(name, *args, **kwargs):
        if name.startswith("robotparts"):
            raise ImportError("no robotparts here")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_robotparts)
    assert idle.load_part("realsense-d405") is None
    assert idle.load_part("") is None


def test_an_older_robot_drivers_without_camera_part_still_streams_the_stock_profile(plugged, monkeypatch):
    idle, serial, env, opened = plugged
    monkeypatch.setattr(idle, "camera_limits_from_part", None)  # what the ImportError branch leaves
    part = idle.from_device(serial, env=env, part=d405(fps_max=Spec(15, "fps")))
    part.read()
    assert part.configure(CameraConfig(color_enabled=True, depth_enabled=False)).frame_rate == 30.0
    assert opened == [{"depth": False, "width": 640, "height": 480, "fps": 30}]
    part.close()
