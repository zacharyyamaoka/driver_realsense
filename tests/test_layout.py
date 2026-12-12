"""``driver_realsense.layout`` and the idle part: a plugged RealSense as ONE read-only row, and a part that never streams.

Every test runs on the fake sysfs / dev / proc of ``test_diagnostics_plugin`` (FakeHost) and ``_fake_rs`` (a pyrealsense2
whose ``pipeline`` and ``config`` count and refuse), so nothing here can open a camera or start a stream.
"""

from __future__ import annotations

import fcntl
import json
import time

import pytest
from _fake_rs import FakeRs, d405, d435
from test_diagnostics_plugin import CAMERA_A, CAMERA_B, RECORDER, host

from driver_realsense import diagnostics
from driver_realsense import layout as layout_module
from driver_realsense.idle import CameraUnavailable, IdleRealSenseCamera, idle_settings
from driver_realsense.layout import Layout, camera_part, layout, scan_ran


def one_d405(host, **fail):
    sdk = FakeRs()
    port = host.plug(CAMERA_A)
    sdk.devices = [d405(sdk, CAMERA_A["realsense_serial"], port, **fail)]
    return sdk, host.environment(sdk)


# ----- layout(): one row, read-only, bounded ------------------------------------------------------
def test_a_plugged_d405_is_one_camera_row_named_by_its_usb_serial_with_the_sdk_identity(host):
    sdk, env = one_d405(host)
    result = layout(CAMERA_A["usb_serial"], env=env)
    assert isinstance(result, Layout) and result.note == "" and scan_ran(result)
    (row,) = result.children
    assert (row.path, row.kind, row.via) == ("", "camera", "")
    assert row.name == "RealSense D405 219323070276"
    assert row.hardware_id == "usb:8086:0b5b:219323070276"
    assert row.part == "driver_realsense.layout:camera_part" and row.args == {"serial": "219323070276"}
    assert row.identity["serial_number"] == CAMERA_A["realsense_serial"]  # the RealSense serial, paired by port
    assert row.identity["model_id"] == "realsense-d405"
    assert (result.port, result.product_id) == ("6-1", "0b5b")
    assert sdk.pipelines == 0


def test_without_identify_the_sdk_is_never_loaded(host):
    sdk, env = one_d405(host)
    result = layout(CAMERA_A["usb_serial"], env=env, identify_sdk=False)
    assert len(result.children) == 1 and result.note == ""
    assert sdk.loads == 0 and sdk.contexts == 0


def test_an_absent_camera_is_no_row_and_not_scanned(host):
    sdk, env = one_d405(host)
    result = layout("000000000000", env=env)
    assert result.children == () and not scan_ran(result)
    assert "no RealSense with USB serial 000000000000" in result.note
    assert sdk.loads == 0


def test_a_camera_another_process_holds_keeps_its_row_names_the_holder_and_is_never_touched(host):
    sdk, env = one_d405(host)
    host.process(4187, RECORDER, holds=("video0",))
    result = layout(CAMERA_A["usb_serial"], env=env)
    assert len(result.children) == 1 and not scan_ran(result)
    assert result.note.startswith("not scanned: held by pid 4187")
    assert sdk.loads == 0 and sdk.contexts == 0


def camera_lock_file(host):
    path = diagnostics.camera_lock_path(host.lock_dir, CAMERA_A["usb_serial"])
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def test_a_held_camera_lock_skips_the_sdk_and_is_not_scanned(host):
    sdk, env = one_d405(host)
    with open(camera_lock_file(host), "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)  # another process's act on this camera (exclusive)
        result = layout(CAMERA_A["usb_serial"], env=env)
    assert not scan_ran(result) and "its lock is held" in result.note
    assert sdk.contexts == 0


def test_layout_takes_the_camera_lock_shared_so_a_sibling_reader_does_not_refuse_it(host):
    sdk, env = one_d405(host)
    with open(camera_lock_file(host), "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)  # another reader of this camera
        result = layout(CAMERA_A["usb_serial"], env=env)
    assert result.note == "" and sdk.contexts == 1


def test_layout_reads_the_camera_while_the_rack_bus_lock_is_held(host):
    """The rack's CAN bus lock (an fdcanusb owner holds it for life) is not the camera's: 2026-12-12."""
    sdk, env = one_d405(host)
    with open(host.lock_path, "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = layout(CAMERA_A["usb_serial"], env=env)
    assert result.note == "" and sdk.contexts == 1


def test_an_sdk_that_hangs_costs_the_timeout_and_keeps_the_row(host, monkeypatch):
    sdk, env = one_d405(host)
    monkeypatch.setattr(layout_module, "identify", lambda camera, env: time.sleep(5))
    started = time.monotonic()
    result = layout(CAMERA_A["usb_serial"], env=env, timeout_s=0.2)
    assert time.monotonic() - started < 1.5
    assert len(result.children) == 1 and scan_ran(result)
    assert result.note.startswith("identity not read: TimeoutError")


def test_no_pyrealsense2_keeps_the_row_from_sysfs(host):
    sdk, env = one_d405(host)

    def missing():
        raise ImportError("pyrealsense2 is not installed")

    result = layout(CAMERA_A["usb_serial"], env=host.environment(sdk, load_sdk=missing))
    assert len(result.children) == 1 and scan_ran(result) and "ImportError" in result.note


def test_the_cli_prints_one_json_line(host, monkeypatch, capsys):
    sdk, env = one_d405(host)
    monkeypatch.setattr(layout_module, "Environment", lambda: env)
    assert layout_module.main([CAMERA_A["usb_serial"]]) == 0
    (line,) = capsys.readouterr().out.splitlines()
    assert json.loads(line)["children"][0]["hardware_id"] == "usb:8086:0b5b:219323070276"


# ----- the idle part: CAMERA_RGBD outside, no stream, no write ------------------------------------
def test_an_idle_read_is_an_empty_frame_stamped_now_with_the_identity_and_never_a_stream(host):
    sdk, env = one_d405(host)
    camera = camera_part("RealSense D405 219323070276", serial=CAMERA_A["usb_serial"], env=env)
    assert isinstance(camera, IdleRealSenseCamera) and camera.kind == "rgbd"
    frame = camera.read()
    assert frame.color.data.shape == (0, 0, 3) and frame.color.encoding == "rgb8"
    assert frame.depth.data.shape == (0, 0) and frame.depth.encoding == "32FC1"
    assert abs(frame.header.stamp - time.time()) < 5.0
    meta = frame.header.meta
    assert meta["stream"] == "idle" and meta["usb_serial"] == "219323070276" and meta["usb_port"] == "6-1"
    assert meta["serial_number"] == CAMERA_A["realsense_serial"]
    for _ in range(5):
        camera.read()
    assert sdk.pipelines == 0
    assert camera.sdk_reads == 1  # identity once; every later read is sysfs only
    assert camera.status() == "operational" and camera.diagnostics().level == "ok"
    assert camera.camera_info() is None  # idle: no stream profile, no intrinsics, and not a fault


def test_an_unplugged_camera_fails_its_read_and_the_part_says_why(host):
    sdk, env = one_d405(host)
    camera = IdleRealSenseCamera("cam", serial=CAMERA_A["usb_serial"], env=env)
    camera.read()
    (host.sys_root / "bus" / "usb" / "devices" / CAMERA_A["port"]).unlink()
    with pytest.raises(CameraUnavailable):
        camera.read()
    record = camera.diagnostics()
    assert record.level == "error" and "no RealSense with USB serial" in record.message


def test_a_held_camera_still_reads_as_present_but_the_sdk_is_not_asked(host):
    sdk, env = one_d405(host)
    host.process(4187, RECORDER, holds=("video0",))
    camera = IdleRealSenseCamera("cam", serial=CAMERA_A["usb_serial"], env=env)
    frame = camera.read()
    assert frame.header.meta["stream"] == "idle" and "serial_number" not in frame.header.meta
    assert sdk.loads == 0
    with pytest.raises(CameraUnavailable, match="held by pid 4187"):
        camera.settings()


def test_settings_are_the_options_read_idle_in_si_with_every_option_in_meta(host):
    sdk, env = one_d405(host)
    settings = IdleRealSenseCamera("cam", serial=CAMERA_A["usb_serial"], env=env).settings()
    assert settings.exposure_time == pytest.approx(33000 * 1e-6)  # the D405 stereo module: microseconds
    assert settings.gain == 16.0 and settings.auto_exposure is True and settings.frame_rate is None
    assert settings.header.meta["realsense.stereo.gain"] == "16"
    assert sdk.pipelines == 0


def test_a_d435s_settings_come_from_its_colour_sensor():
    settings = idle_settings({"color.exposure": 166.0, "color.gain": 64.0, "color.white_balance": 4600.0,
                              "color.enable_auto_exposure": 0.0, "color.enable_auto_white_balance": 1.0,
                              "depth.exposure": 8500.0})
    assert settings.exposure_time == pytest.approx(0.0166)
    assert (settings.gain, settings.white_balance, settings.auto_exposure, settings.auto_white_balance) == (
        64.0, 4600.0, False, True)
    assert settings.header.meta["realsense.depth.exposure"] == "8500"


def test_the_idle_part_never_writes(host):
    sdk, env = one_d405(host)
    from robot_msgs.sensor import CameraConfig

    camera = IdleRealSenseCamera("cam", serial=CAMERA_A["usb_serial"], env=env)
    with pytest.raises(ValueError, match="read-only"):
        camera.configure(CameraConfig(gain=20.0))
    assert [utility.name for utility in camera.utilities()] == ["check_comms", "identify"]  # identify: a viewer asks
    camera.settings()
    assert all(sensor.writes == [] for sensor in sdk.devices[0].query_sensors())


def test_two_cameras_each_find_only_their_own(host):
    sdk = FakeRs()
    port_a, port_b = host.plug(CAMERA_A), host.plug(CAMERA_B, product_id="0b07",
                                                     product="Intel(R) RealSense(TM) Depth Camera 435 ")
    sdk.devices = [d405(sdk, CAMERA_A["realsense_serial"], port_a), d435(sdk, CAMERA_B["realsense_serial"], port_b)]
    env = host.environment(sdk)
    host.process(4187, RECORDER, holds=("video6",))  # the D435 streams for a recorder
    a, b = layout(CAMERA_A["usb_serial"], env=env), layout(CAMERA_B["usb_serial"], env=env)
    assert scan_ran(a) and a.children[0].identity["serial_number"] == CAMERA_A["realsense_serial"]
    assert not scan_ran(b) and b.children[0].hardware_id == "usb:8086:0b07:130523071221"
    assert sdk.pipelines == 0
