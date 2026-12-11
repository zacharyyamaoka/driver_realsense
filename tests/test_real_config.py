"""A REAL RealSense's configuration, read and set while it is idle, and which camera is which.

Three gaps Robot Drivers found after RobotDx's RealSense Configuration tab worked on the twin (io-diagnostics 425f0d2):

1. ``diagnostics`` sent no ``config`` records and had no ``set_config``, so a real camera gave RobotDx nothing to edit.
2. ``RealSenseCamera`` reads options only while streaming. ``driver_realsense.device`` opens the camera's sensors with
   no pipeline (``rs.context().query_devices()`` -> ``first_depth_sensor()``) and reads and writes options there.
3. With two cameras attached, the console needs USB serial -> RealSense serial: ``list_devices`` / ``select_device``.

Every test runs on ``_fake_rs`` (a pyrealsense2 with sensors and no stream: its ``pipeline`` counts and refuses) and
the fake sysfs of ``test_diagnostics_plugin``. No camera is opened. The record shapes are the io-diagnostics fixture's
(``tests/fixtures/plugins-command-cameras/camera_twins.py``) and every line is parsed back with the contract.
"""

from __future__ import annotations

import io
import json

import pytest
from _fake_rs import FakeRs, d405, d435
from test_diagnostics_plugin import (  # noqa: F401 - host and contract are fixtures
    CAMERA_A,
    CAMERA_B,
    RECORDER,
    assert_contract,
    contract,
    host,
)

from driver_realsense import device as rs_device
from driver_realsense import diagnostics
from driver_realsense.options import OptionOutOfRangeError, OptionReadOnlyError

OVERHEAD = {**CAMERA_B, "realsense_serial": "042222070792", "usb_serial": "042222070792B"}


def two_cameras(host, **fail):
    """The rack's D405 on 6-1 and a D435 on 6-2 (the overhead's serial). Returns (sdk, D405, D435)."""

    sdk = FakeRs()
    port_a, port_b = host.plug(CAMERA_A), host.plug(OVERHEAD, product_id="0b07",
                                                     product="Intel(R) RealSense(TM) Depth Camera 435 ")
    a = d405(sdk, CAMERA_A["realsense_serial"], port_a, **fail)
    b = d435(sdk, OVERHEAD["realsense_serial"], port_b, **fail)
    sdk.devices = [a, b]
    return sdk, a, b


def config_records(records):
    return {record["key"]: record for record in records if record["record"] == "config"}


# ----- gap 3: which camera is which -------------------------------------------------------------
def test_list_devices_pairs_each_realsense_serial_with_its_usb_serial_and_port(host):
    sdk, _, _ = two_cameras(host)
    found = {info.serial: info for info in rs_device.list_devices(rs=sdk, sys_root=host.sys_root)}
    assert set(found) == {"218622270111", "042222070792"}
    overhead = found["042222070792"]
    assert (overhead.usb_serial, overhead.usb_port, overhead.product_id) == ("042222070792B", "6-2", "0b07")
    assert (overhead.model, overhead.product_line, overhead.firmware_version) == ("D435", "D400", "5.15.1")
    assert overhead.hardware_id == "usb:8086:0b07:042222070792B"  # the host's device id, the diagnostics key
    rack = found["218622270111"]
    assert (rack.usb_serial, rack.usb_port, rack.model, rack.hardware_id) == (
        "219323070276", "6-1", "D405", "usb:8086:0b5b:219323070276")
    assert sdk.pipelines == 0


@pytest.mark.parametrize("name", ["042222070792", "042222070792B", "6-2", "usb:8086:0b07:042222070792B",
                                  "usb:8086:0b07@6-2", "host/usb-6-2/d435-042222070792B"])
def test_select_device_takes_every_id_the_console_may_hold(host, name):
    sdk, _, _ = two_cameras(host)
    assert rs_device.select_device(name, rs=sdk, sys_root=host.sys_root).serial == "042222070792"


def test_select_device_refuses_an_unknown_id_and_never_pairs_by_elimination(host):
    sdk, a, _ = two_cameras(host)
    with pytest.raises(rs_device.DeviceNotFoundError):
        rs_device.select_device("nope", rs=sdk, sys_root=host.sys_root)
    # the D405's SDK record loses its port: its USB serial is then unknown, even though it is the only one left
    a.info["physical_port"] = "unreadable"
    infos = {info.serial: info for info in rs_device.list_devices(rs=sdk, sys_root=host.sys_root)}
    assert infos["218622270111"].usb_serial == "" and infos["218622270111"].usb_port == ""
    with pytest.raises(rs_device.DeviceNotFoundError):
        rs_device.select_device(CAMERA_A["usb_serial"], rs=sdk, sys_root=host.sys_root)
    # its RealSense serial still selects it
    assert rs_device.select_device("218622270111", rs=sdk, sys_root=host.sys_root).serial == "218622270111"


# ----- gap 2: options on an idle camera ---------------------------------------------------------
def test_an_idle_d435_lists_reads_and_sets_its_options_without_a_stream(host):
    sdk, _, b = two_cameras(host)
    camera = rs_device.open_device("042222070792B", rs=sdk, sys_root=host.sys_root)
    options = camera.conf_options()
    assert options["color.gain"].minimum == 0 and options["color.gain"].maximum == 128
    assert options["depth.laser_power"].step == 30 and options["depth.asic_temperature"].read_only
    assert camera.conf_get("color.gain") == 64.0
    assert camera.conf_set("color.gain", 40) == 40.0
    assert camera.conf_get("color.gain") == 40.0
    assert b.color.values["gain"] == 40.0  # the write reached the sensor
    assert sdk.pipelines == 0


def test_an_idle_set_snaps_to_the_step_and_refuses_out_of_range_and_read_only(host):
    sdk, _, b = two_cameras(host)
    camera = rs_device.open_device("042222070792", rs=sdk, sys_root=host.sys_root)
    assert camera.conf_set("depth.laser_power", 200) == 210.0  # 0 + round(200 / 30) * 30
    assert b.sensors[0].writes == [("laser_power", 210.0)]  # the device was only ever sent an on-step value
    with pytest.raises(OptionOutOfRangeError):
        camera.conf_set("depth.laser_power", 400)
    with pytest.raises(OptionReadOnlyError):
        camera.conf_set("depth.asic_temperature", 30)
    assert camera.conf_get("depth.laser_power") == 210.0  # the refusals changed nothing
    assert sdk.pipelines == 0


def test_a_d405_has_one_stereo_module_and_names_its_options_stereo(host):
    sdk, a, _ = two_cameras(host)
    camera = rs_device.open_device("218622270111", rs=sdk, sys_root=host.sys_root)
    assert set(camera.conf_options()) == {"stereo.enable_auto_exposure", "stereo.exposure", "stereo.gain",
                                          "stereo.asic_temperature"}
    assert camera.model == "D405"
    assert camera.conf_set("stereo.gain", 40) == 40.0 and camera.conf_get("gain") == 40.0
    assert a.sensors[0].values["gain"] == 40.0


def test_read_options_reports_an_unreadable_option_instead_of_failing(host):
    sdk, _, _ = two_cameras(host, fail_get=("white_balance",))
    camera = rs_device.open_device("042222070792", rs=sdk, sys_root=host.sys_root)
    readings = {reading.key: reading for reading in camera.read_options()}
    assert readings["color.gain"].value == 64.0 and readings["color.gain"].error == ""
    assert readings["color.white_balance"].value is None and "VIDIOC_G_CTRL" in readings["color.white_balance"].error


def test_reset_puts_one_option_or_all_back_to_the_devices_default(host):
    sdk, _, _ = two_cameras(host)
    camera = rs_device.open_device("042222070792", rs=sdk, sys_root=host.sys_root)
    camera.conf_set("color.gain", 10)
    camera.conf_set("depth.laser_power", 300)
    assert camera.conf_reset("color.gain") == 64.0
    assert camera.conf_get("depth.laser_power") == 300.0
    camera.conf_reset()
    assert camera.conf_get("depth.laser_power") == 150.0


def test_the_streaming_camera_keeps_its_contract_conf_before_start_is_refused():
    # WHY pinned here too: the idle path is a separate handle; RealSenseCamera's contract (test_options_contract) is unchanged
    from driver_realsense.real import RealSenseCamera
    from driver_realsense.records import SensorNotStartedError

    camera = RealSenseCamera.__new__(RealSenseCamera)
    camera._pipeline = camera._config = None
    with pytest.raises(SensorNotStartedError):
        camera._sensors()


# ----- gap 1: config records and set_config in the diagnostics plugin ----------------------------
def v02(host, sdk, **overrides):
    return host.environment(sdk, record_version="0.2", **overrides)


def test_describe_at_record_0_2_registers_set_and_reset_config_with_their_gates(contract):
    description = diagnostics.describe(record_version="0.2")
    actions = {line["name"]: contract.from_dict(line) for line in description["actions"]}
    for name in ("set_config", "reset_config"):
        assert actions[name].title == {"set_config": "Set configuration…", "reset_config": "Reset configuration…"}[name]
        assert (actions[name].danger, actions[name].scope) == ("changes", "device")
        assert {check for check, _ in actions[name].preconditions} == {"camera_free", "bus_lock_free"}
    assert "persist_config" not in actions  # a RealSense keeps its options in RAM: nothing to save
    assert description["config_write"] == {"gates": ["camera_free", "bus_lock_free"]}
    assert "set_config" not in {line["name"] for line in diagnostics.describe()["actions"]}  # 0.1 hosts see no change


def test_diagnose_at_0_2_sends_one_config_record_per_option_with_its_value(host, contract):
    sdk, _, _ = two_cameras(host)
    records = diagnostics.diagnose(env=v02(host, sdk))
    assert_contract(contract, records)
    path = "host/usb-6-2/d435-042222070792B"
    configs = {(r["path"], r["key"]): r for r in records if r["record"] == "config"}
    gain = configs[(path, "color.gain")]
    assert gain == {"schema": diagnostics.SCHEMA, "record": "config", "path": path, "key": "color.gain", "value": 64.0,
                    "group": "color", "stamp": gain["stamp"], "source": gain["source"], "writable": True,
                    "type": "float", "range": [0.0, 128.0], "default": 64.0}
    assert "042222070792" in gain["source"] and "no stream" in gain["source"]
    auto = configs[(path, "color.enable_auto_exposure")]
    assert (auto["type"], auto["value"], auto["default"]) == ("bool", True, True) and "range" not in auto
    laser = configs[(path, "depth.laser_power")]
    assert (laser["value"], laser["range"]) == (150.0, [0.0, 360.0])
    assert (path, "depth.asic_temperature") not in configs  # read-only rows are not settings
    assert (("host/usb-6-1/d405-219323070276", "stereo.gain")) in configs
    entity = next(r for r in records if r["record"] == "entity" and r["path"] == path)
    assert {"set_config", "reset_config"} <= {action["name"] for action in entity["actions"]}
    status = next(r for r in records if r["record"] == "status" and r["name"].endswith("configuration")
                  and r["path"] == path)
    assert status["level"] == "ok" and "no stream" in status["message"]
    assert sdk.pipelines == 0


def test_diagnose_at_0_1_sends_no_config_and_reads_no_option(host):
    sdk, _, b = two_cameras(host)
    records = diagnostics.diagnose(env=host.environment(sdk))
    assert not config_records(records)
    assert b.color.writes == []


def test_a_held_camera_gets_no_config_read_and_says_why(host, contract):
    sdk, _, _ = two_cameras(host)
    host.process(4100, RECORDER, holds=("video6",))
    records = diagnostics.diagnose("042222070792B", env=v02(host, sdk))
    assert_contract(contract, records)
    assert not config_records(records)  # the held camera's options are never read (its free sibling's are: test_two_cameras)
    status = next(r for r in records if r["record"] == "status" and r["name"] == "D435 usb-042222070792B: configuration")
    assert status["level"] == "unknown" and status["code"] == "BusyHeldBy"


def test_an_unreadable_option_warns_and_the_rest_are_still_sent(host, contract):
    sdk, _, _ = two_cameras(host, fail_get=("white_balance",))
    records = diagnostics.diagnose("042222070792B", env=v02(host, sdk))
    assert_contract(contract, records)
    assert "color.gain" in config_records(records) and "color.white_balance" not in config_records(records)
    status = next(r for r in records if r["record"] == "status" and r["name"].endswith("configuration"))
    assert status["level"] == "warn" and status["code"] == "OptionUnreadable" and "white_balance" in status["message"]


def act(host, sdk, *argv):
    out = io.StringIO()
    code = diagnostics.main(["act", "--device", "042222070792B", *argv], env=v02(host, sdk), stream=out)
    return code, [json.loads(line) for line in out.getvalue().splitlines()]


def test_set_config_dry_run_names_the_call_and_the_token_is_the_realsense_serial(host):
    sdk, _, _ = two_cameras(host)
    diagnostics.diagnose(env=v02(host, sdk))  # learns the RealSense serial, as the host's poll does
    code, (result,) = act(host, sdk, "--action", "set_config", "--key", "color.gain", "--value", "40", "--dry-run")
    assert code == 0 and result["record"] == "action-result" and result["dry_run"]
    assert result["confirm_token"] == "042222070792"
    assert any("conf_set('color.gain', 40" in line for line in result["command"])


def test_set_config_round_trip_applies_snaps_and_prints_the_read_back(host, contract):
    sdk, _, b = two_cameras(host)
    code, records = act(host, sdk, "--action", "set_config", "--key", "color.gain", "--value", "40",
                        "--confirm", "042222070792")
    assert code == 0, records
    assert_contract(contract, [r for r in records if r["record"] != "action-result"])
    assert config_records(records)["color.gain"]["value"] == 40.0 and b.color.values["gain"] == 40.0
    assert next(r for r in records if r["record"] == "event")["code"] == "ConfigSet"
    code, records = act(host, sdk, "--action", "set_config", "--key", "depth.laser_power", "--value", "200",
                        "--confirm", "042222070792")
    assert code == 0 and config_records(records)["depth.laser_power"]["value"] == 210.0  # snapped to the 30 mW step
    assert sdk.pipelines == 0


def test_set_config_out_of_range_is_config_rejected_and_changes_nothing(host, contract):
    sdk, _, b = two_cameras(host)
    code, records = act(host, sdk, "--action", "set_config", "--key", "depth.laser_power", "--value", "400",
                        "--confirm", "042222070792")
    assert code == 1
    assert_contract(contract, records)
    (event,) = [r for r in records if r["record"] == "event"]
    assert event["code"] == "ConfigRejected" and "outside" in event["message"]
    assert b.sensors[0].values["laser_power"] == 150.0 and b.sensors[0].writes == []


@pytest.mark.parametrize("key,value", [("depth.asic_temperature", "30"), ("color.no_such", "1"), ("color.gain", "lots")])
def test_set_config_refuses_read_only_unknown_and_non_numbers(host, key, value):
    sdk, _, _ = two_cameras(host)
    code, records = act(host, sdk, "--action", "set_config", "--key", key, "--value", value,
                        "--confirm", "042222070792")
    assert code == 1 and [r["code"] for r in records if r["record"] == "event"] == ["ConfigRejected"]


def test_set_config_needs_the_realsense_serial_and_a_free_camera(host):
    sdk, _, b = two_cameras(host)
    code, records = act(host, sdk, "--action", "set_config", "--key", "color.gain", "--value", "40",
                        "--confirm", "042222070792B")  # the USB serial is not the token
    assert code == 3 and records[0]["args"]["reason"] == "ConfirmMismatch"
    host.process(4100, RECORDER, holds=("video6",))
    code, records = act(host, sdk, "--action", "set_config", "--key", "color.gain", "--value", "40",
                        "--confirm", "042222070792")
    assert code == 3 and records[0]["args"]["reason"] == "BusyHeldBy"
    assert b.color.writes == []


def test_reset_config_puts_one_key_or_every_key_back_to_the_default(host):
    sdk, _, b = two_cameras(host)
    act(host, sdk, "--action", "set_config", "--key", "color.gain", "--value", "10", "--confirm", "042222070792")
    act(host, sdk, "--action", "set_config", "--key", "depth.laser_power", "--value", "300", "--confirm", "042222070792")
    code, records = act(host, sdk, "--action", "reset_config", "--key", "color.gain", "--to", "default",
                        "--confirm", "042222070792")
    assert code == 0 and config_records(records)["color.gain"]["value"] == 64.0
    assert b.sensors[0].values["laser_power"] == 300.0
    # the host's "Revert all" is --to stored with no key: a RealSense stores nothing, so a restart = the defaults
    code, records = act(host, sdk, "--action", "reset_config", "--to", "stored", "--confirm", "042222070792")
    assert code == 0 and config_records(records)["depth.laser_power"]["value"] == 150.0
    code, records = act(host, sdk, "--action", "reset_config", "--key", "color.gain", "--to", "expected",
                        "--confirm", "042222070792")
    assert code == 1 and records[-1]["code"] == "ConfigRejected"


# ----- the real half (parked: hardware off 2026-12-10) ------------------------------------------
# env DRIVER_REALSENSE_REAL=1 uv run --project /home/bam/driver_realsense --extra real --group dev pytest -q \
#     /home/bam/driver_realsense/tests/test_real_config.py -k real_camera
from _real_gate import DEVICE_SERIALS, SKIP_REASON  # noqa: E402


@pytest.mark.skipif(not DEVICE_SERIALS, reason=SKIP_REASON)
@pytest.mark.parametrize("serial", DEVICE_SERIALS or ["none"])
def test_real_camera_idle_config_round_trip(serial, monkeypatch):
    """On a connected, idle camera: both serials paired, every option read with no stream, gain set and read back
    through a fresh handle, an out-of-range value refused, an off-step value snapped, the original restored."""

    import pyrealsense2 as rs

    def no_stream(*_args, **_kwargs):
        raise AssertionError("idle config started a stream")

    monkeypatch.setattr(rs, "pipeline", no_stream)
    infos = {info.serial: info for info in rs_device.list_devices()}
    info = infos[serial]
    assert info.usb_serial and info.usb_port and info.hardware_id, info  # the console's USB id -> this serial
    assert rs_device.select_device(info.hardware_id).serial == serial
    camera = rs_device.open_device(serial)
    unreadable = {reading.key: reading.error for reading in camera.read_options() if reading.error}
    assert not unreadable, f"read idle, the SDK refused: {unreadable}"
    options = camera.conf_options()
    key = "color.gain" if "color.gain" in options else "stereo.gain"
    spec = options[key]
    original = camera.conf_get(key)
    target = spec.minimum + round((spec.minimum + spec.maximum) / 2 - spec.minimum)  # mid-range, on a step of 1
    target = target if target != original else target + max(spec.step, 1.0)
    try:
        assert camera.conf_set(key, target) == target
        assert rs_device.open_device(serial).conf_get(key) == target  # a fresh handle: the device holds it
        with pytest.raises(OptionOutOfRangeError):
            camera.conf_set(key, spec.maximum + 10 * max(spec.step, 1.0))
        assert camera.conf_get(key) == target
        if "depth.laser_power" in options and options["depth.laser_power"].step > 1:
            laser = options["depth.laser_power"]
            before = camera.conf_get("depth.laser_power")
            off_step = laser.minimum + laser.step * 2 + laser.step / 3
            assert camera.conf_set("depth.laser_power", off_step) == laser.minimum + laser.step * 2
            camera.conf_set("depth.laser_power", before)
    finally:
        camera.conf_set(key, original)


def test_telemetry_the_sdk_will_not_read_idle_is_a_value_not_a_warn(host, contract):
    # the real D405 130523071221 (2026-12-11): it lists stereo.asic_temperature, then "object doesn't support option"
    sdk, _, _ = two_cameras(host, fail_get=("asic_temperature",))
    records = diagnostics.diagnose("042222070792B", env=v02(host, sdk))
    assert_contract(contract, records)
    status = next(r for r in records if r["record"] == "status" and r["name"].endswith("configuration"))
    assert status["level"] == "ok", status
    assert any(value["key"].startswith("not read idle") and "asic_temperature" in value["key"] for value in status["values"])
