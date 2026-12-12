"""The owner-free utilities (``python -m driver_realsense.ownerless``) on a fake sysfs, /proc and pyrealsense2.

RobotDx runs these with no owner process attached (RobotDx build contract v1, section 1, ``[[driver.utility]]``
``module``): ``<driver>/.venv/bin/python -I -m driver_realsense.ownerless --device <name> --utility <u>
[--node <path>] [--dry-run]``, which prints ONE JSON line ``{"name","ok","message","dry_run","values"}`` and exits
0 ok, 2 refused, anything else an error. Nothing here touches a camera: the fakes are test_diagnostics_plugin's.
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
from driver_realsense import diagnostics, ownerless
from test_diagnostics_plugin import (  # noqa: F401 - host is a fixture
    CAMERA_A,
    IMAGE_NAME,
    RECORDER,
    FakeCalibrator,
    FakeRealSense,
    host,
    old_camera,
    realsense,
)

ROOT = Path(__file__).resolve().parents[1]
RESULT_KEYS = ["name", "ok", "message", "dry_run", "values"]
DEVICE = "usb:8086:0b5b:219323070276"  # what RobotDx passes: launcher.device_name(<device key>), port dropped
UTILITIES = {"update_firmware": "changes", "calibrate": "changes", "reboot": "interrupts"}


def run(argv, environment):
    buffer = io.StringIO()
    code = ownerless.main(argv, env=environment, stream=buffer)
    lines = buffer.getvalue().splitlines()
    assert len(lines) == 1, lines  # ONE JSON line, whatever happened
    return code, json.loads(lines[0])


@pytest.mark.parametrize("utility", sorted(UTILITIES))
def test_ownerless_dry_run_prints_one_result_line(host, utility):
    host.add_firmware_image(IMAGE_NAME)
    calibrator = FakeCalibrator()
    device = old_camera(host, calibrator=calibrator)
    sdk = FakeRealSense([device])
    environment = host.environment(sdk)
    diagnostics.diagnose(env=environment)  # one free live read: the cache learns the RealSense serial
    contexts = sdk.contexts
    code, result = run(["--device", DEVICE, "--utility", utility, "--dry-run"], environment)
    assert code == 0
    assert list(result) == RESULT_KEYS
    assert (result["name"], result["ok"], result["dry_run"]) == (utility, True, True)
    assert isinstance(result["message"], str) and result["message"]
    assert result["values"]["command"] and result["values"]["danger"] == UTILITIES[utility]
    # nothing ran: no SDK query, reset, flash, calibration
    assert sdk.contexts == contexts
    assert (device.resets, calibrator.runs, host.commands) == (0, [], [])


def test_ownerless_refuses_when_port_held(host):
    device = realsense(CAMERA_A, host.plug(CAMERA_A))
    sdk = FakeRealSense([device])
    host.process(4187, RECORDER, holds=("video0",))  # a recorder (an owner) holds the camera
    code, result = run(["--device", DEVICE, "--utility", "reboot"], host.environment(sdk))
    assert code == 2
    assert list(result) == RESULT_KEYS
    assert (result["ok"], result["dry_run"]) == (False, False)
    assert result["values"]["code"] == "BusyHeldBy" and "4187" in result["message"]
    assert (device.resets, sdk.loads) == (0, 0)


def test_a_confirmed_run_calibrates_the_named_camera(host):
    calibrator = FakeCalibrator((0.6, 0.1))
    device = realsense(CAMERA_A, host.plug(CAMERA_A), calibrator=calibrator)
    code, result = run(["--device", DEVICE, "--utility", "calibrate"], host.environment(FakeRealSense([device])))
    assert code == 0 and result["ok"] is True and result["dry_run"] is False
    assert result["values"]["realsense_serial"] == "218622270111" and result["values"]["wrote"] is True
    assert len(calibrator.runs) == 1


def test_a_confirmed_run_flashes_through_rs_fw_update(host):
    image = host.add_firmware_image(IMAGE_NAME)
    environment = host.environment(FakeRealSense([old_camera(host)]))
    code, result = run(["--device", DEVICE, "--utility", "update_firmware"], environment)
    assert code == 0 and result["ok"] is True
    assert host.commands == [(["/usr/bin/rs-fw-update", "-s", "218622270111", "-f", str(image)],
                              diagnostics.FIRMWARE_UPDATE_TIMEOUT_S)]


def test_a_failed_flash_is_an_error_not_a_refusal(host):
    host.add_firmware_image(IMAGE_NAME)
    host.command_result = (1, "flash failed")
    code, result = run(["--device", DEVICE, "--utility", "update_firmware"],
                       host.environment(FakeRealSense([old_camera(host)])))
    assert code not in (0, 2) and result["ok"] is False and result["values"]["code"] == "ActionFailed"


@pytest.mark.parametrize("utility", ["check_comms", "open_console", "identify", "set_config"])
def test_anything_but_the_three_utilities_is_refused(host, utility):
    environment = host.environment(FakeRealSense([realsense(CAMERA_A, host.plug(CAMERA_A))]))
    code, result = run(["--device", DEVICE, "--utility", utility, "--dry-run"], environment)
    assert code == 2 and result["ok"] is False and result["values"]["code"] == "UnknownUtility"


def test_an_unplugged_device_is_refused(host):
    environment = host.environment(FakeRealSense([]))
    code, result = run(["--device", DEVICE, "--utility", "reboot", "--dry-run"], environment)
    assert code == 2 and result["values"]["code"] == "DeviceNotFound"


def test_the_module_imports_and_answers_help_with_no_device():
    # WHY -I: RobotDx runs it isolated in the driver's env (robot-drivers check imports it the same way).
    completed = subprocess.run([sys.executable, "-I", "-m", "driver_realsense.ownerless", "--help"],
                               capture_output=True, text=True, timeout=60, check=False)
    assert completed.returncode == 0, completed.stderr
    assert "--utility" in completed.stdout and "--dry-run" in completed.stdout


def test_robot_driver_toml_declares_the_contract_and_the_owner_free_utilities():
    driver = tomllib.loads((ROOT / "robot-driver.toml").read_text())["driver"][0]
    assert driver["match"] and {match.get("contract") for match in driver["match"]} == {"camera/rgbd"}
    utilities = {utility["name"]: utility for utility in driver.get("utility", [])}
    # WHY reboot is not declared (robot_drivers 81fab61, PEP 0016): "reboot" is now a standard contract utility, and the
    # registry refuses a standard name in robot-driver.toml; driver_realsense.ownerless still runs it from the CLI
    assert set(utilities) == set(UTILITIES) - {"reboot"}
    for name, utility in utilities.items():
        assert utility["side_effect"] == UTILITIES[name]
        assert (utility["needs_owner"], utility["exclusive"]) == (False, True)
        assert utility["module"] == "driver_realsense.ownerless"
        assert name in ownerless.UTILITIES
