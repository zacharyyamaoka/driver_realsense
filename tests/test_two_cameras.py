"""Two D435s on one host (Milestone 1 "Connected", the pilot cell's overhead + side cameras), on the fake SDK and fake sysfs.

Two gaps found while landing io-diagnostics' RealSense Config tab end to end (io-diagnostics afabe09,
tests/test_realsense_config_cell.py):

1. **The rack bus lock.** A read-only diagnose takes it SHARED, so the two cameras' diagnoses (polled on the same period, each
   its own process) never refuse each other with ``BusLockHeld``; a write (``act``) still takes it EXCLUSIVE, and an
   experiment's exclusive lock still wins over every read.
2. **camera_free is per camera.** While the overhead camera streams, the side camera is read and configured; only the camera
   another process holds (or every camera, while realsense-viewer runs) is refused.
"""

from __future__ import annotations

import fcntl
import io
import json

import pytest
from _fake_rs import FakeRs, d435
from test_diagnostics_plugin import (  # noqa: F401 - host and contract are fixtures
    CAMERA_A,
    CAMERA_B,
    RECORDER,
    assert_contract,
    check,
    contract,
    host,
)

from driver_realsense import diagnostics

D435 = {"product_id": "0b07", "product": "Intel(R) RealSense(TM) Depth Camera 435 "}
SIDE = {**CAMERA_A, "realsense_serial": "044322072026", "usb_serial": "044322072026B"}  # 6-1, video0-5
OVERHEAD = {**CAMERA_B, "realsense_serial": "042222070792", "usb_serial": "042222070792B"}  # 6-2, video6-11


def pilot_cell(host):
    """The pilot cell's two D435s: (sdk, side, overhead)."""

    sdk = FakeRs()
    side = d435(sdk, SIDE["realsense_serial"], host.plug(SIDE, **D435))
    overhead = d435(sdk, OVERHEAD["realsense_serial"], host.plug(OVERHEAD, **D435))
    sdk.devices = [side, overhead]
    return sdk, side, overhead


def v02(host, sdk):
    return host.environment(sdk, record_version="0.2")


def act(host, sdk, device, *argv):
    out = io.StringIO()
    code = diagnostics.main(["act", "--device", device, *argv], env=v02(host, sdk), stream=out)
    return code, [json.loads(line) for line in out.getvalue().splitlines()]


def set_gain(host, sdk, camera, value):
    return act(host, sdk, camera["usb_serial"], "--action", "set_config", "--key", "color.gain", "--value", str(value),
               "--confirm", camera["realsense_serial"])


def config_paths(records):
    return {record["path"] for record in records if record["record"] == "config"}


# ----- gap 1: the rack bus lock -------------------------------------------------------------------------------------------
def test_a_diagnose_reads_the_sdk_while_the_other_camera_s_diagnose_holds_the_lock_shared(host, contract):
    sdk, _, _ = pilot_cell(host)
    with open(host.lock_path, "a") as other_camera:
        fcntl.flock(other_camera, fcntl.LOCK_SH | fcntl.LOCK_NB)
        records = diagnostics.diagnose(SIDE["usb_serial"], env=v02(host, sdk))
    assert_contract(contract, records)
    identity = check(records, "identity", port="6-1")
    assert identity["level"] == "ok" and identity.get("code", "") != "BusLockHeld", identity
    assert sdk.contexts >= 1


def test_diagnose_holds_the_lock_shared_during_its_query(host, monkeypatch):
    """While the SDK is asked, another reader can take the lock SHARED and a writer cannot take it EXCLUSIVE."""

    sdk, _, _ = pilot_cell(host)
    seen = []
    context = sdk.context

    def watched_context():
        with open(host.lock_path, "a") as probe:
            fcntl.flock(probe, fcntl.LOCK_SH | fcntl.LOCK_NB)  # raises if diagnose held it exclusive
            fcntl.flock(probe, fcntl.LOCK_UN)
            try:
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                seen.append("unlocked")
                fcntl.flock(probe, fcntl.LOCK_UN)
            except BlockingIOError:
                seen.append("held shared")
        return context()

    monkeypatch.setattr(sdk, "context", watched_context)
    diagnostics.diagnose(env=v02(host, sdk))
    assert seen and set(seen) == {"held shared"}, seen


def test_a_write_still_takes_the_lock_exclusive_so_a_reader_refuses_it(host):
    sdk, side, _ = pilot_cell(host)
    with open(host.lock_path, "a") as reader:
        fcntl.flock(reader, fcntl.LOCK_SH | fcntl.LOCK_NB)
        code, records = set_gain(host, sdk, SIDE, 40)
    assert code == 3 and records[0]["args"]["reason"] == "BusLockHeld"
    assert side.color.writes == []


def test_an_experiment_s_exclusive_lock_still_wins_over_a_diagnose(host):
    sdk, _, _ = pilot_cell(host)
    with open(host.lock_path, "a") as experiment:
        fcntl.flock(experiment, fcntl.LOCK_EX | fcntl.LOCK_NB)
        records = diagnostics.diagnose(env=v02(host, sdk))
    assert sdk.contexts == 0
    for port in ("6-1", "6-2"):
        assert check(records, "identity", port=port)["code"] == "BusLockHeld"


# ----- gap 2: camera_free is per camera -----------------------------------------------------------------------------------
def test_the_side_camera_is_read_while_the_overhead_streams(host, contract):
    sdk, _, _ = pilot_cell(host)
    host.process(4100, RECORDER, holds=("video6",))  # the overhead streams
    records = diagnostics.diagnose(env=v02(host, sdk))
    assert_contract(contract, records)
    side = check(records, "identity", port="6-1")
    assert side["level"] == "ok" and side.get("code", "") == "", side
    held = check(records, "identity", port="6-2")
    assert held["code"] == "BusyHeldBy" and "pid 4100" in held["message"]
    paths = config_paths(records)
    assert paths and all("/usb-6-1/" in path for path in paths), paths  # the held camera's options are never read
    assert sdk.pipelines == 0


def test_the_side_camera_is_configured_while_the_overhead_streams(host):
    sdk, side, overhead = pilot_cell(host)
    host.process(4100, RECORDER, holds=("video6",))
    code, records = set_gain(host, sdk, SIDE, 40)
    assert code == 0, records
    assert side.color.writes == [("gain", 40.0)] and overhead.color.writes == []
    assert [r["code"] for r in records if r["record"] == "event"] == ["ConfigSet"]


def test_the_streaming_camera_itself_is_still_refused(host):
    sdk, side, overhead = pilot_cell(host)
    host.process(4100, RECORDER, holds=("video6",))
    code, records = set_gain(host, sdk, OVERHEAD, 40)
    assert code == 3 and records[0]["args"]["reason"] == "BusyHeldBy" and "6-2: pid 4100" in records[0]["message"]
    assert overhead.color.writes == [] and sdk.loads == 0


def test_a_dry_run_judges_camera_free_for_its_own_camera(host):
    sdk, _, _ = pilot_cell(host)
    host.process(4100, RECORDER, holds=("video6",))

    def camera_free(camera):
        code, (result,) = act(host, sdk, camera["usb_serial"], "--action", "reboot", "--dry-run")
        assert code == 0
        return next(item for item in result["preconditions"] if item["check"] == "camera_free")

    assert camera_free(SIDE)["state"] == "pass"
    held = camera_free(OVERHEAD)
    assert held["state"] == "fail" and "4100" in held["detail"]


@pytest.mark.parametrize("held_node", ["video0", "bus/usb/006/002"])
def test_a_held_side_camera_does_not_stop_the_overhead(host, held_node):
    sdk, side, overhead = pilot_cell(host)
    host.process(4100, RECORDER, holds=(held_node,))
    code, _ = set_gain(host, sdk, OVERHEAD, 40)
    assert code == 0 and overhead.color.writes == [("gain", 40.0)] and side.color.writes == []


def test_realsense_viewer_still_holds_every_camera(host):
    sdk, side, _ = pilot_cell(host)
    host.process(6001, ("/usr/bin/realsense-viewer",), comm="realsense-viewe")
    code, records = set_gain(host, sdk, SIDE, 40)
    assert code == 3 and records[0]["args"]["reason"] == "BusyHeldBy" and "realsense-viewer" in records[0]["message"]
    assert side.color.writes == []
