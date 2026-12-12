"""A RealSense never waits on the rack's CAN bus lock: its only lock is its own, one per camera.

Found 2026-12-12 by io-monitor's stream-latency lane (reports/stream-latency-2026-12-11.html): the D405's plug-in owner
showed no frames whenever the fdcanusb deployment ran, on both like_keras backends. driver_moteus' owner
(``driver_moteus_owner.launch.hold_rack_locks``) holds ``~/.cache/rack-commissioning/bus.lock`` and
``bus.<adapter serial>.lock`` EXCLUSIVE for its whole life (a real interlock: no second opener of that tty), and this
driver took the same ``bus.lock`` for every SDK read and refused a stream switch with ``BusLockHeld``. A camera on USB
shares nothing with a CAN bus. Zach's goal: plug devices in and see every one of them live at once.

What stays: reads of one camera share its lock, a write / stream start / snapshot takes it exclusive, so an ``act`` on a
camera still never runs beside another process's act on the SAME camera; the other cameras are untouched.

Frozen before the fix (red first).
"""

from __future__ import annotations

import contextlib
import fcntl
import io
import json
from dataclasses import fields

import numpy as np
from _fake_rs import FakeRs, d435
from robot_msgs.sensor import CameraConfig, RgbdFrame
from test_diagnostics_plugin import CAMERA_A, CAMERA_B, check, host  # noqa: F401 - host is a fixture
from test_live_stream_switch import FakeStream

from driver_realsense import diagnostics

FDCANUSB_SERIAL = "272813EF"  # the rack's fdcanusb: the deployment that starved the D405
D435 = {"product_id": "0b07", "product": "Intel(R) RealSense(TM) Depth Camera 435 "}
SIDE = {**CAMERA_A, "realsense_serial": "044322072026", "usb_serial": "044322072026B"}
OVERHEAD = {**CAMERA_B, "realsense_serial": "042222070792", "usb_serial": "042222070792B"}


@contextlib.contextmanager
def fdcanusb_owner_running(host):
    """What driver_moteus_owner.launch.hold_rack_locks holds while the fdcanusb deployment runs: the rack bus lock and
    the adapter's own lock beside it, EXCLUSIVE, for the owner's whole life."""

    handles = []
    try:
        for path in (host.lock_path, host.lock_path.parent / f"bus.{FDCANUSB_SERIAL}.lock"):
            handle = open(path, "a")  # noqa: SIM115
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            handles.append(handle)
        yield
    finally:
        for handle in handles:
            handle.close()


def pilot_cell(host):
    sdk = FakeRs()
    side = d435(sdk, SIDE["realsense_serial"], host.plug(SIDE, **D435))
    overhead = d435(sdk, OVERHEAD["realsense_serial"], host.plug(OVERHEAD, **D435))
    sdk.devices = [side, overhead]
    return sdk, side, overhead


def act(host, sdk, camera, *argv):
    out = io.StringIO()
    code = diagnostics.main(["act", "--device", camera["usb_serial"], *argv],
                            env=host.environment(sdk, record_version="0.2"), stream=out)
    return code, [json.loads(line) for line in out.getvalue().splitlines()]


def set_gain(host, sdk, camera, value):
    return act(host, sdk, camera, "--action", "set_config", "--key", "color.gain", "--value", str(value),
               "--confirm", camera["realsense_serial"])


# ----- the bug: the fdcanusb owner's rack locks starve the camera ---------------------------------------------------------
def test_the_d405_owner_streams_frames_while_the_fdcanusb_owner_holds_the_rack_locks(host, monkeypatch):
    import driver_realsense.idle as idle
    from test_component import one_d405

    monkeypatch.setattr(idle, "open_stream", lambda rs, sdk_serial, *, depth, **_: FakeStream(depth))
    sdk, env = one_d405(host)
    with fdcanusb_owner_running(host):
        part = idle.from_device(CAMERA_A["usb_serial"], env=env)
        part.read()  # identity: the SDK serial a stream is opened by
        assert part.identity.get("serial_number") == CAMERA_A["realsense_serial"], part.identity
        back = part.configure(CameraConfig(color_enabled=True, depth_enabled=True))
        assert back.color_enabled is True and back.depth_enabled is True
        frames = [part.read() for _ in range(3)]
        part.close()
    assert all(isinstance(frame, RgbdFrame) for frame in frames), frames
    assert all(frame.color.data.size > 0 and np.asarray(frame.depth.data).size > 0 for frame in frames)


def test_diagnose_reads_every_camera_while_the_fdcanusb_owner_holds_the_rack_locks(host):
    sdk, _, _ = pilot_cell(host)
    with fdcanusb_owner_running(host):
        records = diagnostics.diagnose(env=host.environment(sdk, record_version="0.2"))
    for port in ("6-1", "6-2"):
        identity = check(records, "identity", port=port)
        assert identity["level"] == "ok" and identity.get("code", "") == "", identity


def test_a_camera_write_runs_while_the_fdcanusb_owner_holds_the_rack_locks(host):
    sdk, side, _ = pilot_cell(host)
    with fdcanusb_owner_running(host):
        code, records = set_gain(host, sdk, SIDE, 40)
    assert code == 0, records
    assert side.color.writes, "the gain was not written"


def test_no_camera_lock_lives_in_the_rack_s_bus_lock_directory():
    """The boundary itself: nothing this driver locks by default is the rack's (CAN) lock or beside it."""

    env = diagnostics.Environment()
    for field in fields(env):
        value = getattr(env, field.name)
        assert "rack-commissioning" not in str(value), f"Environment.{field.name} = {value}"


def test_describe_gates_a_camera_on_the_camera_alone(host):
    description = diagnostics.describe()
    assert "bus_lock_free" not in json.dumps(description), "a camera's actions and config writes gate on the rack lock"


# ----- what stays: one camera's own lock, per camera ----------------------------------------------------------------------
def test_an_exclusive_hold_on_one_camera_refuses_only_that_camera(host):
    sdk, side, overhead = pilot_cell(host)
    env = host.environment(sdk, record_version="0.2")
    side_lock = diagnostics.camera_lock_path(env.lock_dir, SIDE["usb_serial"])
    side_lock.parent.mkdir(parents=True, exist_ok=True)
    with open(side_lock, "a") as other_act:
        fcntl.flock(other_act, fcntl.LOCK_EX | fcntl.LOCK_NB)  # another process's act on the side camera
        refused_code, refused = set_gain(host, sdk, SIDE, 40)
        code, records = set_gain(host, sdk, OVERHEAD, 41)
        diagnosed = diagnostics.diagnose(env=env)
    assert refused_code == 3 and refused[0]["args"]["reason"] == "CameraLockHeld", refused
    assert side.color.writes == []
    assert code == 0 and overhead.color.writes, records
    assert check(diagnosed, "identity", port="6-1")["code"] == "CameraLockHeld"
    assert check(diagnosed, "identity", port="6-2")["level"] == "ok"


def test_two_readers_of_one_camera_share_its_lock(host):
    sdk, _, _ = pilot_cell(host)
    env = host.environment(sdk, record_version="0.2")
    side_lock = diagnostics.camera_lock_path(env.lock_dir, SIDE["usb_serial"])
    side_lock.parent.mkdir(parents=True, exist_ok=True)
    with open(side_lock, "a") as other_reader:
        fcntl.flock(other_reader, fcntl.LOCK_SH | fcntl.LOCK_NB)
        records = diagnostics.diagnose(env=env)
        write_code, _ = set_gain(host, sdk, SIDE, 40)  # a write still waits for the reader to finish
    assert check(records, "identity", port="6-1")["level"] == "ok"
    assert write_code == 3
