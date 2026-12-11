"""A plugged RealSense as robot_drivers' launcher opens it: ``part = "driver_realsense:from_device"`` in robot-driver.toml,
``robot_drivers.component(from_device(device))``, one like_keras component served on its attach socket (robot_drivers
PEP 0006; no owner package: Zach, 2026-12-11, relayed: "why would we need a separate owner for these different things?").

Read-only and idle: no stream, no option write. Runs on the fake sysfs / proc of ``test_diagnostics_plugin`` and
``_fake_rs`` (whose pipeline refuses). Where robot_drivers is not installed (this repo's dev env), the component is
robot_components' ``RgbdCameraComponent``, the class ``robot_drivers.component.COMPONENT_CLASS["camera/rgbd"]`` names.
"""

from __future__ import annotations

import ast
import shutil
import tempfile
import time
from pathlib import Path

import pytest
from _fake_rs import FakeRs, d405
from test_diagnostics_plugin import CAMERA_A, RECORDER, host  # noqa: F401 - host is a fixture

import driver_realsense
from driver_realsense.idle import IdleRealSenseCamera, from_device

ROOT = Path(__file__).resolve().parents[1]
KEY = "usb:8086:0b5b:219323070276"


def one_d405(host):
    sdk = FakeRs()
    port = host.plug(CAMERA_A)
    sdk.devices = [d405(sdk, CAMERA_A["realsense_serial"], port)]
    return sdk, host.environment(sdk)


def wrap(part, **options):
    """What the launcher builds: robot_drivers.component(part, camera/rgbd) when robot_drivers is here, else the same class."""

    try:
        from robot_drivers import CONTRACTS
        from robot_drivers.component import component
    except ImportError:
        from robot_components import RgbdCameraComponent

        return RgbdCameraComponent(driver=part, **options)
    return component(part, CONTRACTS["camera/rgbd"], **options)


# ----- the boundary: the driver never imports the framework ---------------------------------------
def test_no_driver_realsense_module_imports_like_keras_or_robot_components():
    offenders = []
    for path in sorted((ROOT / "src" / "driver_realsense").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else (
                [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            offenders += [f"{path.name}: {name}" for name in names
                          if name.split(".")[0] in ("like_keras", "robot_components")]
    assert offenders == [], f"driver_realsense must not import the framework (docs/peps/0004): {offenders}"


# ----- from_device: what robot-driver.toml's `part` names -----------------------------------------
@pytest.mark.parametrize("device", ["usb", KEY, f"{KEY}@6-1", CAMERA_A["usb_serial"]])
def test_from_device_takes_a_device_address_a_key_or_a_serial_and_opens_nothing(host, device):
    from robot_msgs.control import Usb

    sdk, env = one_d405(host)
    if device == "usb":
        device = Usb(vendor_id=0x8086, product_id=0x0B5B, serial=CAMERA_A["usb_serial"], port_path="6-1")
    part = from_device(device, env=env)
    assert isinstance(part, IdleRealSenseCamera) and part.name == "RealSense D405 219323070276"
    assert sdk.loads == 0 and sdk.contexts == 0
    assert driver_realsense.from_device is from_device  # "driver_realsense:from_device" resolves


def test_from_device_refuses_a_camera_that_is_not_plugged_in(host):
    sdk, env = one_d405(host)
    with pytest.raises(LookupError, match="not scanned: no RealSense with USB serial 000000000000"):
        from_device("000000000000", env=env)
    with pytest.raises(ValueError, match="names no USB serial"):
        from_device("usb:8086:0b5b@6-1", env=env)


def test_robot_driver_toml_names_from_device_on_every_match():
    import tomllib

    declared = tomllib.loads((ROOT / "robot-driver.toml").read_text())
    matches = declared["driver"][0]["match"]
    assert {match.get("part") for match in matches} == {"driver_realsense:from_device"}


# ----- the component: the three standard ports, read-only and idle --------------------------------
def test_the_stock_component_publishes_an_idle_state_the_config_and_ok_diagnostics(host):
    # WHY no dx override: robot_diagnostics 8aa97cb judges frame rate only while streaming (meta["stream"] == "idle" is ok);
    # the launcher serves the stock spec so a streaming-but-slow camera still warns
    sdk, env = one_d405(host)
    component = wrap(from_device(CAMERA_A["usb_serial"], env=env))
    component.activate()
    out = component.update()
    for _ in range(3):
        time.sleep(0.05)
        out = component.update()
    state = component.state.current_state
    assert state.data.shape == (0, 0, 3) and state.header.meta["stream"] == "idle"
    assert state.header.meta["serial_number"] == CAMERA_A["realsense_serial"]
    config = component.state.current_config
    assert config.gain == 16.0 and config.frame_rate is None
    record = component.diagnose_now(component.dx_clock())
    assert record is None or record.level == "ok", record
    assert sdk.pipelines == 0
    assert all(sensor.writes == [] for sensor in sdk.devices[0].query_sensors())


def test_a_held_camera_wraps_and_says_so_without_touching_it(host):
    sdk, env = one_d405(host)
    host.process(4187, RECORDER, holds=("video0",))
    component = wrap(from_device(CAMERA_A["usb_serial"], env=env))
    component.activate()
    component.update()
    assert component.state.current_state.header.meta["stream"] == "idle"  # still enumerated: present
    assert component.state.current_config is None  # its options are not read while another process holds it
    assert sdk.loads == 0


# ----- served as the launcher serves it: one component, attach socket -----------------------------
@pytest.fixture
def served(host):
    """The component in a one-component like_keras deployment exposing its three ports (the launcher's generic path);
    yields (address, sdk). WHY a short temp runtime dir: an AF_UNIX path is at most 107 bytes."""

    import os

    import like_keras as lk

    run = Path(tempfile.mkdtemp(prefix="rsc-"))
    old = os.environ.get("XDG_RUNTIME_DIR")
    os.environ["XDG_RUNTIME_DIR"] = str(run)
    sdk, env = one_d405(host)
    component = wrap(from_device(CAMERA_A["usb_serial"], env=env))
    system = lk.System("realsense_219323070276")
    system.add(component, "self")
    system.expose(**{f"self__{port}": getattr(component.o, port)
                     for port in ("current_state", "current_config", "diagnostics")})
    deployment = lk.Deployment(system)
    deployment.place(system, hz=2.0)
    deployment.start()
    try:
        yield deployment.describe()["attach"]["socket"], sdk
    finally:
        deployment.stop()
        if old is None:
            os.environ.pop("XDG_RUNTIME_DIR", None)
        else:
            os.environ["XDG_RUNTIME_DIR"] = old
        shutil.rmtree(run, ignore_errors=True)


def read_ports(address: str, names: list[str], wait_s: float = 5.0) -> dict:
    """What a client (RobotDx) gets on ``names`` at ``address``, the freshest value within ``wait_s``."""

    from like_keras import ports

    client = ports.PortClient(address, "test client", timeout_s=2.0)
    try:
        resolved = {client.port(name, "out"): name for name in names}
        client.subscribe(sorted(resolved))
        got, deadline = {}, time.monotonic() + wait_s
        while time.monotonic() < deadline:
            client.pump(0.05, early=True)
            while client.news:
                _, name, value = client.news.popleft()
                if name in resolved:
                    got[resolved[name]] = value
            if len(got) == len(names) and got.get("self__diagnostics") is not None \
                    and got["self__diagnostics"].level == "ok":
                break
        return got
    finally:
        client.close()


def test_a_client_reads_the_config_and_ok_diagnostics_over_like_keras(served):
    address, sdk = served
    got = read_ports(address, ["self__current_config", "self__diagnostics"])
    assert got["self__current_config"].gain == 16.0
    assert got["self__diagnostics"].level == "ok", got["self__diagnostics"]
    assert got["self__diagnostics"].mode == "operational"
    assert sdk.pipelines == 0


def test_the_idle_frame_reaches_a_client(served):
    # like_keras A76 (ff10b20) + robot_msgs 16db5a1: Image.data travels with its dtype and shape, a 0 x 0 one too
    address, _ = served
    state = read_ports(address, ["self__current_state"])["self__current_state"]
    assert state.header.meta["stream"] == "idle" and state.data.shape == (0, 0, 3)


# ----- identify: the viewer's one ask for pixels ---------------------------------------------------
def _fake_snapshot(calls):
    import numpy as np

    from driver_realsense.records import RgbdFrame as DriverRgbdFrame

    def snapshot(rs, sdk_serial, **_):
        calls.append(sdk_serial)
        depth = np.full((4, 6), 0.5, np.float32)
        depth[0, 0] = 0.0
        return DriverRgbdFrame(rgb=np.full((4, 6, 3), 100, np.uint8), depth_m=depth, timestamp_s=123.0, frame_number=7)
    return snapshot


def test_identify_takes_one_snapshot_by_the_sdk_serial_and_every_later_read_carries_it(host, monkeypatch):
    import driver_realsense.idle as idle

    calls = []
    monkeypatch.setattr(idle, "snapshot", _fake_snapshot(calls))
    sdk, env = one_d405(host)
    part = from_device(CAMERA_A["usb_serial"], env=env)
    assert part.read().color.data.shape == (0, 0, 3)  # idle until asked
    result = part.run("identify")
    assert result.ok, result
    assert calls == [CAMERA_A["realsense_serial"]]
    assert result.values["width"] == 6 and result.values["height"] == 4 and result.values["median_depth_m"] == 0.5
    frame = part.read()
    assert frame.color.data.shape == (4, 6, 3) and frame.depth.data.shape == (4, 6)
    assert frame.header.meta["stream"] == "idle" and frame.header.meta["snapshot_stamp"] == "123.0"
    assert all(sensor.writes == [] for sensor in sdk.devices[0].query_sensors())  # still nothing written


def test_identify_refuses_a_held_camera_without_streaming(host, monkeypatch):
    import driver_realsense.idle as idle

    calls = []
    monkeypatch.setattr(idle, "snapshot", _fake_snapshot(calls))
    sdk, env = one_d405(host)
    part = from_device(CAMERA_A["usb_serial"], env=env)
    host.process(4187, RECORDER, holds=("video0",))
    result = part.run("identify")
    assert not result.ok and "CameraUnavailable" in result.message
    assert calls == [] and sdk.pipelines == 0 and part.snapshot is None


def test_reset_is_still_not_offered():
    assert [utility.name for utility in IdleRealSenseCamera.UTILITIES] == ["check_comms", "identify"]
