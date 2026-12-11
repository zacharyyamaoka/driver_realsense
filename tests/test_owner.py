"""``driver_realsense_owner``: one plugged RealSense served as ONE like_keras deployment, read-only and idle, attachable
at ``$XDG_RUNTIME_DIR/like_keras/<device key>.sock`` (robot_drivers PEP 0006), refusing a second owner or a held camera.

Runs on the fake sysfs / proc of ``test_diagnostics_plugin`` and ``_fake_rs`` (whose pipeline refuses): no camera is
opened. The client side reads the owner exactly as RobotDx does: ``like_keras.ports.PortClient`` on the attach socket,
the exposed names from the deployment's own sheet.
"""

from __future__ import annotations

import ast
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("like_keras", reason="like_keras is in the dev group (uv sync installs it)")
pytest.importorskip("robot_components", reason="robot_components is in the dev group")

from _fake_rs import FakeRs, d405
from test_diagnostics_plugin import CAMERA_A, RECORDER, host

import driver_realsense_owner as owner

ROOT = Path(__file__).resolve().parents[1]
KEY = "usb:8086:0b5b:219323070276"


@pytest.fixture
def run():
    """A short XDG_RUNTIME_DIR: an AF_UNIX path is at most 107 bytes, and pytest's tmp_path plus the key overruns it."""

    path = Path(tempfile.mkdtemp(prefix="rso-"))
    yield path
    shutil.rmtree(path, ignore_errors=True)


def one_d405(host):
    sdk = FakeRs()
    port = host.plug(CAMERA_A)
    sdk.devices = [d405(sdk, CAMERA_A["realsense_serial"], port)]
    return sdk, host.environment(sdk)


def read_ports(address: str, names: list[str], wait_s: float = 5.0) -> dict:
    """What a client (RobotDx) gets on ``names`` at ``address`` within ``wait_s``."""

    from like_keras import ports

    client = ports.PortClient(address, "test client", timeout_s=2.0)
    try:
        resolved = {client.port(name, "out"): name for name in names}
        client.subscribe(sorted(resolved))
        got, deadline = {}, time.monotonic() + wait_s
        while time.monotonic() < deadline and len(got) < len(names):
            client.pump(0.05, early=True)
            while client.news:
                _, name, value = client.news.popleft()
                if name in resolved:
                    got[resolved[name]] = value
        return got
    finally:
        client.close()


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


# ----- the system: one row, the camera ------------------------------------------------------------
def test_the_system_is_one_self_component_exposing_the_three_standard_ports(host):
    sdk, env = one_d405(host)
    system = owner.camera_system(CAMERA_A["usb_serial"], env=env)
    deployment = owner.camera_deployment(CAMERA_A["usb_serial"], env=env)
    sheet = deployment.describe()
    (component,) = sheet["components"]
    assert component == "realsense_219323070276.self"
    assert sheet["components"][component]["impl"].endswith("RgbdCameraComponent")
    assert set(sheet["exposed"]) == {f"self__{port}" for port in owner.PORTS}
    assert sheet["exposed"]["self__diagnostics"] == f"{component}.diagnostics"
    assert system.__dict__["layout"].children[0].hardware_id == KEY
    assert sdk.pipelines == 0


def test_an_absent_camera_has_no_system(host):
    sdk, env = one_d405(host)
    with pytest.raises(owner.CameraRefused, match="no RealSense with USB serial 000000000000"):
        owner.camera_system("000000000000", env=env)


def test_the_device_key_has_no_port_and_the_alias_is_robotdxs_current_spelling(host):
    sdk, env = one_d405(host)
    assert owner.device_key(CAMERA_A["usb_serial"], env=env) == (KEY, f"{KEY}@6-1")


# ----- the owner process --------------------------------------------------------------------------
def serve_in_thread(host, env, runtime_dir, serial=CAMERA_A["usb_serial"]):
    stop, said, codes = threading.Event(), [], []
    thread = threading.Thread(target=lambda: codes.append(owner.serve(serial, runtime_dir=str(runtime_dir), stop=stop,
                                                                      ready=said.append, env=env)), daemon=True)
    thread.start()
    deadline = time.monotonic() + 10.0
    while not said and thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.02)
    return stop, said, codes, thread


def test_serve_links_the_device_key_serves_state_config_and_ok_diagnostics_and_stops_cleanly(host, run):
    sdk, env = one_d405(host)
    runtime = run
    stop, said, codes, thread = serve_in_thread(host, env, runtime)
    try:
        assert said == [f"ready {KEY}"]
        link, alias = runtime / "like_keras" / f"{KEY}.sock", runtime / "like_keras" / f"{KEY}@6-1.sock"
        assert link.is_symlink() and alias.is_symlink() and os.readlink(link) == os.readlink(alias)
        # WHY not current_state here: see test_the_idle_frame_reaches_a_client (a like_keras wire bug)
        got = read_ports(f"unix:{link}", ["self__current_config", "self__diagnostics"])
        config, diagnostics = got["self__current_config"], got["self__diagnostics"]
        assert config.gain == 16.0 and config.frame_rate is None
        assert diagnostics.level == "ok", diagnostics
        assert diagnostics.mode == "operational"
        # a second owner (the same camera, a second plug event) is refused, having opened nothing
        loads = sdk.loads
        assert owner.serve(CAMERA_A["usb_serial"], runtime_dir=str(runtime), stop=threading.Event(), env=env,
                           ready=said.append) == 2
        assert sdk.loads == loads
    finally:
        stop.set()
        thread.join(10.0)
    assert codes == [0]
    assert not (runtime / "like_keras" / f"{KEY}.sock").exists()
    assert not (runtime / "like_keras" / f"{KEY}@6-1.sock").is_symlink()
    assert sdk.pipelines == 0
    assert all(sensor.writes == [] for sensor in sdk.devices[0].query_sensors())


@pytest.mark.xfail(strict=True, reason="like_keras 7f7c62a (and main 21eb8a8) sends an ndarray field as flat float64, so "
                   "a robot_msgs Image fails to decode at the client (rgb8 needs uint8); like_keras A76 (shaped_arrays) is "
                   "the fix in flight. Strict: when it lands this XPASSes, so drop the mark and bump the like-keras pin.")
def test_the_idle_frame_reaches_a_client(host, run):
    sdk, env = one_d405(host)
    stop, said, codes, thread = serve_in_thread(host, env, run)
    try:
        state = read_ports(f"unix:{run / 'like_keras' / f'{KEY}.sock'}", ["self__current_state"])["self__current_state"]
        assert state.header.meta["stream"] == "idle" and state.data.shape == (0, 0, 3)  # the colour Image, no pixels
        assert state.header.meta["serial_number"] == CAMERA_A["realsense_serial"]
    finally:
        stop.set()
        thread.join(10.0)


def test_serve_refuses_a_held_camera_with_exit_2_and_links_nothing(host, tmp_path, capsys):
    sdk, env = one_d405(host)
    host.process(4187, RECORDER, holds=("video0",))
    assert owner.serve(CAMERA_A["usb_serial"], runtime_dir=str(tmp_path), stop=threading.Event(), env=env) == 2
    assert "held by pid 4187" in capsys.readouterr().err
    assert not (tmp_path / "like_keras").exists() or not any((tmp_path / "like_keras").iterdir())
    assert sdk.loads == 0


def test_serve_refuses_an_absent_camera_with_exit_2(host, tmp_path, capsys):
    sdk, env = one_d405(host)
    assert owner.serve("000000000000", runtime_dir=str(tmp_path), stop=threading.Event(), env=env) == 2
    assert "no RealSense with USB serial 000000000000" in capsys.readouterr().err


def test_a_dead_owners_link_is_replaced(host, run):
    tmp_path = run
    sdk, env = one_d405(host)
    directory = tmp_path / "like_keras"
    directory.mkdir()
    (directory / f"{KEY}.sock").symlink_to(directory / "gone.sock")  # a crashed owner left it
    stop, said, codes, thread = serve_in_thread(host, env, tmp_path)
    try:
        assert said == [f"ready {KEY}"]
        assert read_ports(f"unix:{directory / f'{KEY}.sock'}", ["self__diagnostics"])
    finally:
        stop.set()
        thread.join(10.0)
    assert codes == [0]


def test_unplugging_turns_the_diagnostics_to_error_while_the_owner_keeps_serving(host, run):
    tmp_path = run
    sdk, env = one_d405(host)
    stop, said, codes, thread = serve_in_thread(host, env, tmp_path)
    try:
        (host.sys_root / "bus" / "usb" / "devices" / CAMERA_A["port"]).unlink()
        address = f"unix:{tmp_path / 'like_keras' / f'{KEY}.sock'}"
        deadline, level = time.monotonic() + 8.0, None
        while time.monotonic() < deadline and level != "error":
            level = read_ports(address, ["self__diagnostics"], wait_s=1.5).get("self__diagnostics").level
        assert level == "error"
    finally:
        stop.set()
        thread.join(10.0)


# ----- the CLI: a real process, a real signal -----------------------------------------------------
CHILD = textwrap.dedent("""
    import sys
    sys.path.insert(0, {tests!r})
    from pathlib import Path
    from _fake_rs import FakeRs, d405
    from test_diagnostics_plugin import CAMERA_A, FakeHost
    import driver_realsense_owner as owner
    host = FakeHost(Path({root!r}))
    sdk = FakeRs()
    sdk.devices = [d405(sdk, CAMERA_A["realsense_serial"], host.plug(CAMERA_A))]
    env = host.environment(sdk)
    owner.Environment = lambda: env
    raise SystemExit(owner.main([CAMERA_A["usb_serial"]]))
""")


@pytest.mark.parametrize("signal_number", [signal.SIGTERM, signal.SIGINT])
def test_the_cli_stops_cleanly_on_a_signal_and_removes_its_links(tmp_path, run, signal_number):
    root, runtime = tmp_path / "host", run
    root.mkdir()
    script = CHILD.format(tests=str(ROOT / "tests"), root=str(root))
    process = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, env={**os.environ, "XDG_RUNTIME_DIR": str(runtime)})
    try:
        line = process.stdout.readline()
        assert line.strip() == f"ready {KEY}", process.stderr.read() if not line else line
        assert (runtime / "like_keras" / f"{KEY}.sock").is_symlink()
        process.send_signal(signal_number)
        assert process.wait(15.0) == 0, process.stderr.read()
    finally:
        if process.poll() is None:
            process.kill()
    assert not (runtime / "like_keras" / f"{KEY}.sock").is_symlink()
    assert not (runtime / "like_keras" / f"{KEY}@6-1.sock").is_symlink()


def test_the_cli_refuses_a_camera_that_is_not_plugged_in_with_exit_2(tmp_path):
    done = subprocess.run([sys.executable, "-m", "driver_realsense_owner", "NOT-A-SERIAL-0"], check=False,
                          capture_output=True,
                          text=True, timeout=60, env={**os.environ, "XDG_RUNTIME_DIR": str(tmp_path)})
    assert done.returncode == 2 and done.stdout == ""
    assert "no RealSense with USB serial NOT-A-SERIAL-0" in done.stderr
