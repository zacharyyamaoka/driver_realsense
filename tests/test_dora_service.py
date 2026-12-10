"""The dora wrapper on the twin, without dora (docs/drivers.md): the Service, its image topics, conf commands, and the
CLI talking to the real gateway over a real unix socket (the dora hop between node and gateway is a direct call)."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from driver_realsense import RealSenseCamera, RealSenseDigitalTwin, RealsenseConfig
from driver_realsense import cli
from driver_realsense.dora_node import Service, camera_from_env
from driver_realsense.gateway import Gateway
from driver_realsense.protocol import Command

MANUAL = RealsenseConfig().manual()


class FlatScene:
    """A robot_models Scene: uniform grey (128 in sRGB, read at the D435's default exposure) on a plane 1.25 m away."""

    def look(self, camera, camera_pose=None):
        from robot_models.sensors.camera_model import SceneView

        shape = (camera.height, camera.width)
        return SceneView(radiance=np.full((*shape, 3), (128 / 255) ** 2.2), depth_m=np.full(shape, 1.25))

    def default_camera(self, width, height, **others):
        from robot_models.sensors.camera_model import PinholeCameraModel

        return PinholeCameraModel(width, height, 600.0, 600.0, width / 2, height / 2, **others)


def service(tmp_path=None, model="D435"):
    camera = RealSenseDigitalTwin(FlatScene(), model=model)
    path = None if tmp_path is None else tmp_path / "overrides.json"
    return Service(camera, MANUAL, overrides_path=path, log=lambda _t: None)


def by_id(outputs):
    return {output_id: (payload, meta) for output_id, payload, meta in outputs}


def send(svc, op, **fields):
    (_id, text, _meta), = svc.handle(Command(op, "test", 1, **fields))
    return json.loads(text)


def test_tick_publishes_dora_hub_images_state_and_health():
    outputs = by_id(service().tick())
    rgb, rgb_meta = outputs["rgb"]
    depth, depth_meta = outputs["depth"]
    assert (rgb_meta["encoding"], rgb_meta["width"], rgb_meta["height"], rgb_meta["primitive"]) == (
        "rgb8", 640, 480, "image")
    assert rgb.dtype == np.uint8 and rgb.size == 640 * 480 * 3
    assert (depth_meta["encoding"], depth_meta["primitive"]) == ("mono16", "depth")
    assert depth.dtype == np.uint16 and depth.size == 640 * 480
    assert depth_meta["focal"] == [600.0, 600.0]
    valid = depth[depth > 0]
    assert abs(float(np.median(valid)) - 1250.0) < 60.0  # 1.25 m in millimetres, through the noise model
    state = json.loads(outputs["state"][0])
    health = json.loads(outputs["health"][0])
    assert state["model"] == "D435" and state["frame_number"] == 1 and state["conf_seq"] == 0
    assert (health["level"], health["code"]) == ("ok", "")


def test_real_one_without_a_device_fails_as_data():
    class Absent:
        serial, model = "none", None

        def start(self, config):
            raise RuntimeError("no RealSense device connected")

        description = None

    health = json.loads(by_id(Service(Absent(), log=lambda _t: None).tick())["health"][0])
    assert (health["level"], health["code"]) == ("error", "NoDevice")
    assert "no RealSense device" in health["message"]


def test_conf_set_get_and_refusals_come_back_as_replies():
    svc = service()
    accepted = send(svc, "conf_set", option="color.white_balance", value=3005.0)
    assert accepted["accepted"] and accepted["value"] == 3000.0
    assert send(svc, "conf_get", option="color.white_balance")["value"] == 3000.0
    refused = send(svc, "conf_set", option="color.gain", value=500.0)
    assert not refused["accepted"] and refused["reason"].startswith("OptionOutOfRangeError")
    read_only = send(svc, "conf_set", option="depth.asic_temperature", value=1.0)
    assert read_only["reason"].startswith("OptionReadOnlyError")
    state = json.loads(by_id(svc.tick())["state"][0])
    assert state["conf_seq"] == 1 and state["last_conf"]["held"] == 3000.0 and state["last_conf"]["by"] == "test"


def test_conf_options_lists_the_table():
    rows = send(service(), "conf_options")["data"]["rows"]
    assert rows["depth.laser_power"][:4] == [0.0, 360.0, 30.0, 150.0]
    assert rows["depth.laser_power"][5] is True  # verified


def test_a_restart_replays_accepted_overrides_and_never_resets(tmp_path):
    first = service(tmp_path)
    send(first, "conf_set", option="color.gain", value=40.0)
    resets = []
    second = service(tmp_path)
    second.camera.hardware_reset = lambda: resets.append(1)
    second.tick()
    assert second.camera.conf_get("color.gain") == 40.0
    assert resets == []


def test_camera_from_env_picks_the_twin_and_its_model():
    camera = camera_from_env({"REALSENSE_TWIN": "1", "REALSENSE_MODEL": "D405"})
    assert isinstance(camera, RealSenseDigitalTwin) and camera.model == "D405"


class Graph:
    """Service on the twin + the real Gateway on a socket, relayed in a thread every 100 ms."""

    def __init__(self, directory: Path) -> None:
        self.service = service()
        self.socket = directory / "realsense.sock"
        self.gateway = Gateway(self.socket)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def _relay(self, outputs) -> None:
        for kind, payload, _meta in outputs:
            if kind in ("state", "health", "reply"):
                self.gateway.relay(kind, payload)

    def _loop(self) -> None:
        while not self.stop.is_set():
            for text in self.gateway.pending():
                self._relay(self.service.handle(Command.from_json(text)))
            self._relay(self.service.tick())
            time.sleep(0.1)

    def __enter__(self) -> "Graph":
        self.gateway.listen()
        self.thread.start()
        time.sleep(0.4)
        return self

    def __exit__(self, *_exc) -> None:
        self.stop.set()
        self.thread.join(timeout=2)
        self.gateway.close()

    def cli(self, *argv: str) -> tuple[int, dict]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli.main(["--socket", str(self.socket), "--sender", "test", *argv])
        return code, json.loads(out.getvalue())


@pytest.fixture
def directory():
    with tempfile.TemporaryDirectory() as name:
        yield Path(name)


def test_status_json_age_and_exit_codes(directory):
    with Graph(directory) as graph:
        code, status = graph.cli("status", "--json")
        assert code == cli.EXIT_OK and status["age_s"] < 2.0 and status["level"] == "ok"
        graph.stop.set()
        graph.thread.join()
        time.sleep(0.5)
        code, _status = graph.cli("status", "--json", "--max-age", "0.2")
        assert code == cli.EXIT_STALE


def test_no_gateway_is_exit_three(directory):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = cli.main(["--socket", str(directory / "none.sock"), "status", "--json"])
    assert code == cli.EXIT_NO_LINK


def test_conf_through_the_gateway(directory):
    with Graph(directory) as graph:
        code, reply = graph.cli("send", "conf_set", "--option", "laser_power", "--value", "200")
        assert code == cli.EXIT_OK and reply["value"] == 210.0
        code, reply = graph.cli("send", "conf_set", "--option", "laser_power", "--value", "999")
        assert code == cli.EXIT_REFUSED and "OptionOutOfRangeError" in reply["reason"]
        code, reply = graph.cli("send", "conf_get", "--option", "depth.laser_power")
        assert code == cli.EXIT_OK and reply["value"] == 210.0


def test_the_real_camera_class_has_the_same_driver_api():
    for name in ("start", "stop", "capture", "conf_get", "conf_set", "conf_options", "description"):
        assert hasattr(RealSenseCamera, name)


def test_a_closed_gateway_leaves_no_thread_running(directory):
    """WHY (2026-12-10): close() returned while the accept thread still polled (0.2 s timeout); under load it died
    seconds later, inside robot_models' no_threads conformance check of the next test, which counted it as -1."""

    def gateway_threads():
        return [t for t in threading.enumerate() if t.name.startswith("gateway") or "(_accept)" in t.name
                or "(_read)" in t.name]

    assert not gateway_threads()
    with Graph(directory) as graph:
        code, _status = graph.cli("status", "--json")
        assert code == cli.EXIT_OK
        assert gateway_threads()
    assert not gateway_threads()
