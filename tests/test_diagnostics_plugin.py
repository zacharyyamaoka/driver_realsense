"""The IO diagnostics plugin (``driver_realsense.diagnostics``) on a fake sysfs, /proc and pyrealsense2.

Nothing here touches a camera: every root points into ``tmp_path`` and the SDK is a fake object
with no pipeline on it. Every emitted line is parsed back with the io-diagnostics contract itself
(``contract/record.py``, a dev-only check that skips when that repo is absent), so "the plugin
writes the contract" is measured, not eyeballed: each record must ``validate`` clean and re-encode
to exactly the line the plugin wrote.

Fixture numbers: the two USB serials and the 6-1 / 6-2 ports are the rack's D405s as sysfs showed
them on 2026-10-22; the RealSense serials are invented, but differ from the USB serials the way the
real ones do.
"""

from __future__ import annotations

import fcntl
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from driver_realsense import diagnostics
from driver_realsense.diagnostics import DIAGNOSE_PERIOD_S, Environment
from driver_realsense.real import RealSenseDependencyError

IO_DIAGNOSTICS = Path("/home/bam/io-diagnostics")
CONTRACT_RECORD = IO_DIAGNOSTICS / "contract" / "record.py"
VOCABULARY = IO_DIAGNOSTICS / "docs" / "actions-vocabulary-v0.1.md"
PLUGIN_TOML = IO_DIAGNOSTICS / "plugins.d" / "intel_rgbd.toml"
NOW = 1_792_700_000.0  # 2026-10-22; the plugin reads time only through Environment.clock

CAMERA_A = {
    "port": "6-1",
    "usb_serial": "219323070276",
    "realsense_serial": "218622270111",
    "devnum": 2,
    "videos": (0, 1, 2, 3, 4, 5),
}
CAMERA_B = {
    "port": "6-2",
    "usb_serial": "130523071221",
    "realsense_serial": "128422270222",
    "devnum": 3,
    "videos": (6, 7, 8, 9, 10, 11),
}
RECORDER = ("python", "-m", "bam_rack_twin.hardware", "record", "--out-dir", "/tmp/session")


# ----- the contract (dev-only) -------------------------------------------------------------------
@pytest.fixture(scope="module")
def contract():
    if not CONTRACT_RECORD.is_file():
        pytest.skip("io-diagnostics contract/record.py is not on this machine (dev-only check)")
    spec = importlib.util.spec_from_file_location("io_diagnostics_contract_record", CONTRACT_RECORD)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve string annotations through sys.modules
    spec.loader.exec_module(module)
    return module


def contract_problems(contract, parsed):
    problems = contract.validate(parsed)
    if "model_id" not in contract.IDENTITY_KEYS:
        # WHY: record v0.1 adds identity["model_id"] (actions-vocabulary-v0.1), but
        # contract/record.py is still the frozen v0 and this plugin does not edit it: drop only
        # that one problem.
        problems = [problem for problem in problems if "identity key 'model_id'" not in problem]
    return problems


def assert_contract(contract, records):
    """Every record parses, validates clean and re-encodes to exactly what the plugin wrote."""

    for record in records:
        line = json.loads(json.dumps(record))  # what the host reads off stdout
        assert line["schema"] == contract.SCHEMA
        if line["record"] == "action-result":
            continue  # not a contract record (the dry-run result): checked by its own tests
        parsed = contract.from_dict(line)
        assert contract_problems(contract, parsed) == [], (
            line,
            contract_problems(contract, parsed),
        )
        assert contract.to_dict(parsed) == line


def summarize(contract, records):
    entities = [contract.from_dict(record) for record in records if record["record"] == "entity"]
    reports = [contract.from_dict(record) for record in statuses(records)]
    return contract.summarize(entities, reports, NOW)


# ----- fakes -------------------------------------------------------------------------------------
class FakeCalibrator:
    """auto_calibrated_device: records what the plugin asks, runs no calibration."""

    def __init__(self, health=(0.6, 0.1)):
        self.health = health
        self.runs: list[tuple[str, int]] = []
        self.tables: list[list[int]] = []
        self.written = 0

    def run_on_chip_calibration(self, json_content, timeout_ms):
        self.runs.append((json_content, timeout_ms))
        return [7, 7, 7], self.health

    def set_calibration_table(self, table):
        self.tables.append(table)

    def write_calibration(self):
        self.written += 1


class FakeDevice:
    def __init__(self, calibrator=None, **info):
        self.info = info
        self.resets = 0
        self.calibrator = calibrator

    def supports(self, key):
        return key in self.info

    def get_info(self, key):
        return self.info[key]

    def hardware_reset(self):
        self.resets += 1

    def is_auto_calibrated_device(self):
        return self.calibrator is not None

    def as_auto_calibrated_device(self):
        return self.calibrator


class FakeRealSense:
    """The slice of pyrealsense2 the plugin and ``RealSenseCamera.hardware_reset`` use.

    It has no pipeline at all, so nothing built on it can stream.
    """

    __version__ = "2.58.3"

    def __init__(self, devices=(), *, fail=None):
        self.devices = list(devices)
        self.fail = fail
        self.camera_info = SimpleNamespace(**{name: name for name in diagnostics.SDK_FIELDS})
        self.loads = self.contexts = self.queries = 0

    def load(self):
        self.loads += 1
        return self

    def context(self):
        self.contexts += 1
        if self.fail:
            raise self.fail
        sdk = self

        class Context:
            def query_devices(self):
                sdk.queries += 1
                return list(sdk.devices)

        return Context()


def missing_sdk():
    raise RealSenseDependencyError("No module named 'pyrealsense2'")


def realsense(
    camera, physical_port, *, firmware="5.17.0.10", recommended="5.17.0.10", usb="3.2", **extra
):
    return FakeDevice(
        **extra,
        name="Intel RealSense D405",
        serial_number=camera["realsense_serial"],
        firmware_version=firmware,
        recommended_firmware_version=recommended,
        usb_type_descriptor=usb,
        physical_port=physical_port,
        product_id="0B5B",
        product_line="D400",
        connection_type="USB",
    )


class FakeHost:
    """A sysfs / dev / proc tree shaped like this machine's, under tmp_path."""

    def __init__(self, root: Path):
        self.root = root
        self.sys_root, self.dev_root, self.proc_root = root / "sys", root / "dev", root / "proc"
        (self.sys_root / "bus" / "usb" / "devices").mkdir(parents=True)
        (self.sys_root / "class" / "video4linux").mkdir(parents=True)
        self.dev_root.mkdir()
        self.proc_root.mkdir()
        (root / "rack").mkdir()
        # The rack's CAN bus lock: what driver_moteus' fdcanusb owner holds for its life. The plugin must never take it
        # (test_rack_bus_independence); the tests hold it to prove that.
        self.lock_path = root / "rack" / "bus.lock"
        self.lock_dir = root / "locks"  # the cameras' own locks (diagnostics.camera_lock)
        self.cache_path = root / "cache" / "aliases.json"
        self.firmware_dir = root / "firmware"
        self.udev_dir = root / "udev"
        self.udev_dir.mkdir()
        (self.udev_dir / "60-librealsense2-udev-rules.rules").write_text("# fake rules\n")
        self.commands: list[tuple[list[str], float]] = []  # every argv the plugin would run
        self.command_result = (0, "")
        self.spawned: list[list[str]] = []
        self.denied: set[Path] = set()  # nodes this fake user may not read and write

    def plug(
        self,
        camera,
        *,
        speed="5000",
        version=" 3.20",
        product_id="0b5b",
        vendor="8086",
        product="Intel(R) RealSense(TM) Depth Camera 405 ",
        plugged_at=NOW - 3600.0,
    ) -> str:
        """Add a camera; returns the camera_info.physical_port the SDK reports (its first node)."""

        port = camera["port"]
        bus = port.split("-")[0]
        pci = self.sys_root / "devices" / "pci0000:00" / "0000:00:08.1" / "0000:0f:00.4"
        device = pci / f"usb{bus}" / port
        interface = device / f"{port}:1.0"
        interface.mkdir(parents=True)
        attributes = {
            "idVendor": vendor,
            "idProduct": product_id,
            "serial": camera["usb_serial"],
            "product": product,
            "manufacturer": product,
            "speed": speed,
            "version": version,
            "busnum": bus,
            "devnum": str(camera["devnum"]),
        }
        for name, value in attributes.items():
            (device / name).write_text(value + "\n")
        link = self.sys_root / "bus" / "usb" / "devices" / port
        link.symlink_to(device)
        os.utime(link, (plugged_at, plugged_at), follow_symlinks=False)
        for index in camera["videos"]:
            video = self.sys_root / "class" / "video4linux" / f"video{index}"
            video.mkdir()
            (video / "device").symlink_to(interface)
            (self.dev_root / f"video{index}").write_text("")
        usb_node = self.dev_root / "bus" / "usb" / f"{int(bus):03d}" / f"{camera['devnum']:03d}"
        usb_node.parent.mkdir(parents=True, exist_ok=True)
        usb_node.write_text("")
        if not camera["videos"]:
            return str(interface)
        return f"{interface}/video4linux/video{camera['videos'][0]}"

    def process(self, pid, argv, *, holds=(), comm="python"):
        process = self.proc_root / str(pid)
        (process / "fd").mkdir(parents=True)
        (process / "cmdline").write_bytes(b"\0".join(part.encode() for part in argv) + b"\0")
        (process / "comm").write_text(comm + "\n")
        for number, node in enumerate(holds, start=3):
            (process / "fd" / str(number)).symlink_to(self.dev_root / node)

    def add_firmware_image(self, name: str) -> Path:
        self.firmware_dir.mkdir(exist_ok=True)
        image = self.firmware_dir / name
        image.write_bytes(b"\0")
        return image

    def run_command(self, argv, timeout_s):
        self.commands.append((list(argv), timeout_s))
        return self.command_result

    def spawn(self, argv):
        self.spawned.append(list(argv))
        return 4242

    def environment(self, sdk, **overrides) -> Environment:
        settings = {
            "sys_root": self.sys_root,
            "dev_root": self.dev_root,
            "proc_root": self.proc_root,
            # getattr: io-monitor's fake_world builds a FakeHost without __init__
            "lock_dir": getattr(self, "lock_dir", self.root / "locks"),
            "cache_path": self.cache_path,
            "firmware_dir": self.firmware_dir,
            "udev_rules_dirs": (self.udev_dir,),
            "load_sdk": sdk.load,
            "probe_sdk": lambda: sdk.__version__,
            "can_access": lambda node: node not in self.denied,
            "node_group": lambda node: ("plugdev", True),
            "which": lambda name: f"/usr/bin/{name}",
            "run_command": self.run_command,
            "spawn": self.spawn,
            "clock": lambda: NOW,
            "own_pid": os.getpid(),
        }
        settings.update(overrides)
        return Environment(**settings)


@pytest.fixture
def host(tmp_path):
    return FakeHost(tmp_path)


def statuses(records):
    return [record for record in records if record["record"] == "status"]


def entities(records, kind):
    return [record for record in records if record["record"] == "entity" and record["kind"] == kind]


def check(records, name, *, port="6-1"):
    """The status whose name ends with ``: name`` on the camera at ``port``."""

    return next(
        record
        for record in statuses(records)
        if record["name"].endswith(f": {name}") and f"/usb-{port}/" in record["path"]
    )


def values(record):
    return {pair["key"]: pair["value"] for pair in record.get("values", [])}


def measurements(record):
    return {item["key"]: item for item in record.get("measurements", [])}


def device_entity(records, port="6-1"):
    return next(
        device for device in entities(records, "device") if device["via"].endswith(f"usb-{port}")
    )


def reason(records):
    return records[0]["args"]["reason"]


# ----- describe ----------------------------------------------------------------------------------
def vocabulary_labels():
    """``{name: label}`` from the frozen vocabulary's table (dev-only: skips if absent)."""

    if not VOCABULARY.is_file():
        pytest.skip("io-diagnostics docs/actions-vocabulary-v0.1.md is not on this machine")
    rows = re.findall(r"^\| `(\w+)` \| ([^|]+) \|", VOCABULARY.read_text(), flags=re.MULTILINE)
    return {name: label.strip() for name, label in rows}


def test_describe_claims_the_realsense_family_and_registers_the_standard_actions(contract):
    description = diagnostics.describe()
    json.dumps(description)  # one JSON line
    assert description["name"] == "intel_rgbd"
    assert description["schema"] == contract.SCHEMA == diagnostics.SCHEMA
    assert description["matches"] == [{"bus": "usb", "vid": "8086", "pid": "0b*"}]
    parsed = [contract.from_dict(line) for line in description["actions"]]
    actions = {action.name: action for action in parsed}
    # the vocabulary's order; no identify (a D400 has none), no moteus-only names
    assert [action.name for action in parsed] == [
        "check_comms",
        "check_firmware",
        "update_firmware",
        "calibrate",
        "reboot",
        "open_console",
    ]
    for action in parsed:
        assert contract.validate(action) == []
    shape = {name: (action.danger, action.kind, action.scope) for name, action in actions.items()}
    assert shape == {
        "check_comms": ("query", contract.TOUCHES, "device"),
        "check_firmware": ("query", contract.TOUCHES, "device"),
        "update_firmware": ("changes", contract.CHANGES, "device"),
        "calibrate": ("changes", contract.CHANGES, "device"),
        "reboot": ("interrupts", contract.CHANGES, "device"),
        "open_console": ("interrupts", contract.CHANGES, "device"),
    }
    reboot, calibrate = actions["reboot"], actions["calibrate"]
    assert "{serial}" in reboot.confirm and "default" in reboot.confirm
    # WHY no bus_lock_free (2026-12-12): that is the rack's CAN bus lock; a camera gates on itself alone
    assert {name for name, _ in reboot.preconditions} == {"camera_free"}
    assert {name for name, _ in calibrate.preconditions} == {"camera_free", "target_in_view"}
    assert "update_available" in {name for name, _ in actions["update_firmware"].preconditions}


def test_every_standard_action_title_is_the_vocabularys_label():
    labels = vocabulary_labels()
    for action in diagnostics.ACTIONS:
        assert action["title"] == labels[action["name"]], action["name"]


# ----- diagnose: shapes --------------------------------------------------------------------------
def test_a_healthy_camera_reports_its_entities_and_quiet_checks(host, contract):
    physical_port = host.plug(CAMERA_A)
    sdk = FakeRealSense([realsense(CAMERA_A, physical_port)])
    records = diagnostics.diagnose(env=host.environment(sdk))
    assert_contract(contract, records)

    device = device_entity(records)
    path = "host/usb-6-1/d405-219323070276"
    assert device["path"] == path and device["via"] == "host/usb-6-1"
    # what sysfs shows, so the OS observer computes the same key
    assert device["hardware_id"] == "usb:8086:0b5b:219323070276"
    # the RealSense serial is identity, not the key
    assert device["identity"]["serial_number"] == "218622270111"
    assert device["identity"]["sw_version"] == "5.17.0.10"
    # model_id from the model sysfs reports; update_firmware only with a local image to flash
    assert device["identity"]["model_id"] == "realsense-d405"
    assert [action["name"] for action in device["actions"]] == [
        "check_comms",
        "check_firmware",
        "calibrate",
        "reboot",
        "open_console",
    ]
    streams = entities(records, "stream")
    assert {(stream["path"], stream["part_of"]) for stream in streams} == {
        (f"{path}/colour", path),
        (f"{path}/depth", path),
    }
    assert all("hardware_id" not in stream and "identity" not in stream for stream in streams)

    checks = (
        "identity",
        "firmware",
        "usb link",
        "setup: udev rules",
        "setup: node access",
        "setup: pyrealsense2",
        "colour stream",
        "depth stream",
    )
    names = {record["name"] for record in statuses(records)}
    assert names == {f"D405 usb-219323070276: {name}" for name in checks}
    for record in statuses(records):
        assert record["level"] == "ok", record
        assert record["hardware_id"] == device["hardware_id"]  # parts carry the parent's id
        assert record["expected_period_s"] == DIAGNOSE_PERIOD_S and record["stamp"] == NOW
    identity = values(check(records, "identity"))
    assert identity["realsense_serial"] == "218622270111"
    assert identity["usb_serial"] == "219323070276"
    assert identity["usb_type"] == "3.2" and identity["usb_port"] == "6-1"
    assert identity["physical_port"] == physical_port
    assert identity["firmware_version"] == identity["recommended_firmware_version"] == "5.17.0.10"
    colour, depth = check(records, "colour stream"), check(records, "depth stream")
    assert colour["path"] == f"{path}/colour" and values(colour)["resolution"] == "640x480"
    expected_rate = {"key": "expected_rate", "value": 30, "unit": "Hz"}
    assert measurements(colour)["expected_rate"] == expected_rate
    assert values(depth)["format"] == "z16" and measurements(depth)["expected_rate"]["value"] == 30
    assert measurements(check(records, "usb link"))["link_speed"]["value"] == 5000
    assert sdk.contexts == 1 and sdk.queries == 1  # one camera_info query, nothing else
    assert summarize(contract, records)[path].level == "ok"  # quiet when OK


def test_the_stock_projection_keeps_name_level_and_the_numbers(host, contract):
    sdk = FakeRealSense([realsense(CAMERA_A, host.plug(CAMERA_A))])
    records = diagnostics.diagnose(env=host.environment(sdk))
    stock = contract.to_diagnostic_status(contract.from_dict(check(records, "colour stream")))
    assert stock["level"] == 0 and stock["name"] == "D405 usb-219323070276: colour stream"
    assert {"key": "expected_rate", "value": "30 Hz"} in stock["values"]
    assert stock["hardware_id"] == "usb:8086:0b5b:219323070276"


@pytest.mark.parametrize(
    ("installed", "recommended", "level"),
    [
        ("5.16.0.1", "5.17.0.10", "warn"),
        ("5.9.0.0", "5.10.0.0", "warn"),  # numeric: a string compare would call 5.9 newer
        ("5.17.0.10", "5.17.0.10", "ok"),
        ("5.17.1.0", "5.17.0.10", "ok"),  # newer than the SDK knows is not an update
    ],
)
def test_firmware_below_the_recommendation_warns_update_available(
    host, contract, installed, recommended, level
):
    physical_port = host.plug(CAMERA_A)
    device = realsense(CAMERA_A, physical_port, firmware=installed, recommended=recommended)
    records = diagnostics.diagnose(env=host.environment(FakeRealSense([device])))
    assert_contract(contract, records)
    firmware = check(records, "firmware")
    assert firmware["level"] == level
    assert values(firmware)["installed_version"] == installed
    assert values(firmware)["latest_version"] == recommended
    assert values(firmware)["recommended_by"] == "pyrealsense2 2.58.3"
    if level == "warn":
        # the record spec's rule 6: an update is a warn on the firmware check
        assert firmware["code"] == "UpdateAvailable" and recommended in firmware["message"]
        assert summarize(contract, records)[device_entity(records)["path"]].level == "warn"
    else:
        assert "code" not in firmware


def test_a_usb3_camera_on_a_usb2_link_warns_and_names_the_configured_streams(host, contract):
    physical_port = host.plug(CAMERA_A, speed="480", version=" 2.10")
    sdk = FakeRealSense([realsense(CAMERA_A, physical_port, usb="2.1")])
    records = diagnostics.diagnose(env=host.environment(sdk))
    assert_contract(contract, records)
    link = check(records, "usb link")
    assert (link["level"], link["code"]) == ("warn", "Usb2Link")
    assert "848x480" in link["message"] and "640x480" in link["message"]
    assert values(link)["usb_version"] == "2.1" and values(link)["usb_type"] == "2.1"
    speed = contract.from_dict(link).measurements[0]
    assert (speed.key, speed.value, speed.unit, speed.level) == (
        "link_speed",
        480,
        "Mbit/s",
        "warn",
    )
    # one cause, one warning: the link row carries it, the stream rows stay quiet
    assert check(records, "colour stream")["level"] == "ok"


def test_a_usb3_link_is_quiet_and_says_which_generation(host):
    sdk = FakeRealSense([realsense(CAMERA_A, host.plug(CAMERA_A, speed="10000"))])
    link = check(diagnostics.diagnose(env=host.environment(sdk)), "usb link")
    assert link["level"] == "ok" and "USB 3.2 Gen 2" in link["message"]


# ----- diagnose: busy, locked, missing -----------------------------------------------------------
def test_a_held_camera_reports_busy_and_its_sibling_is_still_read(host, contract):
    """camera_free is per camera (2026-12-10): the held camera is BusyHeldBy, the free one is asked."""

    device_a = realsense(CAMERA_A, host.plug(CAMERA_A))
    device_b = realsense(CAMERA_B, host.plug(CAMERA_B))
    sdk = FakeRealSense([device_a, device_b])
    host.process(4187, RECORDER, holds=("video0",))
    records = diagnostics.diagnose(env=host.environment(sdk))
    assert_contract(contract, records)
    for name in ("identity", "firmware"):
        held = check(records, name, port="6-1")
        assert (held["level"], held["code"]) == ("unknown", "BusyHeldBy")
        assert "pid 4187 python" in held["message"]
        assert check(records, name, port="6-2")["level"] == "ok"


def test_with_every_camera_held_the_sdk_is_never_touched(host, contract):
    device_a = realsense(CAMERA_A, host.plug(CAMERA_A))
    device_b = realsense(CAMERA_B, host.plug(CAMERA_B))
    sdk = FakeRealSense([device_a, device_b])
    host.process(4187, RECORDER, holds=("video0",))
    host.process(4188, RECORDER, holds=("video6",))
    records = diagnostics.diagnose(env=host.environment(sdk))
    assert_contract(contract, records)
    assert (sdk.loads, sdk.contexts) == (0, 0)  # not even imported
    for port, pid in (("6-1", "4187"), ("6-2", "4188")):
        held = check(records, "identity", port=port)
        assert held["code"] == "BusyHeldBy" and f"pid {pid} python" in held["message"]
    # the passive check still runs
    assert check(records, "usb link", port="6-1")["level"] == "ok"
    assert check(records, "usb link", port="6-2")["level"] == "ok"


def test_a_busy_camera_keeps_its_realsense_serial_from_the_last_live_read(host, contract):
    sdk = FakeRealSense([realsense(CAMERA_A, host.plug(CAMERA_A))])
    environment = host.environment(sdk)
    diagnostics.diagnose(env=environment)  # free: one live read fills the alias cache
    host.process(4187, RECORDER, holds=("video3",))
    records = diagnostics.diagnose(env=environment)
    assert_contract(contract, records)
    assert sdk.contexts == 1  # only the first, free run asked the SDK
    assert device_entity(records)["identity"]["serial_number"] == "218622270111"
    identity = check(records, "identity")
    assert identity["code"] == "BusyHeldBy"
    assert values(identity)["realsense_serial"] == "218622270111"
    assert "(cache)" in values(identity)["identity_source"]
    assert values(check(records, "firmware"))["installed_version"] == "5.17.0.10"
    # a RealSense serial still resolves to its USB device while busy, through the same cache
    selected = diagnostics.diagnose("218622270111", env=environment)
    assert device_entity(selected)["hardware_id"] == "usb:8086:0b5b:219323070276"


def test_a_process_holding_the_usbfs_node_is_a_holder(host):
    sdk = FakeRealSense([realsense(CAMERA_A, host.plug(CAMERA_A))])
    host.process(5120, ("rs-enumerate-devices",), holds=("bus/usb/006/002",), comm="rs-enumerate")
    records = diagnostics.diagnose(env=host.environment(sdk))
    assert check(records, "identity")["code"] == "BusyHeldBy" and sdk.contexts == 0


def test_a_running_realsense_viewer_holds_every_camera_but_a_mention_does_not(host):
    device_a = realsense(CAMERA_A, host.plug(CAMERA_A))
    device_b = realsense(CAMERA_B, host.plug(CAMERA_B))
    sdk = FakeRealSense([device_a, device_b])
    host.process(6000, ("bash", "-c", "grep realsense-viewer notes.md"), comm="bash")
    assert check(diagnostics.diagnose(env=host.environment(sdk)), "identity")["level"] == "ok"
    host.process(6001, ("/usr/bin/realsense-viewer",), comm="realsense-viewe")
    records = diagnostics.diagnose(env=host.environment(sdk))
    for port in ("6-1", "6-2"):
        held = check(records, "identity", port=port)
        assert held["code"] == "BusyHeldBy" and "pid 6001 realsense-viewer" in held["message"]


def test_this_process_is_never_its_own_holder(host):
    sdk = FakeRealSense([realsense(CAMERA_A, host.plug(CAMERA_A))])
    host.process(os.getpid(), ("python",), holds=("video0",))
    assert check(diagnostics.diagnose(env=host.environment(sdk)), "identity")["level"] == "ok"


def camera_lock_file(host, camera) -> Path:
    path = diagnostics.camera_lock_path(host.lock_dir, camera["usb_serial"])
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def test_a_held_camera_lock_skips_the_sdk(host, contract):
    sdk = FakeRealSense([realsense(CAMERA_A, host.plug(CAMERA_A))])
    with open(camera_lock_file(host, CAMERA_A), "a") as other_act:
        fcntl.flock(other_act, fcntl.LOCK_EX | fcntl.LOCK_NB)  # another process's act on this camera
        records = diagnostics.diagnose(env=host.environment(sdk))
    assert_contract(contract, records)
    assert sdk.contexts == 0
    assert check(records, "identity")["code"] == "CameraLockHeld"
    assert check(records, "firmware")["code"] == "CameraLockHeld"


def test_the_camera_lock_is_released_after_the_query(host):
    sdk = FakeRealSense([realsense(CAMERA_A, host.plug(CAMERA_A))])
    diagnostics.diagnose(env=host.environment(sdk))
    with open(camera_lock_file(host, CAMERA_A), "a") as other_act:
        fcntl.flock(other_act, fcntl.LOCK_EX | fcntl.LOCK_NB)  # raises if the plugin still held it


def test_a_camera_the_sdk_does_not_list_is_an_error_unless_just_plugged(host, contract):
    host.plug(CAMERA_A)
    host.plug(CAMERA_B, plugged_at=NOW - 1.0)
    records = diagnostics.diagnose(env=host.environment(FakeRealSense([])))
    assert_contract(contract, records)
    missing, enumerating = (
        check(records, "identity", port="6-1"),
        check(records, "identity", port="6-2"),
    )
    assert (missing["level"], missing["code"]) == ("error", "NotVisibleToSdk")
    assert (enumerating["level"], enumerating["code"]) == ("unknown", "Enumerating")


def test_an_sdk_device_without_a_readable_port_is_never_paired_by_guess(host, contract):
    host.plug(CAMERA_A)
    records = diagnostics.diagnose(env=host.environment(FakeRealSense([realsense(CAMERA_A, "")])))
    assert_contract(contract, records)
    identity = check(records, "identity")
    assert (identity["level"], identity["code"]) == ("unknown", "SdkPortUnmapped")
    assert "realsense_serial" not in values(identity)
    assert "serial_number" not in device_entity(records)["identity"]


def query_fails(host, sdk):
    return host.environment(FakeRealSense(fail=RuntimeError("xioctl(VIDIOC_QUERYCAP) failed")))


@pytest.mark.parametrize(
    ("make_environment", "code"),
    [
        (lambda host, sdk: host.environment(sdk, load_sdk=missing_sdk), "SdkUnavailable"),
        (query_fails, "SdkQueryFailed"),
    ],
    ids=["sdk_missing", "sdk_raises"],
)
def test_a_missing_or_failing_sdk_becomes_unknown_records_not_a_crash(
    host, contract, make_environment, code
):
    sdk = FakeRealSense([realsense(CAMERA_A, host.plug(CAMERA_A))])
    records = diagnostics.diagnose(env=make_environment(host, sdk))
    assert_contract(contract, records)
    assert check(records, "identity")["code"] == code and check(records, "firmware")["code"] == code
    assert check(records, "usb link")["level"] == "ok"


def test_passive_never_loads_the_sdk(host, contract):
    sdk = FakeRealSense([realsense(CAMERA_A, host.plug(CAMERA_A))])
    records = diagnostics.diagnose(env=host.environment(sdk), passive=True)
    assert_contract(contract, records)
    assert sdk.loads == 0
    assert check(records, "identity")["code"] == "PassiveOnly"
    assert check(records, "usb link")["level"] == "ok"


def test_only_intel_0b_products_are_claimed(host):
    host.plug(CAMERA_A)
    host.plug(CAMERA_B, vendor="046d", product_id="08e5", product="Logi Webcam C920e")
    records = diagnostics.diagnose(env=host.environment(FakeRealSense([])), passive=True)
    parents = {record["via"] for record in records if "via" in record}
    assert parents == {"host/usb-6-1"}


# ----- diagnose: choosing a device ---------------------------------------------------------------
def test_every_device_id_form_selects_the_same_camera(host, tmp_path):
    device_a = realsense(CAMERA_A, host.plug(CAMERA_A))
    device_b = realsense(CAMERA_B, host.plug(CAMERA_B))
    sdk = FakeRealSense([device_a, device_b])
    by_id = tmp_path / "usb-Intel_R__RealSense_TM__Depth_Camera_405_219323070276-video-index0"
    by_id.symlink_to(host.dev_root / "video0")
    forms = [
        "218622270111",  # RealSense serial: resolved by the first live read
        "219323070276",
        "6-1",
        "usb:6-1",  # the io-diagnostics host's skeleton id (io_facts), what it passes to diagnose
        "usb:8086:0b5b:219323070276",
        str(host.dev_root / "video0"),
        str(by_id),
        str(host.sys_root / "bus" / "usb" / "devices" / "6-1"),
        "host/usb-6-1/d405-219323070276",
    ]
    for form in forms:
        records = diagnostics.diagnose(form, env=host.environment(sdk))
        devices = entities(records, "device")
        assert [device["hardware_id"] for device in devices] == ["usb:8086:0b5b:219323070276"], form


def test_a_camera_without_a_usb_serial_has_the_os_skeletons_hardware_id(host):
    # WHY: the io-diagnostics host attaches these records to its device row by an exact hardware_id
    # match, and io_facts.skeleton writes usb:<vid>:<pid>@<port> when sysfs has no serial.
    serial_less = {**CAMERA_A, "usb_serial": ""}
    host.plug(serial_less)
    records = diagnostics.diagnose("usb:6-1", env=host.environment(FakeRealSense([])), passive=True)
    hardware_ids = [device["hardware_id"] for device in entities(records, "device")]
    assert hardware_ids == ["usb:8086:0b5b@6-1"]


def test_an_unknown_device_is_one_not_found_event(host, contract):
    sdk = FakeRealSense([realsense(CAMERA_A, host.plug(CAMERA_A))])
    records = diagnostics.diagnose("ttyACM0-fdcanusb", env=host.environment(sdk))
    assert_contract(contract, records)
    assert [(record["record"], record["code"]) for record in records] == [
        ("event", "DeviceNotFound")
    ]
    assert sdk.contexts == 0  # not shaped like a RealSense serial: nothing to ask the SDK
    records = diagnostics.diagnose("999999999999", env=host.environment(sdk))
    assert [record["code"] for record in records] == ["DeviceNotFound"]
    assert sdk.contexts == 1  # a serial-shaped id is looked up through one gated query


# ----- act ---------------------------------------------------------------------------------------
def test_reboot_without_confirm_is_refused_before_the_sdk_is_loaded(host, contract):
    device = realsense(CAMERA_A, host.plug(CAMERA_A))
    sdk = FakeRealSense([device])
    code, records = diagnostics.act("6-1", "reboot", env=host.environment(sdk))
    assert_contract(contract, records)
    assert code == 3 and records[0]["code"] == "ActionRefused"
    assert reason(records) == "ConfirmRequired"
    assert (sdk.loads, device.resets) == (0, 0)


def test_reboot_confirmed_with_the_usb_serial_is_refused(host, contract):
    device = realsense(CAMERA_A, host.plug(CAMERA_A))
    environment = host.environment(FakeRealSense([device]))
    code, records = diagnostics.act("6-1", "reboot", "219323070276", env=environment)
    assert_contract(contract, records)
    assert code == 3 and reason(records) == "ConfirmMismatch"
    assert "218622270111" in records[0]["message"] and device.resets == 0


def test_reboot_of_a_held_camera_is_refused(host):
    device = realsense(CAMERA_A, host.plug(CAMERA_A))
    sdk = FakeRealSense([device])
    host.process(4187, RECORDER, holds=("video1",))
    environment = host.environment(sdk)
    code, records = diagnostics.act("6-1", "reboot", "218622270111", env=environment)
    assert code == 3 and reason(records) == "BusyHeldBy" and "pid 4187" in records[0]["message"]
    assert (sdk.loads, device.resets) == (0, 0)


def test_reboot_under_a_held_camera_lock_is_refused(host):
    device = realsense(CAMERA_A, host.plug(CAMERA_A))
    environment = host.environment(FakeRealSense([device]))
    with open(camera_lock_file(host, CAMERA_A), "a") as other_act:
        fcntl.flock(other_act, fcntl.LOCK_SH | fcntl.LOCK_NB)  # even a reader of this camera keeps a reset out
        code, records = diagnostics.act("6-1", "reboot", "218622270111", env=environment)
    assert code == 3 and reason(records) == "CameraLockHeld" and device.resets == 0


@pytest.mark.parametrize("action", ["identify", "hardware_reset", "clear_faults", "set_id"])
def test_an_unregistered_action_is_refused(host, action):
    host.plug(CAMERA_A)
    code, records = diagnostics.act("6-1", action, env=host.environment(FakeRealSense([])))
    assert code == 3 and reason(records) == "UnknownAction"


def test_reset_refuses_when_the_driver_would_import_a_different_sdk(host, monkeypatch):
    device = realsense(CAMERA_A, host.plug(CAMERA_A))
    other = FakeRealSense([realsense(CAMERA_A, "")])
    monkeypatch.setitem(sys.modules, "pyrealsense2", other)  # what RealSenseCamera would import
    environment = host.environment(FakeRealSense([device]))
    code, records = diagnostics.act("6-1", "reboot", "218622270111", env=environment)
    assert code == 3 and reason(records) == "SdkMismatch" and device.resets == 0


def test_a_confirmed_reset_runs_the_drivers_reset_on_that_camera_only(host, contract, monkeypatch):
    device_a = realsense(CAMERA_A, host.plug(CAMERA_A))
    device_b = realsense(CAMERA_B, host.plug(CAMERA_B))
    sdk = FakeRealSense([device_a, device_b])
    # RealSenseCamera imports pyrealsense2 itself: it must find the fake (the plugin checks that).
    monkeypatch.setitem(sys.modules, "pyrealsense2", sdk)
    environment = host.environment(sdk)
    code, records = diagnostics.act("219323070276", "reboot", "218622270111", env=environment)
    assert_contract(contract, records)
    assert code == 0 and [record["code"] for record in records] == ["ActionCompleted"]
    assert records[0]["hardware_id"] == "usb:8086:0b5b:219323070276"
    assert (device_a.resets, device_b.resets) == (1, 0)


def test_check_firmware_returns_the_fresh_checks_and_changes_nothing(host, contract):
    device = realsense(CAMERA_A, host.plug(CAMERA_A), firmware="5.16.0.1")
    environment = host.environment(FakeRealSense([device]))
    code, records = diagnostics.act("6-1", "check_firmware", env=environment)
    assert_contract(contract, records)
    assert code == 0 and records[-1]["code"] == "ActionCompleted" and device.resets == 0
    assert check(records, "firmware")["code"] == "UpdateAvailable"


# ----- firmware with no SDK recommendation -------------------------------------------------------
def test_a_firmware_the_sdk_has_no_recommendation_for_is_ok_and_keeps_its_values(host, contract):
    # Live on the rack PC: D405 130523071221 runs fw 5.16.0.1 and pyrealsense2 2.58.3 names none.
    device = realsense(CAMERA_B, host.plug(CAMERA_B), firmware="5.16.0.1", recommended="")
    records = diagnostics.diagnose(env=host.environment(FakeRealSense([device])))
    assert_contract(contract, records)
    firmware = check(records, "firmware", port="6-2")
    assert firmware["level"] == "ok" and "code" not in firmware
    assert (
        firmware["message"] == "firmware 5.16.0.1 · no newer version known to pyrealsense2 2.58.3"
    )
    assert values(firmware) == {
        "installed_version": "5.16.0.1",
        "recommended_by": "pyrealsense2 2.58.3",
    }
    summary = summarize(contract, records)
    assert summary[device_entity(records, "6-2")["path"]].level == "ok"
    assert not any(record["level"] != "ok" for record in statuses(records))


# ----- setup: passive rows with their fix commands -----------------------------------------------
def test_missing_udev_rules_warn_with_the_install_command_and_mipi_rules_do_not_count(host):
    (host.udev_dir / "60-librealsense2-udev-rules.rules").unlink()
    (host.udev_dir / "60-librealsense2-mipi-udev-rules.rules").write_text("# mipi\n")
    host.plug(CAMERA_A)
    records = diagnostics.diagnose(env=host.environment(FakeRealSense([])), passive=True)
    rules = check(records, "setup: udev rules")
    assert (rules["level"], rules["code"]) == ("warn", "UdevRulesMissing")
    assert values(rules)["fix"] == diagnostics.UDEV_FIX
    assert "sudo apt install librealsense2-udev-rules" in values(rules)["fix"]
    (host.udev_dir / "99-realsense-libusb.rules").write_text("# manual install\n")
    records = diagnostics.diagnose(env=host.environment(FakeRealSense([])), passive=True)
    assert check(records, "setup: udev rules")["level"] == "ok"


def test_setup_rows_are_passive_and_ok_on_a_set_up_machine(host, contract):
    sdk = FakeRealSense([realsense(CAMERA_A, host.plug(CAMERA_A))])
    records = diagnostics.diagnose(env=host.environment(sdk), passive=True)
    assert_contract(contract, records)
    assert sdk.loads == 0 and sdk.contexts == 0  # sysfs, udev files and an import probe only
    for name in ("setup: udev rules", "setup: node access", "setup: pyrealsense2"):
        assert check(records, name)["level"] == "ok", name
    assert "pyrealsense2 2.58.3 imports" in check(records, "setup: pyrealsense2")["message"]


def test_a_node_this_user_cannot_open_warns_with_the_udev_reload_or_the_group_fix(host, contract):
    host.plug(CAMERA_A)
    video = host.dev_root / "video2"
    host.denied.add(video)
    sdk = FakeRealSense([])
    records = diagnostics.diagnose(env=host.environment(sdk), passive=True)
    assert_contract(contract, records)
    access = check(records, "setup: node access")
    assert (access["level"], access["code"]) == ("warn", "NodeNotAccessible")
    assert values(access)["nodes"] == str(video)
    assert values(access)["fix"] == "sudo udevadm control --reload-rules && sudo udevadm trigger"
    # a node owned by a group this user is not in: the fix is joining it
    environment = host.environment(sdk, node_group=lambda node: ("video", False))
    records = diagnostics.diagnose(env=environment, passive=True)
    access = check(records, "setup: node access")
    assert values(access)["fix"] == "sudo usermod -aG video $USER"
    assert "log out and in" in access["message"]
    # rules not installed at all and the group is fine: install them
    (host.udev_dir / "60-librealsense2-udev-rules.rules").unlink()
    records = diagnostics.diagnose(env=host.environment(sdk), passive=True)
    assert values(check(records, "setup: node access"))["fix"] == diagnostics.UDEV_FIX


def test_a_camera_with_no_device_nodes_is_unknown_not_accessible(host):
    host.plug({**CAMERA_A, "videos": ()})
    (host.dev_root / "bus" / "usb" / "006" / "002").unlink()
    records = diagnostics.diagnose(env=host.environment(FakeRealSense([])), passive=True)
    access = check(records, "setup: node access")
    assert (access["level"], access["code"]) == ("unknown", "NoDeviceNodes")
    assert values(access)["fix"] == "sudo modprobe uvcvideo"


def test_pyrealsense2_that_does_not_import_warns_with_the_uv_sync_command(host, contract):
    host.plug(CAMERA_A)
    sdk = FakeRealSense([])

    def broken():
        raise ImportError("libusb-1.0.so.0: cannot open shared object file")

    records = diagnostics.diagnose(env=host.environment(sdk, probe_sdk=broken), passive=True)
    assert_contract(contract, records)
    row = check(records, "setup: pyrealsense2")
    assert (row["level"], row["code"]) == ("warn", "SdkNotImportable")
    assert "libusb-1.0" in row["message"]
    fix = values(row)["fix"]
    # WHY this checkout's root from __file__ (2026-12-12): the fix names the project the driver runs from, and the suite
    # runs from any checkout (a worktree too), not only /home/bam/driver_realsense.
    assert fix == f"uv sync --project {Path(__file__).resolve().parents[1]} --extra real"


def test_a_usb2_link_carries_a_text_fix(host):
    sdk = FakeRealSense([realsense(CAMERA_A, host.plug(CAMERA_A, speed="480", version=" 2.10"))])
    link = check(diagnostics.diagnose(env=host.environment(sdk)), "usb link")
    assert "USB 3 port" in values(link)["fix"]


# ----- identity.model_id -------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("product", "product_id", "model_id"),
    [
        ("Intel(R) RealSense(TM) Depth Camera 405 ", "0b5b", "realsense-d405"),
        ("", "0b5b", "realsense-d405"),  # no string: the USB product id table says D405
        ("Intel(R) RealSense(TM) Depth Camera 435 ", "0b07", None),  # no frozen id yet
        ("", "0b99", None),  # an unknown model is never guessed
    ],
)
def test_model_id_comes_from_the_model_sysfs_reports_and_is_empty_otherwise(
    host, product, product_id, model_id
):
    host.plug(CAMERA_A, product=product, product_id=product_id)
    records = diagnostics.diagnose(env=host.environment(FakeRealSense([])), passive=True)
    assert device_entity(records)["identity"].get("model_id") == model_id


# ----- the actions: check_comms ------------------------------------------------------------------
def test_check_comms_reports_who_answers_and_changes_nothing(host, contract):
    device_a = realsense(CAMERA_A, host.plug(CAMERA_A))
    device_b = realsense(CAMERA_B, host.plug(CAMERA_B))
    environment = host.environment(FakeRealSense([device_a, device_b]))
    code, records = diagnostics.act("6-1", "check_comms", env=environment)
    assert_contract(contract, records)
    done = records[-1]
    assert code == 0 and done["code"] == "ActionCompleted" and "severity" not in done  # info
    assert done["args"]["answered"] is True and done["args"]["listed"] == 2
    assert "lists 2 RealSense" in done["message"] and "218622270111" in done["message"]
    assert check(records, "identity")["level"] == "ok"
    assert (device_a.resets, device_b.resets, host.commands, host.spawned) == (0, 0, [], [])


def test_check_comms_on_a_camera_the_sdk_does_not_list_is_an_error_result_not_a_refusal(
    host, contract
):
    host.plug(CAMERA_A)
    code, records = diagnostics.act("6-1", "check_comms", env=host.environment(FakeRealSense([])))
    assert_contract(contract, records)
    assert code == 0
    done = records[-1]
    assert (done["code"], done["severity"]) == ("ActionCompleted", "error")
    assert done["args"]["answered"] is False and "NotVisibleToSdk" not in done["message"]
    assert check(records, "identity")["code"] == "NotVisibleToSdk"


def test_check_comms_is_refused_while_a_camera_is_held(host):
    sdk = FakeRealSense([realsense(CAMERA_A, host.plug(CAMERA_A))])
    host.process(4187, RECORDER, holds=("video0",))
    code, records = diagnostics.act("6-1", "check_comms", env=host.environment(sdk))
    assert code == 3 and reason(records) == "BusyHeldBy" and sdk.loads == 0


# ----- the actions: update_firmware --------------------------------------------------------------
OLD, NEW = "5.16.0.1", "5.17.0.10"
IMAGE_NAME = "Signed_Image_UVC_5_17_0_10.bin"


def old_camera(host, **extra):
    return realsense(CAMERA_A, host.plug(CAMERA_A), firmware=OLD, recommended=NEW, **extra)


def offered(records):
    return {action["name"] for action in device_entity(records)["actions"]}


def test_update_firmware_is_offered_only_with_a_newer_recommendation_and_one_local_image(host):
    environment = host.environment(FakeRealSense([old_camera(host)]))
    assert "update_firmware" not in offered(diagnostics.diagnose(env=environment))  # no image yet
    host.add_firmware_image("Signed_Image_UVC_5_17_0_100.bin")  # 5.17.0.100 is not 5.17.0.10
    assert "update_firmware" not in offered(diagnostics.diagnose(env=environment))
    host.add_firmware_image(IMAGE_NAME)
    assert "update_firmware" in offered(diagnostics.diagnose(env=environment))
    host.add_firmware_image("D4XX_5.17.0.10_copy.bin")  # two candidates: refuse to choose
    assert "update_firmware" not in offered(diagnostics.diagnose(env=environment))


def test_update_firmware_is_not_offered_when_the_camera_is_current_or_nothing_is_recommended(host):
    host.add_firmware_image(IMAGE_NAME)
    current = realsense(CAMERA_A, host.plug(CAMERA_A), firmware=NEW, recommended=NEW)
    assert "update_firmware" not in offered(
        diagnostics.diagnose(env=host.environment(FakeRealSense([current])))
    )
    unrecommended = realsense(CAMERA_B, host.plug(CAMERA_B), firmware=OLD, recommended="")
    records = diagnostics.diagnose(env=host.environment(FakeRealSense([unrecommended])))
    assert "update_firmware" not in {
        action["name"] for action in device_entity(records, "6-2")["actions"]
    }


def test_update_firmware_flashes_the_recommended_image_through_rs_fw_update(host, contract):
    image = host.add_firmware_image(IMAGE_NAME)
    environment = host.environment(FakeRealSense([old_camera(host)]))
    code, records = diagnostics.act("6-1", "update_firmware", env=environment)
    assert code == 3 and reason(records) == "ConfirmRequired" and host.commands == []
    code, records = diagnostics.act("6-1", "update_firmware", "219323070276", env=environment)
    assert code == 3 and reason(records) == "ConfirmMismatch" and host.commands == []
    code, records = diagnostics.act("6-1", "update_firmware", "218622270111", env=environment)
    assert_contract(contract, records)
    assert code == 0 and records[0]["code"] == "ActionCompleted"
    assert host.commands == [
        (
            ["/usr/bin/rs-fw-update", "-s", "218622270111", "-f", str(image)],
            diagnostics.FIRMWARE_UPDATE_TIMEOUT_S,
        )
    ]
    # the cached (now stale) firmware fields are gone, the alias is not
    cached = json.loads(host.cache_path.read_text())["usb:8086:0b5b:219323070276"]
    assert cached["serial_number"] == "218622270111" and "firmware_version" not in cached


def test_update_firmware_reports_a_failed_flash_and_refuses_when_nothing_is_to_install(host):
    image = host.add_firmware_image(IMAGE_NAME)
    environment = host.environment(FakeRealSense([old_camera(host)]))
    host.command_result = (1, "Error: the image does not match the product")
    code, records = diagnostics.act("6-1", "update_firmware", "218622270111", env=environment)
    assert code == 1 and records[0]["code"] == "ActionFailed"
    assert "does not match the product" in records[0]["message"]
    image.unlink()
    host.commands.clear()
    code, records = diagnostics.act("6-1", "update_firmware", "218622270111", env=environment)
    assert code == 3 and reason(records) == "NotOffered" and host.commands == []


# ----- the actions: calibrate --------------------------------------------------------------------
@pytest.mark.parametrize(
    ("health", "wrote"),
    [
        ((0.60, 0.10), True),  # out of the good band, and better
        ((0.10, 0.05), False),  # already good: the stored calibration stays
        ((0.60, 0.70), False),  # not improved: the stored calibration stays
        ((-0.40, -0.10), True),  # the sign does not matter
    ],
)
def test_calibrate_writes_the_new_calibration_only_when_it_improves_a_poor_one(
    host, contract, health, wrote
):
    calibrator = FakeCalibrator(health)
    device = realsense(CAMERA_A, host.plug(CAMERA_A), calibrator=calibrator)
    environment = host.environment(FakeRealSense([device]))
    code, records = diagnostics.act("6-1", "calibrate", "218622270111", env=environment)
    assert_contract(contract, records)
    assert code == 0 and records[0]["code"] == "ActionCompleted"
    assert records[0]["args"]["wrote"] is wrote
    assert (records[0]["args"]["health_before"], records[0]["args"]["health_after"]) == health
    assert calibrator.runs == [
        (json.dumps(diagnostics.ON_CHIP_CONFIG), diagnostics.ON_CHIP_TIMEOUT_MS)
    ]
    assert (calibrator.tables, calibrator.written) == (([[7, 7, 7]], 1) if wrote else ([], 0))
    assert device.resets == 0 and host.commands == []


def test_calibrate_is_refused_without_the_serial_and_for_a_camera_that_cannot(host):
    calibrator = FakeCalibrator()
    device = realsense(CAMERA_A, host.plug(CAMERA_A), calibrator=calibrator)
    environment = host.environment(FakeRealSense([device]))
    assert diagnostics.act("6-1", "calibrate", env=environment)[0] == 3
    code, records = diagnostics.act("6-1", "calibrate", "219323070276", env=environment)
    assert code == 3 and reason(records) == "ConfirmMismatch" and calibrator.runs == []
    plain = realsense(CAMERA_B, host.plug(CAMERA_B))  # not an auto-calibrated device
    environment = host.environment(FakeRealSense([plain]))
    code, records = diagnostics.act("6-2", "calibrate", "128422270222", env=environment)
    assert code == 3 and reason(records) == "NotCalibratable"


# ----- the actions: open_console -----------------------------------------------------------------
def test_open_console_starts_the_viewer_detached_only_after_the_gates(host, contract):
    sdk = FakeRealSense([realsense(CAMERA_A, host.plug(CAMERA_A))])
    environment = host.environment(sdk)
    assert diagnostics.act("6-1", "open_console", env=environment)[0] == 3 and host.spawned == []
    code, records = diagnostics.act("6-1", "open_console", "218622270111", env=environment)
    assert_contract(contract, records)
    assert code == 0 and records[0]["args"]["pid"] == 4242
    assert host.spawned == [["/usr/bin/realsense-viewer"]]
    host.process(4242, ("/usr/bin/realsense-viewer",), comm="realsense-viewe")  # now it holds them
    code, records = diagnostics.act("6-1", "open_console", "218622270111", env=environment)
    assert code == 3 and reason(records) == "BusyHeldBy" and len(host.spawned) == 1


# ----- the actions: --dry-run --------------------------------------------------------------------
DRY_RUN_COMMANDS = {
    "reboot": ["driver_realsense.real.RealSenseCamera('218622270111').hardware_reset()"],
    "open_console": ["/usr/bin/realsense-viewer"],
}


@pytest.mark.parametrize("action", diagnostics.ACTION_NAMES)
def test_dry_run_prints_the_command_and_runs_nothing(host, action, monkeypatch):
    host.add_firmware_image(IMAGE_NAME)
    calibrator = FakeCalibrator()
    device = old_camera(host, calibrator=calibrator)
    sdk = FakeRealSense([device])
    monkeypatch.setitem(sys.modules, "pyrealsense2", sdk)
    environment = host.environment(sdk)
    diagnostics.diagnose(
        env=environment
    )  # one free live read: the cache learns the RealSense serial
    contexts = sdk.contexts
    code, records = diagnostics.act("6-1", action, "218622270111", dry_run=True, env=environment)
    assert code == 0 and len(records) == 1
    result = records[0]
    json.dumps(result)
    assert (result["schema"], result["record"]) == (diagnostics.SCHEMA, "action-result")
    assert (result["action"], result["dry_run"]) == (action, True)
    assert result["hardware_id"] == "usb:8086:0b5b:219323070276"
    assert result["command"] and all(isinstance(part, str) for part in result["command"])
    assert result["command_kind"] in ("argv", "sdk")
    assert result["danger"] == diagnostics.ACTION_BY_NAME[action]["danger"]
    if action in DRY_RUN_COMMANDS:
        assert result["command"] == DRY_RUN_COMMANDS[action]
    # nothing ran: no SDK query, reset, flash, calibration, viewer
    assert sdk.contexts == contexts
    assert (device.resets, calibrator.runs, host.commands, host.spawned) == (0, [], [], [])


def test_dry_run_of_update_firmware_is_the_exact_rs_fw_update_argv(host):
    image = host.add_firmware_image(IMAGE_NAME)
    environment = host.environment(FakeRealSense([old_camera(host)]))
    diagnostics.diagnose(env=environment)
    code, records = diagnostics.act("6-1", "update_firmware", dry_run=True, env=environment)
    result = records[0]
    assert code == 0 and result["command_kind"] == "argv"
    assert result["command"] == ["/usr/bin/rs-fw-update", "-s", "218622270111", "-f", str(image)]
    assert result["confirm_required"] is True and result["confirm_token"] == "218622270111"
    assert result["confirm_given"] is False
    states = {item["check"]: item["state"] for item in result["preconditions"]}
    assert states == {"camera_free": "pass", "update_available": "pass"}
    assert "5.17.0.10" in next(
        item["text"] for item in result["preconditions"] if item["check"] == "update_available"
    )


def test_dry_run_of_calibrate_names_the_sdk_calls_and_leaves_the_target_to_a_person(host):
    environment = host.environment(FakeRealSense([realsense(CAMERA_A, host.plug(CAMERA_A))]))
    code, records = diagnostics.act("6-1", "calibrate", dry_run=True, env=environment)
    result = records[0]
    assert code == 0 and result["command_kind"] == "sdk"
    assert result["command"][1].endswith(
        f"run_on_chip_calibration({json.dumps(diagnostics.ON_CHIP_CONFIG)!r}, "
        f"{diagnostics.ON_CHIP_TIMEOUT_MS})"
    )
    assert "<RealSense serial>" in result["command"][1]  # nothing learned yet: no SDK was asked
    states = {item["check"]: item["state"] for item in result["preconditions"]}
    assert states["target_in_view"] == "unknown"


def test_dry_run_reports_failing_preconditions_without_taking_anything(host):
    sdk = FakeRealSense([realsense(CAMERA_A, host.plug(CAMERA_A))])
    host.process(4187, RECORDER, holds=("video0",))
    host.process(4300, ("python", "act.py"))
    environment = host.environment(sdk)
    lock = camera_lock_file(host, CAMERA_A)
    with open(lock, "a") as other_act:
        fcntl.flock(other_act, fcntl.LOCK_EX | fcntl.LOCK_NB)
        info = lock.stat()
        # /proc/locks as the kernel writes it: who holds which device:inode (the fake proc has none)
        wanted = f"{os.major(info.st_dev):02x}:{os.minor(info.st_dev):02x}:{info.st_ino}"
        (host.proc_root / "locks").write_text(f"1: FLOCK  ADVISORY  WRITE 4300 {wanted} 0 EOF\n")
        code, records = diagnostics.act("6-1", "reboot", dry_run=True, env=environment)
    assert code == 0
    states = {item["check"]: item for item in records[0]["preconditions"]}
    detail = states["camera_free"]["detail"]
    assert states["camera_free"]["state"] == "fail" and "4187" in detail and "pid 4300" in detail, detail
    assert "bus_lock_free" not in states
    assert sdk.loads == 0


def test_dry_run_of_an_action_not_offered_is_refused(host):
    environment = host.environment(FakeRealSense([old_camera(host)]))  # no image on this machine
    code, records = diagnostics.act("6-1", "update_firmware", dry_run=True, env=environment)
    assert code == 3 and reason(records) == "NotOffered"
    code, records = diagnostics.act("6-1", "identify", dry_run=True, env=environment)
    assert code == 3 and reason(records) == "UnknownAction"


def test_the_cli_dry_run_flag_prints_one_action_result_line(host):
    environment = host.environment(FakeRealSense([realsense(CAMERA_A, host.plug(CAMERA_A))]))
    buffer = io.StringIO()
    argv = ["act", "--device", "6-1", "--action", "reboot", "--dry-run"]
    assert diagnostics.main(argv, env=environment, stream=buffer) == 0
    (line,) = buffer.getvalue().splitlines()
    assert json.loads(line)["record"] == "action-result"


# ----- the plugin process ------------------------------------------------------------------------
def test_the_cli_writes_one_contract_record_per_line(host, contract):
    sdk = FakeRealSense([realsense(CAMERA_A, host.plug(CAMERA_A))])
    buffer = io.StringIO()
    argv = ["diagnose", "--device", "6-1", "--period", "30"]
    assert diagnostics.main(argv, env=host.environment(sdk), stream=buffer) == 0
    lines = buffer.getvalue().splitlines()
    # device + 2 streams; identity, firmware, usb link, 3 setup rows + 2 stream checks
    assert len(lines) == 11
    records = [json.loads(line) for line in lines]
    assert_contract(contract, records)
    assert {record["expected_period_s"] for record in statuses(records)} == {30.0}
    buffer = io.StringIO()
    argv = ["act", "--device", "6-1", "--action", "reboot"]
    assert diagnostics.main(argv, env=host.environment(sdk), stream=buffer) == 3
    assert json.loads(buffer.getvalue())["code"] == "ActionRefused"


def test_describe_runs_as_a_plugin_process():
    # describe never imports pyrealsense2 (its version comes from package metadata): device-free.
    completed = subprocess.run(
        [sys.executable, "-m", "driver_realsense.diagnostics", "describe"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    lines = completed.stdout.splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["name"] == "intel_rgbd"


def test_the_plugin_declaration_runs_this_module_at_its_period():
    tomllib = pytest.importorskip("tomllib")
    if not PLUGIN_TOML.is_file():
        pytest.skip("io-diagnostics plugins.d/intel_rgbd.toml is not on this machine")
    declared = tomllib.loads(PLUGIN_TOML.read_text())
    command = declared["command"]
    if "intel_rgbd.diagnostics" in command:
        # WHY (lift to driver_realsense, 2026-12-10): io-diagnostics still runs the bam_ws intel_rgbd copy; the
        # declaration moves to this package in the caller-switch step, and this test then checks it again.
        pytest.skip("io-diagnostics plugins.d/intel_rgbd.toml still runs bam_ws intel_rgbd (callers not switched)")
    assert declared["name"] == "intel_rgbd"
    assert command[-3:] == ["python", "-m", "driver_realsense.diagnostics"]
    project = Path(command[command.index("--project") + 1])
    assert project == Path(declared["cwd"])
    assert (project / "src" / "driver_realsense" / "diagnostics.py").is_file()
    # WHY both spellings: the host accepts `period`/`timeout` and writes `period_s`/`timeout_s` (2026-10-22)
    period = declared.get("period_s", declared.get("period"))
    timeout = declared.get("timeout_s", declared.get("timeout"))
    assert period == DIAGNOSE_PERIOD_S and timeout > 0
