"""driver_realsense diagnostics: the IO diagnostics plugin for Intel RealSense cameras (USB 8086:0b*).

    python -m driver_realsense.diagnostics describe
    python -m driver_realsense.diagnostics diagnose [--device ID] [--parent PATH] [--passive]
    python -m driver_realsense.diagnostics act --device ID --action check_comms
    python -m driver_realsense.diagnostics act --device ID --action reboot --confirm SERIAL [--dry-run]
    python -m driver_realsense.diagnostics act --device ID --action set_config --key color.gain --value 40 --confirm SERIAL
    python -m driver_realsense.diagnostics act --device ID --action reset_config [--key K] --to default --confirm SERIAL

It speaks the IO diagnostics plugin boundary (io-diagnostics ``docs/build-plan-v1.md``, "Plugin
boundary"): JSON lines on stdout, each a diagnostics record v0 (io-diagnostics
``contract/record.py``, ``"diagnostics-record/0"``) tagged by its ``record`` key. WHY it does not
import io-diagnostics: a plugin runs in its driver's own uv env, so the records are written here in
the contract's canonical encoding (a field equal to its default is left out, ``level`` is always
written) and ``tests/test_diagnostics_plugin.py`` parses every line back with the contract itself.
The actions use the cross-driver vocabulary (io-diagnostics ``docs/actions-vocabulary-v0.1.md``):
same machine name and label as every other driver.

One ``diagnose`` reports, per camera:

- Entities: the camera (``kind`` device, ``via`` its USB port, ``hardware_id``
  ``usb:8086:<pid>:<USB serial>``, ``identity.serial_number`` = the RealSense serial) and its
  colour and depth streams (``part_of`` the camera).
- Checks: ``identity`` (the SDK sees it; both serials, firmware, USB type, physical port),
  ``firmware`` (installed vs the SDK's recommended: only a known-newer recommendation is an
  ``UpdateAvailable`` warn; no recommendation at all is OK, with the installed version kept),
  ``usb link`` (``Usb2Link`` warn for a USB 3 camera on a USB 2 link), the passive setup checks
  (``setup: udev rules``, ``setup: node access``, ``setup: pyrealsense2``, each warn with its
  ``fix`` command) and one per stream (the profile driver_realsense configures and its expected rate).
- ``identity.model_id``: the robotparts part id (``realsense-d405``), only for a model read from
  sysfs or the SDK that has a frozen id; empty otherwise.

The rules that keep it from hurting anything:

- **Two serials.** A D405's USB descriptor serial (219323070276) is not its RealSense serial
  (2186222...). The USB serial is what every observer reads from sysfs, so it is the
  ``hardware_id``; the RealSense serial is identity. They are paired only through the SDK's
  ``physical_port`` (the sysfs path of the camera's video node) or an exact serial match, never by
  elimination, and the pairing is cached so a busy camera still has its name.
- **Never a stream.** The SDK is asked through ``rs.context().query_devices()`` and
  ``camera_info`` only, and, for a record-0.2 host (``IO_DIAGNOSTICS_RECORD_VERSION``), each camera's options
  read idle through its sensors (``driver_realsense.device``: no ``rs.config``, no ``rs.pipeline``), inside the
  same gates. They are the Configuration tab's ``config`` records (io-diagnostics docs/state-config-v1.md
  sections 2 and 8, the shapes of its camera_twins fixture): ``group`` the sensor, ``type`` bool / float,
  ``range``, the device's own ``default``; read-only options are not settings. No ``stored``: a RealSense keeps
  options in RAM until a power cycle, so there is nothing to Save and no ``persist_config``.
- **Busy means hands off, per camera** (2026-12-10; ``camera_free_holders`` has the WHY). A camera
  another process holds (its video or usbfs node) reports ``BusyHeldBy``: its info and options are
  not read and no action touches it. The other cameras are still read and configured, so the side
  camera works while the overhead streams. realsense-viewer holds every camera; with every camera
  held the SDK is not even loaded. Enumerating still lists the held camera (the SDK builds every
  device it lists). The passive USB link check always runs.
- **One lock per camera, never the rack's.** The SDK is asked about a camera only while this process
  holds that camera's own lock (``camera_lock``: ``~/.cache/intel_rgbd/locks/camera.<USB serial>.lock``,
  ``LOCK_NB``; held = skip with ``CameraLockHeld``): SHARED for a read, so two readers never refuse
  each other; EXCLUSIVE for ``act`` and a stream start, so two acts on ONE camera never interleave.
  The other cameras are untouched. WHY not the rack bus lock (2026-12-12, io-monitor stream-latency
  report): that is the CAN bus's interlock, and driver_moteus' fdcanusb owner holds it EXCLUSIVE for
  its whole life, so the D405 showed no frames whenever the fdcanusb deployment ran. A camera on USB
  shares nothing with a CAN bus; ``camera_lock`` has the history.
- **Actions** (``check_comms``, ``check_firmware``, ``update_firmware``, ``calibrate``,
  ``reboot``, ``open_console``) run only through ``act``. Every one but the two queries needs
  ``--confirm <RealSense serial>``, read live and compared before anything is touched. ``--dry-run``
  runs nothing and prints one ``action-result`` line whose ``command`` is what the button would
  run. There is no ``identify``: a D400 has no LED and the SDK has no identify call.

- **Config writes** (record 0.2): ``set_config --key K --value V`` and ``reset_config [--key K]
  --to default|stored`` (``stored`` = what a power cycle leaves = the defaults; ``expected`` is refused: no
  deployment record names a RealSense option yet). Same gates and ``--confirm <RealSense serial>`` as the
  actions above; the device's own range refuses, its step snaps (``options.quantize_checked``), and the plugin
  prints the ``config`` records it then reads back plus ``ConfigSet`` (exit 0) or ``ConfigRejected`` (exit 1).

Exit codes: 0 = ran (the records carry the verdict), 3 = an action was refused, 1 = an action
failed (``ConfigRejected`` included), 2 = usage.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import importlib
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

from . import __version__
from .device import (
    OptionReading,
    RealSenseDevice,
    describe_device,
    port_from_physical_port,
)
from .options import OptionError
from .real import RealSenseCamera, _load_pyrealsense2
from .records import RgbdConfig

# io-diagnostics contract/record.py SCHEMA; the tests pin it to the contract's.
SCHEMA = "diagnostics-record/0"
PLUGIN = "intel_rgbd"  # WHY kept: the RobotDx plugin id robotparts parts and io-diagnostics key on
OK, WARN, ERROR, UNKNOWN = "ok", "warn", "error", "unknown"

INTEL_VENDOR_ID = "8086"
# WHY "0b": the RealSense family this plugin claims (D435 0b07, D435i 0b3a, D405 0b5b, D455 0b5c,
# L515 0b64). Every one of them is a USB 3 device, which is what makes a USB 2 link a warning.
REALSENSE_PRODUCT_PREFIX = "0b"
KNOWN_MODELS = {"0b07": "D435", "0b3a": "D435i", "0b5b": "D405", "0b5c": "D455", "0b64": "L515"}
USB3_MIN_SPEED_MBPS = 5000
USB_GENERATIONS = {5000: "USB 3.2 Gen 1", 10000: "USB 3.2 Gen 2", 20000: "USB 3.2 Gen 2x2"}
# A USB device like 6-2 or 7-1.1.3, never an interface (6-2:1.0).
PORT_NAME = re.compile(r"^\d+-[\d.]+$")

# The host polls diagnose this often (io-diagnostics plugins.d/intel_rgbd.toml ``period``) and
# every status promises it. WHY a minute: each live query briefly holds the camera's lock and its
# RealSense nodes; identity and firmware change only on a replug or a flash.
DIAGNOSE_PERIOD_S = 60.0
# The kernel enumerated it this recently: uvcvideo may not be bound yet, so an SDK miss is not news.
ENUMERATION_GRACE_S = 5.0
# WHY its own directory, not the rack's ~/.cache/rack-commissioning (camera_lock has the history): nothing a camera
# locks may be confused with, or wait on, the CAN bus's interlock.
CAMERA_LOCK_DIR = Path.home() / ".cache" / "intel_rgbd" / "locks"
ALIAS_CACHE = Path.home() / ".cache" / "intel_rgbd" / "diagnostics-aliases.json"
# The camera_holders rule: a running viewer holds every RealSense.
VIEWER_NAMES = ("realsense-viewer",)

# camera_info fields read per device: identity and versions only, never an option or a profile.
SDK_FIELDS = (
    "name",
    "serial_number",
    "asic_serial_number",
    "firmware_version",
    "recommended_firmware_version",
    "usb_type_descriptor",
    "physical_port",
    "product_id",
    "product_line",
    "firmware_update_id",
    "connection_type",
)

CAMERA_FREE = ["camera_free", "No other process holds a RealSense and realsense-viewer is closed"]
UPDATE_AVAILABLE = [
    "update_available",
    "The SDK recommends a newer firmware ({latest}) than installed",
]
# WHY not passive: no sensor can see a target. The host shows this precondition as "can't tell"
# (unknown), which is the truth: the person who clicks confirms it.
TARGET_IN_VIEW = [
    "target_in_view",
    "A textured, well-lit target fills the camera's view and nothing else holds the camera",
]
# Field order and names are contract/record.py ``Action``'s. Names and titles are the cross-driver
# vocabulary's (io-diagnostics docs/actions-vocabulary-v0.1.md): the tests read the titles from it.
ACTIONS: tuple[dict[str, Any], ...] = (
    {
        "name": "check_comms",
        "title": "Check communication",
        "description": "Ask the SDK which RealSense cameras answer (enumerate) and read this one's "
        "camera_info (no stream, no option read), while no other process holds a RealSense and the "
        "bus lock is free.",
        "danger": "query",
        "scope": "device",
        "confirm": "",
        "preconditions": [CAMERA_FREE],
        # WHY touches, not passive: enumerating asks the camera (the SDK opens its nodes).
        "kind": "touches",
    },
    {
        "name": "check_firmware",
        "title": "Check firmware",
        "description": "Read the installed and the SDK's recommended firmware through camera_info "
        "(no stream, no option read), while no other process holds a RealSense and the bus lock "
        "is free.",
        "danger": "query",
        "scope": "device",
        "confirm": "",
        "preconditions": [CAMERA_FREE],
        "kind": "touches",
    },
    {
        "name": "update_firmware",
        "title": "Update firmware…",
        "description": "rs-fw-update with the SDK-recommended image, which must already sit in "
        "~/.cache/intel_rgbd/firmware (this plugin downloads nothing). The camera flashes and "
        "re-enumerates; every stream stops and every option returns to its firmware default. "
        "Offered only when the recommended version is newer than the installed one and its image "
        "is present.",
        "danger": "changes",
        "scope": "device",
        "confirm": "Update {name} ({serial}) to firmware {latest}? Do not unplug it: it flashes, "
        "re-enumerates, and every option returns to its firmware default.",
        "preconditions": [CAMERA_FREE, UPDATE_AVAILABLE],
        "kind": "changes",
    },
    {
        "name": "calibrate",
        "title": "Run calibration…",
        "description": "The SDK's on-chip self-calibration (auto_calibrated_device."
        "run_on_chip_calibration). Nothing moves. The result replaces the camera's stored "
        "calibration only when its health factor was out of the good band and improved.",
        "danger": "changes",
        "scope": "device",
        "confirm": "Run on-chip self-calibration on {name} ({serial})? A textured, well-lit target "
        "must fill its view and nothing else may hold the camera; the camera's stored calibration "
        "is rewritten when the result improves it.",
        "preconditions": [CAMERA_FREE, TARGET_IN_VIEW],
        "kind": "changes",
    },
    {
        "name": "reboot",
        "title": "Reboot…",
        "description": "RealSenseCamera.hardware_reset(): the camera drops off USB for about 3 s, "
        "re-enumerates, and every option returns to its firmware default (measured on the D435: "
        "exposure 250 -> 166, auto-exposure back on). Anything streaming from it must start again.",
        "danger": "interrupts",
        "scope": "device",
        "confirm": "Reboot {name} ({serial})? It drops off USB for about 3 s and every "
        "option returns to its firmware default.",
        "preconditions": [CAMERA_FREE],
        "kind": "changes",
    },
    {
        "name": "open_console",
        # WHY "Open console": the vocabulary's label for this name on every driver; the description
        # names the tool (realsense-viewer here, tview on a moteus).
        "title": "Open console",
        "description": "Start realsense-viewer, the vendor's own console, detached. It holds every "
        "RealSense until it is closed, so every stream and recorder must be stopped first.",
        "danger": "interrupts",
        "scope": "device",
        "confirm": "Open realsense-viewer for {name} ({serial})? It holds every RealSense until "
        "you close it.",
        "preconditions": [CAMERA_FREE],
        "kind": "changes",
    },
)
ACTION_NAMES = tuple(action["name"] for action in ACTIONS)
ACTION_BY_NAME = {action["name"]: action for action in ACTIONS}
# v0.2 (io-diagnostics docs/state-config-v1.md section 8): the Configuration tab's writes, registered only for a host that
# says record 0.2 or later. WHY no persist_config: a RealSense keeps its options in RAM, there is nothing to save.
# Titles are the vocabulary's (contract/record.py); scope device as the camera_twins fixture's (one entity per camera).
CONFIG_ACTIONS: tuple[dict[str, Any], ...] = (
    {
        "name": "set_config",
        "title": "Set configuration…",
        "description": "Set one option live on the idle camera (no stream), through its sensor: the device's range "
        "refuses, its step snaps, and the value read back is reported. The camera keeps it until a power cycle, a "
        "reboot, or the next driver start that names that option.",
        "danger": "changes",
        "scope": "device",
        "confirm": "Set an option on {name} ({serial})?",
        "preconditions": [CAMERA_FREE],
        "kind": "changes",
    },
    {
        "name": "reset_config",
        "title": "Reset configuration…",
        "description": "Put one option (or, with no key, every option) back to the device's own default, live.",
        "danger": "changes",
        "scope": "device",
        "confirm": "Reset options on {name} ({serial})?",
        "preconditions": [CAMERA_FREE],
        "kind": "changes",
    },
)
CONFIG_ACTION_NAMES = tuple(action["name"] for action in CONFIG_ACTIONS)
RECORD_VERSION_ENV = "IO_DIAGNOSTICS_RECORD_VERSION"
RECORD_FD_ENV = "IO_DIAGNOSTICS_RECORD_FD"  # io-diagnostics docs/runs-v1.md section 3
# WHY camera_free alone (2026-12-12): bus_lock_free is the rack's CAN bus lock, which a camera never needs (camera_lock)
CONFIG_WRITE = {"gates": ["camera_free"]}
RESET_TARGETS = ("default", "stored", "expected")


def speaks_config(record_version: str) -> bool:
    """Whether the host reads record 0.2 (``config`` records, the config actions): ``"0.2"`` and later."""

    try:
        return tuple(int(part) for part in str(record_version).split(".")[:2]) >= (0, 2)
    except ValueError:
        return False


def registered_actions(record_version: str) -> tuple[dict[str, Any], ...]:
    return ACTIONS + (CONFIG_ACTIONS if speaks_config(record_version) else ())

# WHY only D405: the RobotParts agent has frozen no other RealSense id yet (actions-vocabulary
# "Identity: model_id"); a model without an entry reports an empty id, never a guess.
MODEL_IDS = {"D405": "realsense-d405"}
FIRMWARE_DIR = Path.home() / ".cache" / "intel_rgbd" / "firmware"
FIRMWARE_UPDATE_TOOL = "rs-fw-update"
FIRMWARE_UPDATE_TIMEOUT_S = 300.0
VIEWER_TOOL = "realsense-viewer"
# WHY these numbers: speed 3 is the slowest, most accurate on-chip scan and scan parameter 0 the
# intrinsic one (the viewer's defaults); a health factor inside +-0.25 is the viewer's "good" band.
ON_CHIP_CONFIG = {"speed": 3, "scan parameter": 0}
ON_CHIP_TIMEOUT_MS = 120_000
ON_CHIP_HEALTH_GOOD = 0.25
UDEV_RULES_DIRS = (
    Path("/lib/udev/rules.d"),
    Path("/usr/lib/udev/rules.d"),
    Path("/etc/udev/rules.d"),
)
UDEV_FIX = (
    "sudo apt install librealsense2-udev-rules "
    "&& sudo udevadm control --reload-rules && sudo udevadm trigger"
)


# ----- records: the contract's canonical encoding ------------------------------------------------
def _compact(fields: dict[str, Any], required: Iterable[str] = ()) -> dict[str, Any]:
    """Leave out every field equal to its contract default (record.py ``_fields``)."""

    keep = set(required)
    return {
        key: value
        for key, value in fields.items()
        if key in keep or value not in (None, "", [], {}, ())
    }


def _measurement(key: str, value: float | None, unit: str = "", **limits: float) -> dict[str, Any]:
    return _compact({"key": key, "value": value, "unit": unit, **limits}, required=("key",))


def _status(
    *,
    level: str,
    name: str,
    message: str,
    path: str,
    hardware_id: str,
    stamp: float,
    period: float,
    code: str = "",
    values: Sequence[tuple[str, Any]] = (),
    measurements: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    fields = {
        "level": level,
        "name": name,
        "message": message,
        "hardware_id": hardware_id,
        "values": [
            {"key": key, "value": str(value)} for key, value in values if value not in (None, "")
        ],
        "path": path,
        "code": "" if level == OK else code,
        "stamp": stamp,
        "expected_period_s": period,
        "source": PLUGIN,
        "measurements": list(measurements),
    }
    return {"schema": SCHEMA, "record": "status", **_compact(fields, required=("level",))}


def _entity(
    *,
    path: str,
    name: str,
    kind: str,
    via: str | None = None,
    part_of: str | None = None,
    hardware_id: str = "",
    identity: dict[str, str] | None = None,
    actions: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    fields = {
        "path": path,
        "name": name,
        "kind": kind,
        "via": via,
        "part_of": part_of,
        "hardware_id": hardware_id,
        "identity": identity or {},
        "owner": PLUGIN,
        "actions": list(actions),
    }
    return {"schema": SCHEMA, "record": "entity", **_compact(fields, required=("path",))}


def _event(
    *,
    code: str,
    stamp: float,
    severity: str,
    message: str,
    path: str = "",
    hardware_id: str = "",
    args: dict[str, Any] | None = None,
) -> dict[str, Any]:
    fields = {
        "code": code,
        "stamp": stamp,
        "severity": None if severity == "info" else severity,  # "info" is the contract default
        "message": message,
        "path": path,
        "hardware_id": hardware_id,
        "args": args or {},
        "source": PLUGIN,
    }
    return {"schema": SCHEMA, "record": "event", **_compact(fields, required=("code",))}


def _action_fields(action: dict[str, Any]) -> dict[str, Any]:
    fields = dict(action)
    if fields.get("kind") == "changes":
        fields["kind"] = None  # the contract's default gate class: omitted like every default
    return _compact(fields, required=("name", "title", "description", "danger", "scope", "confirm"))


# ----- passive: what sysfs and /proc say ---------------------------------------------------------
def _probe_pyrealsense2() -> str:
    """Import pyrealsense2 (no context, so no camera is touched); its version, or ImportError."""

    return str(getattr(_load_pyrealsense2(), "__version__", "") or "")


def _can_read_write(node: Path) -> bool:
    return os.access(node, os.R_OK | os.W_OK)  # an access(2) check: the node is never opened


def _node_group(node: Path) -> tuple[str, bool]:
    """``(group name, this user is in it)`` of a device node; ``("", True)`` when unreadable."""

    try:
        gid = node.stat().st_gid
    except OSError:
        return "", True
    try:
        import grp

        name = grp.getgrgid(gid).gr_name
    except (ImportError, KeyError):
        name = str(gid)
    return name, gid in {*os.getgroups(), os.getgid()}


def _run_command(argv: Sequence[str], timeout_s: float) -> tuple[int, str]:
    completed = subprocess.run(
        list(argv),
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
        stdin=subprocess.DEVNULL,
    )
    return completed.returncode, (completed.stdout + completed.stderr).strip()


def _spawn_detached(argv: Sequence[str]) -> int:
    process = subprocess.Popen(
        list(argv),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,  # the console outlives this plugin process
    )
    return process.pid


@dataclass
class Environment:
    """Where the plugin looks and what it calls: this machine by default, fakes in the tests."""

    sys_root: Path = Path("/sys")
    dev_root: Path = Path("/dev")
    proc_root: Path = Path("/proc")
    lock_dir: Path = CAMERA_LOCK_DIR  # one lock file per camera (camera_lock); never the rack's bus lock
    cache_path: Path = ALIAS_CACHE
    firmware_dir: Path = FIRMWARE_DIR
    udev_rules_dirs: tuple[Path, ...] = UDEV_RULES_DIRS
    # Raises ImportError (RealSenseDependencyError) when pyrealsense2 is missing.
    load_sdk: Callable[[], Any] = _load_pyrealsense2
    # The passive setup check: import only (no context), the version or ImportError.
    probe_sdk: Callable[[], str] = _probe_pyrealsense2
    can_access: Callable[[Path], bool] = _can_read_write
    node_group: Callable[[Path], tuple[str, bool]] = _node_group
    which: Callable[[str], str | None] = shutil.which
    run_command: Callable[[Sequence[str], float], tuple[int, str]] = _run_command
    spawn: Callable[[Sequence[str]], int] = _spawn_detached
    clock: Callable[[], float] = time.time
    own_pid: int = field(default_factory=os.getpid)
    # The record version the host reads (``IO_DIAGNOSTICS_RECORD_VERSION``); 0.2 adds config records and writes.
    record_version: str = field(default_factory=lambda: os.environ.get(RECORD_VERSION_ENV) or "0.1")


@dataclass(frozen=True)
class UsbCamera:
    """One RealSense as the kernel shows it (sysfs only: nothing here talks to the camera)."""

    port: str  # "6-2"
    device_dir: Path  # the resolved sysfs device directory
    product_id: str  # "0b5b"
    usb_serial: str  # the USB iSerial descriptor: NOT the RealSense serial
    product: str  # "Intel(R) RealSense(TM) Depth Camera 405"
    speed_mbps: float | None  # sysfs ``speed``: 480 = USB 2, 5000 = USB 3.2 Gen 1
    usb_version: str  # sysfs ``version``, the bcdUSB of the current link: "3.2", "2.1"
    plugged_at: float | None  # when the kernel created the sysfs node (epoch s)
    video_nodes: tuple[Path, ...] = ()
    usb_node: Path | None = None  # /dev/bus/usb/BBB/DDD

    @property
    def model(self) -> str:
        found = re.search(r"Depth Camera (\w+)", self.product)
        if found:
            return f"D{found[1]}"
        return KNOWN_MODELS.get(self.product_id, f"RealSense {self.product_id}")

    @property
    def slug(self) -> str:
        return re.sub(r"[^a-z0-9]+", "-", self.model.lower()).strip("-")

    @property
    def hardware_id(self) -> str:
        # The record spec's rule 4: what sysfs shows, so the OS observer computes the same string.
        # WHY @port without a serial: io_facts.skeleton writes usb:<vid>:<pid>@<port> then, and the
        # host attaches these records to its device row by an exact hardware_id match.
        if not self.usb_serial:
            return f"usb:{INTEL_VENDOR_ID}:{self.product_id}@{self.port}"
        return f"usb:{INTEL_VENDOR_ID}:{self.product_id}:{self.usb_serial}"

    @property
    def label(self) -> str:
        # WHY "usb-" in every check name: the RealSense serial differs, and a name that says which
        # serial it is cannot be misread. Stable for the device's life, so the host's
        # (path, name) key never forks when the SDK serial is learned.
        return f"{self.model} usb-{self.usb_serial or self.port}"

    def default_parent(self) -> str:
        return f"host/usb-{self.port}"

    def default_path(self) -> str:
        return f"{self.default_parent()}/{self.slug}-{self.usb_serial or self.port}"

    def nodes(self) -> tuple[Path, ...]:
        # WHY the usbfs node too: an SDK built on libusb (RSUSB) holds it instead of a video node.
        return self.video_nodes + ((self.usb_node,) if self.usb_node else ())


def _read(path: Path) -> str:
    try:
        return path.read_text(errors="replace").strip()
    except OSError:
        return ""


def _number(text: str) -> float | int | None:
    try:
        value = float(text)
    except ValueError:
        return None
    return int(value) if value.is_integer() else value


def _usb_version(text: str) -> str:
    """sysfs ``version`` (" 3.20", bcdUSB) -> "3.2", the spelling of usb_type_descriptor."""

    major, _, minor = text.strip().partition(".")
    return f"{major}.{minor.rstrip('0') or '0'}" if major and minor else text.strip()


def _port_order(port: str) -> list[int]:
    return [int(part) for part in re.split(r"[-.]", port) if part.isdigit()]


def list_cameras(env: Environment) -> list[UsbCamera]:
    """Every enumerated USB device with vendor 8086 and product 0b**, by port. Reads sysfs only."""

    devices_dir = env.sys_root / "bus" / "usb" / "devices"
    video_class = env.sys_root / "class" / "video4linux"
    video_devices = []
    if video_class.is_dir():
        for entry in sorted(video_class.glob("video*")):
            video_devices.append((entry.name, os.path.realpath(entry / "device")))
    entries = []
    if devices_dir.is_dir():
        entries = sorted(devices_dir.iterdir(), key=lambda entry: _port_order(entry.name))
    cameras = []
    for link in entries:
        if not PORT_NAME.match(link.name):
            continue
        vendor, product_id = _read(link / "idVendor").lower(), _read(link / "idProduct").lower()
        if vendor != INTEL_VENDOR_ID or not product_id.startswith(REALSENSE_PRODUCT_PREFIX):
            continue
        device_dir = Path(os.path.realpath(link))
        busnum, devnum = _number(_read(link / "busnum")), _number(_read(link / "devnum"))
        usb_node = None
        if busnum and devnum:
            usb_node = env.dev_root / "bus" / "usb" / f"{int(busnum):03d}" / f"{int(devnum):03d}"
        try:
            plugged_at = link.lstat().st_mtime  # io_facts.usb: the kernel's enumeration time
        except OSError:
            plugged_at = None
        video_nodes = tuple(
            env.dev_root / name
            for name, target in video_devices
            if target.startswith(str(device_dir) + os.sep)
        )
        cameras.append(
            UsbCamera(
                port=link.name,
                device_dir=device_dir,
                product_id=product_id,
                usb_serial=_read(link / "serial"),
                product=_read(link / "product"),
                speed_mbps=_number(_read(link / "speed")),
                usb_version=_usb_version(_read(link / "version")),
                plugged_at=plugged_at,
                video_nodes=video_nodes,
                usb_node=usb_node,
            )
        )
    return cameras


def scan_holders(cameras: Sequence[UsbCamera], env: Environment) -> dict[str, list[str]]:
    """``{port: ["pid 4187 python", ...]}``: every OTHER process holding one of the camera's nodes.

    bam_rack_twin's ``camera_holders`` rule, per camera and with the usbfs node added. A running
    realsense-viewer (by its executable's own name, so a shell that merely mentions it is not a
    viewer) holds every camera.
    """

    camera_of_node = {
        os.path.realpath(node): camera.port for camera in cameras for node in camera.nodes()
    }
    holders: dict[str, list[str]] = {camera.port: [] for camera in cameras}
    viewers: list[str] = []
    try:
        processes = list(env.proc_root.iterdir())
    except OSError:
        processes = []
    for process in processes:
        if not process.name.isdigit() or int(process.name) == env.own_pid:
            continue
        try:
            argv0 = (process / "cmdline").read_bytes().split(b"\0")[0].decode(errors="replace")
            if Path(argv0).name in VIEWER_NAMES:
                viewers.append(f"pid {process.name} {Path(argv0).name}")
                continue
            held = set()
            for descriptor in (process / "fd").iterdir():
                port = camera_of_node.get(os.path.realpath(descriptor))
                if port is not None:
                    held.add(port)
        except OSError:  # gone, or another user's process: its fds are not ours to read
            continue
        if held:
            who = f"pid {process.name} {_read(process / 'comm') or Path(argv0).name}"
            for port in held:
                holders[port].append(who)
    for names in holders.values():
        names.extend(viewers)
    return holders


def camera_free_holders(camera: UsbCamera, env: Environment) -> list[str]:
    """Who holds THIS camera (its video and usbfs nodes, matched by its USB port), plus a running realsense-viewer,
    which opens every RealSense: the ``camera_free`` gate. Empty = free.

    WHY per camera, not "any RealSense on the host" (dispatcher decision, 2026-12-10, Milestone 1 "Connected"): the
    pilot cell streams the overhead D435 continuously, and configuring the side D435 must not need the overhead
    stopped. What the SDK itself still forces host-wide: ``rs.context().query_devices()`` builds a device object for
    EVERY RealSense it lists, so the held camera is still enumerated (its camera_info read at construction, a few
    control transfers on its nodes, no stream and no option). librealsense lets a second process do that beside a
    streaming one (realsense-viewer lists a camera another process streams); NOT YET RUN on the two real D435s
    (hardware off 2026-12-10). Nothing beyond enumeration touches a held camera: no option read, no write, no reset.
    Another process's act on the same camera during the query is kept out by that camera's own lock (``camera_lock``).
    """

    return scan_holders([camera], env)[camera.port]


class CameraLockHeld(Exception):
    """Another process holds this camera's own lock (an act, or a stream starting, on the SAME camera).
    ``args[0]`` names the holders."""


def camera_key(camera: UsbCamera) -> str:
    """What names one camera's lock: its USB descriptor serial (the device key's), else its USB port."""

    return camera.usb_serial or camera.port


def camera_lock_path(lock_dir: Path, key: str) -> Path:
    """The lock file of the camera ``key`` names (:func:`camera_key`): ``<lock_dir>/camera.<key>.lock``."""

    return lock_dir / f"camera.{re.sub(r'[^A-Za-z0-9._-]', '_', key)}.lock"


def _lock_holders(lock_path: Path, proc_root: Path) -> list[str]:
    """Who holds ``lock_path``, read from /proc/locks (never by taking the lock)."""

    try:
        info = lock_path.stat()
        lines = (proc_root / "locks").read_text().splitlines()
    except OSError:
        return []
    wanted = f"{os.major(info.st_dev):02x}:{os.minor(info.st_dev):02x}:{info.st_ino}"
    holders = []
    for line in lines:
        fields = line.split()
        if "->" not in fields and len(fields) >= 6 and fields[5] == wanted:
            holders.append(f"pid {fields[4]} {_read(proc_root / fields[4] / 'comm') or '?'}")
    return holders


def camera_lock_holders(camera: UsbCamera, env: Environment) -> list[str]:
    """Who holds ``camera``'s own lock right now, read from /proc/locks (never by taking it)."""

    return _lock_holders(camera_lock_path(env.lock_dir, camera_key(camera)), env.proc_root)


@contextlib.contextmanager
def camera_lock(camera: UsbCamera, env: Environment, *, shared: bool = False) -> Iterator[str]:
    """Hold ``camera``'s own lock for one query, write or stream start: ``LOCK_SH | LOCK_NB`` for a read (``shared``),
    else ``LOCK_EX | LOCK_NB``. Raises ``CameraLockHeld`` (never waits) when another process holds it the other way.

    WHY one lock per camera and never the rack bus lock (2026-12-12; io-monitor reports/stream-latency-2026-12-11.html):
    this driver used to take ``~/.cache/rack-commissioning/bus.lock`` (SHARED for a read, EXCLUSIVE for an act or a
    stream start) so that a rack session, which takes it before its recorder opens a camera, refused up front. That
    lock is the CAN bus's interlock: since 2026-12-11 driver_moteus' fdcanusb owner holds it EXCLUSIVE for its whole
    life (``driver_moteus_owner.launch.hold_rack_locks``: no second opener of the tty), so the D405's owner never read
    its identity, never started a stream, and showed no frames whenever the fdcanusb deployment ran, on both like_keras
    backends. A camera on USB shares nothing with a CAN bus. What the lock still has to do is per camera: two acts on
    ONE camera (a firmware flash, a reset, a stream start) must not interleave, while reads share and every other
    camera is untouched. A process that already streams a camera holds its nodes, which every other process's
    ``camera_free`` gate sees, so the lock is held only around the act itself.

    WHY shared readers cannot starve a writer: every writer takes the lock exclusive and non-blocking and refuses (a
    retry is the caller's), and a read holds it for one SDK query (about a second) once per DIAGNOSE_PERIOD_S.
    """

    lock_path = camera_lock_path(env.lock_dir, camera_key(camera))
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    # "a": never truncates a file another process locks
    with open(lock_path, "a") as handle:
        try:
            fcntl.flock(handle, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        except BlockingIOError:
            holders = ", ".join(_lock_holders(lock_path, env.proc_root)) or "another process"
            raise CameraLockHeld(holders) from None
        try:
            yield "held"
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


# ----- setup: what is installed and permitted, passive -------------------------------------------
@dataclass(frozen=True)
class SetupProbe:
    """Machine-wide setup facts, read once per run (no camera is opened for any of them)."""

    rules: tuple[Path, ...]  # the librealsense udev rules files found
    sdk_version: str  # pyrealsense2 imported in this env: its version
    sdk_error: str  # "" when it imported


@dataclass(frozen=True)
class SetupCheck:
    """One passive setup status of one camera; ``fix`` is the command that cures a non-OK."""

    name: str
    level: str
    message: str
    code: str = ""
    values: tuple[tuple[str, Any], ...] = ()


def probe_setup(env: Environment) -> SetupProbe:
    rules: list[Path] = []
    for directory in env.udev_rules_dirs:
        # WHY not mipi: that rules file is for the MIPI (CSI) cameras, not USB ones.
        rules += [
            rule for rule in sorted(directory.glob("*realsense*.rules")) if "mipi" not in rule.name
        ]
    try:
        version, error = env.probe_sdk(), ""
    except Exception as exc:  # noqa: BLE001 - WHY: a broken .so is a finding, not a crash
        version, error = "", f"{type(exc).__name__}: {exc}"
    return SetupProbe(tuple(rules), version, error)


def setup_checks(camera: UsbCamera, probe: SetupProbe, env: Environment) -> list[SetupCheck]:
    """The record spec's setup rows: udev rules, node access, pyrealsense2 (the USB link is the
    existing ``usb link`` check). Each non-OK row carries the ``fix`` command."""

    checks = []
    if probe.rules:
        message = f"librealsense udev rules present ({probe.rules[0]})"
        checks.append(SetupCheck("setup: udev rules", OK, message))
    else:
        searched = ", ".join(str(directory) for directory in env.udev_rules_dirs)
        message = (
            f"no librealsense udev rules in {searched}: a non-root user may not open the camera"
        )
        values = (("fix", UDEV_FIX),)
        checks.append(SetupCheck("setup: udev rules", WARN, message, "UdevRulesMissing", values))

    existing = [node for node in camera.nodes() if node.exists()]
    denied = [node for node in existing if not env.can_access(node)]
    if not existing:
        message = f"no device node for port {camera.port} (is uvcvideo bound?)"
        values = (("fix", "sudo modprobe uvcvideo"),)
        checks.append(SetupCheck("setup: node access", UNKNOWN, message, "NoDeviceNodes", values))
    elif denied:
        group, member = env.node_group(denied[0])
        listed = ", ".join(str(node) for node in denied)
        message = f"this user cannot read and write {listed}"
        if group and not member:
            fix = f"sudo usermod -aG {group} $USER"
            message += f" (not in group {group}; log out and in after the fix)"
        elif not probe.rules:
            fix = UDEV_FIX
        else:
            fix = "sudo udevadm control --reload-rules && sudo udevadm trigger"
        values = (("nodes", listed), ("fix", fix))
        checks.append(SetupCheck("setup: node access", WARN, message, "NodeNotAccessible", values))
    else:
        message = f"this user can read and write all {len(existing)} device nodes"
        checks.append(SetupCheck("setup: node access", OK, message))

    if probe.sdk_error:
        driver_dir = Path(__file__).resolve().parents[2]
        message = f"pyrealsense2 does not import in this env ({probe.sdk_error})"
        values = (("fix", f"uv sync --project {driver_dir} --extra real"),)
        checks.append(SetupCheck("setup: pyrealsense2", WARN, message, "SdkNotImportable", values))
    else:
        message = f"pyrealsense2 {probe.sdk_version} imports in this env"
        checks.append(SetupCheck("setup: pyrealsense2", OK, message))
    return checks


def identified_model_id(camera: UsbCamera, known: dict[str, Any]) -> str:
    """The robotparts id of the model sysfs (or, failing that, the SDK's name) reports; else ""."""

    model = camera.model
    if not re.fullmatch(r"D\d+\w*", model):
        found = re.search(r"\b(D\d{3}\w*)", known.get("name", ""))
        model = found[1] if found else ""
    return MODEL_IDS.get(model, "")


def find_firmware_image(directory: Path, version: str) -> tuple[Path | None, str]:
    """The one ``.bin`` in ``directory`` whose name carries ``version`` (5.17.0.10 or 5_17_0_10).

    ``(None, why)`` for none or for several: flashing the wrong file is not recoverable by a click.
    """

    parts = re.findall(r"\d+", version or "")
    if not parts:
        return None, "the SDK names no recommended version"
    pattern = re.compile(r"(?<!\d)" + r"[._]".join(parts) + r"(?!\d)")
    try:
        entries = sorted(directory.iterdir())
    except OSError:
        return None, f"no firmware image for {version}: {directory} does not exist"
    found = [
        entry for entry in entries if entry.suffix.lower() == ".bin" and pattern.search(entry.name)
    ]
    if len(found) == 1:
        return found[0], ""
    if found:
        names = ", ".join(entry.name for entry in found)
        return None, f"several firmware images match {version} in {directory}: {names}"
    return None, f"no firmware image for {version} in {directory}"


# ----- the alias cache: RealSense serial <-> USB device, learned from live reads -----------------
def load_cache(path: Path) -> dict[str, dict[str, Any]]:
    try:
        cache = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return cache if isinstance(cache, dict) else {}


def save_cache(path: Path, cache: dict[str, dict[str, Any]]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        scratch = path.with_name(path.name + ".tmp")
        scratch.write_text(json.dumps(cache, indent=1, sort_keys=True) + "\n")
        os.replace(scratch, path)  # atomic: a concurrent reader never sees half a file
    except OSError:
        pass  # a read-only home only costs the busy-time name; the live report is complete


# ----- the SDK: camera_info only -----------------------------------------------------------------
@dataclass
class SdkView:
    """What the SDK said about one camera this run, or why it was not asked."""

    code: str = ""  # "" = read live
    level: str = UNKNOWN
    message: str = ""
    info: dict[str, str] | None = None
    sdk_version: str = ""
    query_s: float | None = None
    # record 0.2: the camera's options, read idle; None = not read (``config_code`` / ``config_message`` say why)
    config: tuple[OptionReading, ...] | None = None
    config_code: str = ""
    config_message: str = ""


def query_sdk(rs: Any) -> list[dict[str, str]]:
    """``camera_info`` of every RealSense the SDK lists. Never a pipeline, sensor or option."""

    found = []
    for device in rs.context().query_devices():
        info = {}
        for field_name in SDK_FIELDS:
            key = getattr(rs.camera_info, field_name, None)
            if key is None:
                continue
            try:
                if device.supports(key):
                    info[field_name] = str(device.get_info(key))
            except RuntimeError:
                continue  # one unreadable field must not hide the rest
        found.append(info)
    return found


def match_sdk(
    cameras: Sequence[UsbCamera],
    infos: Sequence[dict[str, str]],
    *,
    sdk_version: str,
    query_s: float | None,
    now: float,
) -> dict[str, SdkView]:
    """Pair each SDK device with its USB device by physical port or an exact serial match.

    Never by elimination: pairing the wrong two serials is the trap this plugin exists to avoid.
    """

    by_port = {camera.port: camera for camera in cameras}
    by_usb_serial = {camera.usb_serial: camera for camera in cameras if camera.usb_serial}
    matched: dict[str, dict[str, str]] = {}
    unmapped: list[dict[str, str]] = []
    for info in infos:
        camera = by_port.get(port_from_physical_port(info.get("physical_port", "")) or "")
        if camera is None:
            for serial in (info.get("asic_serial_number"), info.get("serial_number")):
                if serial in by_usb_serial:
                    camera = by_usb_serial[serial]
                    break
        if camera is None or camera.port in matched:
            unmapped.append(info)
            continue
        matched[camera.port] = info
    views = {}
    for camera in cameras:
        info = matched.get(camera.port)
        if info is not None:
            view = SdkView("", OK, "", info)
        elif unmapped:
            listed = ", ".join(info.get("serial_number", "?") for info in unmapped)
            view = SdkView(
                "SdkPortUnmapped",
                UNKNOWN,
                f"the SDK lists {listed} without a USB port this plugin can read; not paired by "
                f"guess (the USB serial is not the RealSense serial)",
            )
        elif camera.plugged_at is not None and now - camera.plugged_at < ENUMERATION_GRACE_S:
            age = now - camera.plugged_at
            view = SdkView(
                "Enumerating", UNKNOWN, f"plugged {age:.0f} s ago; the SDK does not list it yet"
            )
        else:
            view = SdkView(
                "NotVisibleToSdk",
                ERROR,
                f"sysfs shows it on port {camera.port} but the SDK does not list it (udev rules, "
                f"uvcvideo not bound, or stuck firmware; replug it)",
            )
        view.sdk_version, view.query_s = sdk_version, query_s
        views[camera.port] = view
    return views


# TODO(robotdx-via-like_keras): RobotDx is to talk to the device THROUGH the like_keras component (Zach's daily note,
# 2026-12-10): on plug-in a registry maps the DeviceAddress (driver_realsense.discovery) to this driver, then launches the
# component or attaches as a remote hardware interface. Pass 2 keeps the direct read below (rs.context camera_info, behind
# the holder check and the camera's own lock); facts scraped from the host (sysfs, udev, permissions) stay direct either way.
def read_config(rs: Any, views: dict[str, SdkView], env: Environment) -> None:
    """Each paired camera's options, read idle (``RealSenseDevice.read_options``: no stream), into its view."""

    by_serial = {
        view.info.get("serial_number"): view for view in views.values() if view.info and view.info.get("serial_number")
    }
    if not by_serial:
        return
    for handle in rs.context().query_devices():
        try:
            info = describe_device(rs, handle, sys_root=env.sys_root)
            view = by_serial.get(info.serial)
            if view is None:
                continue
            view.config = RealSenseDevice(handle, rs=rs, info=info).read_options()
        except Exception as error:  # noqa: BLE001 - WHY: one camera's failed read is its record, not a crash
            if view is not None:
                view.config_code, view.config_message = "ConfigReadFailed", f"{type(error).__name__}: {error}"


def read_sdk(
    cameras: Sequence[UsbCamera],
    env: Environment,
    *,
    passive: bool,
    now: float,
    config: bool = False,
) -> dict[str, SdkView]:
    """One gated SDK read for every camera, or the reason none was made (module docstring)."""

    busy_views: dict[str, SdkView] = {}

    def every(code: str, message: str) -> dict[str, SdkView]:
        return {camera.port: busy_views.get(camera.port) or SdkView(code, UNKNOWN, message) for camera in cameras}

    if not cameras:
        return {}
    if passive:
        return every("PassiveOnly", "passive run: the SDK was not asked (sysfs only)")
    # WHY per camera (dispatcher decision, 2026-12-10, Milestone 1): the pilot cell streams the overhead D435
    # continuously, and reading or configuring the side D435 must not need the overhead stopped. A held camera is
    # BusyHeldBy and nothing of it is read; the free ones are asked (camera_free_holders).
    for camera in cameras:
        held_by = camera_free_holders(camera, env)
        if held_by:
            busy_views[camera.port] = SdkView(
                "BusyHeldBy",
                UNKNOWN,
                f"held by {', '.join(held_by)}; its info and options are not read and nothing is set on it, "
                f"so its stream is not disturbed",
            )
    with contextlib.ExitStack() as locks:
        # WHY each free camera's own lock SHARED (camera_lock): another process's act on one camera keeps only that
        # camera out of this read; the rack's CAN bus lock is never asked (an fdcanusb owner holds it for life)
        for camera in cameras:
            if camera.port in busy_views:
                continue
            try:
                locks.enter_context(camera_lock(camera, env, shared=True))
            except CameraLockHeld as held:
                busy_views[camera.port] = SdkView(
                    "CameraLockHeld",
                    UNKNOWN,
                    f"its lock is held by {held.args[0]} (an act on this camera runs); its info and options are not "
                    f"read this time",
                )
        if len(busy_views) == len(cameras):
            return dict(busy_views)  # every camera is held: the SDK is not even loaded
        try:
            rs = env.load_sdk()
        except ImportError as error:
            return every("SdkUnavailable", f"pyrealsense2 is not importable here ({error})")
        sdk_version = str(getattr(rs, "__version__", "") or "")
        try:
            started = time.monotonic()
            infos = query_sdk(rs)
            query_s = time.monotonic() - started
            views = match_sdk(cameras, infos, sdk_version=sdk_version, query_s=query_s, now=now)
            views.update(busy_views)  # a held camera keeps BusyHeldBy / CameraLockHeld: nothing of it is read
            if config:
                read_config(rs, views, env)
        except Exception as error:  # noqa: BLE001 - WHY: an SDK fault becomes a record, not a crash
            return every("SdkQueryFailed", f"the SDK query failed: {type(error).__name__}: {error}")
    return views


# ----- the checks --------------------------------------------------------------------------------
@dataclass(frozen=True)
class ConfiguredStream:
    key: str  # path segment and label: "colour" / "depth" (V6's spelling)
    width: int
    height: int
    fps: int
    pixel_format: str

    @property
    def profile(self) -> str:
        return f"{self.width}x{self.height} {self.pixel_format} at {self.fps} Hz"


def configured_streams() -> tuple[ConfiguredStream, ...]:
    """What driver_realsense configures when a caller gives no config: ``RgbdConfig()``.

    WHY rgb8 and z16: ``RealSenseCamera.start`` enables colour as rgb8 and depth as z16.
    """

    config = RgbdConfig()
    color, depth = config.color, config.depth
    return (
        ConfiguredStream("colour", color.width, color.height, color.fps, "rgb8"),
        ConfiguredStream("depth", depth.width, depth.height, depth.fps, "z16"),
    )


def _version_tuple(text: str | None) -> tuple[int, ...] | None:
    parts = re.findall(r"\d+", text or "")
    return tuple(int(part) for part in parts) if parts else None


def firmware_is_older(installed: str, recommended: str) -> bool | None:
    """Numeric, part by part (5.9 < 5.10, which a string compare gets wrong); None = unreadable."""

    left, right = _version_tuple(installed), _version_tuple(recommended)
    if left is None or right is None:
        return None
    width = max(len(left), len(right))
    return left + (0,) * (width - len(left)) < right + (0,) * (width - len(right))


def _read_time(stamp: Any) -> str:
    try:
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(float(stamp)))
    except (TypeError, ValueError):
        return "?"


def camera_records(
    camera: UsbCamera,
    view: SdkView,
    cached: dict[str, Any] | None,
    *,
    now: float,
    period: float = DIAGNOSE_PERIOD_S,
    parent: str | None = None,
    setup: Sequence[SetupCheck] = (),
    firmware_image: Path | None = None,
    record_version: str = "0.1",
) -> list[dict[str, Any]]:
    """The camera's entities and checks, as contract records.

    ``firmware_image`` is the local file ``update_firmware`` would flash; without one that action is
    not offered on the entity.
    """

    live = view.info or {}
    known = live or cached or {}
    realsense_serial = known.get("serial_number", "")
    via = parent or camera.default_parent()
    path = f"{via}/{camera.slug}-{camera.usb_serial or camera.port}"
    hardware_id = camera.hardware_id
    streams = configured_streams()

    identity = {
        "manufacturer": "Intel",
        "model": f"RealSense {camera.model}",
        "serial_number": realsense_serial,
        "sw_version": known.get("firmware_version", ""),
        "model_id": identified_model_id(camera, known),
    }
    offered = [
        action
        for action in registered_actions(record_version)
        if action["name"] != "update_firmware" or firmware_image is not None
    ]
    if realsense_serial:
        name = f"RealSense {camera.model} {realsense_serial}"
    else:
        name = f"RealSense {camera.model} (USB {camera.usb_serial or camera.port})"
    records = [
        _entity(
            path=path,
            name=name,
            kind="device",
            via=via,
            hardware_id=hardware_id,
            identity={key: value for key, value in identity.items() if value},
            actions=[_action_fields(action) for action in offered],
        )
    ]
    for stream in streams:
        records.append(
            _entity(
                path=f"{path}/{stream.key}",
                name=f"{stream.key} stream",
                kind="stream",
                part_of=path,
            )
        )

    def status(
        check: str, level: str, message: str, *, on: str = path, **details
    ) -> dict[str, Any]:
        return _status(
            level=level,
            name=f"{camera.label}: {check}",
            message=message,
            path=on,
            hardware_id=hardware_id,  # a part's records carry its physical parent's id
            stamp=now,
            period=period,
            **details,
        )

    # identity: the SDK sees it, and the two serials side by side
    if live:
        source = "live SDK read" + (
            f" (pyrealsense2 {view.sdk_version})" if view.sdk_version else ""
        )
    elif cached:
        source = f"last SDK read {_read_time(cached.get('read_at'))} (cache)"
    else:
        source = "sysfs only"
    usb_type = known.get("usb_type_descriptor", "")
    identity_values = [
        ("model", f"RealSense {camera.model}"),
        ("realsense_serial", realsense_serial),
        ("usb_serial", camera.usb_serial),
        ("usb_port", camera.port),
        ("physical_port", known.get("physical_port")),
        ("sdk_name", known.get("name")),
        ("product_id", camera.product_id),
        ("product_line", known.get("product_line")),
        ("asic_serial_number", known.get("asic_serial_number")),
        ("firmware_version", known.get("firmware_version")),
        ("recommended_firmware_version", known.get("recommended_firmware_version")),
        ("usb_type", usb_type or camera.usb_version),
        ("video_nodes", " ".join(str(node) for node in camera.video_nodes)),
        ("identity_source", source),
    ]
    if live:
        query = []
        if view.query_s is not None:
            query = [_measurement("sdk_query_time", round(view.query_s, 3), "s")]
        message = (
            f"the SDK sees it: RealSense serial {realsense_serial or '?'}, "
            f"USB serial {camera.usb_serial or '?'}"
        )
        records.append(status("identity", OK, message, values=identity_values, measurements=query))
    else:
        records.append(
            status("identity", view.level, view.message, code=view.code, values=identity_values)
        )

    # firmware: the record spec's rule 6, an update is a warn on the firmware check (never an error)
    installed = known.get("firmware_version", "")
    recommended = known.get("recommended_firmware_version", "")
    recommended_by = f"pyrealsense2 {view.sdk_version}" if live and view.sdk_version else None
    firmware_values = [
        ("installed_version", installed),
        ("latest_version", recommended),
        ("recommended_by", recommended_by),
    ]
    if not live:
        if cached:
            firmware_values.append(("last_read", _read_time(cached.get("read_at"))))
        firmware = (view.level, view.message, view.code)
    elif not installed:
        firmware = (UNKNOWN, "the SDK reports no firmware version", "FirmwareUnread")
    elif not recommended:
        # WHY OK, not unknown: pyrealsense2 2.58.3 names no recommended version for a D405 on
        # fw 5.16.0.1, and a quiet-when-OK panel must not be noisy about a non-problem. Only a
        # known-newer recommendation is a warn (below).
        message = f"firmware {installed} · no newer version known to {recommended_by or 'the SDK'}"
        firmware = (OK, message, "")
    else:
        older = firmware_is_older(installed, recommended)
        if older is None:
            message = f"cannot compare firmware {installed!r} with {recommended!r}"
            firmware = (UNKNOWN, message, "FirmwareUnparsed")
        elif older:
            message = f"firmware {installed}; the SDK recommends {recommended}"
            firmware = (WARN, message, "UpdateAvailable")
        else:
            firmware = (OK, f"firmware {installed} (recommended {recommended})", "")
    level, message, code = firmware
    records.append(status("firmware", level, message, code=code, values=firmware_values))

    # usb link: passive, so it runs even while the camera is busy
    speed = camera.speed_mbps
    link_values = [
        ("usb_port", camera.port),
        ("usb_version", camera.usb_version),
        ("usb_type", usb_type),
    ]
    link_speed = []
    if speed is not None:
        link_speed = [_measurement("link_speed", speed, "Mbit/s", warn_low=USB3_MIN_SPEED_MBPS)]
    if speed is None or speed <= 0:
        message = f"sysfs reports no link speed on port {camera.port}"
        records.append(
            status("usb link", UNKNOWN, message, code="LinkSpeedUnknown", values=link_values)
        )
    elif speed < USB3_MIN_SPEED_MBPS:
        profiles = " and ".join(f"{stream.key} {stream.profile}" for stream in streams)
        generation = "USB 2" if speed >= 480 else "USB 1.x"
        message = (
            f"{generation} link ({speed:g} Mbit/s) for a USB 3 camera: the configured {profiles} "
            f"may not be offered; move it to a USB 3 port and cable"
        )
        records.append(
            status(
                "usb link",
                WARN,
                message,
                code="Usb2Link",
                # WHY text, not a command: a USB 2 link is cured by a cable and a port, not a shell.
                values=[*link_values, ("fix", "use a USB 3 port (blue) and a USB 3 cable")],
                measurements=link_speed,
            )
        )
    else:
        generation = USB_GENERATIONS.get(int(speed), "USB 3")
        message = f"{generation} link ({speed:g} Mbit/s) on port {camera.port}"
        records.append(status("usb link", OK, message, values=link_values, measurements=link_speed))

    # setup: passive too (sysfs, udev rules, an import), each non-OK row with its fix command
    for item in setup:
        records.append(
            status(item.name, item.level, item.message, code=item.code, values=item.values)
        )

    # streams: what driver_realsense configures; diagnostics itself never streams
    for stream in streams:
        message = (
            f"configured {stream.profile} (driver_realsense RgbdConfig default); "
            f"diagnostics never opens a stream"
        )
        stream_values = [
            ("resolution", f"{stream.width}x{stream.height}"),
            ("format", stream.pixel_format),
            ("configured_by", "driver_realsense.RgbdConfig()"),
        ]
        records.append(
            status(
                f"{stream.key} stream",
                OK,
                message,
                on=f"{path}/{stream.key}",
                values=stream_values,
                measurements=[_measurement("expected_rate", stream.fps, "Hz")],
            )
        )
    if speaks_config(record_version):
        records += configuration_records(path, camera, view, realsense_serial, now=now, status=status)
    return records


def config_type(spec: Any) -> str:
    """``bool`` for an on/off option (0..1 step 1 named enable_ / emitter_ / hdr_), else ``float``.

    WHY this rule: the io-diagnostics camera_twins fixture's, so the twin and the real camera draw the same inputs.
    """

    is_switch = spec.minimum == 0 and spec.maximum == 1 and spec.step == 1
    return "bool" if is_switch and spec.name.startswith(("enable_", "emitter_", "hdr_")) else "float"


def config_record(path: str, reading: OptionReading, *, now: float, source: str) -> dict[str, Any]:
    """One option as a contract ``config`` record (docs/state-config-v1.md sections 2 and 8)."""

    spec = reading.spec
    kind = config_type(spec)
    value, default = reading.value, spec.default
    if kind == "bool":
        value, default = bool(value), bool(default)
    fields = {
        "path": path,
        "key": reading.key,
        "value": value,
        "group": spec.sensor,
        "stamp": now,
        "source": source,
        "writable": True,
        "type": kind,
        "range": [spec.minimum, spec.maximum] if kind != "bool" else None,
        "default": default,
    }
    return {"schema": SCHEMA, "record": "config", **_compact(fields, required=("key", "value"))}


def configuration_records(
    path: str, camera: UsbCamera, view: SdkView, serial: str, *, now: float, status: Callable[..., dict]
) -> list[dict[str, Any]]:
    """The writable options as ``config`` records and one ``configuration`` status saying how they were read."""

    if view.config is None:
        code = view.config_code or view.code or "ConfigNotRead"
        why = view.config_message or view.message or "the SDK was not asked"
        return [status("configuration", UNKNOWN, f"options not read: {why}", code=code)]
    source = f"driver_realsense idle read of {serial or camera.label} (no stream)"
    settings = [reading for reading in view.config if reading.spec is not None and not reading.spec.read_only
                and not reading.error]
    # WHY only a writable setting warns (2026-12-11, the real D405 130523071221): the D405 lists stereo.asic_temperature
    # but its get_option says "object doesn't support option Asic Temperature" while idle. A read-only reading (telemetry)
    # the SDK will not give idle is not a settings problem; it stays visible as a value, never a warn.
    unreadable = [reading for reading in view.config if reading.error and reading.spec is not None and not reading.spec.read_only]
    telemetry = [reading for reading in view.config if reading.error and reading not in unreadable]
    records = [config_record(path, reading, now=now, source=source) for reading in settings]
    values = [("settings", len(settings)), ("read_only", sum(1 for r in view.config if r.spec and r.spec.read_only))]
    values += [(f"not read idle {reading.key}", reading.error) for reading in telemetry]
    if unreadable:
        names = ", ".join(reading.key for reading in unreadable)
        message = f"{len(settings)} settings read idle (no stream); the SDK would not read {names}"
        errors = [(f"error {reading.key}", reading.error) for reading in unreadable]
        records.append(status("configuration", WARN, message, code="OptionUnreadable", values=values + errors))
    else:
        message = f"{len(settings)} settings read idle (no stream) from {serial or camera.label}"
        records.append(status("configuration", OK, message, values=values))
    return records


# ----- selecting a device ------------------------------------------------------------------------
def _aliases(camera: UsbCamera, env: Environment, realsense_serial: str | None) -> set[str]:
    aliases = {
        camera.port,
        # WHY: the io-diagnostics host runs `diagnose --device <skeleton id>`, and io_facts names a
        # USB device usb:<port> (usb:6-1); without this alias the host's own call found no camera.
        f"usb:{camera.port}",
        camera.usb_serial,
        camera.hardware_id,
        str(camera.device_dir),
        str(env.sys_root / "bus" / "usb" / "devices" / camera.port),
        camera.default_path(),
        realsense_serial or "",
    }
    aliases |= {str(node) for node in camera.video_nodes}
    aliases |= {os.path.realpath(node) for node in camera.video_nodes}
    return {alias for alias in aliases if alias}


def select_cameras(
    cameras: Sequence[UsbCamera],
    device: str,
    cache: dict[str, dict[str, Any]],
    live: dict[str, dict[str, str]],
    env: Environment,
) -> list[UsbCamera]:
    """The camera(s) ``device`` names: a RealSense serial (live or cached), USB serial, port,
    hardware_id, sysfs path, /dev/videoN, a /dev/v4l/by-id link or a host tree path."""

    wanted = device.strip()
    candidates = {wanted, os.path.realpath(wanted)} if "/" in wanted else {wanted}

    def realsense_serial(camera: UsbCamera) -> str | None:
        learned = live.get(camera.port) or cache.get(camera.hardware_id) or {}
        return learned.get("serial_number")

    found = [
        camera for camera in cameras if candidates & _aliases(camera, env, realsense_serial(camera))
    ]
    if not found and "/" in wanted:
        port = port_from_physical_port(wanted)
        found = [camera for camera in cameras if camera.port == port]
    return found


def _could_be_realsense_serial(device: str) -> bool:
    return bool(re.fullmatch(r"[0-9A-Za-z]{6,24}", device.strip()))


def _not_found(device: str, cameras: Sequence[UsbCamera], now: float, why: str = "") -> dict:
    plugged = ", ".join(f"{camera.port} {camera.label}" for camera in cameras) or "none"
    return _event(
        code="DeviceNotFound",
        stamp=now,
        severity=WARN,
        message=f"no RealSense matches {device!r}{why} (plugged: {plugged})",
        args={"device": device, "plugged": [camera.hardware_id for camera in cameras]},
    )


# ----- the three verbs ---------------------------------------------------------------------------
def describe(record_version: str = "0.1") -> dict[str, Any]:
    """What this plugin claims and can do (the plugin boundary's ``describe``); record 0.2 adds the config writes."""

    try:
        sdk = f"pyrealsense2 {importlib.metadata.version('pyrealsense2')}"
    except importlib.metadata.PackageNotFoundError:
        sdk = None
    return {
        "name": PLUGIN,
        "title": "RealSense camera",
        "version": __version__,
        "schema": SCHEMA,
        "matches": [{"bus": "usb", "vid": INTEL_VENDOR_ID, "pid": f"{REALSENSE_PRODUCT_PREFIX}*"}],
        "actions": [
            {"schema": SCHEMA, "record": "action", **_action_fields(action)}
            for action in registered_actions(record_version)
        ],
        "icon": "camera",
        "sdk": sdk,
        "period_s": DIAGNOSE_PERIOD_S,
        "device_ids": "RealSense serial, USB serial, USB port (6-2), usb:8086:<pid>:<USB serial>, "
        "/dev/videoN, a /dev/v4l/by-id link, a sysfs path or a host tree path (host/usb-6-2/...)",
        "confirm_token": "every action but the two queries takes --confirm <the camera's "
        "RealSense serial>: identity.serial_number, the {serial} in its confirm text",
        "dry_run": "act ... --dry-run runs nothing and prints one action-result line whose "
        "command is what the button would run",
        **({"config_write": CONFIG_WRITE} if speaks_config(record_version) else {}),
    }


def diagnose(
    device: str | None = None,
    *,
    env: Environment | None = None,
    passive: bool = False,
    parent: str | None = None,
    period: float = DIAGNOSE_PERIOD_S,
) -> list[dict[str, Any]]:
    """Records for ``device`` (every RealSense when None). Never starts a stream."""

    env = env or Environment()
    now = env.clock()
    cameras = list_cameras(env)
    cache = load_cache(env.cache_path)
    if device and not select_cameras(cameras, device, cache, {}, env):
        # Only an SDK read turns an unknown RealSense serial into a port; anything else is absent.
        if not cameras or passive or not _could_be_realsense_serial(device):
            return [_not_found(device, cameras, now)]
    views = read_sdk(cameras, env, passive=passive, now=now, config=speaks_config(env.record_version))
    live = {port: view.info for port, view in views.items() if view.info}
    if live:
        for camera in cameras:
            if camera.port in live:
                cache[camera.hardware_id] = {**live[camera.port], "read_at": now}
        save_cache(env.cache_path, cache)
    targets = select_cameras(cameras, device, cache, live, env) if device else cameras
    if device and not targets:
        reasons = sorted({view.code for view in views.values() if view.code})
        why = f"; the SDK could not be asked ({', '.join(reasons)})" if reasons else ""
        return [_not_found(device, cameras, now, why)]
    records = []
    probe = probe_setup(env)
    for camera in targets:
        cached = cache.get(camera.hardware_id)
        view = views[camera.port]
        records += camera_report(
            camera, view, cached, env, probe, now=now, period=period, parent=parent
        )
    return records


def update_candidate(known: dict[str, Any], env: Environment) -> tuple[Path | None, str]:
    """The firmware image ``update_firmware`` would flash, or ``(None, why it is not offered)``."""

    installed, recommended = (
        known.get("firmware_version", ""),
        known.get("recommended_firmware_version", ""),
    )
    if not installed or not recommended:
        return None, "the SDK names no recommended firmware version"
    older = firmware_is_older(installed, recommended)
    if older is None:
        return None, f"cannot compare firmware {installed!r} with {recommended!r}"
    if not older:
        return None, f"firmware {installed} is not older than the recommended {recommended}"
    return find_firmware_image(env.firmware_dir, recommended)


def camera_report(
    camera: UsbCamera,
    view: SdkView,
    cached: dict[str, Any] | None,
    env: Environment,
    probe: SetupProbe,
    *,
    now: float,
    period: float = DIAGNOSE_PERIOD_S,
    parent: str | None = None,
) -> list[dict[str, Any]]:
    """``camera_records`` plus the passive setup rows and the firmware image this machine holds."""

    image, _ = update_candidate(view.info or cached or {}, env)
    return camera_records(
        camera,
        view,
        cached,
        now=now,
        period=period,
        parent=parent,
        setup=setup_checks(camera, probe, env),
        firmware_image=image,
        record_version=env.record_version,
    )


# ----- actions -----------------------------------------------------------------------------------
SERIAL_PLACEHOLDER = "<RealSense serial>"
# WHY a sentinel, not a string: RobotDx's owner-free utilities (driver_realsense.ownerless) are confirmed by the host's
# own dry-run -> token -> run flow, and the device is already named by its USB hardware_id, so the RealSense serial is
# not asked for again; the serial is still read live and reported. No CLI value can spell it.
CONFIRMED_BY_CALLER: Any = object()


class NotCalibratable(Exception):
    """The device has no on-chip calibration (not an auto-calibrated device)."""


def run_on_chip_calibration(rs: Any, serial: str) -> dict[str, Any]:
    """The SDK's on-chip self-calibration on the camera with this RealSense serial.

    The result goes into the camera's stored calibration only when the health factor before was
    outside the good band and the one after is closer to zero; anything else keeps what the
    camera has. ``run_on_chip_calibration`` returns ``(table, (health_before, health_after))``.
    """

    context = rs.context()  # kept alive: the device handles borrow it
    device = None
    for candidate in context.query_devices():
        if candidate.supports(rs.camera_info.serial_number):
            if candidate.get_info(rs.camera_info.serial_number) == serial:
                device = candidate
                break
    if device is None:
        raise RuntimeError(f"RealSense {serial} is not connected")
    if not device.is_auto_calibrated_device():
        raise NotCalibratable(f"RealSense {serial} has no on-chip calibration")
    calibrated = device.as_auto_calibrated_device()
    table, (before, after) = calibrated.run_on_chip_calibration(
        json.dumps(ON_CHIP_CONFIG), ON_CHIP_TIMEOUT_MS
    )
    wrote = abs(before) >= ON_CHIP_HEALTH_GOOD and abs(after) < abs(before)
    if wrote:
        calibrated.set_calibration_table(table)
        calibrated.write_calibration()
    return {"health_before": float(before), "health_after": float(after), "wrote": wrote}


def _value_text(value: str | None) -> str:
    number = parse_config_value(value)
    return f"{number:g}" if number is not None else repr(value)


def parse_config_value(value: str | None) -> float | None:
    """``--value``: a number, or true / false (1 / 0); None when it is neither."""

    if value is None:
        return None
    if value.strip().lower() in ("true", "false"):
        return 1.0 if value.strip().lower() == "true" else 0.0
    try:
        return float(value)
    except ValueError:
        return None


def planned_command(
    action: str,
    serial: str,
    image: Path | None,
    env: Environment,
    *,
    key: str | None = None,
    value: str | None = None,
) -> tuple[str, list[str]]:
    """``("argv" | "sdk", command)``: exactly what ``act`` runs for this action, as text."""

    opened = f"driver_realsense.device.open_device('{serial}')"
    read_back = f"{opened}.read_options()  # the read-back, printed as config records"
    if action == "set_config":
        return "sdk", [f"{opened}.conf_set('{key}', {_value_text(value)})", read_back]
    if action == "reset_config":
        return "sdk", [f"{opened}.conf_reset({repr(key) if key else ''})", read_back]

    if action in ("check_comms", "check_firmware"):
        return "sdk", [
            "pyrealsense2.context().query_devices()",
            "device.get_info(pyrealsense2.camera_info.<field>) for <field> in "
            f"({', '.join(SDK_FIELDS)}), skipping any the device does not support",
        ]
    if action == "reboot":
        return "sdk", [f"driver_realsense.real.RealSenseCamera('{serial}').hardware_reset()"]
    if action == "calibrate":
        return "sdk", [
            "pyrealsense2.context().query_devices()",
            f"device('{serial}').as_auto_calibrated_device().run_on_chip_calibration("
            f"{json.dumps(ON_CHIP_CONFIG)!r}, {ON_CHIP_TIMEOUT_MS})",
            "set_calibration_table(table) then write_calibration(), only when |health_before| >= "
            f"{ON_CHIP_HEALTH_GOOD} and |health_after| < |health_before|",
        ]
    if action == "update_firmware":
        tool = env.which(FIRMWARE_UPDATE_TOOL) or FIRMWARE_UPDATE_TOOL
        return "argv", [tool, "-s", serial, "-f", str(image) if image else "<firmware image>"]
    return "argv", [env.which(VIEWER_TOOL) or VIEWER_TOOL]  # open_console


def passive_preconditions(
    action: dict[str, Any], known: dict[str, Any], camera: UsbCamera, env: Environment
) -> list[dict[str, str]]:
    """Each precondition of ``action`` on ``camera`` judged from /proc and the cache alone: nothing is taken.
    ``camera_free`` is that camera's own holders (camera_free_holders: per camera, not every RealSense) and whoever
    holds its own lock (camera_lock: an act on it runs)."""

    holders = camera_free_holders(camera, env) + [f"{who} (its lock)" for who in camera_lock_holders(camera, env)]
    held = [f"{camera.port}: {', '.join(holders)}"] if holders else []
    installed, recommended = (
        known.get("firmware_version", ""),
        known.get("recommended_firmware_version", ""),
    )
    older = firmware_is_older(installed, recommended) if installed and recommended else None
    results = []
    for check, text in action["preconditions"]:
        if check == "camera_free":
            state, detail = ("fail", "held: " + "; ".join(held)) if held else ("pass", "no holder")
        elif check == "update_available":
            state = {True: "pass", False: "fail", None: "unknown"}[older]
            detail = f"installed {installed or '?'}, recommended {recommended or 'none known'}"
        else:  # target_in_view: no sensor can judge it
            state, detail = "unknown", "a person must confirm it"
        text = text.replace("{latest}", recommended or "?")
        results.append({"check": check, "text": text, "state": state, "detail": detail})
    return results


def config_write(
    rs: Any,
    serial: str,
    action: str,
    *,
    key: str | None,
    value: str | None,
    to: str | None,
    path: str,
    camera: UsbCamera,
    env: Environment,
    now: float,
    event: Callable[..., dict[str, Any]],
) -> tuple[int, list[dict[str, Any]]]:
    """``set_config`` / ``reset_config`` on the idle camera: the write, then every setting read back as ``config``
    records and ``ConfigSet`` (exit 0), or ``ConfigRejected`` (exit 1) with nothing written."""

    def rejected(message: str, **args: Any) -> tuple[int, list[dict[str, Any]]]:
        return 1, [event("ConfigRejected", WARN, f"{action} {key or '(every option)'}: {message}", key=key, **args)]

    if action == "set_config":
        if not key:
            return rejected("--key is required")
        number = parse_config_value(value)
        if number is None:
            return rejected(f"--value {value!r} is not a number, true or false")
    else:
        to = to or "default"
        if to not in RESET_TARGETS:
            return rejected(f"--to is one of {', '.join(RESET_TARGETS)}")
        if to == "expected":
            return rejected("no deployment record names a RealSense option, so there is no expected value")
    camera_handle = None
    for handle in rs.context().query_devices():
        info = describe_device(rs, handle, sys_root=env.sys_root)
        if info.serial == serial:
            camera_handle = RealSenseDevice(handle, rs=rs, info=info)
            break
    if camera_handle is None:
        return rejected(f"RealSense {serial} is no longer listed by the SDK")
    try:
        old = camera_handle.conf_get(key) if key else None
        if action == "set_config":
            kept = camera_handle.conf_set(key, number)
        else:
            # WHY stored = default: a RealSense stores nothing, so what a restart leaves is the factory default
            kept = camera_handle.conf_reset(key)
    except OptionError as error:
        return rejected(f"{type(error).__name__}: {error}")
    readings = camera_handle.read_options()
    source = f"driver_realsense idle read of {serial} after {action} (no stream)"
    records = [
        config_record(path, reading, now=now, source=source)
        for reading in readings
        if reading.spec is not None and not reading.spec.read_only and not reading.error
    ]
    if key:
        asked = number if action == "set_config" else "default"
        message = f"{action} {key}: {old:g} -> {kept:g} on {camera.label} ({serial})"
        if action == "set_config" and abs(kept - number) > 1e-9:
            message += f" (asked {number:g}; the device keeps {kept:g}, its step)"
        records.append(event("ConfigSet", "info", message, key=key, old=old, asked=asked, kept=kept,
                             realsense_serial=serial))
    else:
        message = f"{action}: every option of {camera.label} ({serial}) back to its default"
        records.append(event("ConfigSet", "info", message, to=to, realsense_serial=serial))
    return 0, records


def act(
    device: str,
    action: str,
    confirm: str | None = None,
    *,
    dry_run: bool = False,
    env: Environment | None = None,
    key: str | None = None,
    value: str | None = None,
    to: str | None = None,
) -> tuple[int, list[dict[str, Any]]]:
    """Run one registered action on one camera: ``(exit code, records)``. Refuses, never takes.

    ``dry_run`` runs nothing and touches no camera: it returns one ``action-result`` record
    naming the command the action would run and each precondition as /proc and the cache show it.
    """

    env = env or Environment()
    now = env.clock()
    cameras = list_cameras(env)
    cache = load_cache(env.cache_path)
    targets = select_cameras(cameras, device, cache, {}, env)
    camera = targets[0] if len(targets) == 1 else None
    path = camera.default_path() if camera else ""
    hardware_id = camera.hardware_id if camera else ""

    def event(code: str, severity: str, message: str, **args: Any) -> dict[str, Any]:
        return _event(
            code=code,
            stamp=now,
            severity=severity,
            message=message,
            path=path,
            hardware_id=hardware_id,
            args={"action": action, **args},
        )

    def refused(reason: str, message: str) -> tuple[int, list[dict[str, Any]]]:
        return 3, [event("ActionRefused", WARN, f"{action} refused: {message}", reason=reason)]

    # WHY every action, whatever the record version: describe registers the config writes only for a 0.2 host, but a
    # person running act by hand (the parked real check) must reach them too
    definitions = {item["name"]: item for item in ACTIONS + CONFIG_ACTIONS}
    if action not in definitions:
        registered = ", ".join(definitions)
        return refused("UnknownAction", f"registered: {registered} (a D400 has no identify)")
    if camera is None:
        named = "matches several cameras" if targets else "matches no plugged RealSense"
        return refused("DeviceNotFound", f"{device!r} {named}; diagnose pairs RealSense serials")
    definition = definitions[action]
    needs_confirm = definition["danger"] != "query"
    if dry_run:
        known = cache.get(hardware_id) or {}
        serial = known.get("serial_number") or SERIAL_PLACEHOLDER
        image = None
        if action == "update_firmware":
            image, why = update_candidate(known, env)
            if image is None:
                return refused("NotOffered", f"it is not offered for this camera: {why}")
        kind, command = planned_command(action, serial, image, env, key=key, value=value)
        result = {
            "schema": SCHEMA,
            "record": "action-result",
            "action": action,
            "title": definition["title"],
            "dry_run": True,
            "danger": definition["danger"],
            "path": path,
            "hardware_id": hardware_id,
            "command_kind": kind,
            "command": command,
            "preconditions": passive_preconditions(definition, known, camera, env),
            "confirm_required": needs_confirm,
            "confirm_token": serial if needs_confirm else "",
            "confirm_given": bool(confirm),
            "source": PLUGIN,
            "stamp": now,
            "message": f"dry run: {action} on {camera.label} would run the command; nothing ran",
        }
        return 0, [_compact(result, required=("schema", "record", "action", "command"))]
    if needs_confirm and not confirm:
        return refused(
            "ConfirmRequired", "it changes the camera: pass --confirm <RealSense serial>"
        )
    # WHY this camera only (camera_free_holders): the overhead's stream must not block a write to the side camera
    holders = camera_free_holders(camera, env)
    if holders:
        held = f"{camera.port}: {', '.join(holders)}"
        return refused("BusyHeldBy", f"a RealSense is held ({held}); nothing is taken from it")
    try:
        rs = env.load_sdk()
    except ImportError as error:
        return refused("SdkUnavailable", f"pyrealsense2 is not importable here ({error})")
    sdk_version = str(getattr(rs, "__version__", "") or "")
    try:
        with camera_lock(camera, env):  # EXCLUSIVE, this camera only: the rack's CAN bus lock is never asked
            started = time.monotonic()
            infos = query_sdk(rs)
            query_s = time.monotonic() - started
            views = match_sdk(cameras, infos, sdk_version=sdk_version, query_s=query_s, now=now)
            view = views[camera.port]
            probe = probe_setup(env)
            if view.info is None:
                if action != "check_comms":
                    return refused(view.code, view.message)
                # WHY a result, not a refusal: "the SDK does not list it" is exactly what the
                # check exists to find out.
                records = camera_report(camera, view, cache.get(hardware_id), env, probe, now=now)
                severity = ERROR if view.level == ERROR else WARN
                message = f"check_comms: {camera.label} did not answer: {view.message}"
                return 0, records + [event("ActionCompleted", severity, message, answered=False)]
            cache[hardware_id] = {**view.info, "read_at": now}
            save_cache(env.cache_path, cache)
            serial = view.info.get("serial_number", "")
            if action in ("check_comms", "check_firmware"):
                records = camera_report(camera, view, cache[hardware_id], env, probe, now=now)
                if action == "check_firmware":
                    message = f"check_firmware read {camera.label} ({serial})"
                    return 0, records + [
                        event("ActionCompleted", "info", message, realsense_serial=serial)
                    ]
                usb = view.info.get("usb_type_descriptor") or camera.usb_version or "?"
                speed = f", {camera.speed_mbps:g} Mbit/s" if camera.speed_mbps else ""
                message = (
                    f"check_comms: the SDK lists {len(infos)} RealSense camera(s); {camera.label} "
                    f"answered camera_info (RealSense serial {serial}) over USB {usb}{speed}"
                )
                return 0, records + [
                    event(
                        "ActionCompleted",
                        "info",
                        message,
                        realsense_serial=serial,
                        answered=True,
                        listed=len(infos),
                        query_s=round(query_s, 3),
                    )
                ]
            if confirm is not CONFIRMED_BY_CALLER and confirm != serial:
                return refused(
                    "ConfirmMismatch",
                    f"--confirm {confirm!r} is not this camera's RealSense serial "
                    f"({serial or 'unreadable'}); nothing was changed",
                )
            started = time.monotonic()
            if action in CONFIG_ACTION_NAMES:
                return config_write(rs, serial, action, key=key, value=value, to=to, path=path, camera=camera,
                                    env=env, now=now, event=event)
            if action == "open_console":
                tool = env.which(VIEWER_TOOL)
                if tool is None:
                    return refused("ToolMissing", f"{VIEWER_TOOL} is not on PATH")
                pid = env.spawn([tool])
                message = (
                    f"open_console started {VIEWER_TOOL} (pid {pid}); it holds every RealSense"
                )
                return 0, [
                    event("ActionCompleted", "info", message, pid=pid, realsense_serial=serial)
                ]
            if action == "update_firmware":
                image, why = update_candidate(cache[hardware_id], env)
                if image is None:
                    return refused("NotOffered", f"it is not offered for this camera: {why}")
                tool = env.which(FIRMWARE_UPDATE_TOOL)
                if tool is None:
                    return refused("ToolMissing", f"{FIRMWARE_UPDATE_TOOL} is not on PATH")
                _, command = planned_command(action, serial, image, env)
                code, output = env.run_command(command, FIRMWARE_UPDATE_TIMEOUT_S)
                elapsed = time.monotonic() - started
                if code != 0:
                    tail = output[-300:]
                    message = (
                        f"update_firmware failed: {FIRMWARE_UPDATE_TOOL} exited {code}: {tail}"
                    )
                    return 1, [event("ActionFailed", ERROR, message, exit_code=code)]
                # WHY drop the firmware fields: the camera now runs another version, so the cached
                # one would be a lie to a busy-time report; the next live read refills them.
                stale = ("firmware_version", "recommended_firmware_version", "firmware_update_id")
                cache[hardware_id] = {k: v for k, v in cache[hardware_id].items() if k not in stale}
                save_cache(env.cache_path, cache)
                message = (
                    f"update_firmware flashed {camera.label} ({serial}) with {image.name} in "
                    f"{elapsed:.0f} s; replug or wait for it to re-enumerate"
                )
                return 0, [
                    event(
                        "ActionCompleted",
                        "info",
                        message,
                        realsense_serial=serial,
                        image=str(image),
                        duration_s=round(elapsed, 1),
                    )
                ]
            if action == "calibrate":
                outcome = run_on_chip_calibration(rs, serial)
                elapsed = time.monotonic() - started
                before, after = outcome["health_before"], outcome["health_after"]
                kept = (
                    "the new calibration was written to the camera"
                    if outcome["wrote"]
                    else "the stored calibration was kept (health already good, or not improved)"
                )
                message = (
                    f"calibrate of {camera.label} ({serial}): health {before:+.2f} -> "
                    f"{after:+.2f}; {kept}"
                )
                return 0, [
                    event(
                        "ActionCompleted",
                        "info",
                        message,
                        realsense_serial=serial,
                        duration_s=round(elapsed, 1),
                        **outcome,
                    )
                ]
            # reboot. WHY: it goes through the driver's own import of pyrealsense2; it must be the
            # very SDK this check just asked, or the confirmed device is not the one being reset.
            if importlib.import_module("pyrealsense2") is not rs:
                return refused("SdkMismatch", "the driver's pyrealsense2 is not the one queried")
            RealSenseCamera(serial).hardware_reset()  # the driver's reset + re-enumeration wait
            elapsed = time.monotonic() - started
    except CameraLockHeld as held:
        return refused("CameraLockHeld", f"this camera's lock is held by {held.args[0]} (another act on it runs)")
    except NotCalibratable as error:
        return refused("NotCalibratable", str(error))
    except Exception as error:  # noqa: BLE001 - WHY: report the failure as a record, never a trace
        return 1, [
            event("ActionFailed", ERROR, f"{action} failed: {type(error).__name__}: {error}")
        ]
    message = (
        f"reboot of {camera.label} ({serial}): re-enumerated after {elapsed:.1f} s; "
        f"every option is back at its default"
    )
    completed = event(
        "ActionCompleted", "info", message, realsense_serial=serial, duration_s=round(elapsed, 2)
    )
    return 0, [completed]


# ----- CLI ---------------------------------------------------------------------------------------
def _emit(stream: TextIO, records: Iterable[dict[str, Any]]) -> None:
    stream.writelines(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    stream.flush()


def _positive_seconds(text: str) -> float:
    value = float(text)
    if not value > 0:
        raise argparse.ArgumentTypeError("must be a positive number of seconds")
    return value


def main(
    argv: Sequence[str] | None = None,
    *,
    env: Environment | None = None,
    stream: TextIO | None = None,
) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m driver_realsense.diagnostics",
        description="IO diagnostics plugin for Intel RealSense cameras (JSON lines on stdout).",
    )
    verbs = parser.add_subparsers(dest="verb", required=True)
    verbs.add_parser("describe", help="what this plugin matches and the actions it registers")
    checks = verbs.add_parser("diagnose", help="entities + status records; never opens a stream")
    checks.add_argument("--device", help="one camera (describe's device_ids); default: all")
    checks.add_argument("--parent", help="connectivity parent path (default host/usb-<port>)")
    checks.add_argument("--passive", action="store_true", help="sysfs only: never ask the SDK")
    checks.add_argument(
        "--period",
        type=_positive_seconds,
        default=DIAGNOSE_PERIOD_S,
        help=f"the host's poll period, sent as expected_period_s (default {DIAGNOSE_PERIOD_S:g})",
    )
    action = verbs.add_parser("act", help="run one registered action on one camera")
    action.add_argument("--device", required=True)
    action.add_argument("--action", required=True, help=", ".join(ACTION_NAMES))
    action.add_argument(
        "--confirm", help="every action but the queries: the camera's RealSense serial"
    )
    action.add_argument(
        "--dry-run",
        action="store_true",
        help="run nothing: print one action-result line naming the command and its preconditions",
    )
    action.add_argument("--key", help="set_config / reset_config: the option, sensor.option (color.gain)")
    action.add_argument("--value", help="set_config: the new value (a number, or true / false)")
    action.add_argument("--to", help="reset_config: default | stored (= default on a RealSense) | expected")
    arguments = parser.parse_args(argv)
    out = stream if stream is not None else sys.stdout
    if arguments.verb == "describe":
        version = (env or Environment()).record_version
        _emit(out, [describe(version)])
        return 0
    if arguments.verb == "diagnose":
        records = diagnose(
            arguments.device,
            env=env,
            passive=arguments.passive,
            parent=arguments.parent,
            period=arguments.period,
        )
        _emit(out, records)
        return 0
    code, records = act(
        arguments.device,
        arguments.action,
        arguments.confirm,
        dry_run=arguments.dry_run,
        env=env,
        key=arguments.key,
        value=arguments.value,
        to=arguments.to,
    )
    _emit(out if stream is not None else _record_stream(), records)
    return code


def _record_stream() -> TextIO:
    """``$IO_DIAGNOSTICS_RECORD_FD`` when the host runs an act on a terminal (io-diagnostics docs/runs-v1.md), else
    stdout, the protocol of every other verb (as driver_obsbot's)."""

    fd = os.environ.get(RECORD_FD_ENV)
    if fd and fd.isdigit():
        try:
            return os.fdopen(int(fd), "w", buffering=1)
        except OSError:
            pass
    return sys.stdout


if __name__ == "__main__":
    sys.exit(main())
