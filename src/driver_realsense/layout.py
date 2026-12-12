"""What hangs under one plugged RealSense: the camera itself, one row. Read-only, bounded.

    from driver_realsense.layout import layout
    layout("219323070276")                  # Layout(children=(camera,), note="") -- the D405 on 6-1
    layout("219323070276", identify=False)  # sysfs and /proc only: the SDK is never loaded

    uv run python -m driver_realsense.layout 219323070276 [--no-identify]    # one JSON line

The same shape as driver_moteus.layout (an fdcanusb names its adapter row and one row per board): the USB layer names the
driver (robot-driver.toml's [[driver.match]]), and the driver names the device's children. A RealSense has none: its
colour and depth are streams of ONE device, not devices (Zach, 2026-12-11, on the fdcanusb: "the only devices are the
canfd adapter and the FOC things"), so the layout is the camera's own row (``kind="camera"``, ``path=""``), naming the
robot_models part that reads it (``part`` + ``args``, JSON-plain) so a host builds it without knowing RealSense.

Nothing here is a new way to reach the camera; it is the diagnostics plugin's own code and rules
(:mod:`driver_realsense.diagnostics`):

- the camera is found in sysfs (``diagnostics.list_cameras``) by its USB descriptor serial, the one the device key
  ``usb:8086:<pid>:<USB serial>`` carries (NOT the RealSense serial: see that module's "Two serials");
- **busy means hands off**: a camera another process holds (``camera_free_holders``: its video or usbfs node, or a running
  realsense-viewer) is reported with its holder named, never touched;
- the SDK is asked (``identify=True``) only while this process holds the camera's own lock SHARED (``camera_lock``; never
  the rack's CAN bus lock, which an fdcanusb owner holds for its whole life), only
  through ``rs.context().query_devices()`` and ``camera_info`` (:func:`driver_realsense.device.select_device`), never a
  stream, and inside ``timeout_s``: an SDK that hangs costs ``timeout_s``, never the caller. Its SDK objects are dropped
  before returning, so nothing here keeps a node open.

``note`` says why the row is incomplete; it starts with ``"not scanned"`` when the camera must not be opened at all (not
plugged, held by another process, its lock held by another process's act on it).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

from .diagnostics import (
    MODEL_IDS,
    CameraLockHeld,
    Environment,
    UsbCamera,
    camera_free_holders,
    camera_lock,
    list_cameras,
)

if TYPE_CHECKING:
    from .idle import IdleRealSenseCamera

CAMERA_PART = "driver_realsense.layout:camera_part"
IDENTIFY_TIMEOUT_S = 3.0
NOT_SCANNED = "not scanned"


@dataclass(frozen=True)
class Child:
    """One thing under the device. Paths are relative to the device (the camera's own row is ``""``)."""

    path: str  # "" (the camera itself)
    name: str  # "RealSense D405 219323070276" (also the built part's name)
    kind: str  # "camera"
    via: str  # the parent's path: "" (the device)
    part: str  # "module:Callable" that builds the robot_models part reading it
    args_list: tuple = ()
    args: dict = field(default_factory=dict)  # JSON-plain kwargs for ``part``
    hardware_id: str = ""  # usb:8086:<pid>:<USB serial>, what every observer reads from sysfs
    identity: dict = field(default_factory=dict)  # what the SDK said (RealSense serial, firmware, ...), {} when not asked


@dataclass(frozen=True)
class Layout:
    children: tuple[Child, ...]
    note: str = ""  # why the row is incomplete ("not scanned: held by pid 4187 python", ...); "" when all was read
    port: str = ""  # the camera's USB port ("6-1"), "" when it is not plugged in
    product_id: str = ""  # "0b5b"


def camera_name(camera: UsbCamera) -> str:
    return f"RealSense {camera.model} {camera.usb_serial or camera.port}"


def find_camera(serial: str, env: Environment) -> UsbCamera | None:
    """The plugged RealSense whose USB descriptor serial is ``serial`` (case-insensitive), from sysfs only."""

    wanted = serial.strip().lower()
    return next((camera for camera in list_cameras(env) if camera.usb_serial.lower() == wanted), None)


def scan_ran(result: Layout) -> bool:
    """False when ``layout()`` refused the camera or never found it (its note then starts with "not scanned")."""

    return not result.note.startswith(NOT_SCANNED)


def gate(camera: UsbCamera | None, serial: str, env: Environment) -> str:
    """"" when this process may read the camera now; else the "not scanned: ..." reason. sysfs and /proc only."""

    if camera is None:
        return f"{NOT_SCANNED}: no RealSense with USB serial {serial} is plugged in"
    holders = camera_free_holders(camera, env)
    if holders:
        return f"{NOT_SCANNED}: held by {', '.join(holders)}"
    return ""


def identify(camera: UsbCamera, env: Environment) -> dict[str, str]:
    """The SDK's identity of ``camera`` (``camera_info`` only, no stream), under the camera's own lock SHARED. Raises
    CameraLockHeld, ImportError (no pyrealsense2) or LookupError (the SDK does not list it)."""

    from .device import select_device

    with camera_lock(camera, env, shared=True):
        rs = env.load_sdk()
        info = select_device(camera.hardware_id if camera.usb_serial else camera.port, rs=rs, sys_root=env.sys_root)
        return {"serial_number": info.serial, "name": info.name, "model": info.model,
                "firmware_version": info.firmware_version, "usb_type": info.usb_type, "product_line": info.product_line}


def _bounded(call: Any, timeout_s: float) -> Any:
    """``call()`` on a worker thread; TimeoutError after ``timeout_s`` (the thread is abandoned, never joined)."""

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="realsense-identify")
    try:
        return pool.submit(call).result(timeout_s)
    except concurrent.futures.TimeoutError:
        raise TimeoutError(f"the SDK did not answer within {timeout_s:g} s") from None
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def layout(serial: str, *, identify_sdk: bool = True, timeout_s: float = IDENTIFY_TIMEOUT_S,
           env: Environment | None = None) -> Layout:
    """The camera with USB serial ``serial`` as one row (see the module docstring). Never raises for a camera that is
    absent, held or silent: ``note`` says why."""

    env = env if env is not None else Environment()
    camera = find_camera(serial, env)
    refused = gate(camera, serial, env)
    if camera is None:
        return Layout((), note=refused)
    model_id = MODEL_IDS.get(camera.model, "")
    row = Child(path="", name=camera_name(camera), kind="camera", via="", part=CAMERA_PART,
                args={"serial": camera.usb_serial or camera.port}, hardware_id=camera.hardware_id,
                identity={"model_id": model_id} if model_id else {})
    base = Layout((row,), note=refused, port=camera.port, product_id=camera.product_id)
    if refused or not identify_sdk:
        return base
    try:
        found = _bounded(lambda: identify(camera, env), timeout_s)
    except CameraLockHeld as held:
        return Layout((row,), note=f"{NOT_SCANNED}: its lock is held by {held.args[0]}", port=camera.port,
                      product_id=camera.product_id)
    except Exception as error:
        return Layout((row,), note=f"identity not read: {type(error).__name__}: {error}", port=camera.port,
                      product_id=camera.product_id)
    identity = {**row.identity, **found}
    return Layout((Child(**{**asdict(row), "identity": identity}),), port=camera.port, product_id=camera.product_id)


def camera_part(name: str, *, serial: str, env: Environment | None = None) -> IdleRealSenseCamera:
    """The read-only, idle part of one plugged camera (:class:`driver_realsense.idle.IdleRealSenseCamera`): it never
    streams; each read is a presence and holder check, the SDK asked briefly under the camera's own lock."""

    from .idle import IdleRealSenseCamera

    return IdleRealSenseCamera(name, serial=serial, env=env)


def to_json(result: Layout) -> str:
    return json.dumps(asdict(result), sort_keys=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m driver_realsense.layout",
                                     description="What hangs under one plugged RealSense, read-only: one JSON line.")
    parser.add_argument("serial", help="the camera's USB descriptor serial (the device key's), e.g. 219323070276")
    parser.add_argument("--no-identify", action="store_true", help="sysfs and /proc only; never load the SDK")
    parser.add_argument("--timeout", type=float, default=IDENTIFY_TIMEOUT_S, help="the SDK's bound, seconds")
    options = parser.parse_args(argv)
    print(to_json(layout(options.serial, identify_sdk=not options.no_identify, timeout_s=options.timeout)))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["CAMERA_PART", "Child", "Layout", "camera_name", "camera_part", "find_camera", "gate", "identify", "layout",
           "main", "scan_ran", "to_json"]
