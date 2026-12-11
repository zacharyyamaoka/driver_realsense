"""The owner of one plugged RealSense: a like_keras deployment holding the camera's one row, so RobotDx (and any script)
reads it through like_keras (io-monitor PEP 0015: the owner deployment IS the layout; robot_drivers PEP 0006: one owner
per device, every client only attaches).

    python -m driver_realsense_owner 219323070276     # the camera's USB serial; prints "ready usb:8086:0b5b:219323070276"

WHY a package of its own beside driver_realsense (in the same wheel, as driver_moteus_owner beside driver_moteus,
driver_moteus docs/peps/0005): the owner is a like_keras application ABOVE the driver, and no driver_realsense module
imports like_keras or robot_components (tests/test_owner.py holds that; Zach, 2026-12-10: like_keras sits above the
driver). It needs like_keras and robot_components installed (this repo's dev group); driver_realsense itself imports
neither.

    from driver_realsense_owner import camera_deployment
    deployment = camera_deployment("219323070276")    # layout() finds it, then one System:
    deployment.describe()["components"]                #   realsense_219323070276.self -> RgbdCameraComponent
    deployment.start()

The tree is ``driver_realsense.layout``'s: ONE component, ``self``, the camera device's own row (``self`` = "stands for my
enclosing system", the fdcanusb owner's spelling). Its ``current_state``, ``current_config`` and ``diagnostics`` are
exposed as ``self__<port>``; RobotDx maps them back through the sheet's ``exposed`` map and finds the contract
(camera/rgbd) from the component class (robot_drivers.component.COMPONENT_CLASS).

READ-ONLY AND IDLE (robot_drivers PEP 0006's default for an owner started by a plug-in): the part is
:class:`driver_realsense.idle.IdleRealSenseCamera`: no stream, no write, no reset. ``current_state`` is an empty "idle"
frame (no pixels, the identity in ``header.meta``), ``current_config`` the options read idle once (and on a
``get_config``), ``diagnostics`` a heartbeat over the presence reads (the camera diagnostics' frame-rate, blank-frame and
depth checks judge pixels, and an idle camera has none; docs/peps/0004).

The device key is robot_drivers PEP 0006's: ``usb:8086:<pid>:<USB serial>`` (no port: the same camera on another port
keeps its address). The owner also links ``<key>@<port>.sock``, the spelling RobotDx's owner attach reads today
(io-monitor PEP 0013/0015, ``component_subscriber.device_key``). WHY both: PEP 0006 build step 5 moves RobotDx to the
port-less name; until it lands RobotDx would find no owner. Drop the alias then (``LEGACY_ALIAS``).
"""

from __future__ import annotations

import os
import re
import sys
import threading
from collections.abc import Callable
from typing import Any

from driver_realsense.diagnostics import Environment
from driver_realsense.layout import Layout, find_camera, layout, scan_ran

PORTS = ("current_state", "current_config", "diagnostics")
HZ = 2.0  # presence reads per second: sysfs only (a few ms); the heartbeat warns past 1 s without one
LEGACY_ALIAS = True  # also link <key>@<port>.sock for RobotDx's current attach (module docstring)


class CameraRefused(RuntimeError):
    """The owner will not own this camera (not plugged, held by another process, the rack bus lock held)."""


# ------------------------------------------------------------------------------------------------- the system


def _system_name(serial: str) -> str:
    return re.sub(r"\W", "_", f"realsense_{serial}")


def camera_system(serial: str, *, name: str | None = None, env: Environment | None = None,
                  layout_result: Layout | None = None, timeout_s: float = 3.0) -> Any:
    """One like_keras System for the camera (see the module docstring). Raises CameraRefused when no RealSense with this
    USB serial is plugged in. ``env`` replaces where it looks (the tests' fake sysfs, /proc and SDK)."""

    import dataclasses

    import like_keras as lk
    from robot_components import RgbdCameraComponent
    from robot_diagnostics import Diagnostics

    from driver_realsense.layout import camera_part

    env = env if env is not None else Environment()
    result = layout_result if layout_result is not None else layout(serial, env=env, timeout_s=timeout_s)
    if not result.children:
        raise CameraRefused(result.note)
    row = result.children[0]
    part = camera_part(row.name, **row.args, env=env)
    if row.identity:
        part.identity = {key: value for key, value in row.identity.items() if value}
    # WHY the stock component with a heartbeat-only spec: RgbdCameraDiagnostics judges frame rate, blank frames and valid
    # depth, which an idle camera (no pixels, by design) would fail; the heartbeat still says whether it is enumerated.
    config = dataclasses.replace(RgbdCameraComponent.Config(), dx=Diagnostics())
    component = RgbdCameraComponent(driver=part, config=config)
    system = lk.System(name or _system_name(serial))
    system.add(component, "self")
    system.expose(**{f"self__{port}": getattr(component.o, port) for port in PORTS})
    system.__dict__["layout"] = result
    system.__dict__["parts"] = {"self": part}
    return system


def camera_deployment(serial: str, *, hz: float = HZ, **options: Any) -> Any:
    """``camera_system(serial, **options)`` placed on one thread at ``hz``: the builder robot_drivers' launcher calls
    (PEP 0006: returns an unstarted Deployment)."""

    import like_keras as lk

    system = camera_system(serial, **options)
    deployment = lk.Deployment(system)
    deployment.place(system, hz=hz)
    return deployment


# ------------------------------------------------------------------------------------------------- the owner process


def device_key(serial: str, *, env: Environment | None = None) -> tuple[str, str]:
    """``(usb:8086:<pid>:<USB serial>, usb:8086:<pid>:<USB serial>@<port>)``: the PEP 0006 name and RobotDx's current
    spelling. Raises CameraRefused when no RealSense with this USB serial is plugged in. Reads sysfs only."""

    camera = find_camera(serial, env if env is not None else Environment())
    if camera is None:
        raise CameraRefused(f"no RealSense with USB serial {serial} is plugged in")
    key = f"usb:8086:{camera.product_id}:{camera.usb_serial}"
    return key, f"{key}@{camera.port}"


def _answers(path: str) -> bool:
    import socket

    probe = socket.socket(socket.AF_UNIX)
    probe.settimeout(0.5)
    try:
        probe.connect(path)
        return True
    except OSError:
        return False
    finally:
        probe.close()


def serve(serial: str, *, runtime_dir: str | None = None, stop: threading.Event | None = None,
          ready: Callable[[str], None] = print, env: Environment | None = None, hz: float = HZ,
          timeout_s: float = 3.0) -> int:
    """Own one camera until ``stop`` is set (the CLI sets it on SIGINT / SIGTERM / SIGHUP): build and start
    ``camera_deployment(serial)``, link ``<runtime>/like_keras/<device key>.sock`` (and the ``@<port>`` alias) to its
    attach socket (a System's name cannot hold the key's ``:``), say ``ready <key>``, and on stop remove the links and
    stop cleanly.

    Returns 2, having opened nothing, when another live owner already answers at either name, or when ``layout()``
    refused: the camera is not plugged in, another process holds it, or the rack bus lock is held."""

    from like_keras.attach import socket_path

    env = env if env is not None else Environment()
    try:
        key, alias = device_key(serial, env=env)
    except CameraRefused as refused:
        print(f"refused: {refused}", file=sys.stderr)
        return 2
    directory = os.path.join(runtime_dir or os.environ.get("XDG_RUNTIME_DIR") or "/tmp", "like_keras")
    links = [os.path.join(directory, f"{name}.sock") for name in ((key, alias) if LEGACY_ALIAS else (key,))]
    for link in links:
        if _answers(link):
            print(f"refused: {link} already answers (one owner per camera)", file=sys.stderr)
            return 2
    result = layout(serial, env=env, timeout_s=timeout_s)
    if not scan_ran(result):
        print(f"refused: {result.note}", file=sys.stderr)
        return 2
    deployment = camera_deployment(serial, hz=hz, env=env, layout_result=result)
    target = socket_path(deployment.describe()["attach"]["socket"])
    stop = stop if stop is not None else threading.Event()
    deployment.start()
    made: list[str] = []
    try:
        os.makedirs(directory, exist_ok=True)
        for link in links:
            if os.path.lexists(link):
                os.unlink(link)  # a dead owner's link (it did not answer above)
            os.symlink(target, link)
            made.append(link)
        ready(f"ready {key}")
        sys.stdout.flush()
        stop.wait()
    finally:
        try:
            for link in made:
                if os.path.islink(link) and os.readlink(link) == target:
                    os.unlink(link)
        finally:
            deployment.stop()
    return 0


def main(argv: list[str] | None = None) -> int:
    import argparse
    import signal

    parser = argparse.ArgumentParser(prog="python -m driver_realsense_owner",
                                     description="Own one plugged RealSense, read-only and idle: its row as one "
                                                 "like_keras deployment, attachable at "
                                                 "$XDG_RUNTIME_DIR/like_keras/<device key>.sock.")
    parser.add_argument("serial", help="the camera's USB descriptor serial (the device key's), e.g. 219323070276")
    parser.add_argument("--hz", type=float, default=HZ, help=f"presence reads per second (default {HZ:g})")
    options = parser.parse_args(argv)
    stop = threading.Event()
    # WHY our own handlers, installed before start(): like_keras installs its ending only over SIG_DFL, so the owner
    # removes its links and stops its deployment itself, then exits 0 (a clean stop for systemd)
    for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, lambda *_: stop.set())
    return serve(options.serial, stop=stop, hz=options.hz)


__all__ = ["HZ", "LEGACY_ALIAS", "PORTS", "CameraRefused", "camera_deployment", "camera_system", "device_key", "main",
           "serve"]
