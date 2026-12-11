"""``IdleRealSenseCamera``: a plugged RealSense as robot_models' camera outside (``CAMERA_RGBD``), read-only and idle.

    from driver_realsense.idle import IdleRealSenseCamera
    camera = IdleRealSenseCamera("RealSense D405 219323070276", serial="219323070276")   # the USB serial
    camera.read()          # RgbdFrame with EMPTY (0 x 0) images: "connected, not streaming", identity in header.meta
    camera.settings()      # CameraSettings from the options read idle (no stream); frame_rate None: nothing streams
    camera.configure(...)  # ValueError: this part never writes
    camera.run("identify") # the one ask that streams: one colour + depth snapshot, then idle again; reads carry it after

What a plugged camera is opened as (``part = "driver_realsense:from_device"`` in robot-driver.toml: robot_drivers' launcher
serves ``robot_drivers.component(from_device(device))``; robot_drivers PEP 0006's default: "an owner started by a plug-in
never sends commands on its own" and streams nothing heavy on launch). :class:`driver_realsense.part.RealSenseCameraPart`
is the streaming part; this one never builds an ``rs.config`` or starts an ``rs.pipeline``.

- **A read is a presence check, not a frame.** sysfs only: is a RealSense with this USB serial still enumerated. It
  returns an ``RgbdFrame`` whose colour and depth images are 0 x 0, stamped now, ``header.meta["stream"] = "idle"``,
  plus the camera's identity (port, USB serial, and once the SDK answered: RealSense serial, firmware). WHY an explicit
  empty frame and not silence: RobotDx reads every component's ``current_state`` and reports a silent one as an error
  (io-monitor ``component_subscriber.records_for``, ``NoPortValue``); a camera that is plugged and idle is not broken.
  WHY not a single real frame: starting a stream holds the camera's nodes, which the rack recorder refuses to start
  beside (diagnostics.py "Busy means hands off"), and pushes an ``RgbdConfig`` nobody asked for. Decision:
  docs/peps/0004-a-plug-in-owner-serves-an-idle-camera.md.
- **The SDK is touched only briefly, only when the camera is free.** Identity (first read, until it succeeds) and
  ``settings()`` go through :mod:`driver_realsense.device` (``query_devices`` / sensors, no stream) after a holder check
  (``camera_free_holders``) and inside the rack bus lock SHARED, bounded by ``timeout_s``; the SDK objects are dropped
  before returning, so between those moments the owner holds no camera node. WHY the holder check is not on every read:
  it scans every process's fds (about 0.85 s on bam-GPU, 1143 processes, 2026-12-11).
- **A viewer asks for pixels with ``identify``** (the contract's standard "Identify (snapshot)": "take one frame and
  report what it shows"; RobotDx shows it as the page's utility, the component's ``request`` port runs it). Only then
  does this part stream: holder gate, rack bus lock EXCLUSIVE (a stream holds the camera's nodes, an act), a pipeline at
  the camera's own default profile and its current options (nothing written, no ``RgbdConfig`` pushed), about one second
  for auto exposure to settle, one aligned colour + depth frameset, stop. Every later read carries that snapshot (still
  ``meta["stream"] = "idle"``: nothing streams; ``meta["snapshot_stamp"]`` says when it was taken) until the next
  ``identify``. WHY (Device connectivity system, 2026-12-11: "read-only and idle unless a viewer asks"): the real D405
  had to be seen in RobotDx without the owner streaming on its own.
- **A read fails** (``CameraUnavailable``) when the camera is no longer enumerated: the part's diagnostics then say
  ``ReadFailed`` with why, as for any part.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from robot_drivers import camera as camera_contract  # robot_models PEP 0014: the outsides moved
from robot_models.interfaces.base import PartBase
from robot_msgs.sensor import CameraInfo, CameraSettings, Image, RgbdFrame
from robot_msgs.std import Header

from .diagnostics import BusLockHeld, Environment, rack_bus_lock
from .isp import COLOR_EXPOSURE_UNIT_S
from .layout import IDENTIFY_TIMEOUT_S, _bounded, find_camera, gate, identify
from .messages import META_PREFIX, to_rgbd_frame
from .records import RgbdFrame as DriverRgbdFrame

SNAPSHOT_SETTLE_S = 1.0  # auto exposure's settling time before the kept frameset (about 30 frames at the default 30 fps)
SNAPSHOT_TIMEOUT_S = 10.0  # the whole snapshot: pipeline start, settle, one frameset, stop
STEREO_EXPOSURE_UNIT_S = 1e-6  # the stereo module's exposure option is in microseconds (DepthConfig.exposure_us)


class CameraUnavailable(RuntimeError):
    """The camera is not enumerated, or another process holds it: nothing was opened."""


def idle_frame(name: str, meta: dict[str, str], *, stamp: float | None = None) -> RgbdFrame:
    """An RgbdFrame with no pixels: colour rgb8 0 x 0 x 3, depth 32FC1 0 x 0, ``meta["stream"] = "idle"``."""

    header = Header(stamp=time.time() if stamp is None else stamp, frame_id=name, meta={"stream": "idle", **meta})
    return RgbdFrame(color=Image(data=np.zeros((0, 0, 3), np.uint8), encoding="rgb8", header=header),
                     depth=Image(data=np.zeros((0, 0), np.float32), encoding="32FC1", header=header), header=header)


def idle_settings(values: dict[str, float], *, frame_id: str = "") -> CameraSettings:
    """``{"color.gain": 64.0, "stereo.exposure": 33000.0, ...}`` (options read idle) -> robot_msgs CameraSettings (SI).

    The colour sensor's options when it has one (a D435), else the stereo module's (a D405 has one module for both).
    ``frame_rate`` is None: no stream is chosen while idle. Every option rides in ``header.meta`` as ``realsense.<key>``
    (:data:`driver_realsense.messages.META_PREFIX`, the streaming part's spelling)."""

    sensor = "color" if any(key.startswith("color.") for key in values) else "stereo"

    def get(option: str) -> float | None:
        return values.get(f"{sensor}.{option}")

    exposure = get("exposure")
    unit = COLOR_EXPOSURE_UNIT_S if sensor == "color" else STEREO_EXPOSURE_UNIT_S
    auto_exposure, auto_white_balance = get("enable_auto_exposure"), get("enable_auto_white_balance")
    return CameraSettings(
        exposure_time=None if exposure is None else exposure * unit,
        gain=get("gain"),
        white_balance=get("white_balance"),
        auto_exposure=None if auto_exposure is None else auto_exposure != 0.0,
        auto_white_balance=None if auto_white_balance is None else auto_white_balance != 0.0,
        frame_rate=None,
        header=Header(stamp=time.time(), frame_id=frame_id,
                      meta={f"{META_PREFIX}{key}": f"{value:g}" for key, value in sorted(values.items())}),
    )


def snapshot(rs: Any, sdk_serial: str, *, settle_s: float = SNAPSHOT_SETTLE_S) -> DriverRgbdFrame:
    """One colour + depth frameset (depth aligned to colour, metres) from the RealSense whose SDK serial is
    ``sdk_serial``, at the camera's default profile and current options: no option is written. The pipeline is stopped
    before this returns, whatever happens."""

    config = rs.config()
    config.enable_device(sdk_serial)
    config.enable_stream(rs.stream.color, 0, 0, rs.format.rgb8, 0)  # 0 = the camera's default size / rate
    config.enable_stream(rs.stream.depth, 0, 0, rs.format.z16, 0)
    pipeline = rs.pipeline(rs.context())
    profile = pipeline.start(config)
    try:
        scale_m = float(profile.get_device().first_depth_sensor().get_depth_scale())
        align = rs.align(rs.stream.color)
        deadline = time.monotonic() + settle_s
        while True:
            frames = align.process(pipeline.wait_for_frames(5000))
            color, depth = frames.get_color_frame(), frames.get_depth_frame()
            if color and depth and time.monotonic() >= deadline:
                break
        return DriverRgbdFrame(rgb=np.asanyarray(color.get_data()).copy(),
                               depth_m=(np.asanyarray(depth.get_data()).astype(np.float32) * scale_m).astype(np.float32),
                               timestamp_s=time.time(), frame_number=int(color.get_frame_number()))
    finally:
        pipeline.stop()


def _usb_serial(device: Any) -> str:
    """A DeviceAddress (robot_msgs Usb: its ``serial``), a device key (``usb:8086:0b5b:<serial>[@port]``) or a bare USB
    serial -> the USB descriptor serial. ValueError for an address that names no serial."""

    serial = getattr(device, "serial", None)
    if serial is None and isinstance(device, str):
        serial = device
        if device.startswith("usb:"):
            parts = device.partition("@")[0].split(":")
            serial = parts[3] if len(parts) == 4 else ""
    if not serial:
        raise ValueError(f"{device!r} names no USB serial: a RealSense is opened by its USB descriptor serial")
    return str(serial)


def from_device(device: Any, *, env: Environment | None = None) -> IdleRealSenseCamera:
    """The read-only, idle part of the plugged RealSense ``device`` names: a robot_msgs DeviceAddress (``Usb``), a device
    key (``usb:8086:0b5b:219323070276``) or a USB serial. What robot-driver.toml's ``part`` names (robot_drivers' launcher
    wraps it in ``robot_drivers.component`` and serves it). Reads sysfs only; opens nothing until the first read.
    LookupError ("not scanned: ...") when no such camera is plugged in."""

    from .layout import camera_name

    env = env if env is not None else Environment()
    serial = _usb_serial(device)
    camera = find_camera(serial, env)
    if camera is None:
        raise LookupError(f"not scanned: no RealSense with USB serial {serial} is plugged in")
    return IdleRealSenseCamera(camera_name(camera), serial=serial, env=env)


class IdleRealSenseCamera(PartBase):
    """``CAMERA_RGBD`` of one plugged RealSense, never streamed (module docstring). ``serial``: the USB descriptor
    serial (the device key's). ``env``: where it looks (diagnostics.Environment; fakes in the tests)."""

    settings_type = CameraSettings
    kind = "rgbd"
    simulated = False
    # WHY no reset: a hardware reset is a command. identify is the viewer's one ask for pixels (module docstring).
    UTILITIES = tuple(utility for utility in camera_contract.UTILITIES if utility.name in ("check_comms", "identify"))

    def __init__(self, name: str, *, serial: str, env: Environment | None = None,
                 timeout_s: float = IDENTIFY_TIMEOUT_S) -> None:
        super().__init__(name)
        self.serial = serial
        self.env = env if env is not None else Environment()
        self.timeout_s = timeout_s
        self.identity: dict[str, str] = {}  # what the SDK said, once it did
        self.sdk_reads = 0  # how many times the SDK was asked (identity + settings); the tests hold it small
        self.snapshot: RgbdFrame | None = None  # the last identify's frameset (robot_msgs), carried by every read

    # ---- the stream: a presence check
    def _present(self) -> Any:
        camera = find_camera(self.serial, self.env)
        if camera is None:
            raise CameraUnavailable(f"no RealSense with USB serial {self.serial} is plugged in")
        return camera

    def _read(self) -> RgbdFrame:
        camera = self._present()
        if not self.identity:
            self._try_identify(camera)
        meta = {"usb_serial": camera.usb_serial, "usb_port": camera.port, "product_id": camera.product_id,
                "model": camera.model, "usb_version": camera.usb_version, **self.identity}
        frame = idle_frame(self.name, meta)
        if self.snapshot is not None:
            meta = {**frame.header.meta, "snapshot_stamp": repr(float(self.snapshot.header.stamp)),
                    **{f"snapshot_{key}": value for key, value in self.snapshot.header.meta.items()}}
            header = Header(stamp=frame.header.stamp, frame_id=self.name, meta=meta)
            frame = RgbdFrame(color=Image(data=self.snapshot.color.data, encoding="rgb8", header=header),
                              depth=Image(data=self.snapshot.depth.data, encoding="32FC1", header=header), header=header)
        return frame

    def _try_identify(self, camera: Any) -> None:
        if gate(camera, self.serial, self.env):
            return  # held by another process: hands off; the next read tries again
        try:
            self.sdk_reads += 1
            self.identity = _bounded(lambda: identify(camera, self.env), self.timeout_s)
        except (BusLockHeld, ImportError, LookupError, TimeoutError, RuntimeError):
            return  # an identity not read yet is not a failed read: the camera is enumerated

    def camera_info(self) -> CameraInfo | None:
        """None: idle, no stream profile is chosen, so there are no intrinsics to report. WHY not raise: the component
        counts a raise as a fault (an error diagnostics record on its first step, a logged refusal) for a camera that is
        simply not streaming; None publishes nothing on ``camera_info``."""
        return None

    # ---- settings: read idle, never written
    def _settings(self) -> CameraSettings:
        camera = self._present()
        refused = gate(camera, self.serial, self.env)
        if refused:
            raise CameraUnavailable(refused.removeprefix("not scanned: "))
        self.sdk_reads += 1
        return idle_settings(_bounded(lambda: self._read_options(camera), self.timeout_s), frame_id=self.name)

    def _read_options(self, camera: Any) -> dict[str, float]:
        from .device import open_device

        with rack_bus_lock(self.env.lock_path, self.env.proc_root, shared=True):
            device = open_device(camera.hardware_id if camera.usb_serial else camera.port, rs=self.env.load_sdk(),
                                 sys_root=self.env.sys_root)
            try:
                return {reading.key: reading.value for reading in device.read_options() if reading.value is not None}
            finally:
                del device  # WHY: hold no SDK object (and so no camera node) between reads

    # ---- identify: the one ask that streams
    def _identify(self) -> dict[str, Any]:
        camera = self._present()
        refused = gate(camera, self.serial, self.env)
        if refused:
            raise CameraUnavailable(refused.removeprefix("not scanned: "))
        if not self.identity:
            self._try_identify(camera)
        sdk_serial = self.identity.get("serial_number")
        if not sdk_serial:
            raise CameraUnavailable(f"{self.name}: its RealSense serial is not read yet, so no stream can name it")
        self.sdk_reads += 1
        with rack_bus_lock(self.env.lock_path, self.env.proc_root):  # EXCLUSIVE: a stream holds the camera's nodes
            frame = _bounded(lambda: snapshot(self.env.load_sdk(), sdk_serial), SNAPSHOT_TIMEOUT_S)
        self.snapshot = to_rgbd_frame(frame, frame_id=f"{self.name}_optical")
        valid = frame.depth_m > 0.0
        return {"kind": self.kind, "stamp": frame.timestamp_s, "width": int(frame.rgb.shape[1]),
                "height": int(frame.rgb.shape[0]), "mean_level": round(float(frame.rgb.mean()), 2),
                "depth_valid": round(float(valid.mean()), 3),
                "median_depth_m": round(float(np.median(frame.depth_m[valid])), 3) if valid.any() else None}

    def _apply(self, changes: dict[str, Any]) -> None:
        raise ValueError(f"{self.name!r} is read-only: a plug-in owner never writes to the camera "
                         "(robot_drivers PEP 0006); configure it through diagnostics' set_config")

    def _reset(self) -> None:
        raise ValueError(f"{self.name!r} is read-only: no reset")


__all__ = ["CameraUnavailable", "IdleRealSenseCamera", "from_device", "idle_frame", "idle_settings"]
