"""``IdleRealSenseCamera``: a plugged RealSense as robot_models' camera outside (``CAMERA_RGBD``), read-only and idle.

    from driver_realsense.idle import IdleRealSenseCamera
    camera = IdleRealSenseCamera("RealSense D405 219323070276", serial="219323070276")   # the USB serial
    camera.read()          # RgbdFrame with EMPTY (0 x 0) images: "connected, not streaming", identity in header.meta
    camera.settings()      # CameraConfig from the options read idle (no stream); frame_rate None: nothing streams
    camera.configure(CameraConfig(color_enabled=True, depth_enabled=True))   # streams on request; depth_enabled=False
                           # restarts with colour alone; both False is idle again. Any option write: ValueError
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
  (``camera_free_holders``) and inside the camera's own lock SHARED (``diagnostics.camera_lock``), bounded by ``timeout_s``; the SDK objects are dropped
  before returning, so between those moments the owner holds no camera node. WHY the holder check is not on every read:
  it scans every process's fds (about 0.85 s on bam-GPU, 1143 processes, 2026-12-11).
- **A viewer asks for pixels with ``identify``** (the contract's standard "Identify (snapshot)": "take one frame and
  report what it shows"; RobotDx shows it as the page's utility, the component's ``request`` port runs it). Only then
  does this part stream: holder gate, the camera's own lock EXCLUSIVE (a stream holds the camera's nodes, an act), a pipeline at
  the camera's own default profile and its current options (nothing written, no ``RgbdConfig`` pushed), about one second
  for auto exposure to settle, one aligned colour + depth frameset, stop. Every later read carries that snapshot (still
  ``meta["stream"] = "idle"``: nothing streams; ``meta["snapshot_stamp"]`` says when it was taken) until the next
  ``identify``. WHY (Device connectivity system, 2026-12-11: "read-only and idle unless a viewer asks"): the real D405
  had to be seen in RobotDx without the owner streaming on its own.
- **A read fails** (``CameraUnavailable``) when the camera is no longer enumerated: the part's diagnostics then say
  ``ReadFailed`` with why, as for any part.
- **Streams switch on request** (CameraConfig ``color_enabled`` / ``depth_enabled``, robot_msgs 0.37; docs/peps/0005).
  Idle is both off, and that is what ``settings()`` says. ``configure(CameraConfig(color_enabled=True,
  depth_enabled=True))`` starts one pipeline (`open_stream`: 640 x 480 colour, plus depth aligned onto it, at 30 fps or
  the part's ``frame_rate_max`` if lower, the camera's current options: nothing written); a read is then the newest frameset (colour + depth), or the colour
  Image alone while depth is off, or None when no new frame arrived since the last read. Switching a stream stops this
  camera's pipeline and starts the new set (restart tier: only this camera; the deployment and its other ports keep
  running); both off goes back to idle. Never depth alone: it is aligned onto colour. Every other field stays read-only
  (fixed tier: a plug-in owner never writes an option, robot_drivers PEP 0006). WHY (Zach, 2026-12-11): "verify this
  works ... try doing it on the RealSense camera and see like, can we turn on and off a port streaming basically."
- **The config comes from the camera's robotparts part** (``from_device(..., part=)``, else ``load_part`` by the model
  sysfs reports): robot_drivers' ``camera_limits_from_part`` reads its frame rate, resolution, depth range and field of
  view; the stream's frame rate is capped by it, a stream beyond its resolution refuses at build, and every
  ``settings()`` read carries the limits as ``part.*`` in ``header.meta`` (``part.id`` "" when no part was read).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from robot_drivers import camera as camera_contract  # robot_models PEP 0014: the outsides moved
from robot_models.interfaces.base import PartBase
import json
from dataclasses import replace

from robot_msgs.sensor import CameraConfig, CameraInfo, Image, RgbdFrame
from robot_msgs.std import Header

try:
    from robot_drivers.camera_part import CameraLimits, camera_config_from_part, camera_limits_from_part
except ImportError:  # WHY (2026-12-12): the running lk-usb units put an older robot_drivers worktree first on PYTHONPATH
    # (robot_drivers-wt-dora, before camera_part landed in a9c2ab4); a restart must still stream, at the stock profile.
    camera_config_from_part = camera_limits_from_part = None  # type: ignore[assignment]

    class CameraLimits:  # type: ignore[no-redef]
        part_id = ""
        frame_rate_max = None

        def meta(self) -> dict[str, str]:
            return {}

from .diagnostics import CameraLockHeld, Environment, camera_lock, identified_model_id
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


def idle_settings(values: dict[str, float], *, frame_id: str = "") -> CameraConfig:
    """``{"color.gain": 64.0, "stereo.exposure": 33000.0, ...}`` (options read idle) -> robot_msgs CameraConfig (SI).

    The colour sensor's options when it has one (a D435), else the stereo module's (a D405 has one module for both).
    ``frame_rate`` is None: no stream is chosen while idle. Every option rides in ``header.meta`` as ``realsense.<key>``
    (:data:`driver_realsense.messages.META_PREFIX`, the streaming part's spelling)."""

    sensor = "color" if any(key.startswith("color.") for key in values) else "stereo"

    def get(option: str) -> float | None:
        return values.get(f"{sensor}.{option}")

    exposure = get("exposure")
    unit = COLOR_EXPOSURE_UNIT_S if sensor == "color" else STEREO_EXPOSURE_UNIT_S
    auto_exposure, auto_white_balance = get("enable_auto_exposure"), get("enable_auto_white_balance")
    return CameraConfig(
        exposure_time=None if exposure is None else exposure * unit,
        gain=get("gain"),
        white_balance=get("white_balance"),
        auto_exposure=None if auto_exposure is None else auto_exposure != 0.0,
        auto_white_balance=None if auto_white_balance is None else auto_white_balance != 0.0,
        frame_rate=None,
        color_enabled=False,  # idle: nothing streams (IdleRealSenseCamera reports what it streams after a configure)
        depth_enabled=False,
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


STREAM_WIDTH, STREAM_HEIGHT, STREAM_FPS = 640, 480, 30  # what a requested stream runs at (every D4xx has 640x480@30)
STREAM_TIERS = {"color_enabled": "restart", "depth_enabled": "restart"}
"""The only fields the plug-in owner changes: which streams its pipeline runs (restart: this camera's pipeline only)."""


class LiveStream:
    """One running pipeline of one RealSense: colour, plus depth aligned onto it when ``depth``. ``poll()`` is the newest
    frameset not yet returned (None when none arrived since), never blocking: the owner steps at 50 Hz and must not
    wait on a 30 fps camera. ``stop()`` ends it (idempotent)."""

    def __init__(self, rs: Any, sdk_serial: str, *, depth: bool, width: int = STREAM_WIDTH,
                 height: int = STREAM_HEIGHT, fps: int = STREAM_FPS) -> None:
        self.rs, self.depth = rs, depth
        config = rs.config()
        config.enable_device(sdk_serial)
        config.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
        if depth:
            config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        self.pipeline = rs.pipeline(rs.context())
        profile = self.pipeline.start(config)
        self.scale_m = float(profile.get_device().first_depth_sensor().get_depth_scale()) if depth else 0.0
        self.align = rs.align(rs.stream.color) if depth else None
        self.intrinsics = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.running = True

    def poll(self) -> DriverRgbdFrame | None:
        frames = self.pipeline.poll_for_frames()
        if not frames:
            return None
        if self.align is not None:
            frames = self.align.process(frames)
        color = frames.get_color_frame()
        if not color:
            return None
        depth_m = None
        if self.depth:
            depth = frames.get_depth_frame()
            if not depth:
                return None
            depth_m = (np.asanyarray(depth.get_data()).astype(np.float32) * self.scale_m).astype(np.float32)
        return DriverRgbdFrame(rgb=np.asanyarray(color.get_data()).copy(), depth_m=depth_m,
                               timestamp_s=time.time(), frame_number=int(color.get_frame_number()))

    def camera_info(self) -> CameraInfo:
        native = self.intrinsics
        k = [[native.fx, 0.0, native.ppx], [0.0, native.fy, native.ppy], [0.0, 0.0, 1.0]]
        lens = {"d": list(native.coeffs)} if any(native.coeffs) else {}
        return CameraInfo(width=native.width, height=native.height, k=k, **lens)

    def stop(self) -> None:
        if self.running:
            self.running = False
            try:
                self.pipeline.stop()
            except RuntimeError:
                pass  # already stopped, or the camera left


def open_stream(rs: Any, sdk_serial: str, *, depth: bool, width: int = STREAM_WIDTH, height: int = STREAM_HEIGHT,
                fps: int = STREAM_FPS) -> LiveStream:
    """Start the pipeline a stream switch asks for (tests swap this for a fake, as ``snapshot``)."""

    return LiveStream(rs, sdk_serial, depth=depth, width=width, height=height, fps=fps)


def load_part(model_id: str) -> Any:
    """The robotparts part ``model_id`` names (``realsense-d405``), or None: no id, robotparts not installed in this
    env, or no such part. WHY optional (2026-12-12): robotparts is a 131 MB, catalogue-sized package this driver never
    needs to stream, so it is read when the env has it and the owner streams its stock profile when it does not; the
    settings then say ``part.id = ""`` instead of pretending a part was read."""

    if not model_id:
        return None
    try:
        from robotparts import v2
    except ImportError:
        return None
    try:
        return v2.get(model_id)
    except (KeyError, LookupError, ValueError):
        return None


def stream_profile(part: Any) -> tuple[CameraLimits, int]:
    """The part's limits and the frame rate a requested stream runs at: ``STREAM_FPS``, lowered to the part's
    ``frame_rate_max``. ValueError (naming the part) when the ``STREAM_WIDTH`` x ``STREAM_HEIGHT`` stream is beyond the
    resolution the part states. No part: no limits, the stock profile."""

    if part is None or camera_limits_from_part is None:
        return CameraLimits(), STREAM_FPS
    limits = camera_limits_from_part(part)
    fps = STREAM_FPS if limits.frame_rate_max is None else min(STREAM_FPS, int(limits.frame_rate_max))
    camera_config_from_part(part, frame_rate=fps)  # the frame rate a stream asks for, checked against the part
    limits.check_stream(STREAM_WIDTH, STREAM_HEIGHT, fps)
    return limits, fps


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


def from_device(device: Any, *, env: Environment | None = None, part: Any = None) -> IdleRealSenseCamera:
    """The read-only, idle part of the plugged RealSense ``device`` names: a robot_msgs DeviceAddress (``Usb``), a device
    key (``usb:8086:0b5b:219323070276``) or a USB serial. What robot-driver.toml's ``part`` names (robot_drivers' launcher
    wraps it in ``robot_drivers.component`` and serves it). Reads sysfs only; opens nothing until the first read.
    LookupError ("not scanned: ...") when no such camera is plugged in.

    ``part``: the camera's robotparts part (anything with ``specs`` / ``datasheet`` and ``canonical`` /
    ``parameter_mapping``); None looks it up by the model sysfs reports (``load_part``). Its limits set the stream's
    frame rate and are checked against its resolution (``stream_profile``), and ride in every ``settings()`` read.
    WHY (Zach's end-to-end goal, 2026-12-12: datasheet -> robotparts part -> from_part fills the driver config -> the
    deployment): the deployment's config comes from the part, not only from what the device enumerates as."""

    from .layout import camera_name

    env = env if env is not None else Environment()
    serial = _usb_serial(device)
    camera = find_camera(serial, env)
    if camera is None:
        raise LookupError(f"not scanned: no RealSense with USB serial {serial} is plugged in")
    if part is None:
        part = load_part(identified_model_id(camera, {}))
    return IdleRealSenseCamera(camera_name(camera), serial=serial, env=env, part=part)


class IdleRealSenseCamera(PartBase):
    """``CAMERA_RGBD`` of one plugged RealSense, never streamed (module docstring). ``serial``: the USB descriptor
    serial (the device key's). ``env``: where it looks (diagnostics.Environment; fakes in the tests)."""

    settings_type = CameraConfig
    kind = "rgbd"
    simulated = False
    # WHY no reset: a hardware reset is a command. identify is the viewer's one ask for pixels (module docstring).
    UTILITIES = tuple(utility for utility in camera_contract.UTILITIES if utility.name in ("check_comms", "identify"))

    def __init__(self, name: str, *, serial: str, env: Environment | None = None,
                 timeout_s: float = IDENTIFY_TIMEOUT_S, part: Any = None) -> None:
        self.limits, self.stream_fps = stream_profile(part)  # first: a part too small refuses before anything is held
        super().__init__(name)
        self.serial = serial
        self.env = env if env is not None else Environment()
        self.timeout_s = timeout_s
        self.identity: dict[str, str] = {}  # what the SDK said, once it did
        self.sdk_reads = 0  # how many times the SDK was asked (identity + settings); the tests hold it small
        self.snapshot: RgbdFrame | None = None  # the last identify's frameset (robot_msgs), carried by every read
        self.stream: Any = None  # the LiveStream a stream switch started; None while idle
        self.options: CameraConfig | None = None  # the options as last read idle (a stream is never written to)

    # ---- the stream: a presence check
    def _present(self) -> Any:
        camera = find_camera(self.serial, self.env)
        if camera is None:
            raise CameraUnavailable(f"no RealSense with USB serial {self.serial} is plugged in")
        return camera

    def _read(self) -> RgbdFrame | Image | None:
        if self.stream is not None:
            return self._streamed()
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
        except (CameraLockHeld, ImportError, LookupError, TimeoutError, RuntimeError):
            return  # an identity not read yet is not a failed read: the camera is enumerated

    def _streamed(self) -> RgbdFrame | Image | None:
        """The newest frame of the running stream: an RgbdFrame (colour + depth), the colour Image alone while depth is
        off, or None when no new frame arrived since the last read (the component then publishes nothing this step)."""
        frame = self.stream.poll()
        if frame is None:
            return None
        message = to_rgbd_frame(frame, frame_id=f"{self.name}_optical")
        meta = {**message.header.meta, "stream": "color+depth" if frame.depth_m is not None else "color",
                **self.identity}
        header = Header(stamp=message.header.stamp, frame_id=message.header.frame_id, meta=meta)
        if isinstance(message, Image):
            return replace(message, header=header)
        return RgbdFrame(color=replace(message.color, header=header), depth=replace(message.depth, header=header),
                         header=header)

    def camera_info(self) -> CameraInfo | None:
        """The colour stream's intrinsics while a stream runs; None while idle: no stream profile is chosen, so there
        are no intrinsics to report. WHY not raise: the component counts a raise as a fault (an error diagnostics
        record on its first step, a logged refusal) for a camera that is simply not streaming; None publishes nothing
        on ``camera_info``."""
        if self.stream is None:
            return None
        info = self.stream.camera_info()
        return None if info is None else replace(info, header=Header(frame_id=f"{self.name}_optical"))

    # ---- settings: read idle, never written
    def _settings(self) -> CameraConfig:
        """The options as read idle, and which streams run. While a stream runs the options are the ones read before it
        started (this part never writes one, and the SDK is not opened a second time beside the stream)."""
        if self.stream is None or self.options is None:
            camera = self._present()
            refused = gate(camera, self.serial, self.env)
            if refused:
                raise CameraUnavailable(refused.removeprefix("not scanned: "))
            self.sdk_reads += 1
            self.options = idle_settings(_bounded(lambda: self._read_options(camera), self.timeout_s),
                                         frame_id=self.name)
        options = self.options
        tiers = {**{name: "fixed" for name in ("exposure_time", "gain", "white_balance", "gamma", "auto_exposure",
                                               "auto_white_balance", "focus", "frame_rate")
                    if getattr(options, name) is not None}, **STREAM_TIERS}
        streaming = self.stream is not None
        return replace(options, color_enabled=streaming, depth_enabled=streaming and bool(self.stream.depth),
                       frame_rate=float(self.stream_fps) if streaming else None,
                       header=replace(options.header, stamp=time.time(),
                                      meta={**options.header.meta, "part.id": self.limits.part_id,
                                            **self.limits.meta(), "apply": json.dumps(tiers)}))

    def _read_options(self, camera: Any) -> dict[str, float]:
        from .device import open_device

        with camera_lock(camera, self.env, shared=True):
            device = open_device(camera.hardware_id if camera.usb_serial else camera.port, rs=self.env.load_sdk(),
                                 sys_root=self.env.sys_root)
            try:
                return {reading.key: reading.value for reading in device.read_options() if reading.value is not None}
            finally:
                del device  # WHY: hold no SDK object (and so no camera node) between reads

    # ---- identify: the one ask that streams
    def _identify(self) -> dict[str, Any]:
        if self.stream is not None:
            raise CameraUnavailable(f"{self.name}: it streams now (set_config color_enabled): read current_state, "
                                    "or switch the streams off for a snapshot")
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
        with camera_lock(camera, self.env):  # EXCLUSIVE, this camera only: a snapshot holds the camera's nodes
            frame = _bounded(lambda: snapshot(self.env.load_sdk(), sdk_serial), SNAPSHOT_TIMEOUT_S)
        self.snapshot = to_rgbd_frame(frame, frame_id=f"{self.name}_optical")
        valid = frame.depth_m > 0.0
        return {"kind": self.kind, "stamp": frame.timestamp_s, "width": int(frame.rgb.shape[1]),
                "height": int(frame.rgb.shape[0]), "mean_level": round(float(frame.rgb.mean()), 2),
                "depth_valid": round(float(valid.mean()), 3),
                "median_depth_m": round(float(np.median(frame.depth_m[valid])), 3) if valid.any() else None}

    def _apply(self, changes: dict[str, Any]) -> None:
        """Switch streams (``color_enabled`` / ``depth_enabled``); refuse every other field by name. Atomic: every
        check runs before the running stream is touched."""
        written = sorted(name for name in changes if name not in STREAM_TIERS)
        if written:
            raise ValueError(f"{self.name!r}: {', '.join(written)} cannot be set here: a plug-in owner is read-only and never writes an "
                             "option to the camera (robot_drivers PEP 0006); only color_enabled / depth_enabled switch "
                             "its streams")
        streaming = self.stream is not None
        color = bool(changes.get("color_enabled", streaming))
        depth = bool(changes.get("depth_enabled", streaming and bool(self.stream.depth)))
        if depth and not color:
            raise ValueError(f"{self.name!r}: depth_enabled=True needs color_enabled=True: depth is aligned onto the "
                             "colour image (docs/peps/0005); set both")
        if (color, depth) == (streaming, streaming and bool(self.stream.depth)):
            return
        if color and self.options is None:
            self._settings()  # read the options idle once, before a stream holds the camera
        self._stop_stream()
        if color:
            self._start_stream(depth)

    def _start_stream(self, depth: bool) -> None:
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
        # WHY the camera's own lock EXCLUSIVE around the start only: starting a stream is an act (it takes the camera's
        # nodes); once it runs, the nodes are held by this process, which the holder gate of every other process sees.
        # WHY never the rack's bus lock (diagnostics.camera_lock): the fdcanusb owner holds that for its whole life, and
        # under it this camera never streamed (2026-12-12)
        with camera_lock(camera, self.env):
            self.stream = _bounded(lambda: open_stream(self.env.load_sdk(), sdk_serial, depth=depth, width=STREAM_WIDTH,
                                                       height=STREAM_HEIGHT, fps=self.stream_fps), SNAPSHOT_TIMEOUT_S)

    def _stop_stream(self) -> None:
        stream, self.stream = self.stream, None
        if stream is not None:
            stream.stop()

    def _reset(self) -> None:
        raise ValueError(f"{self.name!r} is read-only: no reset")

    def _close(self) -> None:
        self._stop_stream()


__all__ = ["CameraUnavailable", "IdleRealSenseCamera", "LiveStream", "from_device", "idle_frame", "idle_settings",
           "load_part", "open_stream", "stream_profile"]
