"""Ladder rung D1: robot_msgs <-> what librealsense (pyrealsense2) itself holds, as plain data, and back.

    from driver_realsense.codec import codec, to_vendor, from_vendor
    from robot_msgs.sensor import CameraSettings

    to_vendor(CameraSettings(exposure_time=0.008, auto_exposure=False))
    # {'options': {'color.enable_auto_exposure': 0.0, 'color.exposure': 80.0}, 'streams': {}}

The standard message set of an RGBD camera (robot_drivers ``standard_messages(CAMERA_RGBD)``) and the vendor shape
each becomes. No pyrealsense2 import, no device: these are pure functions over the values the SDK would hand over or
take (``sensor.set_option``, ``frame.get_data()``, ``profile.get_intrinsics()``), in the SDK's own units and names.

- ``CameraSettings`` -> ``{"options": {"<sensor>.<rs.option name>": value in device units}, "streams": {...}}``. The
  option names and ranges are this driver's option table (``options.py``, D435 rows, read from the live D435); the
  config field <-> option pairs are the ones the real driver pushes (``firmware_twin.COLOR_OPTIONS`` /
  ``DEPTH_OPTIONS``); vendor knobs with no ``CameraSettings`` field ride in ``header.meta`` as ``realsense.<section>.
  <config field>``, the spelling ``messages.to_camera_settings`` already writes. Sparse both ways: a ``None`` field
  writes no option. ``exposure_time`` is the COLOUR exposure, in the D435's ~100 us device units
  (``isp.COLOR_EXPOSURE_UNIT_S``; the verified options.py row): 8 ms is ``color.exposure`` = 80. The depth sensor's
  exposure is in us: ``realsense.depth.exposure_us`` = ``"8000.0"`` is ``depth.exposure`` = 8000.
- ``CameraInfo`` -> this driver's ``Intrinsics`` (pyrealsense2's ``rs.intrinsics`` spelling: width, height, fx, fy,
  ppx, ppy, model, coeffs). ``plumb_bob`` is ``brown_conrady`` (``firmware_twin.intrinsics_of``); no distortion (an
  empty ``d``) is ``none``.
- ``RgbdFrame`` (robot_msgs: ``rgb8`` colour + ``32FC1`` depth in m, as ``messages.to_rgbd_frame`` produces) ->
  ``{"color": {"format": "rgb8", "data": HxWx3 uint8}, "depth": {"format": "z16", "data": HxW uint16 counts},
  "depth_scale": m per count, "timestamp_ms", "frame_number", "metadata": {"actual_exposure", "actual_gain"}}``: the
  streams ``real.py`` opens (``rs.format.rgb8`` / ``rs.format.z16``) and its counts -> metres expression.

Refused (ValueError, nothing silently dropped), each because the vendor has nowhere to put it:

- ``CameraSettings.gain`` (dB): the D435 colour gain (0..128) has no known dB mapping (messages.py); set it as
  ``realsense.color.gain``. ``gamma`` (an exponent): the colour ``gamma`` option (100..500) has no known mapping;
  ``realsense.color.gamma``. ``focus``: the D435 has no focus option. Any value outside its options.py range, or off
  its step (the camera would snap it), a non-integer ``frame_rate``, an unknown ``realsense.*`` meta key, or a meta key
  that duplicates a field.
- ``CameraInfo`` with skew, a ``k`` that is not a pinhole, an ``r`` other than identity, a ``p`` other than ``[k | 0]``
  (rs.intrinsics carries none of these), a distortion model other than ``plumb_bob`` with 5 coefficients (or none),
  and, on the way back, an ``rs.distortion`` model with no ``CameraInfo`` spelling in this driver (modified / inverse
  Brown-Conrady, ftheta, kannala_brandt4).
- ``RgbdFrame`` with a colour encoding other than ``rgb8`` or a depth other than ``32FC1`` (the streams the driver
  opens), unaligned or empty images, and depth that is negative, non-finite, past 65535 counts or not on the
  ``depth_scale`` grid (z16 holds whole counts; rounding would lose it).

Not vendor data, so not carried (documented, and outside D1's compare): a message's ``header.frame_id`` and any
``header.meta`` key that is not ``realsense.*`` / a frame's metadata. The driver sets the frame id (``part.py``). The
SDK stores intrinsics as float32; the plain data here keeps the float64 a ``CameraInfo`` holds.

WHY D435 only: ``exposure_time`` <-> ``color.exposure`` is the D435 colour sensor's unit. The D405's one stereo module
takes exposure in us (options.py), so it would need its own mapping; none is written until a D405 needs it.
"""

from __future__ import annotations

import math
from dataclasses import fields
from typing import Any

import numpy as np
from robot_msgs.sensor import CameraInfo, CameraSettings, Image, RgbdFrame
from robot_msgs.std import Header

from . import messages
from .firmware_twin import COLOR_OPTIONS, DEPTH_OPTIONS
from .isp import COLOR_EXPOSURE_UNIT_S
from .messages import META_PREFIX
from .options import model_options, quantize_checked
from .records import (
    D435_DEPTH_SCALE_M,
    RS_DISTORTION_NAMES,
    ColorConfig,
    DepthConfig,
    Intrinsics,
)
from .records import RgbdFrame as DriverRgbdFrame

PRODUCT = "D435"
COLOR_FORMAT = "rgb8"  # real.py: rs.format.rgb8
DEPTH_FORMAT = "z16"  # real.py: rs.format.z16
Z16_MAX = 65535
# CameraSettings field -> (sensor, rs.option name); frame_rate is a stream's fps, not an option.
_FIELD_OPTIONS = {
    "auto_exposure": ("color", "enable_auto_exposure"),
    "exposure_time": ("color", "exposure"),
    "auto_white_balance": ("color", "enable_auto_white_balance"),
    "white_balance": ("color", "white_balance"),
}
_REFUSED_FIELDS = {
    "gain": "the D435 colour gain (0..128) has no known dB mapping: set header.meta['realsense.color.gain']",
    "gamma": "the colour gamma option (100..500) has no known exponent mapping: set header.meta['realsense.color.gamma']",
    "focus": "the D435 has no focus option",
}
_SECTIONS = {"color": (ColorConfig, COLOR_OPTIONS), "depth": (DepthConfig, DEPTH_OPTIONS)}
_STREAM_FIELDS = ("width", "height", "fps")
# config fields that already have a CameraSettings field (messages._MAPPED_COLOR): never also in meta
_MAPPED = {("color", name) for name in ("auto_exposure", "exposure", "auto_white_balance", "white_balance_k", "fps")}


# ---- one option value at the edge ------------------------------------------------------------------------------------
def _option_value(sensor: str, option: str, value: float) -> float:
    """``value`` in device units if the D435 holds it as is; ValueError (an options.OptionError) if out of range or
    off its step."""

    row = model_options(PRODUCT).resolve(f"{sensor}.{option}")
    held = quantize_checked(f"{sensor}.{option}", value, row.minimum, row.maximum, row.step)
    if not math.isclose(held, float(value), rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(f"{sensor}.{option}={float(value):g} is off its {row.step:g} step: the camera would hold "
                         f"{held:g}")
    return held


def _field_default(section: str, name: str) -> Any:
    kind = _SECTIONS[section][0]
    return {item.name: item.default for item in fields(kind)}[name]


def _parse_meta(key: str, default: Any, text: str) -> Any:
    if isinstance(default, bool):
        if text not in ("True", "False"):
            raise ValueError(f"{key}={text!r}: a switch is 'True' or 'False'")
        return text == "True"
    try:
        return int(text) if isinstance(default, int) else float(text)
    except ValueError as error:
        raise ValueError(f"{key}={text!r} is not a number") from error


# ---- CameraSettings <-> options --------------------------------------------------------------------------------------
def settings_to_vendor(settings: CameraSettings) -> dict[str, Any]:
    """robot_msgs ``CameraSettings`` -> ``{"options": {"color.exposure": 80.0, ...}, "streams": {"color": {"fps": 30}}}``."""

    for name, why in _REFUSED_FIELDS.items():
        if getattr(settings, name) is not None:
            raise ValueError(f"CameraSettings.{name}: {why}")
    options: dict[str, float] = {}
    streams: dict[str, dict[str, int]] = {}
    for name, (sensor, option) in _FIELD_OPTIONS.items():
        value = getattr(settings, name)
        if value is None:
            continue
        if name == "exposure_time":
            value = round(value / COLOR_EXPOSURE_UNIT_S, 9)  # s -> ~100 us device units
        options[f"{sensor}.{option}"] = _option_value(sensor, option, float(value))
    if settings.frame_rate is not None:
        fps = settings.frame_rate
        if fps != int(fps):
            raise ValueError(f"CameraSettings.frame_rate={fps:g}: a RealSense stream runs at a whole fps")
        streams.setdefault("color", {})["fps"] = int(fps)
    # WHY "enabled" under streams (docs/peps/0005): which streams the pipeline runs is chosen at rs.config, not an option
    if settings.color_enabled is False:
        raise ValueError("CameraConfig.color_enabled=False: this driver always streams colour (depth is aligned onto it)")
    for section, flag in (("color", settings.color_enabled), ("depth", settings.depth_enabled)):
        if flag is not None:
            streams.setdefault(section, {})["enabled"] = int(bool(flag))
    for key, text in settings.header.meta.items():
        if not key.startswith(META_PREFIX):
            continue
        section, _, name = key[len(META_PREFIX):].partition(".")
        if section not in _SECTIONS:
            raise ValueError(f"header.meta[{key!r}]: no RealSense sensor {section!r}")
        if (section, name) in _MAPPED:
            raise ValueError(f"header.meta[{key!r}] duplicates a CameraSettings field: set the field")
        if name in _STREAM_FIELDS:
            count = _parse_meta(key, _field_default(section, name), text)
            if count <= 0:
                raise ValueError(f"header.meta[{key!r}]={count}: a stream size or rate is > 0")
            streams.setdefault(section, {})[name] = count
            continue
        option = dict(_SECTIONS[section][1]).get(name)
        if option is None:
            raise ValueError(f"header.meta[{key!r}]: the driver has no {section} knob {name!r}")
        value = _parse_meta(key, _field_default(section, name), text)
        options[f"{section}.{option}"] = _option_value(section, option, float(value))
    return {"options": options, "streams": streams}


def settings_from_vendor(vendor: dict[str, Any]) -> CameraSettings:
    """``{"options": ..., "streams": ...}`` -> robot_msgs ``CameraSettings``; unmapped knobs back into ``header.meta``."""

    changes: dict[str, Any] = {}
    meta: dict[str, str] = {}
    by_option = {value: key for key, value in _FIELD_OPTIONS.items()}
    for qualified, raw in vendor.get("options", {}).items():
        sensor, _, option = qualified.partition(".")
        value = _option_value(sensor, option, raw)
        if (sensor, option) in by_option:
            name = by_option[(sensor, option)]
            if name == "exposure_time":
                changes[name] = value * COLOR_EXPOSURE_UNIT_S
            elif name.startswith("auto_"):
                changes[name] = value != 0.0
            else:
                changes[name] = value
            continue
        if sensor not in _SECTIONS:
            raise ValueError(f"{qualified}: no RealSense sensor {sensor!r}")
        names = {opt: name for name, opt in _SECTIONS[sensor][1]}
        if option not in names:
            raise ValueError(f"{qualified}: the driver has no {sensor} knob {option!r}")
        name = names[option]
        default = _field_default(sensor, name)
        meta[f"{META_PREFIX}{sensor}.{name}"] = messages._meta_value(value != 0.0 if isinstance(default, bool)
                                                                   else float(value))
    for section, shape in vendor.get("streams", {}).items():
        for name, count in shape.items():
            if section == "color" and name == "fps":
                changes["frame_rate"] = float(count)
            elif name == "enabled":
                changes[f"{section}_enabled"] = bool(count)
            else:
                meta[f"{META_PREFIX}{section}.{name}"] = messages._meta_value(int(count))
    return CameraSettings(**changes, header=Header(meta=meta))


# ---- CameraInfo <-> rs.intrinsics ------------------------------------------------------------------------------------
def info_to_vendor(info: CameraInfo) -> Intrinsics:
    """robot_msgs ``CameraInfo`` -> ``Intrinsics`` (rs.intrinsics as plain data)."""

    k = np.asarray(info.k, dtype=float)
    if k[0, 1] != 0.0:
        raise ValueError(f"CameraInfo.k has skew {k[0, 1]:g}: rs.intrinsics has no skew")
    if k[1, 0] != 0.0 or k[2, 0] != 0.0 or k[2, 1] != 0.0 or k[2, 2] != 1.0:
        raise ValueError(f"CameraInfo.k is not a pinhole [[fx,0,cx],[0,fy,cy],[0,0,1]]: {k.tolist()}")
    if not (np.isfinite(k).all() and k[0, 0] > 0.0 and k[1, 1] > 0.0):
        raise ValueError(f"CameraInfo.k needs finite fx, fy > 0: {k.tolist()}")
    if not np.array_equal(np.asarray(info.r, dtype=float), np.eye(3)):
        raise ValueError("CameraInfo.r is not identity: rs.intrinsics carries no rectification")
    if not np.array_equal(np.asarray(info.p, dtype=float), np.hstack([k, np.zeros((3, 1))])):
        raise ValueError("CameraInfo.p is not [k | 0]: rs.intrinsics carries no separate projection")
    d = np.asarray(info.d, dtype=float)
    if not np.isfinite(d).all():
        raise ValueError("CameraInfo.d must be finite")
    if d.size == 0:
        model, coeffs = "none", (0.0,) * 5
    elif info.distortion_model == "plumb_bob" and d.size == 5:
        model, coeffs = "brown_conrady", tuple(float(value) for value in d)
    else:
        raise ValueError(f"CameraInfo distortion {info.distortion_model!r} with {d.size} coefficients: this driver "
                         "maps only plumb_bob (5) <-> brown_conrady, or none")
    return Intrinsics(width=info.width, height=info.height, fx=float(k[0, 0]), fy=float(k[1, 1]),
                      ppx=float(k[0, 2]), ppy=float(k[1, 2]), model=model, coeffs=coeffs)


def info_from_vendor(intrinsics: Intrinsics) -> CameraInfo:
    """``Intrinsics`` -> robot_msgs ``CameraInfo``."""

    if intrinsics.model not in RS_DISTORTION_NAMES:
        raise ValueError(f"rs.distortion {intrinsics.model!r} is not one of {RS_DISTORTION_NAMES}")
    if int(intrinsics.width) <= 0 or int(intrinsics.height) <= 0:
        raise ValueError(f"intrinsics size {intrinsics.width}x{intrinsics.height}: must be > 0")
    if not (intrinsics.fx > 0.0 and intrinsics.fy > 0.0):
        raise ValueError(f"intrinsics fx={intrinsics.fx:g}, fy={intrinsics.fy:g}: must be > 0")
    k = [[intrinsics.fx, 0.0, intrinsics.ppx], [0.0, intrinsics.fy, intrinsics.ppy], [0.0, 0.0, 1.0]]
    if intrinsics.model == "none":
        if any(intrinsics.coeffs):
            raise ValueError(f"rs.distortion none with coefficients {intrinsics.coeffs}")
        return CameraInfo(width=intrinsics.width, height=intrinsics.height, k=k)
    if intrinsics.model == "brown_conrady":
        if len(intrinsics.coeffs) != 5:
            raise ValueError(f"brown_conrady needs 5 coefficients, got {len(intrinsics.coeffs)}")
        return CameraInfo(width=intrinsics.width, height=intrinsics.height, k=k, d=list(intrinsics.coeffs),
                          distortion_model="plumb_bob")
    raise ValueError(f"rs.distortion {intrinsics.model!r} has no CameraInfo spelling in this driver "
                     "(only brown_conrady -> plumb_bob, none)")


# ---- RgbdFrame <-> rgb8 + z16 frames ---------------------------------------------------------------------------------
def counts_to_metres(counts: np.ndarray, depth_scale: float) -> np.ndarray:
    """z16 counts -> float32 metres, real.py's own expression (``RealSenseCamera.capture``)."""

    return (counts.astype(np.float32) * depth_scale).astype(np.float32)


def _depth_scale(value: float) -> float:
    # WHY the depth_units row: the depth scale IS that option (options.py, D435 default 0.001 m measured)
    return _option_value("depth", "depth_units", value)


def frame_to_vendor(frame: RgbdFrame, *, depth_scale: float = D435_DEPTH_SCALE_M) -> dict[str, Any]:
    """robot_msgs ``RgbdFrame`` (rgb8 + 32FC1 m) -> rgb8 + z16 frames with the depth scale and frame metadata."""

    if frame.color.encoding != "rgb8":
        raise ValueError(f"colour encoding {frame.color.encoding!r}: the driver streams rs.format.rgb8 only")
    if frame.depth.encoding != "32FC1":
        raise ValueError(f"depth encoding {frame.depth.encoding!r}: the driver publishes 32FC1 metres "
                         "(records.RgbdFrame.depth_encoding)")
    if frame.color.data.size == 0:
        raise ValueError("an empty image: a RealSense stream is at least 1x1")
    scale = _depth_scale(depth_scale)
    native = messages.from_rgbd_frame(frame)  # the driver's own record: checks aligned uint8 HxWx3 + float32 HxW
    depth_m = native.depth_m
    if not np.isfinite(depth_m).all() or (depth_m < 0.0).any():
        raise ValueError("depth must be finite and >= 0 (0 = no data)")
    counts = np.rint(depth_m.astype(np.float64) / scale)
    if counts.max(initial=0.0) > Z16_MAX:
        raise ValueError(f"depth {float(depth_m.max()):g} m is past z16's {Z16_MAX} counts at {scale:g} m/count")
    counts = counts.astype(np.uint16)
    if not np.array_equal(counts_to_metres(counts, scale), depth_m):
        raise ValueError(f"depth is not on the {scale:g} m depth_scale grid: z16 would round it")
    metadata = {name: value for name in ("actual_exposure", "actual_gain")
                if (value := getattr(native, name)) is not None}
    return {
        "color": {"format": COLOR_FORMAT, "data": np.array(native.rgb)},
        "depth": {"format": DEPTH_FORMAT, "data": counts},
        "depth_scale": scale,
        "timestamp_ms": native.timestamp_s * 1000.0,
        "frame_number": native.frame_number,
        "metadata": metadata,
    }


def frame_from_vendor(vendor: dict[str, Any]) -> RgbdFrame:
    """rgb8 + z16 frames -> robot_msgs ``RgbdFrame`` (rgb8 + 32FC1 m), through the driver's ``messages.to_rgbd_frame``."""

    color, depth = vendor["color"], vendor["depth"]
    if color["format"] != COLOR_FORMAT or depth["format"] != DEPTH_FORMAT:
        raise ValueError(f"formats {color['format']!r} / {depth['format']!r}: the driver opens rgb8 / z16")
    counts = np.asarray(depth["data"])
    if counts.dtype != np.uint16:
        raise ValueError(f"z16 data is uint16, got {counts.dtype}")
    metadata = vendor.get("metadata", {})
    native = DriverRgbdFrame(
        rgb=color["data"],
        depth_m=counts_to_metres(counts, _depth_scale(vendor["depth_scale"])),
        timestamp_s=float(vendor.get("timestamp_ms", 0.0)) / 1000.0,
        frame_number=int(vendor.get("frame_number", 0)),
        actual_exposure=metadata.get("actual_exposure"),
        actual_gain=metadata.get("actual_gain"),
    )
    return messages.to_rgbd_frame(native)


# ---- the codec -------------------------------------------------------------------------------------------------------
def to_vendor(message: Any) -> Any:
    """One standard message -> its vendor value."""

    if isinstance(message, CameraSettings):
        return settings_to_vendor(message)
    if isinstance(message, CameraInfo):
        return info_to_vendor(message)
    if isinstance(message, RgbdFrame):
        return frame_to_vendor(message)
    raise ValueError(f"{type(message).__name__} is not in a RealSense camera's standard message set")


def from_vendor(vendor: Any, kind: type) -> Any:
    """A vendor value -> the robot_msgs ``kind`` it becomes."""

    if kind is CameraSettings:
        return settings_from_vendor(vendor)
    if kind is CameraInfo:
        return info_from_vendor(vendor)
    if kind is RgbdFrame:
        return frame_from_vendor(vendor)
    raise ValueError(f"{kind.__name__} is not in a RealSense camera's standard message set")


def samples() -> list[Any]:
    """One or more of each standard message, as the driver produces them (synthetic pixels, no camera)."""

    from .records import RgbdConfig

    rng = np.random.default_rng(435)
    rgb = rng.integers(0, 256, size=(6, 8, 3), dtype=np.uint8)
    counts = rng.integers(0, 4000, size=(6, 8), dtype=np.uint16)
    counts[0, 0] = 0  # no data
    header = Header(stamp=1.5, meta={"frame_number": "7", "realsense.actual_exposure": "80.0"})
    frame = RgbdFrame(color=Image(data=rgb, encoding="rgb8", header=header),
                      depth=Image(data=counts_to_metres(counts, D435_DEPTH_SCALE_M), encoding="32FC1", header=header),
                      header=header)
    return [
        messages.to_camera_settings(RgbdConfig().manual()),  # every knob the driver reads back
        CameraSettings(exposure_time=0.008, auto_exposure=False, frame_rate=30.0),
        CameraInfo.from_intrinsics(615.5, 615.25, 321.0, 239.5, 640, 480),
        CameraInfo(width=1280, height=720, k=[[910.0, 0.0, 640.5], [0.0, 909.5, 360.25], [0.0, 0.0, 1.0]],
                   d=[0.1, -0.2, 0.001, -0.002, 0.05], distortion_model="plumb_bob"),
        frame,
    ]


def codec() -> Any:
    """This driver's D1 codec: a robot_drivers ``ladder.MessageCodec`` (``DriverSpec.messages``).

    WHY imported here: robot_drivers is the rulers' package, not a runtime dependency of this driver."""

    from robot_drivers.ladder import MessageCodec

    return MessageCodec(samples=samples(), to_vendor=to_vendor, from_vendor=from_vendor)


__all__ = ["codec", "counts_to_metres", "frame_from_vendor", "frame_to_vendor", "from_vendor", "info_from_vendor",
           "info_to_vendor", "samples", "settings_from_vendor", "settings_to_vendor", "to_vendor"]
