"""This driver's types <-> the standard message set for an RGBD camera (robot_msgs + robot_models), and back.

WHY (Zach, 2026-12-10: "Use robot_msgs / robot_models types where a contract already defines them"; ladder rung D1,
"robot_msgs <-> vendor types and back"): every camera looks the same from outside — robot_models' ``CAMERA_RGBD``
outside, whose settings are robot_msgs ``CameraConfig`` and whose read is robot_models ``RgbdFrame`` (two robot_msgs
``Image``s). ``RealsenseConfig`` / ``driver_realsense.RgbdFrame`` stay this driver's own native-unit types (they predate
the standard set and every pass-1 caller uses them); these pure functions are the one place the two meet.

Units at the edge: robot_msgs is SI. RealSense colour exposure is in ~100 us device units, so ``exposure_time`` (s) =
``exposure`` x 100e-6. The D435's colour gain (0..128) has no known mapping to dB, so it is not put in ``gain`` (dB):
it rides in ``header.meta`` as ``realsense.color.gain``, like every other vendor knob without a field (brightness,
contrast, gamma, saturation, sharpness, hue, the depth sensor's options).
"""

from __future__ import annotations

from dataclasses import fields, replace
from typing import Any

from robot_msgs.sensor import CameraConfig, Image
from robot_msgs.std import Header

from .isp import COLOR_EXPOSURE_UNIT_S
from .records import RgbdConfig, RgbdFrame

META_PREFIX = "realsense."
# Config fields that map onto a CameraConfig field; everything else rides in header.meta.
_MAPPED_COLOR = ("auto_exposure", "exposure", "auto_white_balance", "white_balance_k", "fps")


def _meta_value(value: Any) -> str:
    return repr(bool(value)) if isinstance(value, bool) else repr(float(value)) if isinstance(value, float) else str(value)


def _parse_meta(current: Any, text: str) -> Any:
    if isinstance(current, bool):
        return text == "True"
    if isinstance(current, int):
        return int(text)
    return float(text)


def to_camera_settings(config: RgbdConfig, *, stamp: float = 0.0, frame_id: str = "") -> CameraConfig:
    """``RealsenseConfig`` -> robot_msgs ``CameraConfig`` (SI; robot_msgs 0.37 renamed CameraSettings); the rest of the
    config rides in ``header.meta``. ``color_enabled`` is always True (colour carries the frame and depth is aligned
    onto it, docs/peps/0005); ``depth_enabled`` is ``DepthConfig.enabled``."""

    color = config.color
    meta: dict[str, str] = {}
    for section_name, section in (("color", color), ("depth", config.depth)):
        for item in fields(section):
            if section_name == "color" and item.name in _MAPPED_COLOR or (section_name, item.name) == ("depth", "enabled"):
                continue
            meta[f"{META_PREFIX}{section_name}.{item.name}"] = _meta_value(getattr(section, item.name))
    return CameraConfig(
        exposure_time=color.exposure * COLOR_EXPOSURE_UNIT_S,
        gain=None,
        white_balance=float(color.white_balance_k),
        auto_exposure=color.auto_exposure,
        auto_white_balance=color.auto_white_balance,
        frame_rate=float(color.fps),
        color_enabled=True,
        depth_enabled=config.depth.enabled,
        header=Header(stamp=stamp, frame_id=frame_id, meta=meta),
    )


def from_camera_settings(settings: CameraConfig, base: RgbdConfig) -> RgbdConfig:
    """robot_msgs ``CameraConfig`` -> ``RealsenseConfig``: ``base`` with every field the config sets replaced.

    A ``None`` field (not set) leaves ``base``'s value; ``realsense.*`` meta keys set the vendor knobs.
    ``depth_enabled`` switches the depth stream; ``color_enabled=False`` is refused (ValueError naming it): depth is
    aligned onto the colour image, so this driver always streams colour (docs/peps/0005).
    """

    if settings.color_enabled is False:
        raise ValueError("color_enabled=False: this driver always streams colour (depth is aligned onto the colour "
                         "image, and the colour frame is its clock); switch depth_enabled instead")

    color_changes: dict[str, Any] = {}
    if settings.exposure_time is not None:
        color_changes["exposure"] = round(settings.exposure_time / COLOR_EXPOSURE_UNIT_S, 6)
    if settings.white_balance is not None:
        color_changes["white_balance_k"] = float(settings.white_balance)
    if settings.auto_exposure is not None:
        color_changes["auto_exposure"] = settings.auto_exposure
    if settings.auto_white_balance is not None:
        color_changes["auto_white_balance"] = settings.auto_white_balance
    if settings.frame_rate is not None:
        color_changes["fps"] = int(round(settings.frame_rate))
    depth_changes: dict[str, Any] = {}
    if settings.depth_enabled is not None:
        depth_changes["enabled"] = bool(settings.depth_enabled)
    for key, text in settings.header.meta.items():
        if not key.startswith(META_PREFIX):
            continue
        section_name, _, name = key[len(META_PREFIX):].partition(".")
        section = {"color": base.color, "depth": base.depth}.get(section_name)
        if section is None or not hasattr(section, name):
            continue
        target = color_changes if section_name == "color" else depth_changes
        target[name] = _parse_meta(getattr(section, name), text)
    return replace(base, color=replace(base.color, **color_changes), depth=replace(base.depth, **depth_changes))


def to_rgbd_frame(frame: RgbdFrame, *, frame_id: str = "") -> Any:
    """This driver's ``RgbdFrame`` -> robot_msgs ``RgbdFrame`` (``rgb8`` colour + ``32FC1`` depth, m, 0 = no data), or
    the colour ``Image`` alone when the frame has no depth (the depth stream is off: robot_components'
    RgbdCameraComponent then sends nothing on its ``depth`` port)."""

    from robot_msgs.sensor import RgbdFrame as ModelsRgbdFrame  # WHY robot_msgs (0.29): like_keras records and moves only robot_msgs messages; robot_models re-exports it

    meta = {"frame_number": str(frame.frame_number)}
    if frame.actual_exposure is not None:
        meta[f"{META_PREFIX}actual_exposure"] = repr(float(frame.actual_exposure))
    if frame.actual_gain is not None:
        meta[f"{META_PREFIX}actual_gain"] = repr(float(frame.actual_gain))
    header = Header(stamp=frame.timestamp_s, frame_id=frame_id, meta=meta)
    if frame.depth_m is None:
        return Image(data=frame.rgb, encoding="rgb8", header=header)
    return ModelsRgbdFrame(
        color=Image(data=frame.rgb, encoding="rgb8", header=header),
        depth=Image(data=frame.depth_m, encoding="32FC1", header=header),
        header=header,
    )


def from_rgbd_frame(frame: Any) -> RgbdFrame:
    """robot_models ``RgbdFrame`` (``rgb8`` + ``32FC1``) -> this driver's ``RgbdFrame``."""

    meta = frame.header.meta

    def optional(key: str) -> float | None:
        text = meta.get(f"{META_PREFIX}{key}")
        return float(text) if text is not None else None

    return RgbdFrame(
        rgb=frame.color.data,
        depth_m=frame.depth.data,
        timestamp_s=frame.header.stamp,
        frame_number=int(meta.get("frame_number", "0")),
        actual_exposure=optional("actual_exposure"),
        actual_gain=optional("actual_gain"),
    )


def contract() -> Any:
    """The outside this driver's types map onto: robot_drivers ``CAMERA_RGBD`` (robot_models PEP 0014 moved the outsides)."""

    from robot_drivers import CAMERA_RGBD

    return CAMERA_RGBD


__all__ = ["contract", "from_camera_settings", "from_rgbd_frame", "to_camera_settings", "to_rgbd_frame"]
