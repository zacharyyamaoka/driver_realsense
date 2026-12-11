"""The D1 codec (``driver_realsense.codec``) as properties: varied messages come back equal, the vendor edge is in the
SDK's units, and what the D435 cannot hold is refused rather than dropped.

Ranges and units cited from the driver's own tables: options.py (D435 rows, read from the live D435), records.py
(``D435_DEPTH_SCALE_M``, ``RS_DISTORTION_NAMES``), isp.py (``COLOR_EXPOSURE_UNIT_S``), real.py (rgb8 + z16 streams).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping

import numpy as np
import pytest
from robot_msgs.sensor import CameraInfo, CameraSettings, Image, RgbdFrame
from robot_msgs.std import Header

from driver_realsense import FirmwareTwin, IdealScene, codec, messages
from driver_realsense.records import D435_DEPTH_SCALE_M, Intrinsics, RgbdConfig


def same_message(a, b) -> bool:
    """Field-by-field equality with NaN equal to NaN in the same slot (the same rule as robot_drivers'
    ladder.same_message: header skipped, rtol 1e-9; kept local so this public package's tests need no private dependency)."""

    if dataclasses.is_dataclass(a) and dataclasses.is_dataclass(b):
        return type(a) is type(b) and all(same_message(getattr(a, f.name), getattr(b, f.name))
                                          for f in dataclasses.fields(a) if f.name != "header")
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return a.keys() == b.keys() and all(same_message(a[k], b[k]) for k in a)
    if isinstance(a, str) or isinstance(b, str) or a is None or b is None:
        return a == b
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)) and not _numeric(a) and not _numeric(b):
        return len(a) == len(b) and all(same_message(x, y) for x, y in zip(a, b))
    try:
        x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    except (TypeError, ValueError):
        return a == b
    return x.shape == y.shape and bool(np.allclose(x, y, rtol=1e-9, atol=1e-12, equal_nan=True))


def _numeric(values) -> bool:
    return all(isinstance(v, (int, float, np.number)) for v in values)


def round_trip(message):
    return codec.from_vendor(codec.to_vendor(message), type(message))


def frame_of(counts: np.ndarray, rgb: np.ndarray, *, scale: float = D435_DEPTH_SCALE_M, meta=None) -> RgbdFrame:
    header = Header(stamp=2.25, meta=meta or {})
    depth = codec.counts_to_metres(counts, scale)
    return RgbdFrame(color=Image(data=rgb, encoding="rgb8", header=header),
                     depth=Image(data=depth, encoding="32FC1", header=header), header=header)


# ---- round trips over varied messages -------------------------------------------------------------------------------
SETTINGS = [
    CameraSettings(),
    CameraSettings(exposure_time=0.0001),  # 1 unit, the colour exposure minimum
    CameraSettings(exposure_time=1.0, auto_exposure=False),  # 10000 units, the maximum
    CameraSettings(white_balance=2800.0, auto_white_balance=False),
    CameraSettings(white_balance=6500.0, frame_rate=15.0),
    CameraSettings(exposure_time=0.0123, header=Header(meta={"realsense.color.gain": "128.0",
                                                             "realsense.depth.laser_power": "360.0",
                                                             "realsense.depth.emitter_enabled": "False",
                                                             "realsense.depth.exposure_us": "165000.0",
                                                             "realsense.color.hue_deg": "-180.0"})),
    messages.to_camera_settings(RgbdConfig()),
    messages.to_camera_settings(RgbdConfig().manual().with_color(exposure=250.0, gamma=500.0, width=1280, height=720,
                                                                 fps=6).with_depth(laser_power=0.0, gain=248.0)),
]


@pytest.mark.parametrize("settings", SETTINGS, ids=range(len(SETTINGS)))
def test_settings_round_trip_with_their_vendor_knobs(settings):
    back = round_trip(settings)
    assert same_message(settings, back)
    assert dict(back.header.meta) == dict(settings.header.meta)  # meta is outside D1's compare; check it here


INFOS = [
    CameraInfo.from_intrinsics(615.5, 615.25, 321.0, 239.5, 640, 480),
    CameraInfo.from_intrinsics(1.0, 1.0, 0.0, 0.0, 1, 1),
    CameraInfo(width=848, height=480, k=[[421.7, 0.0, 425.3], [0.0, 421.7, 238.9], [0.0, 0.0, 1.0]],
               d=[0.0, 0.0, 0.0, 0.0, 0.0], distortion_model="plumb_bob"),  # 5 zeros stays brown_conrady
    CameraInfo(width=1920, height=1080, k=[[1380.1, 0.0, 962.3], [0.0, 1379.4, 541.7], [0.0, 0.0, 1.0]],
               d=[-0.05, 0.07, -0.0003, 0.0002, -0.02], distortion_model="plumb_bob"),
]


@pytest.mark.parametrize("info", INFOS, ids=range(len(INFOS)))
def test_camera_info_round_trips(info):
    assert same_message(info, round_trip(info))


def test_a_twin_frame_and_its_optics_round_trip():
    """A frame the firmware twin actually rendered (the IdealScene test card): its depth is on the 1 mm grid."""

    twin = FirmwareTwin(IdealScene(depth_m=0.5))
    twin.start(RgbdConfig().manual())
    try:
        native = twin.capture()
        frame = messages.to_rgbd_frame(native, frame_id="front_camera_optical")
        intrinsics = twin.description.color_intrinsics
    finally:
        twin.stop()
    back = round_trip(frame)
    assert same_message(frame, back)
    assert back.header.stamp == pytest.approx(frame.header.stamp)
    assert dict(back.header.meta) == dict(frame.header.meta)  # frame number + actual exposure/gain survive
    info = codec.info_from_vendor(intrinsics)
    assert codec.info_to_vendor(info) == intrinsics


@pytest.mark.parametrize("seed", range(5))
def test_random_frames_round_trip(seed):
    rng = np.random.default_rng(seed)
    height, width = rng.integers(1, 40, size=2)
    counts = rng.integers(0, 65536, size=(height, width), dtype=np.uint16)
    rgb = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    scale = float(rng.choice([0.001, 0.0001, 0.000001, 0.01]))
    frame = frame_of(counts, rgb, scale=scale)
    vendor = codec.frame_to_vendor(frame, depth_scale=scale)
    assert np.array_equal(vendor["depth"]["data"], counts)
    assert same_message(frame, codec.from_vendor(vendor, RgbdFrame))


# ---- units at the edge ----------------------------------------------------------------------------------------------
def test_exposure_is_in_device_units_at_the_edge():
    """8 ms is 80 colour units (~100 us each, the D435 colour row) and 8000 us on the depth sensor."""

    vendor = codec.to_vendor(CameraSettings(exposure_time=0.008, header=Header(
        meta={"realsense.depth.exposure_us": "8000.0"})))
    assert vendor["options"]["color.exposure"] == 80.0
    assert vendor["options"]["depth.exposure"] == 8000.0
    assert codec.from_vendor({"options": {"color.exposure": 166.0}}, CameraSettings).exposure_time == pytest.approx(0.0166)


def test_depth_metres_become_z16_counts_with_the_depth_scale():
    counts = np.array([[0, 1, 500], [1234, 65535, 7]], dtype=np.uint16)
    rgb = np.zeros((2, 3, 3), dtype=np.uint8)
    vendor = codec.to_vendor(frame_of(counts, rgb))
    assert vendor["depth"]["format"] == "z16" and vendor["depth"]["data"].dtype == np.uint16
    assert vendor["depth_scale"] == 0.001
    assert vendor["depth"]["data"].tolist() == counts.tolist()  # 0.5 m -> 500, 65.535 m -> 65535, 0 = no data
    fine = codec.frame_to_vendor(frame_of(counts, rgb, scale=0.0001), depth_scale=0.0001)  # D405's 0.1 mm unit
    assert fine["depth_scale"] == 0.0001 and fine["depth"]["data"].tolist() == counts.tolist()
    assert codec.from_vendor(fine, RgbdFrame).depth.data[0, 2] == pytest.approx(0.05, rel=1e-6)  # 500 x 0.1 mm, float32


def test_switches_and_white_balance_land_as_options():
    vendor = codec.to_vendor(CameraSettings(auto_exposure=False, auto_white_balance=True, white_balance=4600.0,
                                            frame_rate=30.0))
    assert vendor == {"options": {"color.enable_auto_exposure": 0.0, "color.enable_auto_white_balance": 1.0,
                                  "color.white_balance": 4600.0}, "streams": {"color": {"fps": 30}}}


def test_intrinsics_use_the_sdk_spelling():
    vendor = codec.to_vendor(INFOS[3])
    assert isinstance(vendor, Intrinsics)
    assert (vendor.fx, vendor.fy, vendor.ppx, vendor.ppy) == (1380.1, 1379.4, 962.3, 541.7)
    assert vendor.model == "brown_conrady" and vendor.coeffs == (-0.05, 0.07, -0.0003, 0.0002, -0.02)
    assert codec.to_vendor(INFOS[0]).model == "none"


# ---- refusals -------------------------------------------------------------------------------------------------------
REFUSED_SETTINGS = {
    "exposure below 1 unit": CameraSettings(exposure_time=0.00005),
    "exposure above 10000 units": CameraSettings(exposure_time=1.5),
    "exposure off the 1-unit step": CameraSettings(exposure_time=0.00805),
    "white balance below 2800 K": CameraSettings(white_balance=2000.0),
    "white balance off the 10 K step": CameraSettings(white_balance=4605.0),
    "gain in dB": CameraSettings(gain=6.0),
    "gamma exponent": CameraSettings(gamma=2.2),
    "focus": CameraSettings(focus=10.0),
    "fractional frame rate": CameraSettings(frame_rate=29.97),
    "colour gain above 128": CameraSettings(header=Header(meta={"realsense.color.gain": "129.0"})),
    "depth gain below 16": CameraSettings(header=Header(meta={"realsense.depth.gain": "8.0"})),
    "laser power off its 30 step": CameraSettings(header=Header(meta={"realsense.depth.laser_power": "100.0"})),
    "depth exposure above 165000 us": CameraSettings(header=Header(meta={"realsense.depth.exposure_us": "200000.0"})),
    "unknown knob": CameraSettings(header=Header(meta={"realsense.color.zoom": "1.0"})),
    "unknown sensor": CameraSettings(header=Header(meta={"realsense.imu.rate": "200"})),
    "meta that duplicates a field": CameraSettings(header=Header(meta={"realsense.color.exposure": "80.0"})),
    "a switch spelt wrong": CameraSettings(header=Header(meta={"realsense.depth.emitter_enabled": "yes"})),
    "a zero stream size": CameraSettings(header=Header(meta={"realsense.depth.width": "0"})),
}


@pytest.mark.parametrize("settings", REFUSED_SETTINGS.values(), ids=REFUSED_SETTINGS.keys())
def test_settings_the_d435_cannot_hold_are_refused(settings):
    with pytest.raises(ValueError):
        codec.to_vendor(settings)


K = [[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]]
REFUSED_INFOS = {
    "skew": CameraInfo(width=640, height=480, k=[[600.0, 0.5, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]]),
    "fisheye": CameraInfo(width=640, height=480, k=K, d=[0.1, 0.01, 0.0, 0.0], distortion_model="equidistant"),
    "rational polynomial": CameraInfo(width=640, height=480, k=K, d=[0.1] * 8, distortion_model="rational_polynomial"),
    "plumb_bob with 4 coefficients": CameraInfo(width=640, height=480, k=K, d=[0.1] * 4),
    "rectified": CameraInfo(width=640, height=480, k=K, r=[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
    "a separate projection": CameraInfo(width=640, height=480, k=K, p=[[500.0, 0, 320, 0], [0, 500.0, 240, 0], [0, 0, 1, 0]]),
    "zero focal length": CameraInfo(width=640, height=480, k=[[0.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]]),
}


@pytest.mark.parametrize("info", REFUSED_INFOS.values(), ids=REFUSED_INFOS.keys())
def test_optics_rs_intrinsics_cannot_carry_are_refused(info):
    with pytest.raises(ValueError):
        codec.to_vendor(info)


@pytest.mark.parametrize("model", ["modified_brown_conrady", "inverse_brown_conrady", "ftheta", "kannala_brandt4",
                                   "made_up"])
def test_vendor_lenses_without_a_camera_info_spelling_are_refused(model):
    with pytest.raises(ValueError):
        codec.from_vendor(Intrinsics(640, 480, 600.0, 600.0, 320.0, 240.0, model=model, coeffs=(0.1, 0, 0, 0, 0)),
                          CameraInfo)


@pytest.mark.parametrize("width,height", [(0, 480), (640, -1)])
def test_vendor_intrinsics_with_no_size_are_refused(width, height):
    with pytest.raises(ValueError):
        codec.from_vendor(Intrinsics(width, height, 600.0, 600.0, 320.0, 240.0), CameraInfo)


def _depth_frame(depth: np.ndarray, *, color_encoding: str = "rgb8") -> RgbdFrame:
    height, width = depth.shape
    channels = 4 if color_encoding in ("rgba8", "bgra8") else 3
    color = Image(data=np.zeros((height, width, channels), dtype=np.uint8), encoding=color_encoding)
    return RgbdFrame(color=color, depth=Image(data=depth, encoding="32FC1"))


REFUSED_FRAMES = {
    "bgr8 colour": _depth_frame(np.zeros((2, 2), np.float32), color_encoding="bgr8"),
    "16UC1 depth": RgbdFrame(color=Image(data=np.zeros((2, 2, 3), np.uint8), encoding="rgb8"),
                             depth=Image(data=np.zeros((2, 2), np.uint16), encoding="16UC1")),
    "negative depth": _depth_frame(np.array([[-0.001, 0.0]], np.float32)),
    "NaN depth": _depth_frame(np.array([[np.nan, 0.0]], np.float32)),
    "past 65535 counts": _depth_frame(np.array([[65.536, 0.0]], np.float32)),
    "off the 1 mm grid": _depth_frame(np.array([[0.5004, 0.0]], np.float32)),
    "unaligned": RgbdFrame(color=Image(data=np.zeros((2, 3, 3), np.uint8), encoding="rgb8"),
                           depth=Image(data=np.zeros((2, 2), np.float32), encoding="32FC1")),
    "empty": _depth_frame(np.zeros((0, 0), np.float32)),
}


@pytest.mark.parametrize("frame", REFUSED_FRAMES.values(), ids=REFUSED_FRAMES.keys())
def test_frames_z16_rgb8_cannot_carry_are_refused(frame):
    with pytest.raises(ValueError):
        codec.to_vendor(frame)


@pytest.mark.parametrize("scale", [0.0, 0.02, -0.001])
def test_a_depth_scale_outside_depth_units_is_refused(scale):
    frame = frame_of(np.zeros((1, 1), np.uint16), np.zeros((1, 1, 3), np.uint8))
    with pytest.raises(ValueError):
        codec.frame_to_vendor(frame, depth_scale=scale)


def test_a_lossy_way_back_fails_the_round_trip():
    """Our own held-red: a way back that forgets the exposure is caught on every sample that set one."""

    sample = CameraSettings(exposure_time=0.008)
    vendor = codec.to_vendor(sample)
    vendor["options"].pop("color.exposure")
    assert not same_message(sample, codec.from_vendor(vendor, CameraSettings))
