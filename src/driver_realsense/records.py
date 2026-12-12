"""Public, backend-independent RGBD sensor data contracts.

Every field uses the real D435's native option scale so the exact same
configuration values drive the physical camera and the digital twin:

- color ``exposure`` is in D435 device units (1 unit is roughly 100 us of
  integration; the D435 default is 166 and the range is [1, 10000])
- depth ``exposure_us`` is in microseconds
- ``white_balance_k`` is a correction color temperature in Kelvin

Option ranges and defaults below were read from a live D435 (serial
044322072026, firmware 5.15.1) rather than copied from documentation.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, field, fields, replace
from typing import Any

import numpy as np

D435_PRODUCT_LINE = "D400"
D435_DEPTH_SCALE_M = 0.001
D435_STEREO_BASELINE_M = 0.0499
D435_MIN_DEPTH_M = 0.28
D435_MAX_DEPTH_M = 10.0

COLOR_OPTION_RANGES: dict[str, tuple[float, float]] = {
    "exposure": (1.0, 10000.0),
    "gain": (0.0, 128.0),
    "white_balance_k": (2800.0, 6500.0),
    "brightness": (-64.0, 64.0),
    "contrast": (0.0, 100.0),
    "gamma": (100.0, 500.0),
    "saturation": (0.0, 100.0),
    "sharpness": (0.0, 100.0),
    "hue_deg": (-180.0, 180.0),
}

DEPTH_OPTION_RANGES: dict[str, tuple[float, float]] = {
    "exposure_us": (1.0, 165000.0),
    "gain": (16.0, 248.0),
    "laser_power": (0.0, 360.0),
}

WHITE_BALANCE_STEP_K = 10.0
# WHY a table and not ``rs.distortion(value).name``: pyrealsense2 is a test/hardware extra and this
# module must import without it.  Values are librealsense's ``rs2_distortion`` order (read back
# from pyrealsense2 2026-10-03); ``rs.distortion(6).name`` is '???', which no lens has, so an
# index past the table is refused rather than stored.
RS_DISTORTION_NAMES = (
    "none",
    "modified_brown_conrady",
    "inverse_brown_conrady",
    "ftheta",
    "brown_conrady",
    "kannala_brandt4",
)
LASER_POWER_STEP = 30.0


def _finite(name: str, value: float) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return result


def _in_range(name: str, value: float, bounds: tuple[float, float]) -> float:
    result = _finite(name, value)
    low, high = bounds
    if not low <= result <= high:
        raise ValueError(f"{name} must be in [{low:g}, {high:g}]; got {result:g}")
    return result


def _positive_int(name: str, value: int) -> int:
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} must be > 0")
    return result


@dataclass(frozen=True)
class ColorConfig:
    """RGB stream shape plus every D435 RGB-sensor control.

    With ``auto_exposure=True`` the ``exposure``/``gain`` values are ignored
    by both backends and the device's converged choice appears in
    ``read_back()``; the same holds for ``auto_white_balance`` and
    ``white_balance_k``.
    """

    width: int = 640
    height: int = 480
    fps: int = 30
    auto_exposure: bool = True
    exposure: float = 166.0
    gain: float = 64.0
    auto_white_balance: bool = True
    white_balance_k: float = 4600.0
    brightness: float = 0.0
    contrast: float = 50.0
    gamma: float = 300.0
    saturation: float = 64.0
    sharpness: float = 50.0
    hue_deg: float = 0.0

    def __post_init__(self) -> None:
        for name in ("width", "height", "fps"):
            object.__setattr__(self, name, _positive_int(name, getattr(self, name)))
        for name in ("auto_exposure", "auto_white_balance"):
            object.__setattr__(self, name, bool(getattr(self, name)))
        for name, bounds in COLOR_OPTION_RANGES.items():
            object.__setattr__(self, name, _in_range(name, getattr(self, name), bounds))

    @property
    def stream_shape(self) -> tuple[int, int, int]:
        return (self.width, self.height, self.fps)


@dataclass(frozen=True)
class DepthConfig:
    """Depth stream shape plus every modeled D435 stereo-module control.

    ``emitter_enabled`` drives the infrared dot projector.  Turning it off,
    or lowering ``laser_power``, degrades stereo matching on low-texture
    surfaces; both backends show that as depth dropout and noise.
    """

    width: int = 848
    height: int = 480
    fps: int = 30
    auto_exposure: bool = True
    exposure_us: float = 8500.0
    gain: float = 16.0
    laser_power: float = 150.0
    emitter_enabled: bool = True
    # WHY a stream switch here (2026-12-11, docs/peps/0005; CameraConfig.depth_enabled): False starts the pipeline
    # without the depth stream, so frames carry no depth (``RgbdFrame.depth_m`` None). Changing it restarts the stream.
    enabled: bool = True

    def __post_init__(self) -> None:
        for name in ("width", "height", "fps"):
            object.__setattr__(self, name, _positive_int(name, getattr(self, name)))
        object.__setattr__(self, "auto_exposure", bool(self.auto_exposure))
        object.__setattr__(self, "emitter_enabled", bool(self.emitter_enabled))
        object.__setattr__(self, "enabled", bool(self.enabled))
        for name, bounds in DEPTH_OPTION_RANGES.items():
            object.__setattr__(self, name, _in_range(name, getattr(self, name), bounds))

    @property
    def stream_shape(self) -> tuple[int, int, int]:
        return (self.width, self.height, self.fps)


@dataclass(frozen=True)
class RgbdConfig:
    """One configuration for one aligned-RGBD sensor, real or twin.

    Depth is always aligned onto the color pixel grid, so every frame's
    ``rgb`` and ``depth_m`` are pixel-registered and color-sized.
    """

    color: ColorConfig = field(default_factory=ColorConfig)
    depth: DepthConfig = field(default_factory=DepthConfig)

    def with_color(self, **changes: Any) -> RgbdConfig:
        """A copy with color fields replaced; keeps sweep code readable."""
        return replace(self, color=replace(self.color, **changes))

    def with_depth(self, **changes: Any) -> RgbdConfig:
        """A copy with depth fields replaced."""
        return replace(self, depth=replace(self.depth, **changes))

    @property
    def streams(self) -> tuple[Any, ...]:
        """What the pipeline is started with: the colour shape, and the depth shape or None when depth is off. A change
        here restarts the stream; anything else is applied live."""
        return (self.color.stream_shape, self.depth.stream_shape if self.depth.enabled else None)

    def manual(self) -> RgbdConfig:
        """A copy with every auto algorithm off, from the current values."""
        return self.with_color(auto_exposure=False, auto_white_balance=False).with_depth(
            auto_exposure=False
        )


# WHY an alias, not a rename (lift to driver_realsense, 2026-12-10; PEP 0008 §4 "the driver package defines its own
# Config type"): RealsenseConfig is this driver's config type by name, and RgbdConfig stays importable for every caller
# written against bam_ws intel_rgbd. They are the same class.
RealsenseConfig = RgbdConfig


def config_field_names(record: Any) -> tuple[str, ...]:
    return tuple(f.name for f in fields(record))


@dataclass(frozen=True)
class Intrinsics:
    """Pinhole intrinsics for the aligned color grid, plus the lens the pixels came through.

    ``model``/``coeffs`` are pyrealsense2's own spelling (``rs.distortion`` member name and its
    five coefficients), defaulted so a bare pinhole is still six positional numbers.  They are
    part of the record's identity: the same K behind a different lens is a different camera.
    """

    width: int
    height: int
    fx: float
    fy: float
    ppx: float
    ppy: float
    model: str = "none"
    coeffs: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        object.__setattr__(self, "coeffs", tuple(float(value) for value in self.coeffs))

    @classmethod
    def from_realsense(cls, native: Any) -> Intrinsics:
        """Copy a pyrealsense2 ``rs.intrinsics`` (or anything shaped like one) exactly.

        WHY nothing is re-derived: the SDK's float32 values are the calibration; a centre
        "correction" or a W/2 substitution on the way in would hide a real device offset.
        """

        distortion = native.model
        if isinstance(distortion, numbers.Integral) and not hasattr(distortion, "name"):
            # A bare int is the SDK's enum value: spell it as the SDK does (never str(4) == '4').
            index = int(distortion)
            if not 0 <= index < len(RS_DISTORTION_NAMES):
                raise ValueError(
                    f"distortion model {index} names no rs.distortion member "
                    f"(0..{len(RS_DISTORTION_NAMES) - 1})"
                )
            model_name = RS_DISTORTION_NAMES[index]
        else:
            # pybind11 enums carry ``.name``; str() is "distortion.<name>" when a stand-in lacks it.
            model_name = getattr(distortion, "name", None) or str(distortion).rsplit(".", 1)[-1]
        return cls(
            width=int(native.width),
            height=int(native.height),
            fx=native.fx,
            fy=native.fy,
            ppx=native.ppx,
            ppy=native.ppy,
            model=model_name,
            coeffs=tuple(native.coeffs),
        )

    def as_matrix(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.ppx], [0.0, self.fy, self.ppy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )


@dataclass(frozen=True, eq=False)
class WorldSnapshot:
    """The world at one exposure time: a time and the full joint vector, owned by the snapshot.

    WHY a value and not "the scene's own state": the camera's clock is the exposure schedule, not
    the servo ticks.  A caller that owns the physics (R4's runner) hands the world as it stood at
    ``time_s``; the camera draws it and never steps anything.  ``qpos`` is copied and frozen so
    the world stepping on afterwards cannot move a snapshot already taken.
    """

    time_s: float
    qpos: np.ndarray = field(compare=False)

    # WHY identity is (time, exact joint bytes) and not time alone: two different worlds at one
    # time must not compare or hash equal, or a frame cache keyed by snapshot hands back the other
    # world's frame.  Bytes and not a tolerance: a one-ulp difference is a different world, and a
    # broadcasting compare would call a 1-vector and a 2-vector of zeros equal.
    def _identity(self) -> tuple[float, tuple[int, ...], bytes]:
        return (self.time_s, self.qpos.shape, self.qpos.tobytes())

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, WorldSnapshot):
            return NotImplemented
        return self._identity() == other._identity()

    def __hash__(self) -> int:
        return hash(self._identity())

    def __post_init__(self) -> None:
        qpos = np.array(self.qpos, dtype=np.float64)
        if qpos.ndim != 1:
            raise ValueError(f"qpos must be a 1-D joint vector; got shape {qpos.shape}")
        qpos.setflags(write=False)
        object.__setattr__(self, "qpos", qpos)
        object.__setattr__(self, "time_s", _finite("time_s", self.time_s))


@dataclass(frozen=True)
class CameraDescription:
    """Identity of the device behind the ``RgbdSensor`` interface."""

    kind: str
    serial: str
    firmware: str | None = None
    usb_type: str | None = None
    depth_scale_m: float = D435_DEPTH_SCALE_M
    color_intrinsics: Intrinsics | None = None


@dataclass(frozen=True)
class RgbdFrame:
    """Owned, pixel-aligned RGB + metric depth from one capture.

    Follows the ``bam_sim.RgbdFrame`` conventions: ``rgb`` is HxWx3 uint8,
    ``depth_m`` is HxW float32 meters with 0.0 meaning "no data" (the
    RealSense invalid-depth convention), or None when the depth stream is off
    (``DepthConfig.enabled`` False: there is no depth image at all).  ``actual_exposure``/``actual_gain``
    are the device-reported values for this exact frame when the backend
    provides them (D435 frame metadata; the twin always provides them).
    """

    rgb: np.ndarray = field(repr=False, compare=False)
    depth_m: np.ndarray | None = field(repr=False, compare=False)
    timestamp_s: float = 0.0
    frame_number: int = 0
    actual_exposure: float | None = None
    actual_gain: float | None = None
    rgb_encoding: str = "rgb8"
    depth_encoding: str = "32FC1"

    def __post_init__(self) -> None:
        rgb = np.asarray(self.rgb).copy()
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"RGB frame must be HxWx3; got {rgb.shape}")
        if rgb.dtype != np.uint8:
            raise ValueError(f"RGB frame must be uint8; got {rgb.dtype}")
        rgb.setflags(write=False)
        depth_m = None
        if self.depth_m is not None:
            depth_m = np.asarray(self.depth_m).copy()
            if depth_m.ndim != 2 or rgb.shape[:2] != depth_m.shape:
                raise ValueError(
                    f"RGB and depth must be pixel-aligned; got {rgb.shape} and {depth_m.shape}"
                )
            if depth_m.dtype != np.float32:
                raise ValueError(f"metric depth must be float32; got {depth_m.dtype}")
            depth_m.setflags(write=False)
        object.__setattr__(self, "rgb", rgb)
        object.__setattr__(self, "depth_m", depth_m)
        object.__setattr__(self, "timestamp_s", _finite("timestamp_s", self.timestamp_s))
        object.__setattr__(self, "frame_number", int(self.frame_number))

    @property
    def mean_luma(self) -> float:
        """Rec.601 mean luma in [0, 1]; the gallery/tests brightness metric."""
        rgb = self.rgb.astype(np.float64) / 255.0
        return float(np.mean(rgb @ np.array([0.299, 0.587, 0.114])))

    @property
    def valid_depth_fraction(self) -> float:
        """The fraction of pixels with depth; 0.0 when the depth stream is off."""
        if self.depth_m is None:
            return 0.0
        return float(np.count_nonzero(self.depth_m > 0.0) / self.depth_m.size)


class SensorNotStartedError(RuntimeError):
    """Raised when frames or read-back are requested before ``start()``."""


class CaptureTimeoutError(RuntimeError):
    """Raised when the backend produced no frame within the timeout."""
