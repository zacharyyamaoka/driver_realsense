"""The firmware twin: what runs ON a RealSense D4xx, as data and pure functions, plus a thin I/O shell.

WHY "firmware twin" (Zach, 2026-12-10: "agreed its a firmware twin thats the precise name for this"): this copies the
camera's onboard behaviour, not the world it looks at:

- the **option table** (:mod:`driver_realsense.options`): which options a model has, their range, step and default,
  the refusals (out of range, read-only, not on this model, ambiguous name) and the couplings (a ``laser_power`` write
  re-enables the emitter; a redundant colour ``enable_auto_exposure=0`` resets ``exposure`` to 166);
- the **ISP's onboard loops**: auto exposure and auto white balance converge frame by frame (:func:`auto_step`), and
  the colour/depth pipelines in :mod:`driver_realsense.isp` develop what the sensor integrated into a frame.

Physics is robot_models' (docs/peps/0008, Zach, 2026-12-10: "a twin copies software, a model approximates physics"),
plugged in as two things: the **model** (``model=``, a ``robot_models.sensors.camera_model.PinholeCameraModel``: the
intrinsics, the lens distortion and the sensor's exposure response) and the **scene** (``scene=``, a robot_models
``Scene``: ``IdealScene``, the test card, or ``MujocoScene`` over a ``MujocoWorld``; the packaged sort cell is
:class:`driver_realsense.mujoco_scene.OwnedMujocoScene`). The twin never draws and never calls the model: it talks to
them through robot_models' inner seam, the ``camera_model`` signature (robot_models PEP 0011 and 0013, Zach,
2026-12-10: "just like there is the contract between the outside world and the model there is a contract between the
driver and the physics model"; the inside is "a plain function or callable, something going in and something coming
out"). Each frame it calls a stepped camera model, :class:`~driver_realsense.sensor_model.PinholeSensor`, as
``sensor(settings, pose, dt_s=1/fps)``: the exposure and gain the firmware chose (robot_msgs ``CameraConfig``) and the
scene's own camera pose (``None``) as two ports, a robot_msgs ``RgbdFrame`` (linear float colour, metric depth) out;
its ISP develops that.

The contract is the data types (Zach, same day: "the contract than is just like the data types that the driver needs
to accept and produce?"):

    state = initial_state("D435")                          # FirmwareState: what the device holds
    state, reply = step(state, Start(RealsenseConfig().manual()))
    state, reply = step(state, ConfSet("color.gain", 500)) # Reply(fault=Fault("OptionOutOfRange", ...)), state unchanged
    state, reply = step(state, ConfSet("laser_power", 200))# Reply(value=210.0); emitter_enabled is 1 again
    state, exposure, white_balance_k = auto_step(state, sensor_linear, config.color)  # one frame of the AE/AWB loops

:class:`FirmwareTwin` is the I/O shell (the model, the scene, the frame clock, the noise generator) over :func:`step`,
and speaks the same API as :class:`~driver_realsense.real.RealSenseCamera`.

Behavioural contract shared with the real camera:

- ``start(config)`` pushes the *entire* configuration (device options never survive a hardware reset, so partial
  pushes are a trap)
- ``capture()`` blocks until the next frame is due, so measured frame rate matches the configured rate on both
  backends; brightness keeps scaling linearly with manual exposure even past the frame interval (measured on the real
  camera: aligned framesets hold the configured rate while the colour sensor integrates longer and clips)
- ``capture_snapshot(snapshot)`` is the unpaced exposure on someone else's clock: the frame shows the
  :class:`~driver_realsense.records.WorldSnapshot` it is handed and is stamped with its time; it never sleeps and never
  steps physics (twin only: a real D435 has no such call)
- ``read_back()`` reports the device's *actual* current option values in config shape; live auto-exposure values
  ride on each frame's ``actual_exposure``/``actual_gain``
- ``hardware_reset()`` drops the stream and reverts every option to its default; the sensor needs ``start()`` again
- ``conf_get(option)`` / ``conf_set(option, value)`` read and write one sensor option through the model's option
  table: out of range raises, steps snap, read-only and missing options are refused, coupled options move together.
  ``start()`` and ``apply()`` push the config through the same table, in the real backend's order and with its
  skip-what-the-device-already-holds rule, so ``conf_get`` after ``start(config)`` reads what the real camera holds.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any

import numpy as np
from robot_models.interfaces.camera_model import CameraModelBehindContract, camera_model_part
from robot_models.interfaces.signatures import InnerModel
from robot_models.sensors.camera_model import PinholeCameraModel, Scene
from robot_msgs.sensor import CameraConfig

from . import isp
from .noise_ahead import NoiseAhead
from .sensor_model import PinholeSensor
from .options import (
    OptionAmbiguousError,
    OptionError,
    OptionNotSupportedError,
    OptionOutOfRangeError,
    OptionReadOnlyError,
    OptionSpec,
    canonical_model,
    default_values,
    model_options,
    write_option,
)
from .records import (
    LASER_POWER_STEP,
    WHITE_BALANCE_STEP_K,
    CameraDescription,
    ColorConfig,
    Intrinsics,
    RgbdConfig,
    RgbdFrame,
    SensorNotStartedError,
    WorldSnapshot,
)

TWIN_HARDWARE_RESET_S = 0.25
AUTO_WHITE_BALANCE_RATE = 0.35  # fraction of the way to the grey-world estimate per frame (bam_ws intel_rgbd twin.py)
AUTO_WHITE_BALANCE_RANGE_K = (2800.0, 6500.0)
# The D435 colour sensor's exposure response for robot_models' camera model: radiance 1 reads full scale at the ISP's
# reference exposure (166 units x 100 us), so a scene's linear radiance is what the D435 reads at its defaults.
D435_EXPOSURE_RESPONSE = 1.0 / (isp.COLOR_REFERENCE_EXPOSURE * isp.COLOR_EXPOSURE_UNIT_S)
# WHY -400 dB for gain 0: the camera model takes dB and a gain of 0 units is no signal at all; 1e-20 x is black.
ZERO_GAIN_DB = -400.0

# (config field, rs option name) pairs, in the order the real backend pushes them. WHY here and not imported from
# real.py at call time: the firmware twin must import without pyrealsense2; real.py reads the same tuples from here.
# Auto toggles go first so manual values land with the autos already off.
COLOR_OPTIONS: tuple[tuple[str, str], ...] = (
    ("auto_exposure", "enable_auto_exposure"),
    ("exposure", "exposure"),
    ("gain", "gain"),
    ("auto_white_balance", "enable_auto_white_balance"),
    ("white_balance_k", "white_balance"),
    ("brightness", "brightness"),
    ("contrast", "contrast"),
    ("gamma", "gamma"),
    ("saturation", "saturation"),
    ("sharpness", "sharpness"),
    ("hue_deg", "hue"),
)
# laser_power must land BEFORE emitter_enabled: writing laser power re-enables the emitter (measured on fw 5.15.1),
# so an explicit emitter_enabled=False has to be the last word.
DEPTH_OPTIONS: tuple[tuple[str, str], ...] = (
    ("auto_exposure", "enable_auto_exposure"),
    ("exposure_us", "exposure"),
    ("gain", "gain"),
    ("laser_power", "laser_power"),
    ("emitter_enabled", "emitter_enabled"),
)


# ---- the data types -----------------------------------------------------------------------------------------------
FAULT_CODES: dict[type[Exception], str] = {
    OptionOutOfRangeError: "OptionOutOfRange",
    OptionReadOnlyError: "OptionReadOnly",
    OptionNotSupportedError: "OptionNotSupported",
    OptionAmbiguousError: "OptionAmbiguous",
    SensorNotStartedError: "NotStreaming",
}
_FAULT_ERRORS = {code: error for error, code in FAULT_CODES.items()}


@dataclass(frozen=True)
class Fault:
    """Why the device refused a command. ``code`` is PascalCase (RobotDx's status-code style)."""

    code: str
    message: str

    @classmethod
    def from_error(cls, error: Exception) -> Fault:
        for kind, code in FAULT_CODES.items():
            if isinstance(error, kind):
                return cls(code, str(error))
        return cls("OptionRefused", str(error))

    def raise_(self) -> None:
        """Raise the exception the class API has always raised for this refusal."""

        raise _FAULT_ERRORS.get(self.code, OptionError)(self.message)


@dataclass(frozen=True)
class ConfGet:
    option: str  # "color.gain", "stereo.exposure", or a bare unique "laser_power"


@dataclass(frozen=True)
class ConfSet:
    option: str
    value: float


@dataclass(frozen=True)
class Start:
    config: RgbdConfig = field(default_factory=RgbdConfig)


@dataclass(frozen=True)
class Apply:
    config: RgbdConfig


@dataclass(frozen=True)
class Stop:
    pass


@dataclass(frozen=True)
class HardwareReset:
    pass


Command = ConfGet | ConfSet | Start | Apply | Stop | HardwareReset
"""Everything the host can ask the camera's firmware. A camera takes no motion command: config is its input."""


@dataclass(frozen=True)
class Reply:
    """The firmware's answer to one command: the value held (ConfGet / ConfSet), or the fault that refused it."""

    command: Command
    value: float | None = None
    fault: Fault | None = None
    restarted: bool = False  # Apply with a new stream shape restarts the stream

    @property
    def ok(self) -> bool:
        return self.fault is None


@dataclass(frozen=True)
class FirmwareState:
    """What the camera holds: every option's value, whether it streams, and the onboard loops' state.

    ``options`` is read-only (``(physical sensor, option name) -> value``); a new state is made by :func:`step`.
    """

    model: str
    options: Mapping[tuple[str, str], float]
    streaming: bool = False
    config: RgbdConfig | None = None
    auto_exposure: float = ColorConfig().exposure  # the AE loop's current exposure (device units, ~100 us)
    auto_white_balance_k: float = ColorConfig().white_balance_k  # the AWB loop's current estimate
    frame_number: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "options", MappingProxyType(dict(self.options)))


def initial_state(model: str = "D435") -> FirmwareState:
    """A camera just powered up (or hardware-reset): every option at its default, not streaming."""

    word = canonical_model(model)
    return FirmwareState(model=word, options=default_values(word))


# ---- pure functions ------------------------------------------------------------------------------------------------
def _quantize(value: float, step: float, minimum: float) -> float:
    """Snap to the device's option grid, exactly like the real backend."""

    return minimum + round((value - minimum) / step) * step


def quantize_config(config: RgbdConfig) -> RgbdConfig:
    """The values a D435 actually holds after being handed ``config``."""

    color = replace(
        config.color,
        exposure=_quantize(config.color.exposure, 1.0, 1.0),
        gain=_quantize(config.color.gain, 1.0, 0.0),
        white_balance_k=_quantize(config.color.white_balance_k, WHITE_BALANCE_STEP_K, 2800.0),
        brightness=_quantize(config.color.brightness, 1.0, -64.0),
        contrast=_quantize(config.color.contrast, 1.0, 0.0),
        gamma=_quantize(config.color.gamma, 1.0, 100.0),
        saturation=_quantize(config.color.saturation, 1.0, 0.0),
        sharpness=_quantize(config.color.sharpness, 1.0, 0.0),
        hue_deg=_quantize(config.color.hue_deg, 1.0, -180.0),
    )
    depth = replace(
        config.depth,
        exposure_us=_quantize(config.depth.exposure_us, 1.0, 1.0),
        gain=_quantize(config.depth.gain, 1.0, 16.0),
        laser_power=_quantize(config.depth.laser_power, LASER_POWER_STEP, 0.0),
    )
    return RgbdConfig(color=color, depth=depth)


def _spec_or_none(model: str, option: str) -> OptionSpec | None:
    try:
        return model_options(model).resolve(option)
    except ValueError:
        return None


def push_config(model: str, options: Mapping[tuple[str, str], float], config: RgbdConfig) -> dict:
    """The real backend's push, onto the option values: same order, same skips. Returns the new values.

    WHY mirror ``RealSenseCamera._push_sensor_options`` rule for rule: what ``conf_get`` reads after ``start(config)``
    must be what the camera holds after the same call — manual values are not written under an active auto, an option
    the model lacks is skipped, and a value the device already holds is not written again.
    """

    values = dict(options)
    for logical, section, mapping in (("color", config.color, COLOR_OPTIONS), ("depth", config.depth, DEPTH_OPTIONS)):
        auto_exposure = section.auto_exposure
        auto_white_balance = getattr(section, "auto_white_balance", False)
        for field_name, option_name in mapping:
            spec = _spec_or_none(model, f"{logical}.{option_name}")
            if spec is None:
                continue
            if field_name in ("exposure", "exposure_us", "gain") and auto_exposure:
                continue
            if field_name == "white_balance_k" and auto_white_balance:
                continue
            value = float(getattr(section, field_name))
            value = min(max(value, spec.minimum), spec.maximum)
            if abs(values[spec.key] - value) <= 1e-6:
                continue
            values, _ = write_option(model, values, f"{spec.sensor}.{spec.name}", value)
    return values


def config_from_options(model: str, options: Mapping[tuple[str, str], float], config: RgbdConfig) -> RgbdConfig:
    """Fold the option values back into the config fields that mirror options.

    A field whose value would fail its own validation (a D405's shared µs exposure written into the D435-unit colour
    exposure, for example) keeps its old value.
    """

    for logical, mapping in (("color", COLOR_OPTIONS), ("depth", DEPTH_OPTIONS)):
        for field_name, option_name in mapping:
            spec = _spec_or_none(model, f"{logical}.{option_name}")
            if spec is None:
                continue
            raw = options[spec.key]
            section = getattr(config, logical)
            current = getattr(section, field_name)
            value = (raw != 0.0) if isinstance(current, bool) else raw
            if value == current:
                continue
            try:
                config = replace(config, **{logical: replace(section, **{field_name: value})})
            except ValueError:
                continue
    return config


def _start(state: FirmwareState, config: RgbdConfig) -> FirmwareState:
    config = quantize_config(config)
    return replace(
        state,
        options=push_config(state.model, state.options, config),
        streaming=True,
        config=config,
        frame_number=0,
        auto_exposure=state.auto_exposure if config.color.auto_exposure else config.color.exposure,
    )


def step(state: FirmwareState, command: Command) -> tuple[FirmwareState, Reply]:
    """One command through the camera's firmware: ``(the state after, the reply)``. Pure: never raises for a refusal
    (the reply carries a :class:`Fault` and the state is returned unchanged), never sleeps, never touches the model or scene."""

    if isinstance(command, HardwareReset):
        return initial_state(state.model), Reply(command)
    if isinstance(command, Start):
        return _start(state, command.config), Reply(command)
    if isinstance(command, Stop):
        return replace(state, streaming=False), Reply(command)
    if not state.streaming or state.config is None:
        return state, Reply(command, fault=Fault("NotStreaming", "sensor is not streaming; call start(config)"))
    try:
        if isinstance(command, ConfGet):
            row = model_options(state.model).resolve(command.option)
            return state, Reply(command, value=state.options[row.key])
        if isinstance(command, ConfSet):
            values, held = write_option(state.model, state.options, command.option, command.value)
            config = config_from_options(state.model, values, state.config)
            after = replace(state, options=values, config=config)
            if not config.color.auto_exposure:
                after = replace(after, auto_exposure=config.color.exposure)
            return after, Reply(command, value=held)
    except OptionError as error:
        return state, Reply(command, fault=Fault.from_error(error))
    if isinstance(command, Apply):
        config = quantize_config(command.config)
        current = state.config
        if config.streams != current.streams:  # a stream's shape, or depth switched on / off: the stream restarts
            return _start(state, config), Reply(command, restarted=True)
        after = replace(state, options=push_config(state.model, state.options, config), config=config)
        if not config.color.auto_exposure:
            after = replace(after, auto_exposure=config.color.exposure)
        return after, Reply(command)
    raise TypeError(f"not a firmware command: {command!r}")


def frame_exposure(state: FirmwareState, color: ColorConfig) -> float:
    """The exposure (device units, ~100 us) the next frame integrates: the AE loop's, or the manual one."""

    return state.auto_exposure if color.auto_exposure else color.exposure


def sensor_settings(exposure: float, gain: float) -> CameraConfig:
    """The firmware's exposure (device units) and analog gain (0..128, 64 = x1) as the camera model's SI settings.

    WHY 64 = 0 dB: the ISP model's own assumption (``gain / COLOR_REFERENCE_GAIN`` scales linear light); the D435's
    gain has no published dB mapping.
    """

    gain_db = 20.0 * math.log10(gain / isp.COLOR_REFERENCE_GAIN) if gain > 0 else ZERO_GAIN_DB
    return CameraConfig(exposure_time=exposure * isp.COLOR_EXPOSURE_UNIT_S, gain=gain_db)


def auto_step(state: FirmwareState, sensor_linear: np.ndarray, color: ColorConfig) -> tuple[FirmwareState, float, float]:
    """One frame of the onboard auto-exposure and auto-white-balance loops.

    ``sensor_linear`` is what the sensor integrated this frame (linear, at :func:`frame_exposure` and the colour
    gain): the loops meter the frame they got, as the device's do. Returns ``(state with the loops advanced, the
    exposure this frame used, the white balance this frame used)``. Manual exposure / white balance bypass their loop.
    """

    after = state
    exposure = frame_exposure(state, color)
    if color.auto_exposure:
        measured = isp.mean_linear_luma(sensor_linear)
        after = replace(after, auto_exposure=isp.auto_exposure_step(exposure, measured, color.fps))

    if color.auto_white_balance:
        estimate = isp.estimate_white_balance_k(sensor_linear)
        held = state.auto_white_balance_k + AUTO_WHITE_BALANCE_RATE * (estimate - state.auto_white_balance_k)
        after = replace(after, auto_white_balance_k=held)
        white_balance_k = float(np.clip(held, *AUTO_WHITE_BALANCE_RANGE_K))
    else:
        white_balance_k = color.white_balance_k
    return after, exposure, white_balance_k


def read_back(state: FirmwareState) -> RgbdConfig:
    """Actual current option values, in the same shape as the request (auto loops report what they chose)."""

    if not state.streaming or state.config is None:
        raise SensorNotStartedError("sensor is not streaming; call start(config)")
    # WHY fold the option values back in: the real read_back reads the device's options, so a coupling (a laser_power
    # write turning the emitter back on) shows in it even when the requested config said otherwise.
    config = config_from_options(state.model, state.options, state.config)
    color = config.color
    if color.auto_exposure:
        color = replace(color, exposure=round(state.auto_exposure))
    if color.auto_white_balance:
        color = replace(color, white_balance_k=_quantize(state.auto_white_balance_k, WHITE_BALANCE_STEP_K, 2800.0))
    return RgbdConfig(color=color, depth=config.depth)


# ---- the I/O shell ---------------------------------------------------------------------------------------------------
def intrinsics_of(optics: PinholeCameraModel) -> Intrinsics:
    """A robot_models pinhole as this driver's ``Intrinsics`` (pyrealsense2's spelling: plumb_bob = brown_conrady)."""

    distorted = any(optics.distortion)
    return Intrinsics(optics.width, optics.height, optics.fx, optics.fy, optics.cx, optics.cy,
                      model="brown_conrady" if distorted else "none", coeffs=tuple(optics.distortion))


class FirmwareTwin:
    """A RealSense firmware twin over robot_models' physics: ``model=`` (the optics) and ``scene=`` (the world).

    - ``scene``: a robot_models ``Scene`` (``look(camera, camera_pose)``); default the packaged MuJoCo sort cell
      (:class:`~driver_realsense.mujoco_scene.OwnedMujocoScene`, needs the ``sim`` extra). A scene may also offer
      ``advance_to(t)`` (a world the camera owns steps on the frame clock), ``at(snapshot)`` (``capture_snapshot``),
      ``reset()`` (a hardware reset) and ``default_camera(width, height)`` (its own lens).
    - ``model``: a robot_models ``PinholeCameraModel`` at the colour stream's size; default the scene's own lens, else
      the ideal pinhole, with the D435's exposure response (:data:`D435_EXPOSURE_RESPONSE`).
    - ``product``: the product word whose option table the firmware runs (``"D435"``, ``"D405"``...). Stored as
      ``.model`` too, the name every backend's ``model`` has (the real camera reports its product there).

    Thin: every decision is :func:`step` / :func:`auto_step`, sent through :meth:`send`; this class owns only the
    model, the scene, the frame clock and the noise generator. ``state`` is the current :class:`FirmwareState`.

    The model and the scene are reached only through robot_models' ``camera_model`` signature (:meth:`sensor_model`,
    a stepped :class:`~driver_realsense.sensor_model.PinholeSensor`): ``CameraConfig`` and a pose in, a robot_msgs
    ``RgbdFrame`` out, the optics as ``CameraInfo``. Swap the model behind that signature and the firmware does not
    change. :meth:`model_part` is the same physics as robot_models' ``CAMERA_MODEL`` part, for its part rulers.
    """

    def __init__(self, scene: Scene | None = None, *, model: PinholeCameraModel | str | None = None,
                 product: str | None = None, serial: str = "TWIN-044322072026", seed: int = 0):
        if isinstance(model, str):
            # WHY: pass-1 callers (open_camera(model="D405"), FirmwareTwin(model="D435")) named the product model=;
            # since PEP 0008 model= is the optics. A word is still taken as the product.
            if product is not None and product != model:
                raise ValueError(f"model={model!r} is a product word and product={product!r} another: name one")
            product, model = model, None
        if scene is None:
            # WHY imported here: the MuJoCo sort cell is the default scene, not part of the firmware, and needs the
            # sim extra (robot_models[mujoco]).
            from .mujoco_scene import OwnedMujocoScene

            scene = OwnedMujocoScene()
        if not callable(getattr(scene, "look", None)):
            raise TypeError(f"scene must be a robot_models Scene (look(camera, camera_pose)); got {type(scene).__name__}")
        self.scene = scene
        self.camera_model: PinholeCameraModel | None = model
        self.serial = serial
        # WHY a product word: the option table (ranges, which options exist, couplings) differs per product; the image
        # model (isp.py) is the D435's for every product (see README "Models covered").
        product = product or "D435"
        model_options(product)  # refuse a product with no table, before anything else
        self.model = canonical_model(product)
        self.state = initial_state(self.model)
        self._rng = np.random.default_rng(seed)
        self._noise = NoiseAhead(self._rng)
        self._sim_time_s = 0.0
        self._next_due_s: float | None = None
        self._sensor: PinholeSensor | None = None  # the inner seam over self.scene, built on first use
        self._model_part: CameraModelBehindContract | None = None  # the same physics as a CAMERA_MODEL part (rulers)
        self._inner: InnerModel | None = None  # how the firmware pushes on self._sensor (robot_models' InnerModel)

    @property
    def product(self) -> str:
        return self.model

    def optics(self, width: int, height: int) -> PinholeCameraModel:
        """The pinhole a ``width`` x ``height`` colour stream is drawn through.

        A ``model=`` given at construction is drawn at its own size, or read out at a resize of its frame (same aspect
        ratio, e.g. 1280x720 or 640x360 of a 1920x1080 calibration) through robot_models' ``scaled_to``, the K a
        scaled colour mode reports. Any other size is refused, naming what to set: the twin never invents a crop.
        """

        if self.camera_model is not None:
            given = self.camera_model
            if (given.width, given.height) == (width, height):
                return given
            # WHY only a pure resize (2026-12-10, robot_models 0.7.0 scaled_to): the real D435 crops for an aspect
            # change (1080p -> 640x480), and scaled_to is a resize; an anisotropic K would be one no camera reports.
            if width * given.height == height * given.width:
                return given.scaled_to(width, height)
            raise ValueError(
                f"the camera model is calibrated for {given.width}x{given.height}; the ColorConfig asks for "
                f"{width}x{height}, another aspect ratio. Set ColorConfig(width={given.width}, "
                f"height={given.height}) to match the model (or a resize of it), or pass a model at {width}x{height}")
        own_lens = getattr(self.scene, "default_camera", None)
        if callable(own_lens):
            return own_lens(width, height, exposure_response=D435_EXPOSURE_RESPONSE)
        return PinholeCameraModel.ideal(width, height, exposure_response=D435_EXPOSURE_RESPONSE)

    def sensor_model(self, width: int, height: int, scene: Scene | None = None) -> PinholeSensor:
        """The physics behind the firmware: robot_models' ``camera_model`` signature in stepped mode, a
        :class:`~driver_realsense.sensor_model.PinholeSensor` rendering ``self.optics(width, height)`` of ``scene``
        (default the twin's own). The one door from the firmware to the model: ``sensor(settings, None, dt_s=...)``.

        One sensor per twin over its own scene, kept frame to frame and rebuilt when the optics change (a new stream
        size, a ``model=`` swap); a snapshot's scene (``at(snapshot)``) gets a fresh one and leaves the kept one alone.
        """

        optics = self.optics(width, height)
        if scene is not None and scene is not self.scene:
            return PinholeSensor.of(optics, scene)
        if self._sensor is None or self._sensor.model != optics:
            self._sensor = PinholeSensor.of(optics, self.scene)
        return self._sensor

    def inner_model(self, width: int, height: int) -> InnerModel:
        """How the firmware pushes on :meth:`sensor_model` over its own scene: robot_models' ``InnerModel`` (stepped:
        ``push(settings, pose, dt_s=...)``, then ``read()`` the latest ``RgbdFrame``). One per sensor, so ``.model`` is
        the very sensor every frame of :meth:`capture` is rendered by and ``read()`` the frame it rendered last.

        WHY (2026-12-12, Zach): a twin must move its own model. robot_drivers' twin-model ruler reads the model inside
        the twin back through this adapter (``part.inner``) to see the exposure it was set to reach the physics."""

        sensor = self.sensor_model(width, height)
        if self._inner is None or self._inner.model is not sensor:
            self._inner = InnerModel.of(sensor)
        return self._inner

    def model_part(self, width: int, height: int, scene: Scene | None = None) -> CameraModelBehindContract:
        """The same physics as :meth:`sensor_model`, as robot_models' ``CAMERA_MODEL`` part: ``self.optics(width,
        height)`` looking at ``scene`` (default the twin's own). WHY kept: robot_models' part rulers
        (``DriverSpec(inner=)``) judge a part; the twin itself calls :meth:`sensor_model` (robot_models PEP 0013).

        One part per twin over its own scene, kept frame to frame; a new stream size reconfigures its optics with
        ``CameraInfo`` (``configure``), as a firmware would push a new readout. A snapshot's scene (``at(snapshot)``)
        gets a fresh part of its own and leaves the kept one alone.
        """

        optics = self.optics(width, height)
        own_scene = scene is None or scene is self.scene
        part = self._model_part if own_scene else None
        # WHY a fresh part when the exposure response differs: CAMERA_MODEL's settings are the optics (CameraInfo),
        # which carry no sensor response, so configure() cannot change it; a model= swap rebuilds the part.
        if part is None or part.model.exposure_response != optics.exposure_response:
            part = camera_model_part(optics, self.scene if own_scene else scene, name="color")
            if own_scene:
                self._model_part = part
            return part
        if part.model != optics:
            part.configure(optics.camera_info(frame_id=part.settings().header.frame_id))
            if part.model != optics:  # CameraInfo could not carry these optics exactly: render through them anyway
                part = self._model_part = camera_model_part(optics, self.scene, name="color")
        return part

    def send(self, command: Command) -> Reply:
        """One command through the firmware (:func:`step`); a refusal raises the exception the API always raised."""

        self.state, reply = step(self.state, command)
        if reply.fault is not None:
            reply.fault.raise_()
        return reply

    # -- lifecycle ---------------------------------------------------------

    def start(self, config: RgbdConfig | None = None) -> None:
        config = quantize_config(config if config is not None else RgbdConfig())
        self.optics(config.color.width, config.color.height)  # refuse a size the model cannot draw, before starting
        self.send(Start(config))
        self._sim_time_s = 0.0
        self._next_due_s = None

    def stop(self) -> None:
        self._noise.stop()
        self.send(Stop())

    def hardware_reset(self) -> None:
        """Power-cycle equivalent: stream dies, every option reverts; a world the camera owns goes back to boot."""

        self._noise.stop()
        self.send(HardwareReset())
        if self._inner is not None:
            self._inner.reset()  # the sensor's clock back to its start, and the adapter forgets its last frame
        elif self._sensor is not None:
            self._sensor.reset()
        reset = getattr(self.scene, "reset", None)
        if callable(reset):
            reset()
        self._sim_time_s = 0.0
        time.sleep(TWIN_HARDWARE_RESET_S)

    # -- streaming ---------------------------------------------------------

    def capture(self, timeout_s: float = 5.0) -> RgbdFrame:
        config = self._require_started()
        # Aligned framesets keep arriving at the configured rate even under a manual colour exposure longer than the
        # frame interval (measured: the depth stream drives frameset delivery while the colour sensor internally
        # slows and keeps integrating brighter).
        interval_s = 1.0 / config.color.fps
        now = time.monotonic()
        if self._next_due_s is None:
            self._next_due_s = now
        if self._next_due_s > now:
            time.sleep(self._next_due_s - now)
        frame_time_s = max(self._next_due_s, now)
        self._next_due_s = frame_time_s + interval_s
        self._sim_time_s += interval_s

        advance_to = getattr(self.scene, "advance_to", None)
        if callable(advance_to):
            advance_to(self._sim_time_s)  # a world the camera owns runs on the frame clock; a shared one is not stepped
        return self._develop(config, self.scene, timestamp_s=frame_time_s)

    def capture_snapshot(self, snapshot: WorldSnapshot) -> RgbdFrame:
        """One exposure of the world as ``snapshot`` holds it, stamped ``snapshot.time_s``.

        WHY this exists beside ``capture()``: ``capture()`` sleeps to hold its own frame rate and advances its own
        simulated clock, so its timestamps follow the twin's cadence and (with a scene the camera owns) its exposures
        move the world. A camera on a shared clock is scheduled by the caller, who owns the physics and the time base;
        this draws the world at the time it is told and touches neither. The ISP (AE/AWB state, noise) runs as in
        ``capture()``.
        """

        config = self._require_started()
        at = getattr(self.scene, "at", None)
        if not callable(at):
            raise TypeError(f"{type(self.scene).__name__} cannot draw a WorldSnapshot (it has no at(snapshot))")
        return self._develop(config, at(snapshot), timestamp_s=snapshot.time_s)

    def _develop(self, config: RgbdConfig, scene: Any, *, timestamp_s: float) -> RgbdFrame:
        """One frame: the firmware calls robot_models' camera model through the inner seam (the ``camera_model``
        signature: the ``CameraConfig`` at the exposure and gain it chose, and the pose, one frame period on) and
        gets the ideal sensor's ``RgbdFrame`` (physics), then the modeled ISP develops it (firmware). The one place a
        frame is made."""

        color = config.color
        # WHY through the kept InnerModel for the twin's own scene: `model` / `inner` on the part are this very sensor and
        # adapter, so what the ruler reads back is the frame rendered here; a snapshot's scene gets a fresh one.
        own_scene = scene is self.scene
        inner = (self.inner_model(color.width, color.height) if own_scene
                 else InnerModel.of(self.sensor_model(color.width, color.height, scene)))
        camera = inner.model
        exposure = frame_exposure(self.state, color)
        # WHY pose=None: a RealSense has no gimbal; the scene's own camera (a fixed or calibrated mount) is the pose.
        inner.push(sensor_settings(exposure, color.gain), None, dt_s=1.0 / color.fps)
        sensor = inner.read()
        sensor_linear = sensor.color.data  # 32FC3, linear, read-only: the ISP never writes its input
        self.state, exposure, white_balance_k = auto_step(self.state, sensor_linear, color)
        noise = self._noise.frame_noise(color.height, color.width)  # drawn ahead, on the worker (noise_ahead.py)
        rgb = isp.develop_color(sensor_linear, color, white_balance_k=white_balance_k, rng=noise)
        depth_m = isp.depth_pipeline(sensor.depth.data, config.depth, camera.model.fx, rng=noise)  # 32FC1, copied once
        if not noise.used_up:
            raise RuntimeError("the ISP drew less noise than one frame holds: the drawn-ahead stream would drift")
        if not config.depth.enabled:
            # WHY developed, then dropped: the drawn-ahead noise holds exactly one frame's draws (the check above), so
            # the depth pipeline still takes its share; the camera then sends no depth image at all
            depth_m = None
        self.state = replace(self.state, frame_number=self.state.frame_number + 1)
        return RgbdFrame(rgb=rgb, depth_m=depth_m, timestamp_s=timestamp_s, frame_number=self.state.frame_number,
                         actual_exposure=exposure, actual_gain=color.gain)

    # -- introspection -----------------------------------------------------

    def read_back(self) -> RgbdConfig:
        """Actual current option values, in the same shape as the request."""

        return read_back(self.state)

    def apply(self, config: RgbdConfig) -> None:
        """Change options live; a stream-shape change, or depth switched on / off, restarts the stream."""

        self._require_started()
        config = quantize_config(config)
        state = self.state
        if config.streams != state.config.streams:  # a new shape, or depth switched on / off: restart, as the camera
            self.start(config)
            return
        self.send(Apply(config))
        self._next_due_s = None

    # -- options -----------------------------------------------------------

    def conf_options(self) -> dict[str, OptionSpec]:
        """Every option this product has, by ``"<sensor>.<name>"``."""

        return {f"{row.sensor}.{row.name}": row for row in model_options(self.model).rows}

    def conf_get(self, option: str) -> float:
        """The value the device holds for ``option`` (``"color.gain"``, or a bare unique name)."""

        return float(self.send(ConfGet(option)).value)

    def conf_set(self, option: str, value: float) -> float:
        """Write one option as the device would; returns the value now held.

        Raises :class:`~driver_realsense.options.OptionError` subclasses: out of range, read-only, not on this product,
        or an ambiguous bare name. A written option that a config field mirrors (``color.gain`` ->
        ``ColorConfig.gain``) updates the config too, so the image and ``read_back()`` follow the write.
        """

        return float(self.send(ConfSet(option, value)).value)

    @property
    def description(self) -> CameraDescription:
        config = self.state.config if self.state.config is not None else RgbdConfig()
        return CameraDescription(
            kind=f"digital-twin-{self.model.lower()}",
            serial=self.serial,
            firmware="isp-model-0.1",
            usb_type=None,
            color_intrinsics=intrinsics_of(self.optics(config.color.width, config.color.height)),
        )

    def _require_started(self) -> RgbdConfig:
        if not self.state.streaming or self.state.config is None:
            raise SensorNotStartedError("sensor is not streaming; call start(config)")
        return self.state.config


__all__ = [
    "D435_EXPOSURE_RESPONSE", "TWIN_HARDWARE_RESET_S", "Apply", "Command", "ConfGet", "ConfSet", "Fault",
    "FirmwareState", "FirmwareTwin", "HardwareReset", "Reply", "Start",
    "Stop", "auto_step", "frame_exposure", "initial_state", "intrinsics_of", "quantize_config", "read_back",
    "sensor_settings", "step",
]
