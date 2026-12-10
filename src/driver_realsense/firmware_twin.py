"""The firmware twin: what runs ON a RealSense D4xx, as data and pure functions, plus a thin I/O shell.

WHY "firmware twin" (Zach, 2026-12-10: "agreed its a firmware twin thats the precise name for this"): this copies the
camera's onboard behaviour, not the world it looks at:

- the **option table** (:mod:`driver_realsense.options`): which options a model has, their range, step and default,
  the refusals (out of range, read-only, not on this model, ambiguous name) and the couplings (a ``laser_power`` write
  re-enables the emitter; a redundant colour ``enable_auto_exposure=0`` resets ``exposure`` to 166);
- the **ISP's onboard loops**: auto exposure and auto white balance converge frame by frame (:func:`auto_step`), and
  the colour/depth pipelines in :mod:`driver_realsense.isp` develop the plant's ideal pixels into a frame.

The world (what the lens sees, at what depth) is the **plant**, a plug (:class:`driver_realsense.plant.Plant`). The
driver never owns physics: the MuJoCo sort-cell scene behind the default plug moves to robot_models (see
:mod:`driver_realsense.mujoco_scene`).

The contract is the data types (Zach, same day: "the contract than is just like the data types that the driver needs
to accept and produce?"):

    state = initial_state("D435")                          # FirmwareState: what the device holds
    state, reply = step(state, Start(RealsenseConfig().manual()))
    state, reply = step(state, ConfSet("color.gain", 500)) # Reply(fault=Fault("OptionOutOfRange", ...)), state unchanged
    state, reply = step(state, ConfSet("laser_power", 200))# Reply(value=210.0); emitter_enabled is 1 again
    state, exposure, white_balance_k = auto_step(state, scene_linear, config.color)   # one frame of the AE/AWB loops

:class:`FirmwareTwin` is the I/O shell (the plant, the frame clock, the noise generator) over :func:`step`, and
speaks the same API as :class:`~driver_realsense.real.RealSenseCamera`.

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

import time
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType

import numpy as np

from . import isp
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
from .plant import Plant
from .records import (
    LASER_POWER_STEP,
    WHITE_BALANCE_STEP_K,
    CameraDescription,
    ColorConfig,
    RgbdConfig,
    RgbdFrame,
    SensorNotStartedError,
    WorldSnapshot,
)

TWIN_HARDWARE_RESET_S = 0.25
AUTO_WHITE_BALANCE_RATE = 0.35  # fraction of the way to the grey-world estimate per frame (bam_ws intel_rgbd twin.py)
AUTO_WHITE_BALANCE_RANGE_K = (2800.0, 6500.0)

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
    (the reply carries a :class:`Fault` and the state is returned unchanged), never sleeps, never touches a plant."""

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
        if (config.color.stream_shape != current.color.stream_shape
                or config.depth.stream_shape != current.depth.stream_shape):
            return _start(state, config), Reply(command, restarted=True)
        after = replace(state, options=push_config(state.model, state.options, config), config=config)
        if not config.color.auto_exposure:
            after = replace(after, auto_exposure=config.color.exposure)
        return after, Reply(command)
    raise TypeError(f"not a firmware command: {command!r}")


def auto_step(state: FirmwareState, scene_linear: np.ndarray, color: ColorConfig) -> tuple[FirmwareState, float, float]:
    """One frame of the onboard auto-exposure and auto-white-balance loops.

    Returns ``(state with the loops advanced, the exposure this frame used, the white balance this frame used)``.
    Manual exposure / white balance bypass their loop.
    """

    after = state
    if color.auto_exposure:
        exposure = state.auto_exposure
        gain_factor = color.gain / isp.COLOR_REFERENCE_GAIN
        measured = isp.mean_linear_luma(scene_linear) * (exposure / isp.COLOR_REFERENCE_EXPOSURE) * gain_factor
        after = replace(after, auto_exposure=isp.auto_exposure_step(exposure, measured, color.fps))
    else:
        exposure = color.exposure

    if color.auto_white_balance:
        estimate = isp.estimate_white_balance_k(scene_linear)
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
class FirmwareTwin:
    """A RealSense firmware twin over a :class:`~driver_realsense.plant.Plant`; defaults to the MuJoCo sort cell.

    Thin: every decision is :func:`step` / :func:`auto_step`; this class owns only the plant, the frame clock and the
    noise generator. ``state`` is the current :class:`FirmwareState`.
    """

    def __init__(self, scene: Plant | None = None, *, serial: str = "TWIN-044322072026", seed: int = 0,
                 model: str = "D435"):
        if scene is None:
            # WHY imported here: the MuJoCo plant is the default plug, not part of the firmware (moves to
            # robot_models; see mujoco_scene.py).
            from .mujoco_scene import MuJoCoRgbdScene

            scene = MuJoCoRgbdScene()
        self.scene = scene
        self.serial = serial
        # WHY a model word: the option table (ranges, which options exist, couplings) differs per model; the image
        # model (isp.py) is the D435's for every model (see README "Models covered").
        model_options(model)  # refuse a model with no table, before anything else
        self.model = canonical_model(model)
        self.state = initial_state(self.model)
        self._rng = np.random.default_rng(seed)
        self._sim_time_s = 0.0
        self._next_due_s: float | None = None

    @property
    def plant(self) -> Plant:
        return self.scene

    def _do(self, command: Command) -> Reply:
        self.state, reply = step(self.state, command)
        if reply.fault is not None:
            reply.fault.raise_()
        return reply

    # -- lifecycle ---------------------------------------------------------

    def start(self, config: RgbdConfig | None = None) -> None:
        config = quantize_config(config if config is not None else RgbdConfig())
        self.scene.prepare(config.color.width, config.color.height)
        self._do(Start(config))
        self._sim_time_s = 0.0
        self._next_due_s = None

    def stop(self) -> None:
        self._do(Stop())

    def hardware_reset(self) -> None:
        """Power-cycle equivalent: stream dies, every option reverts."""

        self._do(HardwareReset())
        self.scene.reset()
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

        rgb_ideal, depth_ideal = self.scene.render(self._sim_time_s)
        return self._develop(config, rgb_ideal, depth_ideal, timestamp_s=frame_time_s)

    def capture_snapshot(self, snapshot: WorldSnapshot) -> RgbdFrame:
        """One exposure of the world as ``snapshot`` holds it, stamped ``snapshot.time_s``.

        WHY this exists beside ``capture()``: ``capture()`` sleeps to hold its own frame rate and advances its own
        simulated clock, so its timestamps follow the twin's cadence and (with a plant that steps physics) its
        exposures move the world. A camera on a shared clock is scheduled by the caller, who owns the physics and the
        time base; this renders the world at the time it is told and touches neither. The ISP (AE/AWB state, noise)
        runs as in ``capture()``.
        """

        config = self._require_started()
        render_snapshot = getattr(self.scene, "render_snapshot", None)
        if render_snapshot is None:
            raise TypeError(f"{type(self.scene).__name__} cannot draw a WorldSnapshot (it has no render_snapshot)")
        rgb_ideal, depth_ideal = render_snapshot(snapshot)
        return self._develop(config, rgb_ideal, depth_ideal, timestamp_s=snapshot.time_s)

    def _develop(self, config: RgbdConfig, rgb_ideal: np.ndarray, depth_ideal: np.ndarray, *,
                 timestamp_s: float) -> RgbdFrame:
        """Ideal plant pixels through the modeled ISP: the one place a frame is made."""

        color = config.color
        scene_linear = isp.decode_srgb(rgb_ideal)
        self.state, exposure, white_balance_k = auto_step(self.state, scene_linear, color)
        rgb = isp.color_pipeline(scene_linear, color, exposure=exposure, white_balance_k=white_balance_k,
                                 rng=self._rng)
        fx = self.scene.intrinsics(color.width, color.height).fx
        depth_m = isp.depth_pipeline(depth_ideal, config.depth, fx, rng=self._rng)
        self.state = replace(self.state, frame_number=self.state.frame_number + 1)
        return RgbdFrame(rgb=rgb, depth_m=depth_m, timestamp_s=timestamp_s, frame_number=self.state.frame_number,
                         actual_exposure=exposure, actual_gain=color.gain)

    # -- introspection -----------------------------------------------------

    def read_back(self) -> RgbdConfig:
        """Actual current option values, in the same shape as the request."""

        return read_back(self.state)

    def apply(self, config: RgbdConfig) -> None:
        """Change options live; a stream-shape change restarts the stream."""

        self._require_started()
        config = quantize_config(config)
        state = self.state
        new_shape = (config.color.stream_shape != state.config.color.stream_shape
                     or config.depth.stream_shape != state.config.depth.stream_shape)
        if new_shape:
            self.start(config)
            return
        self._do(Apply(config))
        self._next_due_s = None

    # -- options -----------------------------------------------------------

    def conf_options(self) -> dict[str, OptionSpec]:
        """Every option this model has, by ``"<sensor>.<name>"``."""

        return {f"{row.sensor}.{row.name}": row for row in model_options(self.model).rows}

    def conf_get(self, option: str) -> float:
        """The value the device holds for ``option`` (``"color.gain"``, or a bare unique name)."""

        return float(self._do(ConfGet(option)).value)

    def conf_set(self, option: str, value: float) -> float:
        """Write one option as the device would; returns the value now held.

        Raises :class:`~driver_realsense.options.OptionError` subclasses: out of range, read-only, not on this model,
        or an ambiguous bare name. A written option that a config field mirrors (``color.gain`` ->
        ``ColorConfig.gain``) updates the config too, so the image and ``read_back()`` follow the write.
        """

        return float(self._do(ConfSet(option, value)).value)

    @property
    def description(self) -> CameraDescription:
        config = self.state.config if self.state.config is not None else RgbdConfig()
        return CameraDescription(
            kind=f"digital-twin-{self.model.lower()}",
            serial=self.serial,
            firmware="isp-model-0.1",
            usb_type=None,
            color_intrinsics=self.scene.intrinsics(config.color.width, config.color.height),
        )

    def _require_started(self) -> RgbdConfig:
        if not self.state.streaming or self.state.config is None:
            raise SensorNotStartedError("sensor is not streaming; call start(config)")
        return self.state.config
