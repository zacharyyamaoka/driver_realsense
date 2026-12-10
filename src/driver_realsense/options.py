"""The RealSense option table: every sensor option a model has, with its range, step, default and coupling.

``conf_get(option)`` / ``conf_set(option, value)`` on BOTH backends go through the rules here, so the twin accepts,
rejects and quantizes exactly as the real driver does:

- **Names** are librealsense's ``rs.option`` spellings. ``"color.exposure"`` / ``"depth.exposure"`` name the sensor;
  a bare name (``"laser_power"``) is accepted when exactly one sensor of the model has it, and refused as ambiguous
  otherwise (:class:`OptionAmbiguousError`).
- **Out of range raises** (:class:`OptionOutOfRangeError`); nothing is clamped. librealsense refuses an out-of-range
  ``set_option`` too, so a silent clamp would be a twin-only behaviour.
- **Steps are snapped host-side** (``min + round((v - min) / step) * step``) before the write, on both backends: the
  driver has always written on-grid values (``RealSenseCamera._push_sensor_options``), and librealsense refuses an
  off-step value for some options, so the host does the snapping in one place.
- **Read-only options are refused** (:class:`OptionReadOnlyError`), as ``rs.sensor.is_option_read_only`` reports.
- **An option the model lacks is refused** (:class:`OptionNotSupportedError`): a D405 has no ``laser_power``.
- **Coupled options** change together, as the device does (see ``_after_write``).

Every row says where its numbers came from (``source``) and whether they were checked against a camera
(``verified``). Only D435 rows read from the live rack D435 (serial 044322072026, fw 5.15.1, 2026-07-28; bam_ws
intel_rgbd ``records.py``) are verified. The rest come from ROS ``ros2 param dump`` files already on disk (defaults
only) or are copied from the D435 and are marked unverified: ``unverified_rows()`` lists them, and the real half of
the conformance suite (``DRIVER_REALSENSE_REAL=1``) compares the verified rows against the device.

No camera was opened to build this table.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

# Sources, named once.
LIVE_D435 = "live D435 044322072026 fw 5.15.1 (bam_ws intel_rgbd records.py / twin.py, 2026-07-28)"
ROS_D435_DUMP = (
    "ros2 param dump of a D435 (bam_ws src/archive/like_keras_gui/lk/archive/sensors/cameras/rgbd/realsense/"
    "docs/references/configs/d435_config.yaml): default only"
)
ROS_D405_DUMP = (
    "ros2 param dump of a D405 (bam_ws src/archive/like_keras_gui/lk/archive/sensors/cameras/rgbd/realsense/"
    "docs/references/configs/d405_config.yaml): default only, may be a value someone had set"
)
GUESS = "not read from any device: placeholder range"
COPIED_D435 = "copied from the D435 colour/stereo range: not read from a D405"


class OptionError(ValueError):
    """A refused ``conf_get`` / ``conf_set``. Subclasses say why."""


class OptionNotSupportedError(OptionError):
    """The option does not exist on this model (or on the named sensor)."""


class OptionAmbiguousError(OptionError):
    """A bare option name exists on more than one sensor: name it as ``"<sensor>.<option>"``."""


class OptionOutOfRangeError(OptionError):
    """The value lies outside the option's [min, max], or is not finite."""


class OptionReadOnlyError(OptionError):
    """The option can be read but not written (a temperature, for example)."""


@dataclass(frozen=True)
class OptionSpec:
    """One option on one physical sensor of one model."""

    sensor: str  # physical sensor: "color", "depth" (D435) or "stereo" (D405's single module)
    name: str  # librealsense rs.option spelling
    minimum: float
    maximum: float
    step: float
    default: float
    read_only: bool = False
    verified: bool = False
    source: str = GUESS
    note: str = ""

    @property
    def key(self) -> tuple[str, str]:
        return (self.sensor, self.name)


def quantize_checked(name: str, value: float, minimum: float, maximum: float, step: float) -> float:
    """The one write rule both backends use: finite, inside [min, max], snapped to the step.

    WHY refuse rather than clamp: librealsense refuses an out-of-range ``set_option``; a clamp would make the twin
    accept what the device rejects.
    """

    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise OptionOutOfRangeError(f"{name}: {value!r} is not a number") from exc
    if not math.isfinite(number):
        raise OptionOutOfRangeError(f"{name}: {number!r} is not finite")
    if not minimum <= number <= maximum:
        raise OptionOutOfRangeError(f"{name}: {number:g} is outside [{minimum:g}, {maximum:g}]")
    if step > 0.0:
        number = minimum + round((number - minimum) / step) * step
        number = min(max(number, minimum), maximum)
        number = round(number, 9)  # WHY: a 1e-6 step (depth_units) must not leave float dust behind
    return float(number)


def _bool(sensor, name, default, *, verified=False, source=GUESS, note=""):
    return OptionSpec(sensor, name, 0.0, 1.0, 1.0, float(default), verified=verified, source=source, note=note)


# ---- D435 (also D435i / D435f / D435if: same colour sensor and stereo module) -----------------------------------
_D435_ROWS: tuple[OptionSpec, ...] = (
    # colour sensor (RGB, UVC): the ranges and defaults bam_ws intel_rgbd validated on the live camera
    _bool("color", "enable_auto_exposure", 1, verified=True, source=LIVE_D435),
    OptionSpec("color", "exposure", 1.0, 10000.0, 1.0, 166.0, verified=True, source=LIVE_D435,
               note="~100 us device units; a hardware reset reverts it to 166 (measured)"),
    OptionSpec("color", "gain", 0.0, 128.0, 1.0, 64.0, verified=True, source=LIVE_D435),
    _bool("color", "enable_auto_white_balance", 1, verified=True, source=LIVE_D435),
    OptionSpec("color", "white_balance", 2800.0, 6500.0, 10.0, 4600.0, verified=True, source=LIVE_D435,
               note="step 10 K"),
    OptionSpec("color", "brightness", -64.0, 64.0, 1.0, 0.0, verified=True, source=LIVE_D435),
    OptionSpec("color", "contrast", 0.0, 100.0, 1.0, 50.0, verified=True, source=LIVE_D435),
    OptionSpec("color", "gamma", 100.0, 500.0, 1.0, 300.0, verified=True, source=LIVE_D435),
    OptionSpec("color", "saturation", 0.0, 100.0, 1.0, 64.0, verified=True, source=LIVE_D435),
    OptionSpec("color", "sharpness", 0.0, 100.0, 1.0, 50.0, verified=True, source=LIVE_D435),
    OptionSpec("color", "hue", -180.0, 180.0, 1.0, 0.0, verified=True, source=LIVE_D435),
    _bool("color", "backlight_compensation", 0, source=ROS_D435_DUMP),
    OptionSpec("color", "power_line_frequency", 0.0, 3.0, 1.0, 3.0, source=ROS_D435_DUMP,
               note="0 off, 1 50 Hz, 2 60 Hz, 3 auto (librealsense enum); range not read"),
    _bool("color", "auto_exposure_priority", 0, source=ROS_D435_DUMP),
    _bool("color", "global_time_enabled", 1, source=ROS_D435_DUMP),
    OptionSpec("color", "frames_queue_size", 0.0, 32.0, 1.0, 16.0, source=ROS_D435_DUMP),
    # stereo module (depth)
    _bool("depth", "enable_auto_exposure", 1, verified=True, source=LIVE_D435),
    OptionSpec("depth", "exposure", 1.0, 165000.0, 1.0, 8500.0, verified=True, source=LIVE_D435, note="us"),
    OptionSpec("depth", "gain", 16.0, 248.0, 1.0, 16.0, verified=True, source=LIVE_D435),
    OptionSpec("depth", "laser_power", 0.0, 360.0, 30.0, 150.0, verified=True, source=LIVE_D435,
               note="step 30; writing it re-enables the emitter (measured fw 5.15.1)"),
    OptionSpec("depth", "emitter_enabled", 0.0, 2.0, 1.0, 1.0, source=ROS_D435_DUMP,
               note="0/1 measured as off/on; the upper bound 2 (laser auto) is not read from the device"),
    OptionSpec("depth", "visual_preset", 0.0, 5.0, 1.0, 0.0, source=ROS_D435_DUMP),
    OptionSpec("depth", "depth_units", 0.000001, 0.01, 0.000001, 0.001, source=LIVE_D435,
               note="default 0.001 m measured (depth scale); range not read"),
    _bool("depth", "error_polling_enabled", 1, source=ROS_D435_DUMP),
    _bool("depth", "global_time_enabled", 1, source=ROS_D435_DUMP),
    _bool("depth", "output_trigger_enabled", 0, source=ROS_D435_DUMP),
    _bool("depth", "hdr_enabled", 0, source=ROS_D435_DUMP),
    _bool("depth", "emitter_on_off", 0, source=ROS_D435_DUMP),
    _bool("depth", "emitter_always_on", 0, source=ROS_D435_DUMP),
    OptionSpec("depth", "inter_cam_sync_mode", 0.0, 260.0, 1.0, 0.0, source=ROS_D435_DUMP),
    OptionSpec("depth", "auto_exposure_limit", 1.0, 165000.0, 1.0, 165000.0, source=ROS_D435_DUMP),
    OptionSpec("depth", "auto_gain_limit", 16.0, 248.0, 1.0, 248.0, source=ROS_D435_DUMP),
    OptionSpec("depth", "frames_queue_size", 0.0, 32.0, 1.0, 16.0, source=ROS_D435_DUMP),
    OptionSpec("depth", "asic_temperature", -40.0, 125.0, 0.0, 35.0, read_only=True,
               note="read-only; the twin reports a constant"),
    OptionSpec("depth", "projector_temperature", -40.0, 125.0, 0.0, 33.0, read_only=True,
               note="read-only; the twin reports a constant"),
)

# ---- D405: one stereo module carries colour and depth, no projector -----------------------------------------------
_D405_ROWS: tuple[OptionSpec, ...] = (
    _bool("stereo", "enable_auto_exposure", 1, source=ROS_D405_DUMP),
    OptionSpec("stereo", "exposure", 1.0, 165000.0, 1.0, 1200.0, source=ROS_D405_DUMP,
               note="us; one exposure for colour AND depth (the same OV9782 imagers); range copied from D435 depth"),
    OptionSpec("stereo", "gain", 16.0, 248.0, 1.0, 16.0, source=ROS_D405_DUMP),
    _bool("stereo", "enable_auto_white_balance", 1, source=ROS_D405_DUMP),
    OptionSpec("stereo", "white_balance", 2800.0, 6500.0, 10.0, 4600.0, source=COPIED_D435),
    OptionSpec("stereo", "brightness", -64.0, 64.0, 1.0, 0.0, source=COPIED_D435),
    OptionSpec("stereo", "contrast", 0.0, 100.0, 1.0, 50.0, source=COPIED_D435),
    OptionSpec("stereo", "gamma", 100.0, 500.0, 1.0, 300.0, source=COPIED_D435),
    OptionSpec("stereo", "saturation", 0.0, 100.0, 1.0, 64.0, source=COPIED_D435),
    OptionSpec("stereo", "sharpness", 0.0, 100.0, 1.0, 50.0, source=COPIED_D435),
    OptionSpec("stereo", "hue", -180.0, 180.0, 1.0, 0.0, source=COPIED_D435),
    _bool("stereo", "backlight_compensation", 0, source=ROS_D405_DUMP),
    OptionSpec("stereo", "power_line_frequency", 0.0, 3.0, 1.0, 3.0, source=ROS_D405_DUMP),
    OptionSpec("stereo", "visual_preset", 0.0, 5.0, 1.0, 0.0, source=ROS_D405_DUMP),
    OptionSpec("stereo", "depth_units", 0.000001, 0.01, 0.000001, 0.0001, source=GUESS,
               note="librealsense documents 0.0001 m as the D405 default depth unit; not read from a D405"),
    _bool("stereo", "error_polling_enabled", 1, source=ROS_D405_DUMP),
    _bool("stereo", "global_time_enabled", 1, source=ROS_D405_DUMP),
    _bool("stereo", "output_trigger_enabled", 0, source=ROS_D405_DUMP),
    _bool("stereo", "hdr_enabled", 0, source=ROS_D405_DUMP),
    OptionSpec("stereo", "auto_exposure_limit", 1.0, 165000.0, 1.0, 165000.0, source=ROS_D405_DUMP),
    OptionSpec("stereo", "auto_gain_limit", 16.0, 248.0, 1.0, 248.0, source=ROS_D405_DUMP),
    OptionSpec("stereo", "frames_queue_size", 0.0, 32.0, 1.0, 16.0, source=ROS_D405_DUMP),
    OptionSpec("stereo", "asic_temperature", -40.0, 125.0, 0.0, 35.0, read_only=True,
               note="read-only; the twin reports a constant"),
)


@dataclass(frozen=True)
class ModelOptions:
    """A model's option table: logical sensors ("color", "depth") mapped onto its physical sensors, and the rows."""

    model: str
    sensors: dict[str, str]  # logical -> physical
    rows: tuple[OptionSpec, ...]

    def spec(self, physical: str, name: str) -> OptionSpec | None:
        for row in self.rows:
            if row.key == (physical, name):
                return row
        return None

    def resolve(self, option: str) -> OptionSpec:
        """``"color.exposure"`` / ``"stereo.gain"`` / a bare unique ``"laser_power"`` -> its row."""

        if "." in option:
            sensor, name = option.split(".", 1)
            physical = self.sensors.get(sensor, sensor)
            if physical not in set(self.sensors.values()):
                raise OptionNotSupportedError(
                    f"{self.model} has no sensor {sensor!r}; sensors: {sorted(self.sensors)}"
                )
            row = self.spec(physical, name)
            if row is None:
                raise OptionNotSupportedError(f"{self.model} {sensor} sensor has no option {name!r}")
            return row
        matches = [row for row in self.rows if row.name == option]
        if not matches:
            raise OptionNotSupportedError(f"{self.model} has no option {option!r}")
        if len(matches) > 1:
            choices = sorted(f"{row.sensor}.{row.name}" for row in matches)
            raise OptionAmbiguousError(f"{option!r} is on more than one {self.model} sensor: name one of {choices}")
        return matches[0]


# WHY aliases and not separate tables: the D435i/f/if carry the D435's colour sensor and stereo module (the i adds
# an IMU, the f an IR-pass filter); their option ranges were not read separately, so they share the D435 rows and the
# alias itself is unverified.
MODEL_ALIASES = {"D435": "D435", "D435I": "D435", "D435F": "D435", "D435IF": "D435", "D405": "D405"}
MODELS: dict[str, ModelOptions] = {
    "D435": ModelOptions("D435", {"color": "color", "depth": "depth"}, _D435_ROWS),
    "D405": ModelOptions("D405", {"color": "stereo", "depth": "stereo", "stereo": "stereo"}, _D405_ROWS),
}
TWIN_MODELS = tuple(sorted(MODEL_ALIASES))


def canonical_model(name: str) -> str:
    """``"Intel RealSense D435I"`` / ``"d435i"`` / ``"D435"`` -> ``"D435I"`` (the product word, upper case)."""

    word = str(name).strip().upper().split()[-1] if str(name).strip() else ""
    return word


def model_options(model: str) -> ModelOptions:
    word = canonical_model(model)
    table = MODEL_ALIASES.get(word)
    if table is None:
        raise ValueError(f"the twin models {list(TWIN_MODELS)}; not {model!r}")
    return MODELS[table]


def unverified_rows(models: Iterable[str] = ("D435", "D405")) -> list[OptionSpec]:
    return [row for model in models for row in MODELS[model].rows if not row.verified]


OptionValues = dict[tuple[str, str], float]
"""What the device holds: ``(physical sensor, option name) -> value``. A plain dict; the pure functions below never
mutate the one they are handed."""


def default_values(model: str) -> OptionValues:
    """Every option at its default: what a hardware reset leaves (measured on the D435)."""

    return {row.key: row.default for row in model_options(model).rows}


def write_option(model: str, values: OptionValues, option: str, value: float) -> tuple[OptionValues, float]:
    """The device's write rule as a pure function: ``(values after the write, the value now held)``.

    Validate, snap, write, then apply the couplings (``couple``). Raises an :class:`OptionError` subclass and leaves
    ``values`` untouched on a refusal.
    """

    table = model_options(model)
    row = table.resolve(option)
    if row.read_only:
        raise OptionReadOnlyError(f"{canonical_model(model)} {row.sensor}.{row.name} is read-only")
    snapped = quantize_checked(f"{row.sensor}.{row.name}", value, row.minimum, row.maximum, row.step)
    after = dict(values)
    before = after[row.key]
    after[row.key] = snapped
    after = couple(table, row, before, snapped, after)
    return after, after[row.key]


def couple(table: ModelOptions, row: OptionSpec, before: float, after: float, values: OptionValues) -> OptionValues:
    """Options that change together on the device; returns a new dict.

    - D435 ``laser_power`` write -> ``emitter_enabled`` = 1 (measured, fw 5.15.1: "writing laser power
      re-enables the emitter"; that is why the driver writes ``emitter_enabled`` last).
    - D435 colour ``enable_auto_exposure`` = 0 written while already 0 -> colour ``exposure`` back to its 166
      default (measured 2026-11-10, fw 5.15.1 at 1920x1080@15; only the redundant write was observed, so only
      that is modelled; it is why the driver never re-writes a value the device holds).
    """

    values = dict(values)
    if table.model == "D435":
        if row.key == ("depth", "laser_power"):
            values[("depth", "emitter_enabled")] = 1.0
        if row.key == ("color", "enable_auto_exposure") and before == 0.0 and after == 0.0:
            values[("color", "exposure")] = table.spec("color", "exposure").default
    return values


class OptionTable:
    """A mutable shell over :func:`write_option`: one model's live option values.

    Kept for callers of the pass-1 API; the firmware twin itself carries its values in
    :class:`~driver_realsense.firmware_twin.FirmwareState` and calls the pure functions.
    """

    def __init__(self, model: str = "D435") -> None:
        self.options = model_options(model)
        self.model = canonical_model(model)
        self.values: OptionValues = {}
        self.reset()

    def reset(self) -> None:
        """Every option back to its default: what a hardware reset does (measured on the D435)."""

        self.values = default_values(self.model)

    def resolve(self, option: str) -> OptionSpec:
        return self.options.resolve(option)

    def get(self, option: str) -> float:
        return self.values[self.resolve(option).key]

    def set(self, option: str, value: float) -> float:
        """Validate, snap and write; apply the couplings; return the value now held."""

        self.values, held = write_option(self.model, self.values, option, value)
        return held
