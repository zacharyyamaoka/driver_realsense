"""The digital twin: a D435-shaped sensor over any rendered scene.

Behavioral contract shared with :class:`driver_realsense.real.RealSenseCamera`:

- ``start(config)`` pushes the *entire* configuration (device options never
  survive a hardware reset, so partial pushes are a trap)
- ``capture()`` blocks until the next frame is due, so measured frame rate
  matches the configured rate on both backends; brightness keeps scaling
  linearly with manual exposure even past the frame interval (measured on
  the real camera: aligned framesets hold the configured rate while the
  color sensor integrates longer and clips)
- ``capture_snapshot(snapshot)`` is the unpaced exposure on someone else's clock: the frame
  shows the :class:`~driver_realsense.records.WorldSnapshot` it is handed and is stamped with its time;
  it never sleeps and never steps physics (twin only: a real D435 has no such call)
- ``read_back()`` reports the device's *actual* current option values in
  config shape; live auto-exposure values ride on each frame's
  ``actual_exposure``/``actual_gain``
- ``hardware_reset()`` drops the stream and reverts every option to its
  default; the sensor needs ``start()`` again afterwards
- ``conf_get(option)`` / ``conf_set(option, value)`` read and write one sensor option
  through the model's option table (:mod:`driver_realsense.options`): out of range
  raises, steps snap, read-only and missing options are refused, coupled options move
  together.  ``start()`` and ``apply()`` push the config through the same table, in the
  real backend's order and with its skip-what-the-device-already-holds rule, so
  ``conf_get`` after ``start(config)`` reads what the real camera would hold.
"""

from __future__ import annotations

import time
from dataclasses import replace
from typing import Protocol

import numpy as np

from . import isp
from .options import OptionSpec, OptionTable, canonical_model, model_options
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


class SceneSource(Protocol):
    """What the twin needs from a world: ideal aligned RGBD on demand.

    A scene that also has ``render_snapshot(WorldSnapshot) -> (rgb, depth)`` supports
    :meth:`RealSenseDigitalTwin.capture_snapshot`; the base contract does not require it.
    """

    def prepare(self, width: int, height: int) -> None: ...

    def render(self, sim_time_s: float) -> tuple[np.ndarray, np.ndarray]: ...

    def intrinsics(self, width: int, height: int) -> Intrinsics: ...

    def reset(self) -> None: ...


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


class RealSenseDigitalTwin:
    """A D435 twin over a :class:`SceneSource`; defaults to the MuJoCo cell."""

    def __init__(
        self,
        scene: SceneSource | None = None,
        *,
        serial: str = "TWIN-044322072026",
        seed: int = 0,
        model: str = "D435",
    ):
        if scene is None:
            from .mujoco_scene import MuJoCoRgbdScene

            scene = MuJoCoRgbdScene()
        self.scene = scene
        self.serial = serial
        # WHY a model word: the option table (ranges, which options exist, couplings) differs per
        # model; the image model (isp.py) is the D435's for every model (see README "Models covered").
        self.model = canonical_model(model)
        self._options = OptionTable(self.model)
        self._rng = np.random.default_rng(seed)
        self._config: RgbdConfig | None = None
        self._started = False
        self._frame_number = 0
        self._sim_time_s = 0.0
        self._next_due_s: float | None = None
        self._auto_exposure_value = ColorConfig().exposure
        self._auto_white_balance_k = ColorConfig().white_balance_k

    # -- lifecycle ---------------------------------------------------------

    def start(self, config: RgbdConfig | None = None) -> None:
        config = quantize_config(config if config is not None else RgbdConfig())
        self.scene.prepare(config.color.width, config.color.height)
        self._push_options(config)
        self._config = config
        self._started = True
        self._frame_number = 0
        self._sim_time_s = 0.0
        self._next_due_s = None
        self._auto_exposure_value = (
            self._auto_exposure_value if config.color.auto_exposure else config.color.exposure
        )

    def stop(self) -> None:
        self._started = False

    def hardware_reset(self) -> None:
        """Power-cycle equivalent: stream dies, every option reverts."""

        self._started = False
        self._config = None
        self._options.reset()
        self.scene.reset()
        self._sim_time_s = 0.0
        self._frame_number = 0
        self._auto_exposure_value = ColorConfig().exposure
        self._auto_white_balance_k = ColorConfig().white_balance_k
        time.sleep(TWIN_HARDWARE_RESET_S)

    # -- streaming ---------------------------------------------------------

    def capture(self, timeout_s: float = 5.0) -> RgbdFrame:
        config = self._require_started()
        color = config.color

        # Aligned framesets keep arriving at the configured rate even under
        # a manual color exposure longer than the frame interval (measured:
        # the depth stream drives frameset delivery while the color sensor
        # internally slows and keeps integrating brighter).
        interval_s = 1.0 / color.fps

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

        WHY this exists beside ``capture()``: ``capture()`` sleeps to hold its own frame rate and
        advances its own simulated clock, so its timestamps follow the twin's cadence and (with a
        scene that steps physics) its exposures move the world.  A camera on a shared clock is
        scheduled by the caller, who owns the physics and the time base; this renders the world
        at the time it is told and touches neither.  The ISP (AE/AWB state, noise) runs as in
        ``capture()``.
        """

        config = self._require_started()
        render_snapshot = getattr(self.scene, "render_snapshot", None)
        if render_snapshot is None:
            raise TypeError(
                f"{type(self.scene).__name__} cannot draw a WorldSnapshot "
                "(it has no render_snapshot)"
            )
        rgb_ideal, depth_ideal = render_snapshot(snapshot)
        return self._develop(config, rgb_ideal, depth_ideal, timestamp_s=snapshot.time_s)

    def _develop(
        self,
        config: RgbdConfig,
        rgb_ideal: np.ndarray,
        depth_ideal: np.ndarray,
        *,
        timestamp_s: float,
    ) -> RgbdFrame:
        """Ideal scene pixels through the modeled ISP: the one place a frame is made."""

        color = config.color
        scene_linear = isp.decode_srgb(rgb_ideal)

        exposure, white_balance_k = self._run_auto_algorithms(scene_linear, color)
        rgb = isp.color_pipeline(
            scene_linear,
            color,
            exposure=exposure,
            white_balance_k=white_balance_k,
            rng=self._rng,
        )
        fx = self.scene.intrinsics(color.width, color.height).fx
        depth_m = isp.depth_pipeline(depth_ideal, config.depth, fx, rng=self._rng)

        self._frame_number += 1
        return RgbdFrame(
            rgb=rgb,
            depth_m=depth_m,
            timestamp_s=timestamp_s,
            frame_number=self._frame_number,
            actual_exposure=exposure,
            actual_gain=color.gain,
        )

    def _run_auto_algorithms(
        self, scene_linear: np.ndarray, color: ColorConfig
    ) -> tuple[float, float]:
        """Advance AE/AWB state and return the values applied to this frame."""

        if color.auto_exposure:
            exposure = self._auto_exposure_value
            gain_factor = color.gain / isp.COLOR_REFERENCE_GAIN
            measured = isp.mean_linear_luma(scene_linear) * (
                exposure / isp.COLOR_REFERENCE_EXPOSURE
            ) * gain_factor
            self._auto_exposure_value = isp.auto_exposure_step(exposure, measured, color.fps)
        else:
            exposure = color.exposure

        if color.auto_white_balance:
            estimate = isp.estimate_white_balance_k(scene_linear)
            self._auto_white_balance_k += 0.35 * (estimate - self._auto_white_balance_k)
            white_balance_k = float(np.clip(self._auto_white_balance_k, 2800.0, 6500.0))
        else:
            white_balance_k = color.white_balance_k
        return exposure, white_balance_k

    # -- introspection -----------------------------------------------------

    def read_back(self) -> RgbdConfig:
        """Actual current option values, in the same shape as the request."""

        config = self._require_started()
        color = config.color
        if color.auto_exposure:
            color = replace(color, exposure=round(self._auto_exposure_value))
        if color.auto_white_balance:
            color = replace(
                color,
                white_balance_k=_quantize(
                    self._auto_white_balance_k, WHITE_BALANCE_STEP_K, 2800.0
                ),
            )
        return RgbdConfig(color=color, depth=config.depth)

    def apply(self, config: RgbdConfig) -> None:
        """Change options live; a stream-shape change restarts the stream."""

        current = self._require_started()
        config = quantize_config(config)
        if (
            config.color.stream_shape != current.color.stream_shape
            or config.depth.stream_shape != current.depth.stream_shape
        ):
            self.start(config)
            return
        self._push_options(config)
        if not config.color.auto_exposure:
            self._auto_exposure_value = config.color.exposure
        self._config = config
        self._next_due_s = None

    # -- options -----------------------------------------------------------

    def _push_options(self, config: RgbdConfig) -> None:
        """The real backend's push, onto the option table: same order, same skips.

        WHY mirror ``RealSenseCamera._push_sensor_options`` rule for rule: what ``conf_get``
        reads after ``start(config)`` must be what the camera holds after the same call —
        manual values are not written under an active auto, an option the model lacks is
        skipped, and a value the device already holds is not written again.
        """

        from .real import RealSenseCamera

        for logical, section, mapping in (
            ("color", config.color, RealSenseCamera._COLOR_OPTIONS),
            ("depth", config.depth, RealSenseCamera._DEPTH_OPTIONS),
        ):
            auto_exposure = section.auto_exposure
            auto_white_balance = getattr(section, "auto_white_balance", False)
            for field_name, option_name in mapping:
                spec = self._spec_or_none(f"{logical}.{option_name}")
                if spec is None:
                    continue
                if field_name in ("exposure", "exposure_us", "gain") and auto_exposure:
                    continue
                if field_name == "white_balance_k" and auto_white_balance:
                    continue
                value = float(getattr(section, field_name))
                value = min(max(value, spec.minimum), spec.maximum)
                if abs(self._options.values[spec.key] - value) <= 1e-6:
                    continue
                self._options.set(f"{spec.sensor}.{spec.name}", value)

    def _spec_or_none(self, option: str) -> OptionSpec | None:
        try:
            return self._options.resolve(option)
        except ValueError:
            return None

    def conf_options(self) -> dict[str, OptionSpec]:
        """Every option this model has, by ``"<sensor>.<name>"``."""

        return {f"{row.sensor}.{row.name}": row for row in model_options(self.model).rows}

    def conf_get(self, option: str) -> float:
        """The value the device holds for ``option`` (``"color.gain"``, or a bare unique name)."""

        self._require_started()
        return self._options.get(option)

    def conf_set(self, option: str, value: float) -> float:
        """Write one option as the device would; returns the value now held.

        Raises :class:`~driver_realsense.options.OptionError` subclasses: out of range,
        read-only, not on this model, or an ambiguous bare name.  A written option that a
        config field mirrors (``color.gain`` -> ``ColorConfig.gain``) updates the twin's
        config too, so the image and ``read_back()`` follow the write.
        """

        config = self._require_started()
        held = self._options.set(option, value)
        self._config = self._config_from_options(config)
        if not self._config.color.auto_exposure:
            self._auto_exposure_value = self._config.color.exposure
        return held

    def _config_from_options(self, config: RgbdConfig) -> RgbdConfig:
        """Fold the option table back into the config fields that mirror options.

        A field whose value would fail its own validation (a D405's shared µs exposure
        written into the D435-unit colour exposure, for example) keeps its old value.
        """

        from .real import RealSenseCamera

        for logical, mapping in (
            ("color", RealSenseCamera._COLOR_OPTIONS),
            ("depth", RealSenseCamera._DEPTH_OPTIONS),
        ):
            for field_name, option_name in mapping:
                spec = self._spec_or_none(f"{logical}.{option_name}")
                if spec is None:
                    continue
                raw = self._options.values[spec.key]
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

    @property
    def description(self) -> CameraDescription:
        config = self._config if self._config is not None else RgbdConfig()
        return CameraDescription(
            kind=f"digital-twin-{self.model.lower()}",
            serial=self.serial,
            firmware="isp-model-0.1",
            usb_type=None,
            color_intrinsics=self.scene.intrinsics(config.color.width, config.color.height),
        )

    def _require_started(self) -> RgbdConfig:
        if not self._started or self._config is None:
            raise SensorNotStartedError("sensor is not streaming; call start(config)")
        return self._config
