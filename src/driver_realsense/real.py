"""Real D435 backend over the optional ``pyrealsense2`` package.

Same contract as :class:`driver_realsense.twin.RealSenseDigitalTwin` — see that
module's docstring.  Two hardware truths shape this implementation, both
observed on the live device:

- options revert to firmware defaults on ``hardware_reset()`` (measured:
  exposure 250 -> 166, auto-exposure re-enabled), so ``start()`` always
  pushes the complete configuration
- under auto exposure the *option* value can lag; the live value is the
  per-frame ``actual_exposure`` metadata
"""

from __future__ import annotations

import importlib
import time
from typing import Any

import numpy as np

from .firmware_twin import COLOR_OPTIONS, DEPTH_OPTIONS
from .options import (
    OptionAmbiguousError,
    OptionError,
    OptionNotSupportedError,
    OptionReadOnlyError,
    OptionSpec,
    canonical_model,
    quantize_checked,
)
from .records import (
    CameraDescription,
    CaptureTimeoutError,
    ColorConfig,
    DepthConfig,
    Intrinsics,
    RgbdConfig,
    RgbdFrame,
    SensorNotStartedError,
)

HARDWARE_RESET_TIMEOUT_S = 15.0


class RealSenseDependencyError(ImportError):
    """Raised when the optional ``pyrealsense2`` package is unavailable."""


def _load_pyrealsense2() -> Any:
    try:
        return importlib.import_module("pyrealsense2")
    except ImportError as exc:
        raise RealSenseDependencyError(
            "The real backend needs the optional `pyrealsense2` package; "
            "install `driver-realsense[real]`."
        ) from exc


def find_device_serials() -> tuple[str, ...]:
    """Serials of connected D400-series devices; empty when none/no SDK."""

    try:
        rs = _load_pyrealsense2()
    except RealSenseDependencyError:
        return ()
    serials = []
    for device in rs.context().query_devices():
        if device.supports(rs.camera_info.serial_number):
            serials.append(device.get_info(rs.camera_info.serial_number))
    return tuple(serials)


class _SensorOptions:
    """``conf_get`` / ``conf_set`` / ``conf_options`` over a device's sensors, for the streaming camera and the idle one.

    The host class sets ``_rs``, ``_device``, ``_color_sensor``, ``_depth_sensor``, ``serial``, ``model`` and
    ``_require_sensors()`` (the streaming camera: raise unless started; :class:`driver_realsense.device.RealSenseDevice`:
    nothing, its sensors are open without a stream).
    """

    _rs: Any
    _device: Any | None
    _color_sensor: Any | None
    _depth_sensor: Any | None
    serial: str
    model: str | None

    def _require_sensors(self) -> None:
        raise NotImplementedError

    def _camera_info(self, name: str) -> str | None:
        rs = self._rs
        key = getattr(rs.camera_info, name)
        if self._device is not None and self._device.supports(key):
            return self._device.get_info(key)
        return None

    def _sensors(self) -> dict[str, Any]:
        self._require_sensors()
        sensors = {"color": self._color_sensor, "depth": self._depth_sensor}
        if self._color_sensor is self._depth_sensor:
            sensors["stereo"] = self._depth_sensor
        return sensors

    def _resolve(self, option: str) -> tuple[str, Any, Any]:
        """``"color.exposure"`` or a bare unique name -> (qualified name, sensor, rs.option).

        Same refusals as the twin's table: unknown sensor or option -> OptionNotSupportedError,
        a bare name on two different sensors -> OptionAmbiguousError.
        """

        sensors = self._sensors()
        if "." in option:
            sensor_name, name = option.split(".", 1)
            sensor = sensors.get(sensor_name)
            if sensor is None:
                raise OptionNotSupportedError(f"no sensor {sensor_name!r}; sensors: {sorted(sensors)}")
            candidates = [(sensor_name, sensor)]
        else:
            name = option
            seen: list[tuple[str, Any]] = []
            for sensor_name, sensor in sensors.items():
                if all(sensor is not other for _, other in seen):
                    seen.append((sensor_name, sensor))
            candidates = seen
        rs_option = getattr(self._rs.option, name, None)
        if rs_option is None:
            raise OptionNotSupportedError(f"librealsense has no option {name!r}")
        having = [(sensor_name, sensor) for sensor_name, sensor in candidates if sensor.supports(rs_option)]
        if not having:
            raise OptionNotSupportedError(f"{self.model or 'this camera'} has no option {option!r}")
        if len(having) > 1:
            choices = sorted(f"{sensor_name}.{name}" for sensor_name, _ in having)
            raise OptionAmbiguousError(f"{option!r} is on more than one sensor: name one of {choices}")
        sensor_name, sensor = having[0]
        return f"{sensor_name}.{name}", sensor, rs_option

    def conf_get(self, option: str) -> float:
        """The value the device holds for ``option`` (``"color.gain"``, or a bare unique name)."""

        _qualified, sensor, rs_option = self._resolve(option)
        return float(sensor.get_option(rs_option))

    def conf_set(self, option: str, value: float) -> float:
        """Write one option; returns the value the device now holds.

        The device's own range decides (``get_option_range``): out of range raises
        OptionOutOfRangeError, the value snaps to the device step, a read-only option raises
        OptionReadOnlyError — the same rule (``options.quantize_checked``) the twin applies to its
        table.  A librealsense refusal of the write itself comes back as OptionError.
        """

        qualified, sensor, rs_option = self._resolve(option)
        if sensor.is_option_read_only(rs_option):
            raise OptionReadOnlyError(f"{qualified} is read-only")
        rng = sensor.get_option_range(rs_option)
        snapped = quantize_checked(qualified, value, float(rng.min), float(rng.max), float(rng.step))
        try:
            sensor.set_option(rs_option, snapped)
        except RuntimeError as exc:
            raise OptionError(f"{qualified}: the device refused {snapped:g}: {exc}") from exc
        return float(sensor.get_option(rs_option))

    def conf_options(self) -> dict[str, OptionSpec]:
        """Every option the connected device reports, with the device's own range and default."""

        rows: dict[str, OptionSpec] = {}
        seen: list[Any] = []
        for sensor_name, sensor in self._sensors().items():
            if any(sensor is other for other in seen):
                continue
            seen.append(sensor)
            physical = "stereo" if sensor_name == "stereo" or (
                sensor is self._color_sensor and sensor is self._depth_sensor) else sensor_name
            for rs_option in sensor.get_supported_options():
                rng = sensor.get_option_range(rs_option)
                rows[f"{physical}.{rs_option.name}"] = OptionSpec(
                    physical,
                    rs_option.name,
                    float(rng.min),
                    float(rng.max),
                    float(rng.step),
                    float(rng.default),
                    read_only=bool(sensor.is_option_read_only(rs_option)),
                    verified=True,
                    source=f"device {self.serial} ({self._camera_info('firmware_version')})",
                )
        return rows



class RealSenseCamera(_SensorOptions):
    """A physical D435 behind the shared RGBD sensor contract."""

    # (config field, rs option name) pairs pushed to each sensor, in order: auto toggles first, and laser_power
    # BEFORE emitter_enabled (writing laser power re-enables the emitter, measured fw 5.15.1). WHY defined in
    # firmware_twin.py: the twin pushes in exactly this order and must import without pyrealsense2.
    _COLOR_OPTIONS = COLOR_OPTIONS
    _DEPTH_OPTIONS = DEPTH_OPTIONS

    def __init__(self, serial: str | None = None, *, model: str | None = None):
        self._rs = _load_pyrealsense2()
        self.serial = serial if serial is not None else self._first_serial()
        # WHY optional: the device names its own model (camera_info.name); a caller that names one
        # gets a refusal at start() when the connected camera is a different model.
        self.expected_model = canonical_model(model) if model else None
        self.model: str | None = self.expected_model
        self._pipeline: Any | None = None
        self._align: Any | None = None
        self._device: Any | None = None
        self._color_sensor: Any | None = None
        self._depth_sensor: Any | None = None
        self._config: RgbdConfig | None = None
        self._depth_scale_m = 0.001
        self._description = CameraDescription(kind="realsense-d435", serial=self.serial)

    def _first_serial(self) -> str:
        serials = find_device_serials()
        if not serials:
            raise RuntimeError("no RealSense device connected")
        return serials[0]

    # -- lifecycle ---------------------------------------------------------

    def start(self, config: RgbdConfig | None = None) -> None:
        rs = self._rs
        config = config if config is not None else RgbdConfig()
        self.stop()

        stream_config = rs.config()
        stream_config.enable_device(self.serial)
        stream_config.enable_stream(
            rs.stream.color,
            config.color.width,
            config.color.height,
            rs.format.rgb8,
            config.color.fps,
        )
        if config.depth.enabled:  # WHY optional (docs/peps/0005): depth off = a pipeline without the depth stream
            stream_config.enable_stream(
                rs.stream.depth,
                config.depth.width,
                config.depth.height,
                rs.format.z16,
                config.depth.fps,
            )
        pipeline = rs.pipeline(rs.context())
        profile = pipeline.start(stream_config)

        self._pipeline = pipeline
        self._align = rs.align(rs.stream.color) if config.depth.enabled else None
        self._device = profile.get_device()
        name = self._camera_info("name")
        self.model = canonical_model(name) if name else self.expected_model
        if self.expected_model and self.model and self.model != self.expected_model:
            pipeline.stop()
            self._pipeline = None
            raise RuntimeError(
                f"RealSense {self.serial} is a {self.model}, not the {self.expected_model} asked for"
            )
        self._depth_sensor = self._device.first_depth_sensor()
        try:
            self._color_sensor = self._device.first_color_sensor()
        except RuntimeError:
            # WHY (unverified on hardware): a D405 streams colour from its one stereo module, so
            # there may be no separate colour sensor; the colour options then live on that module.
            self._color_sensor = self._depth_sensor
        self._depth_scale_m = float(self._depth_sensor.get_depth_scale())
        self._config = config
        self._push_options(config)

        color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
        native = color_profile.get_intrinsics()
        self._description = CameraDescription(
            kind=f"realsense-{(self.model or 'd435').lower()}",
            serial=self.serial,
            firmware=self._camera_info("firmware_version"),
            usb_type=self._camera_info("usb_type_descriptor"),
            depth_scale_m=self._depth_scale_m,
            color_intrinsics=Intrinsics.from_realsense(native),
        )

    def stop(self) -> None:
        if self._pipeline is not None:
            try:
                self._pipeline.stop()
            except RuntimeError:
                pass  # already stopped or device disappeared
        self._pipeline = None
        self._align = None

    def hardware_reset(self) -> None:
        """Full device power cycle; blocks until the camera re-enumerates."""

        rs = self._rs
        device = self._device
        if device is None:
            for candidate in rs.context().query_devices():
                if candidate.get_info(rs.camera_info.serial_number) == self.serial:
                    device = candidate
                    break
        if device is None:
            raise RuntimeError(f"RealSense {self.serial} is not connected")

        device.hardware_reset()
        self.stop()
        self._device = None
        self._color_sensor = None
        self._depth_sensor = None
        self._config = None

        deadline = time.monotonic() + HARDWARE_RESET_TIMEOUT_S
        while time.monotonic() < deadline:
            time.sleep(0.5)
            if self.serial in find_device_serials():
                return
        raise RuntimeError(
            f"RealSense {self.serial} did not re-enumerate within "
            f"{HARDWARE_RESET_TIMEOUT_S:.0f}s of hardware_reset()"
        )

    # -- streaming ---------------------------------------------------------

    def capture(self, timeout_s: float = 5.0) -> RgbdFrame:
        pipeline, config = self._require_started()
        try:
            frames = pipeline.wait_for_frames(int(timeout_s * 1000.0))
        except RuntimeError as exc:
            raise CaptureTimeoutError(
                f"no frame pair within {timeout_s:.1f}s from {self.serial}"
            ) from exc
        if not config.depth.enabled:  # colour alone: nothing to align
            color = frames.get_color_frame()
            if not color:
                raise CaptureTimeoutError("frame set is missing color")
            rgb, depth_m = np.asanyarray(color.get_data()).copy(), None
        else:
            aligned = self._align.process(frames)
            color = aligned.get_color_frame()
            depth = aligned.get_depth_frame()
            if not color or not depth:
                raise CaptureTimeoutError("frame set is missing color or depth")

            rgb = np.asanyarray(color.get_data()).copy()
            depth_raw = np.asanyarray(depth.get_data())
            depth_m = (depth_raw.astype(np.float32) * self._depth_scale_m).astype(np.float32)

        return RgbdFrame(
            rgb=rgb,
            depth_m=depth_m,
            timestamp_s=color.get_timestamp() / 1000.0,
            frame_number=int(color.get_frame_number()),
            actual_exposure=self._metadata(color, "actual_exposure"),
            actual_gain=self._metadata(color, "gain_level"),
        )

    def _metadata(self, frame: Any, name: str) -> float | None:
        key = getattr(self._rs.frame_metadata_value, name)
        if frame.supports_frame_metadata(key):
            return float(frame.get_frame_metadata(key))
        return None

    # -- options -----------------------------------------------------------

    def _push_options(self, config: RgbdConfig) -> None:
        self._push_sensor_options(self._color_sensor, config.color, self._COLOR_OPTIONS)
        self._push_sensor_options(self._depth_sensor, config.depth, self._DEPTH_OPTIONS)

    def _push_sensor_options(
        self, sensor: Any, section: ColorConfig | DepthConfig, mapping: tuple
    ) -> None:
        rs = self._rs
        auto_exposure = section.auto_exposure
        auto_white_balance = getattr(section, "auto_white_balance", False)
        for field_name, option_name in mapping:
            option = getattr(rs.option, option_name)
            if not sensor.supports(option):
                continue
            # Under an active auto algorithm the manual value is the auto's
            # to choose; pushing ours would silently disable the auto.
            if field_name in ("exposure", "exposure_us", "gain") and auto_exposure:
                continue
            if field_name == "white_balance_k" and auto_white_balance:
                continue
            value = float(getattr(section, field_name))
            rng = sensor.get_option_range(option)
            if rng.step > 0.0:
                value = rng.min + round((value - rng.min) / rng.step) * rng.step
            value = min(max(value, rng.min), rng.max)
            # WHY skip a value the device already holds (measured 2026-11-10, fw 5.15.1 at
            # 1920x1080@15): a redundant enable_auto_exposure=0 resets colour exposure to the
            # 166 default, and when it races the exposure write that follows, the frames carry
            # the new exposure while their actual_exposure metadata stays frozen at 166.
            # Comparing against the live device value still pushes the full config after a
            # hardware reset (the device then holds defaults, so everything differs).
            if abs(float(sensor.get_option(option)) - value) <= 1e-6:
                continue
            sensor.set_option(option, value)

    def apply(self, config: RgbdConfig) -> None:
        """Change options live; a stream-shape change, or depth switched on / off, restarts the pipeline (this
        camera's only: librealsense picks a pipeline's streams at ``pipeline.start``)."""

        _, current = self._require_started()
        if config.streams != current.streams:
            self.start(config)
            return
        self._config = config
        self._push_options(config)

    def read_back(self) -> RgbdConfig:
        """Actual device state: negotiated streams + queried option values."""

        rs = self._rs
        pipeline, _ = self._require_started()
        profile = pipeline.get_active_profile()
        color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
        streaming = self._config
        depth_profile = (profile.get_stream(rs.stream.depth).as_video_stream_profile()
                         if streaming.depth.enabled else None)

        def option(sensor: Any, name: str) -> float:
            return float(sensor.get_option(getattr(rs.option, name)))

        color = ColorConfig(
            width=color_profile.width(),
            height=color_profile.height(),
            fps=color_profile.fps(),
            auto_exposure=option(self._color_sensor, "enable_auto_exposure") != 0.0,
            exposure=option(self._color_sensor, "exposure"),
            gain=option(self._color_sensor, "gain"),
            auto_white_balance=option(self._color_sensor, "enable_auto_white_balance") != 0.0,
            white_balance_k=option(self._color_sensor, "white_balance"),
            brightness=option(self._color_sensor, "brightness"),
            contrast=option(self._color_sensor, "contrast"),
            gamma=option(self._color_sensor, "gamma"),
            saturation=option(self._color_sensor, "saturation"),
            sharpness=option(self._color_sensor, "sharpness"),
            hue_deg=option(self._color_sensor, "hue"),
        )
        depth = DepthConfig(
            # depth off: the shape it would start with (no profile streams), and enabled False
            width=depth_profile.width() if depth_profile else streaming.depth.width,
            height=depth_profile.height() if depth_profile else streaming.depth.height,
            fps=depth_profile.fps() if depth_profile else streaming.depth.fps,
            enabled=depth_profile is not None,
            auto_exposure=option(self._depth_sensor, "enable_auto_exposure") != 0.0,
            exposure_us=option(self._depth_sensor, "exposure"),
            gain=option(self._depth_sensor, "gain"),
            laser_power=option(self._depth_sensor, "laser_power"),
            emitter_enabled=option(self._depth_sensor, "emitter_enabled") != 0.0,
        )
        return RgbdConfig(color=color, depth=depth)

    @property
    def description(self) -> CameraDescription:
        return self._description

    def _require_sensors(self) -> None:
        # WHY: this class opens its sensors through the pipeline, so its options exist only while it streams (the
        # contract tests pin it); an idle camera's options are driver_realsense.device.RealSenseDevice's.
        self._require_started()

    def _require_started(self) -> tuple[Any, RgbdConfig]:
        if self._pipeline is None or self._config is None:
            raise SensorNotStartedError("sensor is not streaming; call start(config)")
        return self._pipeline, self._config
