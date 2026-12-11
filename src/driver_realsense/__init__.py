"""driver_realsense: the Intel RealSense RGBD driver, real + digital twin behind one API (PEP 0008 §3).

Lifted from bam_ws ``intel_rgbd`` (docs/provenance.md). One RGBD sensor contract, two interchangeable backends.

``RealSenseCamera`` drives a physical Intel RealSense D4xx through
pyrealsense2; ``FirmwareTwin`` (pass-1 name ``RealSenseDigitalTwin``) copies what runs ON the camera — its option
table and its onboard ISP loops — over robot_models' physics (docs/peps/0008): ``model=`` a ``PinholeCameraModel``
(the optics) and ``scene=`` a ``Scene`` (``IdealScene``, or a MuJoCo world; the packaged sort cell by default).
``RealSenseCameraPart`` (``driver_realsense.part``) is robot_models' ``CAMERA_RGBD`` outside over either backend.
Both accept the same ``RgbdConfig``,
emit the same ``RgbdFrame``, report actual device state through
``read_back()``, and recover through ``hardware_reset()``.

    from driver_realsense import FirmwareTwin, RgbdConfig

    sensor = FirmwareTwin()                  # or RealSenseCamera()
    sensor.start(RgbdConfig().manual().with_color(exposure=80, white_balance_k=3200))
    frame = sensor.capture()                 # frame.rgb, frame.depth_m
    actual = sensor.read_back()              # what the device is really doing
    sensor.hardware_reset()                  # power-cycle; then start() again
    sensor.conf_set("color.gain", 40)        # one option, as the device accepts it

``RealsenseConfig`` is this driver's config type (the same class as ``RgbdConfig``).
"""

from . import discovery, messages, replay
from .discovery import MATCHES, discover
from .driver import BACKENDS, DRIVER_METHODS, RealsenseDriver, open_camera
from .options import (
    OptionAmbiguousError,
    OptionError,
    OptionNotSupportedError,
    OptionOutOfRangeError,
    OptionReadOnlyError,
    OptionSpec,
    OptionTable,
    unverified_rows,
)
from .real import RealSenseCamera, RealSenseDependencyError, find_device_serials
from .device import (
    DeviceAmbiguousError,
    DeviceNotFoundError,
    RealSenseDevice,
    RealSenseDeviceInfo,
    list_devices,
    open_device,
    select_device,
)
from .records import (
    COLOR_OPTION_RANGES,
    D435_DEPTH_SCALE_M,
    D435_MAX_DEPTH_M,
    D435_MIN_DEPTH_M,
    D435_STEREO_BASELINE_M,
    DEPTH_OPTION_RANGES,
    CameraDescription,
    CaptureTimeoutError,
    ColorConfig,
    DepthConfig,
    Intrinsics,
    RealsenseConfig,
    RgbdConfig,
    RgbdFrame,
    SensorNotStartedError,
    WorldSnapshot,
)
from .firmware_twin import FirmwareTwin, quantize_config
from robot_models.sensors.camera_model import IdealScene, PinholeCameraModel, Scene
from .twin import RealSenseDigitalTwin
from .verify import measure_fps, settle

__all__ = [
    "IdleRealSenseCamera",
    "from_device",
    "BACKENDS",
    "MATCHES",
    "discover",
    "discovery",
    "messages",
    "replay",
    "FirmwareTwin",
    "IdealScene",
    "PinholeCameraModel",
    "Scene",
    "DRIVER_METHODS",
    "OptionAmbiguousError",
    "OptionError",
    "OptionNotSupportedError",
    "OptionOutOfRangeError",
    "OptionReadOnlyError",
    "OptionSpec",
    "OptionTable",
    "RealsenseConfig",
    "RealsenseDriver",
    "open_camera",
    "unverified_rows",
    "COLOR_OPTION_RANGES",
    "D435_DEPTH_SCALE_M",
    "D435_MAX_DEPTH_M",
    "D435_MIN_DEPTH_M",
    "D435_STEREO_BASELINE_M",
    "DEPTH_OPTION_RANGES",
    "CameraDescription",
    "CaptureTimeoutError",
    "ColorConfig",
    "DepthConfig",
    "Intrinsics",
    "RealSenseCamera",
    "RealSenseDependencyError",
    "RealSenseDigitalTwin",
    "RgbdConfig",
    "RgbdFrame",
    "SensorNotStartedError",
    "WorldSnapshot",
    "find_device_serials",
    "DeviceAmbiguousError",
    "DeviceNotFoundError",
    "RealSenseDevice",
    "RealSenseDeviceInfo",
    "list_devices",
    "open_device",
    "select_device",
    "measure_fps",
    "quantize_config",
    "settle",
]

__version__ = "0.1.0"

# WHY last: idle imports diagnostics, which reads __version__ from this package. robot-driver.toml's
# `part = "driver_realsense:from_device"` resolves here (robot_drivers' launcher).
from .idle import IdleRealSenseCamera, from_device  # noqa: E402
