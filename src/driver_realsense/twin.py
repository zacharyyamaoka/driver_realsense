"""Pass-1 name of the firmware twin, kept importable: ``RealSenseDigitalTwin`` is :class:`FirmwareTwin`.

WHY an alias module (Zach, 2026-12-10: "agreed its a firmware twin thats the precise name for this"): the twin copies
what runs ON the camera, so the code says so (:mod:`driver_realsense.firmware_twin`); callers written against
``driver_realsense.twin`` / bam_ws ``intel_rgbd.twin`` keep working unchanged. Its physics plugs are robot_models'
(docs/peps/0008): ``Scene`` (what is in front of the lens) and ``PinholeCameraModel`` (the optics).
"""

from robot_models.sensors.camera_model import PinholeCameraModel, Scene

from .firmware_twin import TWIN_HARDWARE_RESET_S, FirmwareTwin, quantize_config

RealSenseDigitalTwin = FirmwareTwin

__all__ = ["TWIN_HARDWARE_RESET_S", "FirmwareTwin", "PinholeCameraModel", "RealSenseDigitalTwin", "Scene",
           "quantize_config"]
