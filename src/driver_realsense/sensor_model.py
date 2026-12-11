"""The physics under the firmware twin, as robot_models' ``camera_model`` signature in stepped mode (PEP 0013 there).

WHY (Zach, 2026-12-10): the inside contract is "a plain function or callable, something going in and something coming
out". The twin calls ``sensor(settings, pose, dt_s=1/fps)`` once a frame: the exposure and gain its firmware chose
(robot_msgs ``CameraSettings``) and the camera pose (``None``: the scene's own camera) as two ports, the linear
``RgbdFrame`` out. No ``CameraCommand`` bundle (deprecated in robot_msgs 0.34.0).

:class:`PinholeSensor` is robot_models' ``SteppedCamera`` holding the twin's *whole* ``PinholeCameraModel``. WHY not
``SteppedCamera`` as is: it rebuilds its pinhole from ``CameraInfo``, which carries no exposure response (the D435's is
:data:`~driver_realsense.firmware_twin.D435_EXPOSURE_RESPONSE`) and may round a calibration; the frames would no
longer be byte-identical (``tests/test_isp_parity.py``). Rendering is ``SteppedCamera``'s own, unchanged.

    sensor = PinholeSensor.of(PinholeCameraModel.ideal(640, 480), IdealScene(depth_m=0.5))
    frame = sensor(CameraSettings(exposure_time=0.004), None, dt_s=1 / 30)   # RgbdFrame: 32FC3 linear + 32FC1 m
"""

from __future__ import annotations

from dataclasses import replace

from robot_models.interfaces.signatures import SteppedCamera
from robot_models.sensors.camera_model import PinholeCameraModel, Scene
from robot_msgs.sensor import CameraInfo


class PinholeSensor(SteppedCamera):
    """``camera_model`` in stepped mode over a whole ``PinholeCameraModel`` (optics + exposure response) and a scene.

    ``__init__`` takes the signature's setting, ``optics`` (``CameraInfo``), and the sensor's ``exposure_response``
    beside it; :meth:`of` keeps a pinhole exactly as given. ``__call__(settings, pose, dt_s=...)`` is
    ``SteppedCamera``'s.
    """

    def __init__(self, *, optics: CameraInfo, scene: Scene, exposure_response: float | None = None,
                 name: str = "color"):
        super().__init__(optics=optics, scene=scene, name=name)
        if exposure_response is not None:
            self.model = replace(self.model, exposure_response=exposure_response)

    @classmethod
    def of(cls, model: PinholeCameraModel, scene: Scene, *, name: str = "color") -> PinholeSensor:
        """A sensor rendering through ``model`` itself (no round trip through ``CameraInfo``)."""

        sensor = cls(optics=model.camera_info(frame_id=f"{name}_optical"), scene=scene, name=name)
        sensor.model = model
        return sensor


__all__ = ["PinholeSensor"]
