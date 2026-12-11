"""
02 · The camera as a like_keras component
=========================================

Rung D3: the RealSense as robot_models' ``CAMERA_RGBD`` outside (``RealSenseCameraPart``), wrapped by like_keras into a
component with no RealSense code in it. Under it, the same driver code that runs a real D435: here the firmware twin
(option table, auto exposure, ISP, depth pipeline) over robot_models' physics (a ``PinholeCameraModel`` imaging an
``IdealScene``, a flat plane 0.5 m away).

At step 3 an upstream component sends ``CameraSettings(exposure_time=0.010)`` into the camera's ``configure`` port.
The scene and the depth stay the same; the colour mean drops because the camera's own exposure went from 25 ms to
10 ms. ``tests/test_like_keras_example.py`` runs this file and holds those three facts.
"""

# WHY a figure (Zach, /rate bad 2026-12-10: "please ensure that all the gallery thumbnails show something sensible"):
# the gallery card is this example's last figure: the exposure step and what it did to the frames.
import matplotlib.pyplot as plt
import numpy as np
import like_keras as lk
from like_keras.data_recorder import DataRecorder
from robot_components.hardware import part_component
from robot_msgs.sensor import CameraSettings, RgbdFrame

from driver_realsense import FirmwareTwin, IdealScene, RealsenseConfig
from driver_realsense.part import RealSenseCameraPart

plt.rcParams.update({"font.size": 12})

# 1. physics (robot_models): what is in front of the lens. The twin's default optics: the ideal pinhole at the colour
#    stream's size, with the D435's exposure response.
scene = IdealScene(depth_m=0.5)
# 2. driver (driver_realsense): the firmware twin, started at a manual 25 ms (250 x 100 us) by the part
twin = FirmwareTwin(scene)
part = RealSenseCameraPart("front_camera", twin, config=RealsenseConfig().manual().with_color(exposure=250))
# 3. component (like_keras): generated from CAMERA_RGBD
camera = part_component(part)
ports = sorted(port for port in type(camera)._lk_ports if port not in ("log", "health", "metrics"))
print("component class:", type(camera).__name__, "| ports:", ports)


class ExposureChange(lk.Component):
    """Anything upstream (a planner, a person, RobotDx): one exposure change at its third step."""

    configure = lk.Out(CameraSettings)

    def activate(self):
        self.steps = 0

    def forward(self):
        self.steps += 1
        return CameraSettings(exposure_time=0.010) if self.steps == 3 else None


class Viewer(lk.Component):
    """Anything downstream (a detector, a recorder): keeps every frame it is handed."""

    frame = lk.In(RgbdFrame, optional=True, fresh=True)

    def activate(self):
        self.seen = []

    def forward(self, frame=None):
        if frame is not None:
            self.seen.append((self.now(), frame))


class Rows:
    """A data-recorder backend that keeps rows in memory."""

    def __init__(self):
        self.rows = []

    def open(self, *arguments, **keywords):
        pass

    def write(self, topic, value, stamp, *arguments, **keywords):
        self.rows.append((topic, value, stamp))

    def frame(self, *arguments, **keywords):
        pass

    def close(self):
        pass


rows = Rows()
with lk.System("bench") as cell:
    source = ExposureChange()
    out = camera(configure=source.configure)
    viewer = Viewer()
    viewer(frame=out.read)
deployment = lk.Deployment(cell, realtime=False, recorder=DataRecorder(rows))
deployment.place(source, hz=30.0)
deployment.place(camera, hz=camera.params.hz)
deployment.place(viewer, hz=camera.params.hz)
deployment.start(until=0.2)
deployment.stop()

exposures_ms = [round(value.exposure_time * 1e3, 3) for topic, value, _ in rows.rows if topic.endswith(".settings")]
for topic, value, stamp in rows.rows:
    if topic.endswith(".settings"):
        print(f"t={stamp:4.3f}s  settings  exposure_time={value.exposure_time * 1e3:.1f} ms")
print(f"viewer got {len(viewer.seen)} frames in 0.2 s")
summary = {"exposures_ms": exposures_ms, "colour_means": [], "depth_medians_m": []}
for stamp, frame in viewer.seen:
    colour_mean = float(frame.color.data.mean())
    depth_median = float(np.median(frame.depth.data[frame.depth.data > 0]))
    summary["colour_means"].append(colour_mean)
    summary["depth_medians_m"].append(depth_median)
for stamp, frame in viewer.seen[:1] + viewer.seen[-1:]:
    print(f"t={stamp:4.3f}s  read  rgb {frame.color.encoding} {frame.color.height}x{frame.color.width} "
          f"mean {frame.color.data.mean():.1f}  |  depth {frame.depth.encoding} "
          f"median {np.median(frame.depth.data[frame.depth.data > 0]):.4f} m")
part.close()

frame_times_ms = [1e3 * stamp for stamp, _ in viewer.seen]
setting_times_ms = [1e3 * stamp for topic, _, stamp in rows.rows if topic.endswith(".settings")]
figure, (colour_axis, depth_axis) = plt.subplots(2, 1, figsize=(6.4, 4), sharex=True, constrained_layout=True)
colour_axis.plot(frame_times_ms, summary["colour_means"], "o-", color="tab:blue", label="colour mean")
colour_axis.set_ylabel("colour mean\n(0-255)", color="tab:blue")
exposure_axis = colour_axis.twinx()
exposure_axis.step(setting_times_ms + [frame_times_ms[-1]], exposures_ms + exposures_ms[-1:], where="post",
                   color="tab:orange", linestyle="--", label="exposure")
exposure_axis.set_ylabel("exposure (ms)", color="tab:orange")
exposure_axis.set_ylim(0, 30)
colour_axis.set_title("configure port: exposure 25 ms → 10 ms")
depth_axis.plot(frame_times_ms, [1e3 * median for median in summary["depth_medians_m"]], "o-", color="tab:green")
depth_axis.set_ylabel("depth median\n(mm)")
depth_axis.set_ylim(490, 510)
depth_axis.set_xlabel("time (ms)")
plt.show()
