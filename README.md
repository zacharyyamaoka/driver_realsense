# driver-realsense

<!-- WHY a card (Zach, 2026-12-11: "really slim it down... most of the stuff should be in the documentation"; picked
proposal "A · Card"): the README is the cover page — hero, what it is, quick start, built on, used by. Everything else
(scope, docs map, decisions) lives in docs/. The hero is the first gallery example's first figure,
copied to docs/assets/hero.png on every docs build (tools/mkdocs_hooks/hero.py). The docs home includes the marked
sections verbatim (pymdownx.snippets), so they are written once. Headings are the package standard: keep them. -->

![driver-realsense: the first gallery example's result](docs/assets/hero.png)

<!-- --8<-- [start:overview] -->
**RealsenseConfig in → aligned RGB + metric depth frames out, from a real Intel RealSense D4xx or its digital twin**

The Intel RealSense RGBD driver: a real pyrealsense2 backend and a **firmware twin** (the camera's onboard option table and ISP loops, as frozen data and a pure `step`) behind one API, over robot_models' physics (a camera **model** and the **scene** in front of it), robot_models' `CAMERA_RGBD` outside on top (`RealSenseCameraPart`), with passive USB + Ethernet discovery, a RobotDx diagnostics plugin and a dora-rs wrapper.

📖 **[Docs](https://zacharyyamaoka.github.io/driver_realsense/)** · [Gallery](https://zacharyyamaoka.github.io/driver_realsense/gallery/) · [API](https://zacharyyamaoka.github.io/driver_realsense/reference/) · [Decisions](https://zacharyyamaoka.github.io/driver_realsense/peps/)
<!-- --8<-- [end:overview] -->

## Quick start

<!-- --8<-- [start:quickstart] -->
```bash
pip install "driver-realsense @ git+https://github.com/zacharyyamaoka/driver_realsense"
```

No camera needed: the firmware twin answers as the camera's firmware does.

```python
from driver_realsense import FirmwareTwin, OptionOutOfRangeError, RealsenseConfig

camera = FirmwareTwin(model="D435")  # or RealSenseCamera(): same calls
camera.start(RealsenseConfig().manual().with_color(exposure=250))
print("white balance 3005 K ->", camera.conf_set("color.white_balance", 3005))
print("laser power 200 ->", camera.conf_set("laser_power", 200))
try:
    camera.conf_set("color.gain", 500)
except OptionOutOfRangeError as error:
    print("refused:", error)
frame = camera.capture()
print("frame", frame.rgb.shape, frame.depth_m.dtype, "luma", round(frame.mean_luma, 3))
camera.stop()
```

Output (run 2026-12-10 in the device-free sandbox):

```text
white balance 3005 K -> 3000.0
laser power 200 -> 210.0
refused: color.gain: 500 is outside [0, 128]
frame (480, 640, 3) float32 luma 0.34
```
<!-- --8<-- [end:quickstart] -->

## Built on

<!-- --8<-- [start:built-on] -->
<!-- package-graph:built-on — generated from package.toml by tools/package_graph.py; edit package.toml -->
| Part | Kind | Used for |
|---|---|---|
| [pyrealsense2](https://github.com/IntelRealSense/librealsense) | stock | the real camera (pinned 2.58.3.10794) |
| [robot-models-lib](https://github.com/zacharyyamaoka/robot_models) | ours | the twin's physics behind the CAMERA_MODEL inner seam (PinholeCameraModel, Scene, MujocoWorld) |
| [mujoco](https://mujoco.org/) | stock | the twin's MuJoCo sort cell, through robot_models' MujocoWorld |
| [dora-rs](https://dora-rs.ai/) | stock | the always-on network node (0.5.0) |
| [numpy](https://numpy.org/) | stock | frames and the ISP model |
| [robot-msgs](https://github.com/zacharyyamaoka/robot_msgs) | ours | CameraSettings, CameraConfig, Image, DeviceAddress: the part's messages and discovery |
| [robot-drivers](https://github.com/zacharyyamaoka/robot_drivers) | ours | the CAMERA_RGBD outside, the shared driver contract and rulers, and the plugged-camera deployment |
| [like_keras](https://github.com/zacharyyamaoka/like_keras) | ours | rung D3 (dev only): the part as a like_keras component |
| [robot-components](https://github.com/zacharyyamaoka/robot_components) | ours | rung D3 (dev only): the part inside its typed component on the standard robot ports |
<!-- /package-graph:built-on -->
<!-- --8<-- [end:built-on] -->

## Used by

<!-- --8<-- [start:used-by] -->
<!-- package-graph:used-by — generated from the other packages' built_on and pyproject dependencies by tools/package_graph.py; never hand-edit -->
_No package under the scanned roots depends on this one yet._
<!-- /package-graph:used-by -->
<!-- --8<-- [end:used-by] -->

MIT
