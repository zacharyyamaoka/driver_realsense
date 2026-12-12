# Scope

What this package does, and what it leaves to others. Moved here from the README (Zach, 2026-12-11: "really slim it
down... most of the stuff should be in the documentation"); the docs home includes the marked section.

<!-- --8<-- [start:scope] -->
**The burger** (robot_models PEP 0008: "a twin copies software, a model approximates physics"). Two contracts, both
robot_msgs messages: the outside one every camera shares, and the inner one between the firmware twin and the physics
model, so a model can be swapped in or out and the twin does not care (Zach, 2026-12-10).

```mermaid
flowchart TB
  user["your code · like_keras · RobotDx"]
  outside{{"OUTSIDE contract: robot_models CAMERA_RGBD<br/>configure CameraSettings · read RgbdFrame (rgb8 + depth m)"}}
  part["RealSenseCameraPart (part.py)"]
  real["RealSenseCamera<br/>pyrealsense2 → the real D4xx"]
  twin["FirmwareTwin: a copy of the camera's software<br/>option table · AE / AWB · colour ISP · depth pipeline"]
  inner{{"INNER contract: robot_models camera_model signature<br/>sensor(CameraSettings, pose, dt_s) → RgbdFrame (32FC3 linear + 32FC1 m)<br/>optics CameraInfo"}}
  model["robot_models physics: PinholeCameraModel + Scene<br/>IdealScene · MujocoScene over a MujocoWorld"]
  user --> outside --> part
  part --> real
  part --> twin --> inner --> model
```

**In scope:**

- One base-driver API over a real Intel RealSense D4xx (`RealSenseCamera`, pyrealsense2) and its firmware twin
  (`FirmwareTwin`, pass-1 name `RealSenseDigitalTwin`: the option table and the onboard AE/AWB loops + ISP model):
  `start`, `capture`, `apply`, `read_back`, `hardware_reset`, and the generic `conf_get(option)` /
  `conf_set(option, value)` / `conf_options()`. `open_camera("real" | "firmware_twin")` (`"twin"` still accepted).
- The twin's physics is robot_models' (its PEP 0008: "a twin copies software, a model approximates physics"):
  `FirmwareTwin(scene=..., model=..., product="D435")`. `model` is a robot_models `PinholeCameraModel` (intrinsics,
  distortion, exposure response; default the scene's own lens at the D435's response), `scene` a robot_models `Scene`
  (`IdealScene`, or `MujocoScene` over a shared `MujocoWorld`; default the packaged sort cell,
  `mujoco_scene.OwnedMujocoScene`). The twin reaches them only through robot_models' **inner seam**, the
  `camera_model` signature (robot_models PEP 0011 and 0013): each frame it calls a stepped camera model,
  `sensor(settings, pose, dt_s=1/fps)`, with the robot_msgs `CameraSettings` the firmware chose and pose `None` (the
  scene's own mount) as two ports, and gets a robot_msgs `RgbdFrame` (linear float colour, metric depth); the ISP
  develops it. The model is `FirmwareTwin.sensor_model(width, height)`, a `sensor_model.PinholeSensor`
  (robot_models' `SteppedCamera` over the twin's whole pinhole, exposure response included); a new stream size
  builds it at the new optics. `FirmwareTwin.model_part` is the same physics as a `CAMERA_MODEL` part, for its
  rulers. `model="D435"` (a word) is still read as the product. A calibration streams at its own size or at a
  resize of its frame (same aspect: 1280x720 / 640x360 of a 1920x1080 K), as robot_models' `scaled_to` readout; any
  other size is refused, naming the `ColorConfig` to set.
- The `CAMERA_RGBD` outside (`part.py`, `RealSenseCameraPart`, robot_models `PartBase`) over any backend: what
  like_keras wraps (`robot_components.hardware.part_component`) and what robot_models' conformance suite and shared driver
  rulers judge (`tests/test_driver_rulers.py`).
- The contract as data (`firmware_twin.py`): frozen `FirmwareState`, commands `ConfGet` / `ConfSet` / `Start` /
  `Apply` / `Stop` / `HardwareReset`, `Reply(value | Fault)`, and the pure `step(state, command) -> (state, reply)`;
  the classes are thin I/O shells over it. Standard types at the edge (`messages.py`): robot_msgs `CameraSettings`,
  robot_models `RgbdFrame`, the `CAMERA_RGBD` outside.
- Passive discovery (`discovery.py`): `MATCHES` and `discover()` as robot_msgs `DeviceAddress` (USB D4xx from sysfs,
  Ethernet D555 by declaration).
- The option table (`options.py`): range, step, default, read-only and coupling per sensor per model. The twin
  accepts, rejects and quantizes from it; the real backend applies the same rule to the device's own ranges.
- The dora-rs wrapper (`dora_node.py` Service + thin loop, `protocol.py`, `gateway.py`, `cli.py`, `dataflow.yml`):
  `rgb` / `depth` images with dora-hub metadata, `state`, `health`, `reply`.
- The RobotDx diagnostics plugin (`diagnostics.py`, plugin id `intel_rgbd`, its declaration in
  `robotdx/intel_rgbd.toml`), the conf-session recorder + replay (`replay.py`) and the depth-capture recorder.

**Models covered:**

| Model | Real backend | Twin option table | Twin image model |
|---|---|---|---|
| D435 | yes (the measured device: fw 5.15.1) | verified rows + unverified extras | D435 ISP |
| D435i / D435f / D435if | yes (generic over device ranges) | alias of the D435 table (alias unverified) | D435 ISP |
| D405 | generic, untested on hardware (colour options assumed on its one stereo module) | own table, every row unverified; no projector options | D435 ISP |
| D415 / D455 / D456 / D457 | generic, untested | refused (`ValueError`) until a table exists | — |

**Out of scope, and where to look instead:**

- The camera model (optics, distortion, exposure response) and every scene: robot_models (`sensors.camera_model`,
  `mujoco_world`). This driver keeps only the sort cell file, its owned clock and a calibrated mount.
- Which part a camera is, its datasheet specs: robotparts `parts/realsense-*` (this driver never imports robotparts).
- Point clouds, filters, multi-camera sync, IMU streams.
- Physics: ray casting, OpenGL, lighting: robot_models (`MujocoScene` >= 0.7.0 is unlit albedo, drawn by OpenGL when
  a context can be made, e.g. `MUJOCO_GL=egl`, else by a threaded CPU ray cast; `backend=` picks one; a shaded render
  is robot_models' later work, behind the same `Scene`).
<!-- --8<-- [end:scope] -->
