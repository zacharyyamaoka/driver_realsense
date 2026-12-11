---
type: decision
id: "0003"
title: "The twin is a firmware twin with a pure step core; its physics is a model + scene owned by robot_models"
package: driver-realsense
status: accepted
date: 2026-12-10
decided_by: Zach (names and layering); agent (the shapes), for his goal
supersedes:
superseded_by:
related: ["[[0002-conf-set-snaps-host-side-and-refuses-out-of-range]]", "[[Decisions/robot_models/0008-a-twin-copies-software-a-model-approximates-physics|robot_models 0008]]", "[[Decisions/robot_models/0011-the-inner-seam-between-a-firmware-twin-and|robot_models 0011]]", "[[Decisions/robotparts/0008-part-model-driver|robotparts 0008]]", "[[Decisions/robotparts/0010-part-as-component|robotparts 0010]]"]
tags: [decision]
---

# 0003 · The twin is a firmware twin with a pure step core; its physics is a model + scene owned by robot_models

> **Amended 2026-12-10 (latest), with robot_models PEP 0013 (a contract is a typed function signature).** Zach: the
> inside is "a plain function or callable, something going in and something coming out", stepped (we drive `dt_s`) or
> free-running. The twin no longer commands a `CAMERA_MODEL` part with a `CameraCommand` bundle (deprecated in
> robot_msgs 0.34.0): each frame it calls a stepped camera model, `sensor(settings, pose, dt_s=1/fps) -> RgbdFrame`,
> the `camera_model` signature, with the firmware's `CameraSettings` and `pose=None` as two ports
> (`FirmwareTwin.sensor_model(width, height)`). The model is `sensor_model.PinholeSensor`, robot_models'
> `SteppedCamera` holding the twin's whole `PinholeCameraModel`: `SteppedCamera` alone rebuilds its pinhole from
> `CameraInfo`, which carries no exposure response, so frames would move. One sensor per twin scene, rebuilt when the
> optics change; a snapshot scene gets its own; `hardware_reset()` resets its clock. robot_models' model rulers
> (`ModelCase`, `run_model_case`) pass it and fail one that ignores its exposure (`tests/test_stepped_sensor.py`);
> `model_part` stays as the same physics behind `CAMERA_MODEL` for `DriverSpec(inner=...)`. `tests/test_inner_seam.py`
> follows the rename (it recorded `CameraCommand`s; it now records the `(settings, pose)` calls, every assertion kept).
> No frame byte moved (`tests/test_isp_parity.py` unedited; the sensor matches the part pixel for pixel). Cost,
> interleaved at load 33: 22.5 ms CPU / 14.6 ms wall per frame stepped vs 22.4 / 15.0 through the part (within
> noise); `capture()` 30.1 fps at 30 configured. Pins: robot_models 0.9.0 @ 241e248, robot_msgs 0.34.0 @ c55e861.

> **Amended 2026-12-10 (later), with robot_models PEP 0011 (the inner seam).** Zach: "just like there is the contract
> between the outside world and the model there is a contract between the driver and the physics model. That allows
> us to just switch in and out the model and the driver doesn't care". The twin no longer calls
> `model.render(scene, settings)`: it holds robot_models' `CAMERA_MODEL` part (`FirmwareTwin.model_part(width,
> height)`, `camera_model_part(optics, scene)`), commands a robot_msgs `CameraCommand` each frame (the exposure and
> gain the firmware chose; `pose=None`, the scene's own mount: a RealSense has no gimbal) and reads a robot_msgs
> `RgbdFrame` (colour `32FC3` linear in [0, 1], depth `32FC1` m). A new stream size reconfigures the same part's
> optics with `CameraInfo`; a model whose exposure response differs gets a new part (CameraInfo carries no response);
> a `capture_snapshot` scene gets a part of its own. Everything after the sensor (AE/AWB, the colour ISP, the depth
> pipeline, quantising) stays in the twin. `DriverSpec(inner=...)` declares the seam, so robot_models' `CAMERA_MODEL`
> conformance runs on the very part the twin commands, and a copy that ignores its commands is held red. No frame
> byte moved (`tests/test_isp_parity.py` unedited, `tests/test_inner_seam.py` against the direct-render path, and
> seeded frame hashes over the test card, a distorted 1080p calibration read out at 640x360 and 1280x720, and the
> MuJoCo sort cell incl. a snapshot). Cost, interleaved in one process at load 45-48: 17.0-22.0 ms CPU / 9.8-11.7 ms
> wall per 640x480 frame through the seam vs 17.0-23.7 / 9.7-12.5 direct, i.e. within noise; `capture()` still
> delivers 30.0 fps at 30 configured. Below, "each frame is `model.render(scene, settings)`" now reads "each frame is
> one `CameraCommand` to the `CAMERA_MODEL` part, then one read".

> **Amended 2026-12-10 (same day), with robot_models PEP 0008 ("a twin copies software, a model approximates
> physics", Zach).** The physics plug is no longer called a *plant*: it is a **model** (`model=`, robot_models
> `PinholeCameraModel`: intrinsics, distortion, exposure response) and a **scene** (`scene=`, a robot_models `Scene`:
> `IdealScene`, or `MujocoScene` over a `MujocoWorld`). `plant.py`, `Plant`, `SceneSource` and `IdealCameraPlant` are
> gone. Each frame is `model.render(scene, settings)` at the firmware's exposure and gain; the firmware's own
> processing (AE/AWB, the ISP after the sensor, the depth pipeline, option snapping and refusals) stays here. The
> MuJoCo sort cell moved onto robot_models' `MujocoWorld` + `MujocoScene` (option 3 below, done by robot_models'
> own lane); `mujoco_scene.OwnedMujocoScene` keeps only the owned world's clock, its boot keyframe, a calibrated mount
> and the fovy lens. The original record follows, with *plant* read as *model + scene*.
>
> **Where it stands (2026-12-10, end of day; robot_models 0.7.0 at git rev 85069a7).** The twin is
> `FirmwareTwin(scene=..., model=..., product="D435")`: `model=` a `PinholeCameraModel` (a calibration at another
> size of the same aspect streams through its `scaled_to`; another aspect is refused), `scene=` any robot_models
> `Scene`, default `OwnedMujocoScene` (robot_models' `MujocoScene`: OpenGL when a context exists, e.g. `MUJOCO_GL=egl`,
> else a threaded CPU ray cast; plus the scene file's illumination). The ISP was made fast without moving a byte
> (`tests/test_isp_parity.py` against the frozen ab057b1 ISP), and the next frame's noise is drawn on a worker while
> this one is developed (`noise_ahead.py`, the same stream). Frame cost at 640x480, scene cached, load average 60-185
> on 24 threads: capture thread 7.4-9.3 ms CPU (was 25-26), noise worker 11-14 ms, process 19-23 ms; the MuJoCo scene
> adds ~14 ms under `MUJOCO_GL=egl`. The ruler is `tests/test_twin_cpu_budget.py` (each stage <= 20 ms, process
> <= 33.3 ms); the wall-clock 30 fps tests passed at load 57 and miss at 61-160.

## Context

Pass 1 shipped `RealSenseDigitalTwin`: an option table, AE/AWB loops and the ISP model, welded to a MuJoCo scene and
written as a class with mutable fields. Zach, 2026-12-10 (his chat, relayed verbatim by the coordinator):

- "agreed its a firmware twin thats the precise name for this"
- on the physics behind a twin (mock / kinematic / analytical / MuJoCo): "agreed but actually it belongs to robot
  models not sim2real"
- "we want to follow like functional programming so really the contract than is just like the data types that the
  driver needs to accept and produce?" (yes)

## Options

1. **Keep the class, rename it.** Cheapest; the behaviour stays buried in mutable fields, and the MuJoCo scene stays
   the driver's. Loses on all three of his calls.
2. **Pure core + thin shell, physics as plugs (chosen).** Frozen `FirmwareState` and command/reply types; one
   `step(state, command) -> (state, reply)` and one `auto_step` for the onboard loops; the class only owns the model,
   the scene, the frame clock and the noise generator (amended: it was one `Plant` protocol).
3. **Move the MuJoCo scene into robot_models now.** Right destination, but this lane may not edit robot_models
   (only the moteus lane may); kept behind the plug and marked instead. (Amended: robot_models 0.6.0 took it as
   `MujocoWorld` + `MujocoScene`, and this driver now uses those; 0.7.0 made them fast: OpenGL or a threaded ray cast.)

## Decision

Option 2. `src/driver_realsense/firmware_twin.py` (`FirmwareState`, `ConfGet`/`ConfSet`/`Start`/`Apply`/`Stop`/
`HardwareReset`, `Reply`, `Fault`, `step`, `auto_step`, `read_back`, class `FirmwareTwin`); the option write rule is
pure in `options.py` (`write_option`, `couple`). The physics is `FirmwareTwin(scene=..., model=...)` (amended: was
`plant.py`'s `Plant`, adapting robot_models' `IdealCamera`); `mujoco_scene.py` is robot_models' `MujocoScene` plus the
owned world's clock. Old names stay as aliases (`RealSenseDigitalTwin`, `driver_realsense.twin`, backend `"twin"`,
`model="D435"` read as the product word). The standard types sit at the edge in `messages.py`
(robot_msgs `CameraSettings`, robot_models `RgbdFrame` / `CAMERA_RGBD`).

## Consequences

- A refusal is data (`Reply.fault`), so a recorded real session replays as a comparison of replies
  (`replay.py`, rung D2): the one real recording on disk replays with zero mismatches (`tests/test_replay.py`).
- The firmware twin runs on any scene, including one with no renderer (`tests/test_firmware_twin.py`), and on any
  robot_models camera model; the shared rulers (`tests/test_driver_rulers.py`, robot_models `DriverRulers`) hold it.
- `read_back` now folds the option values back in (a coupling shows, as on the real camera).
- Done since (amendment): the MuJoCo scene is robot_models'; bam_ws' camera package is no longer a dependency.
