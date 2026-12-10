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
related: ["[[0002-conf-set-snaps-host-side-and-refuses-out-of-range]]", "[[Decisions/robot_models/0008-a-twin-copies-software-a-model-approximates-physics|robot_models 0008]]", "[[Decisions/robotparts/0008-part-model-driver|robotparts 0008]]", "[[Decisions/robotparts/0010-part-as-component|robotparts 0010]]"]
tags: [decision]
---

# 0003 · The twin is a firmware twin with a pure step core; its physics is a model + scene owned by robot_models

> **Amended 2026-12-10 (same day), with robot_models PEP 0008 ("a twin copies software, a model approximates
> physics", Zach).** The physics plug is no longer called a *plant*: it is a **model** (`model=`, robot_models
> `PinholeCameraModel`: intrinsics, distortion, exposure response) and a **scene** (`scene=`, a robot_models `Scene`:
> `IdealScene`, or `MujocoScene` over a `MujocoWorld`). `plant.py`, `Plant`, `SceneSource` and `IdealCameraPlant` are
> gone. Each frame is `model.render(scene, settings)` at the firmware's exposure and gain; the firmware's own
> processing (AE/AWB, the ISP after the sensor, the depth pipeline, option snapping and refusals) stays here. The
> MuJoCo sort cell moved onto robot_models' `MujocoWorld` + `MujocoScene` (option 3 below, done by robot_models'
> own lane); `mujoco_scene.OwnedMujocoScene` keeps only the owned world's clock, its boot keyframe, a calibrated mount
> and the fovy lens. The original record follows, with *plant* read as *model + scene*.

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
   `MujocoWorld` + `MujocoScene`, and this driver now uses those.)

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
