---
type: decision
id: "0003"
title: "The twin is a firmware twin with a pure step core; the world is a plant plug owned by robot_models"
package: driver-realsense
status: accepted
date: 2026-12-10
decided_by: Zach (names and layering); agent (the shapes), for his goal
supersedes:
superseded_by:
related: ["[[0002-conf-set-snaps-host-side-and-refuses-out-of-range]]", "[[Decisions/robotparts/0008-part-model-driver|robotparts 0008]]", "[[Decisions/robotparts/0010-part-as-component|robotparts 0010]]"]
tags: [decision]
---

# 0003 · The twin is a firmware twin with a pure step core; the world is a plant plug owned by robot_models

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
2. **Pure core + thin shell, plant as a plug (chosen).** Frozen `FirmwareState` and command/reply types; one
   `step(state, command) -> (state, reply)` and one `auto_step` for the onboard loops; the class only owns the plant,
   the frame clock and the noise generator. The world is a `Plant` protocol.
3. **Move the MuJoCo scene into robot_models now.** Right destination, but this lane may not edit robot_models
   (only the moteus lane may); kept behind the plug and marked instead.

## Decision

Option 2. `src/driver_realsense/firmware_twin.py` (`FirmwareState`, `ConfGet`/`ConfSet`/`Start`/`Apply`/`Stop`/
`HardwareReset`, `Reply`, `Fault`, `step`, `auto_step`, `read_back`, class `FirmwareTwin`); the option write rule is
pure in `options.py` (`write_option`, `couple`). `plant.py` defines `Plant` and adapts robot_models' `IdealCamera`
as one; `mujoco_scene.py` is marked `MOVES_TO = "robot_models"`. Old names stay as aliases (`RealSenseDigitalTwin`,
`SceneSource`, `driver_realsense.twin`, backend `"twin"`). The standard types sit at the edge in `messages.py`
(robot_msgs `CameraSettings`, robot_models `RgbdFrame` / `CAMERA_RGBD`).

## Consequences

- A refusal is data (`Reply.fault`), so a recorded real session replays as a comparison of replies
  (`replay.py`, rung D2): the one real recording on disk replays with zero mismatches (`tests/test_replay.py`).
- The firmware twin runs on any plant, including one with no renderer (`tests/test_firmware_twin.py`).
- `read_back` now folds the option values back in (a coupling shows, as on the real camera).
- Not done: the MuJoCo scene still lives here until robot_models can take it.
