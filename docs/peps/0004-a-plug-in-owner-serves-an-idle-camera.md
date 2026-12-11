---
type: decision
id: "0004"
title: "A plug-in owner serves an idle camera: an empty frame, options read idle, no stream"
package: driver_realsense
status: accepted
date: 2026-12-11
decided_by: Claude (Opus 5.5, agent call under Zach's standing boundary)
supersedes:
superseded_by:
related: ["[[Decisions/driver_moteus/0005-the-fdcanusb-owner-deployment-lives-in-driver-moteus|driver_moteus 0005]]", "[[Decisions/robot-drivers/0006-the-component-launcher-is-robot-drivers-registry-driving|robot_drivers 0006]]"]
tags: [decision]
---

# 0004 · A plug-in owner serves an idle camera: an empty frame, options read idle, no stream

## Context

Zach (daily note 2026-12-11): plug in a moteus fdcanusb, a RealSense or an OBSBOT and have it come up in RobotDx, first
rung "just CONNECTED", all through like_keras. robot_drivers PEP 0006 (accepted): one owner process per device, started
by udev + `lk-owner@`, every client only attaches; its default 3: "an owner started by a plug-in never sends commands on
its own". driver_moteus 0005 set the shape: `driver_moteus.layout` (no framework) + `driver_moteus_owner` (a sibling
package in the same wheel) serving `<device key>.sock`.

A camera differs from an fdcanusb in one way that forces a choice: robot_components' `RgbdCameraComponent` reads a frame
every step, and its diagnostics (`RgbdCameraDiagnostics`) judge frame rate, blank frames and valid depth. A stream holds
the camera's nodes, which the rack recorder refuses to start beside (diagnostics.py "Busy means hands off"), and pushes
an `RgbdConfig` nobody asked for. RobotDx's owner attach (io-monitor `component_subscriber.read_owner`) reports a
silent `current_state` as `NoPortValue` (error).

## Options

- **Stream, at a low rate.** Shows pixels. Lost: holds the camera; the rack recorder refuses to start while the owner
  runs; a plug-in owner would be the thing blocking the cell.
- **One still frame on launch, then idle.** Lost: still opens a pipeline (holds the camera for seconds, pushes a config);
  and a stale frame on `current_state` reads as live.
- **Silent `current_state`.** Truthful, but RobotDx shows a healthy idle camera as an error (`NoPortValue`).
- **`CameraInfo` (or a status) on the `current_state` port.** Lost: a port that names an Image carrying another type;
  RobotDx's camera page would read it as an Image.
- **An explicit empty frame (chosen).** `current_state` is an `RgbdFrame` with 0 x 0 colour and depth, stamped now,
  `header.meta["stream"] = "idle"` plus the identity (USB serial, port, and once the SDK answered: RealSense serial,
  firmware). No pixels is the truth; the port still says the camera is there.

## Decision

`driver_realsense/idle.py` (`IdleRealSenseCamera`, `idle_frame`, `idle_settings`): a read is a sysfs presence check
(a few ms); identity and options go through `driver_realsense.device` (no `rs.config`, no `rs.pipeline`) only after a
holder check and inside the rack bus lock SHARED, bounded, with the SDK objects dropped before returning; `configure`
and `reset` refuse. `driver_realsense/layout.py` (`layout`, `camera_part`): the camera as one row. `driver_realsense_owner`
(`camera_system`, `camera_deployment`, `serve`, `main`): the stock `RgbdCameraComponent` over the idle part with a
heartbeat-only spec (`robot_diagnostics.Diagnostics()`), exposed as `self__current_state / current_config /
diagnostics`, linked at `$XDG_RUNTIME_DIR/like_keras/usb:8086:<pid>:<USB serial>.sock` (PEP 0006's name) and, until
RobotDx reads that name, `...@<port>.sock`. Refuses (exit 2) a second owner, an absent camera, a held camera or a held
rack lock.

WHY the holder check is not on every read: `scan_holders` reads every process's fds, about 0.85 s on bam-GPU (1143
processes, 2026-12-11).

## Consequences

- An idle owner never holds a camera node between its SDK moments, so the rack recorder and realsense-viewer start
  beside it; tests hold `FakeRs.pipelines == 0` and no option write (tests/test_layout.py, tests/test_owner.py).
- `camera_info` returns None while idle (no stream profile, so no intrinsics); a raise would read as a fault.
- Frames on demand (a client asks the owner to stream) is the next rung; it needs a lease and a write path, not here.
- Blocked outside this package (2026-12-11): like_keras 7f7c62a / main 21eb8a8 cannot carry a robot_msgs `Image` over
  the wire (ndarray fields travel as flat float64), so RobotDx's attach fails the whole device (`OwnerUnreadable`). The
  in-flight like_keras A76 (`shaped_arrays`) fixes the dtype, but as of 14:35 crashed on a zero-size array (the idle
  frame) in `codec._encode`. Without `current_state`, RobotDx's attach reads owner ok + component diagnostics ok.
