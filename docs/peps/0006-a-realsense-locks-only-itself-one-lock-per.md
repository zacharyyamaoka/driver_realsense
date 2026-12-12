---
type: decision
id: "0006"
title: "A RealSense locks only itself (one lock per camera), never the rack's CAN bus lock"
package: driver_realsense
status: accepted
date: 2026-12-12
decided_by: agent (stream-latency follow-up), for Zach's goal
supersedes:
superseded_by:
related: ["[[0004-a-plug-in-owner-serves-an-idle-camera]]", "[[0005-the-realsense-depth-stream-switches-live-depth-off]]"]
tags: [decision]
---

# 0006 · A RealSense locks only itself (one lock per camera), never the rack's CAN bus lock

## Context

io-monitor's stream-latency lane (reports/stream-latency-2026-12-11.html, 2026-12-12) found that the D405
(`usb:8086:0b5b:130523071221`) showed no frames whenever the fdcanusb deployment (`usb:1209:2323:272813EF`) ran, on
both like_keras backends. Since 2026-12-11 driver_moteus' owner (`driver_moteus_owner.launch.hold_rack_locks`) holds
`~/.cache/rack-commissioning/bus.lock` and `bus.<adapter>.lock` EXCLUSIVE for its whole life, a real interlock (no
second opener of that tty). This driver took the same `bus.lock` SHARED for every SDK read and EXCLUSIVE for every act
and stream start, so the D405's owner never read its identity and refused a stream switch with `BusLockHeld`.

The lock came from the rack's tooling (bam_rack_twin `board.camera_lock`): a rack session took `bus.lock` before its
recorder opened a camera, and this driver took it too so such a session refused up front rather than mid-recording.
It made the CAN bus lock a host-wide device mutex.

Zach's goal (2026-12-12): plug devices in and see all of them live at once at Foxglove-level latency.

## Options

- **One lock per camera** (`~/.cache/intel_rgbd/locks/camera.<USB serial>.lock`): reads SHARED, acts and stream starts
  EXCLUSIVE, per camera. Chosen.
- **Keep the rack bus lock, and have driver_moteus hold it only while it scans.** Lost: the owner's lifetime hold is
  the CAN bus's real interlock (a rack session or `flash_fdcanusb` would otherwise open the tty under a live owner);
  weakening a machine-safety interlock to fix a camera is the wrong way round.
- **Tell the fdcanusb owner's holder apart from a rack experiment** (read the holder's cmdline). Lost: brittle, and
  still couples a USB camera to a CAN bus.
- **No lock at all** (the `camera_free` node-holder gate alone). Lost: two acts on one camera (a firmware flash and a
  stream start) could interleave in the window before either holds the camera's nodes.

## Decision

`driver_realsense.diagnostics.camera_lock(camera, env, shared=...)` is the only lock this driver takes, keyed by
`camera_key` (USB serial, else port) under `Environment.lock_dir`. `read_sdk` takes each free camera's lock SHARED
(a camera whose lock an act holds reads `CameraLockHeld`, the others are read); `act` takes the target camera's lock
EXCLUSIVE (`CameraLockHeld` refusal); `layout.identify` and `IdleRealSenseCamera` (`_read_options` shared,
`_identify` and `_start_stream` exclusive) the same. `bus_lock_free` leaves every action's preconditions and
`config_write.gates`; the `camera_free` precondition also names a holder of the camera's own lock.

## Consequences

- The D405 streams beside the fdcanusb deployment (tests/test_rack_bus_independence.py; on hardware, io-monitor
  `tools/bench_foxglove_ws.py --label lockfix`).
- The rack's CAN interlock is untouched: driver_moteus still holds `bus.lock` for its life.
- Accepted: a legacy rack session (bam_rack_twin `camera_lock`, which still takes `bus.lock`) no longer keeps this
  driver from starting a stream on a camera it wants to record. It can only run while no fdcanusb owner holds
  `bus.lock`, and a camera another process streams is still held (its nodes), so its recorder refuses at open with
  the holder named rather than up front. If that matters, the fix is in bam_rack_twin: take the camera's own lock
  (`camera_lock_path`) before opening it.
