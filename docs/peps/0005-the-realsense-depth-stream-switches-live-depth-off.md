---
type: decision
id: "0005"
title: "The RealSense depth stream switches live: depth off restarts only this camera's pipeline without depth, colour always streams, and the plug-in owner streams only on request"
package: driver_realsense
status: accepted
date: 2026-12-11
decided_by: Zach
supersedes:
superseded_by:
related: ["[[0004-a-plug-in-owner-serves-an-idle-camera]]", "[[0002-conf-set-snaps-host-side-and-refuses-out-of-range]]", "[[Decisions/robot_components/0006-set-config-is-one-message-with-none-leave|robot_components 0006]]"]
tags: [decision]
---

# 0005 · The RealSense depth stream switches live: depth off restarts only this camera's pipeline without depth, colour always streams, and the plug-in owner streams only on request

## Context

Zach, 2026-12-11: "verify this works ... try doing it on the RealSense camera and see like, can we turn on and off a port
streaming basically." The contract it proves is robot_components 0006 (set_config one or many, atomic, per-field
feedback, live / restart / fixed tiers) and the design he agreed to: ports never appear or disappear; a switched-off
stream is a declared port that sends nothing; `current_config` says it is off; the diagnostics treat it as off on
purpose, not stale; `set_config` turns it back on. robot_msgs 0.37 gave CameraConfig `color_enabled` / `depth_enabled`.

Two facts of this driver shape the answer: depth is aligned onto the colour grid (`rs.align(rs.stream.color)`; every
frame's rgb and depth_m are pixel-registered and colour-sized), and librealsense fixes a pipeline's streams at
`pipeline.start` (an `rs.config` cannot gain or drop a stream while it runs). And the plugged D405's owner is
`IdleRealSenseCamera` (0004): read-only and idle unless a viewer asks (robot_drivers PEP 0006).

## Options

1. **Depth switch only; colour always on** (chosen). `DepthConfig.enabled`; the pipeline starts without the depth
   stream and frames carry no depth (`RgbdFrame.depth_m` None; the part's read is the colour Image alone).
   `color_enabled=False` is refused naming the field.
2. **Both switches, depth alone allowed**: depth would then be unaligned (its own size, 848 x 480 on a D435), a second
   shape of "depth" on the same port, and RgbdCameraComponent's `current_state` (colour) silent with depth still sent.
   Lost: two meanings for one port; nobody asked for depth without colour.
3. **Keep streaming depth, drop it host-side** (no restart): instant, but the camera keeps the USB bandwidth and the
   stereo processing; "off" would be a lie about what the device does. Lost.
4. **The plug-in owner stays read-only, stream switches only on RealSenseCameraPart**: the deployed D405 could not show
   it. Lost: Zach asked to see it on the RealSense that runs.

## Decision

- `records.py`: `DepthConfig.enabled` (default True); `RgbdConfig.streams` = (colour shape, depth shape or None); a change
  of `streams` restarts the stream (`real.py` `RealSenseCamera.apply` / `start`, `firmware_twin.py` `step(Apply)` /
  `FirmwareTwin.apply`), anything else is applied live as before. `RgbdFrame.depth_m` may be None.
- `messages.py`: CameraConfig `depth_enabled` <-> `DepthConfig.enabled`; `color_enabled` always reads True and False is
  refused ("this driver always streams colour"); `to_rgbd_frame` gives the colour Image alone when there is no depth.
- `part.py` (`RealSenseCameraPart`): declares its tiers in `settings().header.meta["apply"]` (`TIERS`): exposure /
  white balance / auto flags live (librealsense options set while streaming), `frame_rate` and `depth_enabled` restart
  (stream selection, fixed at `pipeline.start`), `color_enabled` fixed. A snapped value names the CameraConfig field.
  Options rs_option.h marks pre-stream / next-session only (depth_units, inter_cam_sync_mode, frames_queue_size,
  global_time_enabled) are not CameraConfig fields; a vendor knob for one would be restart.
- `idle.py` (`IdleRealSenseCamera`, the plug-in owner): idle = both off, and `settings()` says so. `color_enabled` /
  `depth_enabled` start `open_stream` (one `LiveStream`: 640 x 480 colour at 30 fps, plus depth aligned onto it; the
  camera's current options, nothing written; the rack bus lock exclusive around the start only), switch by stopping it
  and starting the new set, and both off returns to idle. A read polls (never blocks the 50 Hz owner): the newest
  frameset, or None when none is new. Every other field is fixed: refused by name ("a plug-in owner never writes an
  option"). Never depth without colour. `identify` is refused while it streams (read `current_state` instead).

## Consequences

- On the deployed D405: `lk` attach + `set_config(CameraConfig(color_enabled=True, depth_enabled=True))` streams;
  `depth_enabled=False` restarts this camera's pipeline with colour alone (the `depth` port sends nothing, the
  diagnostics drop the depth check); True brings depth back. The restart gap and per-port rates are measured in
  reports/media/live-config-2026-12-11/ and the report.
- The owner still never streams on its own (0004, robot_drivers PEP 0006): only a set_config starts a stream, and a
  plug-in restart is idle again.
- Accepted: exposure and the other options cannot be changed through the plug-in owner (fixed); changing them live is
  RealSenseCameraPart's (live tier), whose owner is not what robot-driver.toml launches today.
- Tests: tests/test_live_stream_switch.py (13, frozen before the build at 857c2bf).
