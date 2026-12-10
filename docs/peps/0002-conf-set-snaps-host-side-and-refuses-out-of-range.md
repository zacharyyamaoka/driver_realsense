---
type: decision
id: "0002"
title: "conf_set snaps to the step host-side and refuses out-of-range, on both backends"
package: driver-realsense
status: accepted
date: 2026-12-10
decided_by: agent (lift of bam_ws intel_rgbd), for Zach's goal
supersedes:
superseded_by:
related: ["[[Decisions/robotparts/0008-part-model-driver|robotparts 0008]]"]
tags: [decision]
---

# 0002 · conf_set snaps to the step host-side and refuses out-of-range, on both backends

## Context

Zach, 2026-12-10: every driver has the real thing and a simulated version that behaves the same, "including setting
config and having it accept/reject/update internally as the device does". The real driver already snapped values to
the device grid before writing (`RealSenseCamera._push_sensor_options`), and librealsense refuses out-of-range writes
and, for some options, off-step writes.

## Options

- Pass values straight to librealsense on the real side, and model librealsense's per-option behaviour in the twin:
  the twin would need a rule per option nobody has measured.
- Clamp out-of-range values (what the config push does after `RgbdConfig` validation): hides caller mistakes, and
  the device itself does not clamp.
- **One host-side rule** (`options.quantize_checked`) used by both: refuse out of range, snap to the step.

## Decision

The third. The real backend applies it to the device's own `get_option_range`; the twin to its option table.

## Consequences

The twin and the camera answer `conf_set` the same way by construction; the only thing left to verify on hardware is
the table's numbers, which `tests/test_options_contract.py::test_verified_rows_match_the_device_table` does with
`DRIVER_REALSENSE_REAL=1`.
