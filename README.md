# driver-realsense

<!-- WHY this README is light (Zach, 2026-12-10): it is the repo's map of content — what it is, how to start, where
everything else lives. Its links go to the published docs pages, so they work on GitHub and on the docs home
alike. The depth lives in docs/ (single source of truth); the docs home includes the marked sections
below verbatim (pymdownx.snippets), so they are written once. Headings are the package standard: keep them. -->

<!-- --8<-- [start:overview] -->
**RealsenseConfig in → aligned RGB + metric depth frames out, from a real Intel RealSense D4xx or its digital twin**

The Intel RealSense RGBD driver: a real pyrealsense2 backend and a **firmware twin** (the camera's onboard option table and ISP loops, as frozen data and a pure `step`) behind one API, over a plugged-in plant (the world), with passive USB + Ethernet discovery, a RobotDx diagnostics plugin and a dora-rs wrapper.

📖 **[Docs](https://zacharyyamaoka.github.io/driver-realsense/)** · [Gallery](https://zacharyyamaoka.github.io/driver-realsense/gallery/) · [Contract](https://zacharyyamaoka.github.io/driver-realsense/explanation/contract/) · [Decisions](https://zacharyyamaoka.github.io/driver-realsense/peps/)
<!-- --8<-- [end:overview] -->

## Install

<!-- --8<-- [start:install] -->
```bash
uv sync --project /home/bam/driver_realsense --extra sim            # the twin (MuJoCo scene)
uv sync --project /home/bam/driver_realsense --extra real           # the real camera (pyrealsense2==2.58.3.10794)
```
<!-- --8<-- [end:install] -->

## Quick start

<!-- --8<-- [start:quickstart] -->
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
frame (480, 640, 3) float32 luma 0.321
```
<!-- --8<-- [end:quickstart] -->

## Scope

<!-- --8<-- [start:scope] -->
**In scope:**

- One base-driver API over a real Intel RealSense D4xx (`RealSenseCamera`, pyrealsense2) and its firmware twin
  (`FirmwareTwin`, pass-1 name `RealSenseDigitalTwin`: the option table and the onboard AE/AWB loops + ISP model, over
  any `Plant`): `start`, `capture`, `apply`, `read_back`, `hardware_reset`, and the generic `conf_get(option)` /
  `conf_set(option, value)` / `conf_options()`. `open_camera("real" | "firmware_twin")` (`"twin"` still accepted).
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

- The calibrated camera model and pose-tape renderer: `generic_rgbd_camera` (still in bam_ws; a path source here).
- Which part a camera is, its datasheet specs: robotparts `parts/realsense-*` (this driver never imports robotparts).
- Point clouds, filters, multi-camera sync, IMU streams.
- Physics: the world a twin looks at is robot_models' (`Plant` plug). The MuJoCo sort cell in `mujoco_scene.py`
  **moves to robot_models**; it sits here behind the plug until then.
<!-- --8<-- [end:scope] -->

## API

<!-- --8<-- [start:api] -->
Every part has the same four things (Zach, 2026-12-10: "each thing will have a state, and configuration, and logs and
utilities"). Same calls on `RealSenseCamera` and `FirmwareTwin`.

### State

- `capture() -> RgbdFrame` (aligned `rgb` uint8 + `depth_m` float32 m, `actual_exposure`, `actual_gain`);
  `capture_snapshot(WorldSnapshot)` on the twin (someone else's clock).
- `read_back() -> RealsenseConfig`: what the device actually holds (auto loops report what they chose).
- `description`: kind, serial, firmware, USB link, colour intrinsics. Firmware twin: `FirmwareTwin.state`
  (`FirmwareState`). Passive: `discover() -> list[DeviceAddress]`.

### Configuration

- `start(config)` / `apply(config)` with `RealsenseConfig` (native D435 units); `conf_get` / `conf_set` /
  `conf_options` per option, accept / reject / snap as librealsense does (docs/peps/0002).
- As data: `step(state, ConfSet("color.gain", 40))`. As robot_msgs: `messages.to_camera_settings` /
  `from_camera_settings`.

### Logs

- RobotDx records (`python -m driver_realsense.diagnostics diagnose`): identity, firmware vs recommended, USB link,
  setup checks, one row per stream; JSON lines (`diagnostics-record/0`).
- Conf sessions (`replay.record`, `tools/record_conf_session.py`): every write with the camera's reply, as JSON lines.
- Depth captures (`depth_capture.record_depth_capture`).

### Utilities

- RobotDx actions: `check_comms`, `check_firmware`, `update_firmware`, `calibrate`, `reboot`, and `open_console`
  (the vendor's `realsense-viewer`, run only while no other process holds a RealSense: the `camera_free` gate).
- `hardware_reset()`; `verify.measure_fps` / `settle`; `vendor_tool` (reads `rs-enumerate-devices`).
<!-- --8<-- [end:api] -->

## Success ladder

<!-- --8<-- [start:ladder] -->
Each rung's oracle is never this package's own code. Order from Zach's daily note, 2026-12-10 ("So we build this first
as robotdx builds ontop of that").

| Rung | What passes | Oracle | Status |
|---|---|---|---|
| D0 vendor only | `examples/00_vendor_only.py`: pyrealsense2 alone lists, sets an option, reads it back, takes a frame | the SDK | written, not run on hardware |
| D1 our driver | the real driver reads what `rs-enumerate-devices -s / -o` reads (`tests/test_vendor_tool.py`, gated `DRIVER_REALSENSE_REAL=1`); robot_msgs `CameraSettings` / robot_models `RgbdFrame` <-> driver types and back, exactly (`tests/test_discovery_and_messages.py`) | the vendor tool; robot_msgs / robot_models types | round trips green; vendor comparison written, not run on hardware (the `-o` parser is tested on a written sample only) |
| D2 firmware twin | a recorded real session replays with every accept / reject / clamp and read-back identical; physics not compared (`replay.py`, `tests/test_replay.py`) | the real camera's recorded replies (`docs/evidence/`) | green on the one real recording on disk (rack D435, fw 5.15.1: start, apply, read-back of 10 fields; no rejects or clamps in it). Recorder `tools/record_conf_session.py` ready, not run |
| D3 like_keras component | robotparts PEP 0010 component gates | like_keras | not started (status only) |
| D4 RobotDx | plug it in and every tab fills: State, Config, Log, Utilities (+ a Command tab) | the RobotDx page | plugin records parse with io-diagnostics' contract and its loader accepts `robotdx/intel_rgbd.toml` (fixtures); io-diagnostics plugins.d runs it since ba04407; not seen live (no RealSense on this machine); Config / Command tabs not wired |
<!-- --8<-- [end:ladder] -->

**Left:** the MuJoCo plant moves to robot_models; a real probe recording (rejects + clamps) for D2; D0/D1 on a
camera; D555 over Ethernet untested (no device), and RealSense's own vendor id 0x38E5 cannot be a `MATCHES` pattern
until robot_msgs `Usb` takes a wildcard product id; diagnostics still claims `usb 8086:0b*` while `discover()` is wider;
RobotDx reads the device directly (`TODO(robotdx-via-like_keras)`); the Command tab.

## Docs

<!-- --8<-- [start:docs-map] -->
| | |
|---|---|
| [Tutorial](https://zacharyyamaoka.github.io/driver-realsense/tutorial/) | learn it by doing, simple → complex (the gallery, in order) |
| [How-to](https://zacharyyamaoka.github.io/driver-realsense/how-to/) | recipes for one goal each |
| [Reference](https://zacharyyamaoka.github.io/driver-realsense/reference/) | the API, generated from the code |
| [Explanation](https://zacharyyamaoka.github.io/driver-realsense/explanation/) | why: the [contract](https://zacharyyamaoka.github.io/driver-realsense/explanation/contract/), the [decisions](https://zacharyyamaoka.github.io/driver-realsense/peps/) |
<!-- --8<-- [end:docs-map] -->

## Decisions

One record per real decision, in [`docs/peps/`](docs/peps/) (newest first; all of them on the
[docs site](https://zacharyyamaoka.github.io/driver-realsense/peps/)).

<!-- package-graph:decisions — generated from docs/peps frontmatter by tools/package_graph.py -->
- [0003 · The twin is a firmware twin with a pure step core; the world is a plant plug owned by robot_models](docs/peps/0003-firmware-twin-pure-core-plant-plug.md) — accepted, 2026-12-10
- [0002 · conf_set snaps to the step host-side and refuses out-of-range, on both backends](docs/peps/0002-conf-set-snaps-host-side-and-refuses-out-of-range.md) — accepted, 2026-12-10
- [0001 · driver-realsense follows the package standard (package_template)](docs/peps/0001-adopt-the-package-standard.md) — accepted, 2026-12-10
<!-- /package-graph:decisions -->

## Built on

<!-- --8<-- [start:built-on] -->
<!-- package-graph:built-on — generated from package.toml by tools/package_graph.py; edit package.toml -->
| Part | Kind | Used for |
|---|---|---|
| [pyrealsense2](https://github.com/IntelRealSense/librealsense) | stock | the real camera (pinned 2.58.3.10794) |
| [mujoco](https://mujoco.org/) | stock | rendering the twin's scene |
| [dora-rs](https://dora-rs.ai/) | stock | the always-on network node (0.5.0) |
| [numpy](https://numpy.org/) | stock | frames and the ISP model |
<!-- /package-graph:built-on -->
<!-- --8<-- [end:built-on] -->

## Used by

<!-- --8<-- [start:used-by] -->
<!-- package-graph:used-by — generated from the other packages' built_on by tools/package_graph.py; never hand-edit -->
_No package under the scanned roots lists this one in its `built_on` yet._
<!-- /package-graph:used-by -->
<!-- --8<-- [end:used-by] -->

## License

MIT
