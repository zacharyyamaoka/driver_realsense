# driver-realsense

<!-- WHY this README is light (Zach, 2026-12-10): it is the repo's map of content — what it is, how to start, where
everything else lives. Its links go to the published docs pages, so they work on GitHub and on the docs home
alike. The depth lives in docs/ (single source of truth); the docs home includes the marked sections
below verbatim (pymdownx.snippets), so they are written once. Headings are the package standard: keep them. -->

<!-- --8<-- [start:overview] -->
**RealsenseConfig in → aligned RGB + metric depth frames out, from a real Intel RealSense D4xx or its digital twin**

The Intel RealSense RGBD driver: a real pyrealsense2 backend and a MuJoCo digital twin behind one API, with a generic option table (conf_get / conf_set) that accepts, rejects and quantizes like librealsense, and a dora-rs wrapper.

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
from driver_realsense import OptionOutOfRangeError, RealSenseDigitalTwin, RealsenseConfig

camera = RealSenseDigitalTwin(model="D435")  # or RealSenseCamera(): same calls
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

- One base-driver API over a real Intel RealSense D4xx (`RealSenseCamera`, pyrealsense2) and its digital twin
  (`RealSenseDigitalTwin`, a modeled colour/depth ISP over a MuJoCo or any `SceneSource` scene): `start`, `capture`,
  `apply`, `read_back`, `hardware_reset`, and the generic `conf_get(option)` / `conf_set(option, value)` /
  `conf_options()`.
- The option table (`options.py`): range, step, default, read-only and coupling per sensor per model. The twin
  accepts, rejects and quantizes from it; the real backend applies the same rule to the device's own ranges.
- The dora-rs wrapper (`dora_node.py` Service + thin loop, `protocol.py`, `gateway.py`, `cli.py`, `dataflow.yml`):
  `rgb` / `depth` images with dora-hub metadata, `state`, `health`, `reply`.
- The RobotDx diagnostics plugin (`diagnostics.py`, plugin id `intel_rgbd`) and the depth-capture recorder.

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
<!-- --8<-- [end:scope] -->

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
