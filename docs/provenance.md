# Provenance: lifted from bam_ws `intel_rgbd`

Every file below was copied with `git show 0ef98e96334974af52d77eac6d4fa386dd4d5134:<source>` from
`/home/bam/bam_ws` (branch `main`, HEAD `0ef98e963`, 2026-12-10; the bam_ws working copy of each file equalled HEAD).
The "last change" column is the bam_ws commit that last touched the file. bam_ws itself was not edited.

**What changed in the copy, everywhere:** the import name `intel_rgbd` → `driver_realsense`, the distribution
`intel-rgbd` → `driver-realsense`, and `cd ~/bam_ws/src/core/mdp/agent/sensors/intel_rgbd` → `cd ~/driver_realsense`
in docstrings. **Kept on purpose:** the RobotDx plugin id `PLUGIN = "intel_rgbd"` (robotparts parts and
io-diagnostics key on it), the cache folders `~/.cache/intel_rgbd/…` (shared firmware cache), and the depth-capture
schema id `intel_rgbd.depth_capture/1` (files on /archive carry it).

| Source (`bam_ws/src/core/mdp/agent/sensors/intel_rgbd/…`) | Last change | Here | Further edits |
|---|---|---|---|
| `src/intel_rgbd/__init__.py` | `2ea054291` | `src/driver_realsense/__init__.py` | exports the option API, `RealsenseConfig`, `open_camera` |
| `src/intel_rgbd/records.py` | `9325f2ee3` | `src/driver_realsense/records.py` | `RealsenseConfig = RgbdConfig` alias |
| `src/intel_rgbd/real.py` | `ea6ea7faa` | `src/driver_realsense/real.py` | `model=` keyword + model check; `conf_get/conf_set/conf_options`; colour-sensor fallback for a one-module camera; `description.kind` from the device's model word |
| `src/intel_rgbd/twin.py` | `2ea054291` | `src/driver_realsense/twin.py` | became `firmware_twin.py` (passes 2-3 below); `twin.py` is an alias module |
| `src/intel_rgbd/isp.py` | `76fc593cc` | `src/driver_realsense/isp.py` | `color_pipeline` split (`develop_color`, pass 3); made fast, byte-identical (pass 4) |
| `src/intel_rgbd/mujoco_scene.py` | `9325f2ee3` | `src/driver_realsense/mujoco_scene.py` | rewritten over robot_models' `MujocoScene` (passes 3-4) |
| `src/intel_rgbd/scenes/sort_cell.xml` | `76fc593cc` | `src/driver_realsense/scenes/sort_cell.xml` | none |
| `src/intel_rgbd/verify.py` | `76fc593cc` | `src/driver_realsense/verify.py` | none |
| `src/intel_rgbd/depth_capture.py` | `b1c67bad1` | `src/driver_realsense/depth_capture.py` | schema id kept (see above) |
| `src/intel_rgbd/diagnostics.py` | `e1d8e93eb` | `src/driver_realsense/diagnostics.py` | plugin id and cache paths kept (see above) |
| `tests/conftest.py` | `76fc593cc` | `tests/conftest.py` | real half gated by `DRIVER_REALSENSE_REAL=1` (tests/_real_gate.py); the SDK is not asked for devices otherwise |
| `tests/test_real.py` | `76fc593cc` | `tests/test_real.py` | same gate |
| `tests/test_contract.py` | `76fc593cc` | `tests/test_contract.py` | none |
| `tests/test_twin.py` | `76fc593cc` | `tests/test_twin.py` | none |
| `tests/test_isp.py` | `76fc593cc` | `tests/test_isp.py` | none |
| `tests/test_records.py` | `76fc593cc` | `tests/test_records.py` | none |
| `tests/test_push_options.py` | `ea6ea7faa` | `tests/test_push_options.py` | none |
| `tests/test_depth_capture.py` | `62d5875aa` | `tests/test_depth_capture.py` | none |
| `tests/test_h3_camera_hardening.py` | `ffcf18439` | `tests/test_h3_camera_hardening.py` | none |
| `tests/test_shared_camera_model.py` | `7631710f5` | `tests/test_shared_camera_model.py` | none |
| `tests/test_diagnostics_plugin.py` | `e1d8e93eb` | `tests/test_diagnostics_plugin.py` | `test_the_plugin_declaration_runs_this_module_at_its_period` skips while io-diagnostics' plugins.d/intel_rgbd.toml still runs the bam_ws module (callers not switched) |
| `examples/capture_gallery.py` | `76fc593cc` | `examples/capture_gallery.py` | none (writes out/gallery/, gitignored) |
| `DATASHEET.md` | `76fc593cc` | `DATASHEET.md` | none (describes the intel_rgbd surface; the option API is in README + docs/explanation/contract.md) |
| `docs/Log.md` | `76fc593cc` | `docs/history/Log.md` | none |
| `README.md` | `ea6ea7faa` | `docs/history/intel_rgbd-README.md` | none |

**Not lifted:** `pyproject.toml` / `uv.lock` (rewritten for this package), `out/gallery/` (16 MB of generated frames,
untracked in bam_ws), `dist/`. The bam_ws shared camera package (calibrated model + OpenGL pose renderer) was used
through a `[tool.uv.sources]` path until 2026-12-10, then dropped: robot_models' `PinholeCameraModel` +
`MujocoScene` replace it (0.6.0, now 0.7.0) (docs/peps/0003), and GitHub CI could not fetch a path into private bam_ws.

**New here (not in bam_ws):** `options.py`, `driver.py`, `protocol.py`, `dora_node.py`, `gateway.py` and `cli.py`
(the last two from robotparts `templates/dora_driver/example_driver/` at robotparts HEAD
`bbf4a3f`, renamed), `dataflow.yml`, `bin/`, `tests/_real_gate.py`, `tests/test_options_contract.py`,
`tests/test_twin_options.py`, `tests/test_dora_service.py`, `examples/plot_01_twin_quickstart.py`.

## Pass 2 (2026-12-10): firmware twin, plant plug, discovery, ladder, RobotDx

From Zach's seven decisions (coordinator brief, 2026-12-10). Nothing was lifted; everything below is new or reshaped.

- `twin.py` -> `firmware_twin.py` (`FirmwareTwin`, the pure `step` / `auto_step` core and its frozen types);
  `twin.py` is now an alias module (`RealSenseDigitalTwin = FirmwareTwin`). `options.py` gained the pure
  `write_option` / `couple` / `default_values`; `OptionTable` delegates to them. `real.py` reads its push order
  (`COLOR_OPTIONS`, `DEPTH_OPTIONS`) from `firmware_twin.py`.
- **Behaviour change:** the twin's `read_back()` folds the option values back into the config (as the real one reads
  the device), so a coupling shows in it. No existing test changed or was weakened.
- New: `plant.py`, `messages.py`, `discovery.py`, `replay.py`, `vendor_tool.py`, `robotdx/intel_rgbd.toml`,
  `examples/00_vendor_only.py`, `tools/record_conf_session.py`, `tools/extract_gallery_session.py`, and tests
  `test_firmware_twin.py`, `test_discovery_and_messages.py`, `test_replay.py`, `test_vendor_tool.py`,
  `test_robotdx_declaration.py`. Decision record: `docs/peps/0003-firmware-twin-pure-core-plant-plug.md`.
- `docs/evidence/2026-08-22-d435-gallery-readback.jsonl`: reconstructed by `tools/extract_gallery_session.py` from
  bam_ws `src/core/mdp/agent/sensors/intel_rgbd/out/gallery/index.html` (untracked there; sha256 `609f3fac…6c6d`,
  written 2026-08-22 on the rack D435 044322072026, fw 5.15.1): the REAL read-back column of its "requested vs read
  back" table. Only the final read-back of ten fields survives in that file, so that is all the session claims.
- `mujoco_scene.py` is unchanged in behaviour and marked `MOVES_TO = "robot_models"`.

## Pass 3 (2026-12-10): robot_models 0.6.0 physics (its PEP 0008), D3 outside, shared rulers

- `plant.py` removed: `Plant` / `SceneSource` -> robot_models `Scene`; `IdealCameraPlant` -> robot_models
  `IdealScene`; the twin takes `model=` (robot_models `PinholeCameraModel`) and `scene=`; the product word moved to
  `product=` (a word passed as `model=` still works). `isp.color_pipeline` split: the sensor stage is robot_models'
  `PinholeCameraModel.render`, the rest is `isp.develop_color` (firmware).
- `mujoco_scene.py`: `MuJoCoRgbdScene` (OpenGL, the bam_ws camera package's pose renderer) -> `OwnedMujocoScene`
  (robot_models `MujocoScene` subclass: owned world clock, boot keyframe, calibrated mount, fovy lens). The bam_ws
  path dependency is gone from pyproject, uv.lock, src, tests and docs.
- New: `part.py` (`RealSenseCameraPart`), `examples/plot_02_like_keras_component.py`, `tests/test_driver_rulers.py`,
  `tests/test_like_keras_example.py`, `tests/_ray_oracle.py` (the scene tests' ruler, replacing the OpenGL one).

## Pass 4 (2026-12-10): robot_models 0.7.0, the fast ISP, gallery figures — the current state

- **Physics:** robot_models 0.7.0 at git rev `85069a7` (`pyproject.toml` `[tool.uv.sources]`). The twin is
  `FirmwareTwin(scene=..., model=..., product=...)`: `model=` a `PinholeCameraModel` (a same-aspect calibration streams
  through its `scaled_to`), `scene=` a robot_models `Scene`, default `OwnedMujocoScene` over robot_models' `MujocoScene`
  (OpenGL when a context exists, e.g. `MUJOCO_GL=egl`, else a threaded CPU ray cast). `place_bodies` is gone
  (robot_models places the world).
- **ISP:** `isp.develop_color` / `depth_pipeline` run the same float32 operations in the same order, in place and in
  cache-sized row blocks; `estimate_white_balance_k` reads a once-computed gains table. Every output byte is the old
  one's (`tests/test_isp_parity.py` against `tests/_isp_reference.py`, the frozen ab057b1 module).
- **Noise drawn ahead:** the next frame's read, shot and stereo noise (~1.2 M normals + 0.3 M uniforms at 640x480,
  the floor a byte-identical ISP cannot go below) is drawn on a worker thread while the current frame is developed
  (`noise_ahead.py`); the same stream, so the same bytes and the same generator state after `stop()`.
- **Frame times** (2026-12-10, 640x480 manual, scene cached, best of batches, load average 60-185 on 24 threads):
  capture thread 7.4-9.3 ms CPU (was 25-26: the whole frame on one thread), noise worker 11-14 ms, process 19-23 ms
  CPU; with the MuJoCo scene under `MUJOCO_GL=egl` the whole capture is 30-33 ms process CPU. 1280x720: capture
  thread 27-30 ms, process 66-70 ms (was 71). Rulers: `tests/test_twin_cpu_budget.py` (each stage <= 20 ms, process
  <= 33.3 ms per 640x480 frame). The wall-clock 30 fps tests swing with load: all three passed once at load 57,
  missed at 61-160 (1.8-20 fps).
- **Gallery:** from package_template 6973038 + ce236f3: `tools/mkdocs_hooks/gallery_cards.py` (an example with no
  figure fails the strict build), the card CSS, `mkdocs.yml` gallery settings (`FileNameSortKey`, 800x500 thumbnails,
  `00_vendor_only.py` and `capture_gallery.py` kept out: both need the device), matplotlib in the docs group. Both
  examples end in a figure; `tests/test_docs_build.py` runs `mkdocs build --strict`.
