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
| `src/intel_rgbd/twin.py` | `2ea054291` | `src/driver_realsense/twin.py` | `model=` keyword; option table; `start/apply` push through it in the real order; `conf_get/conf_set/conf_options`; reset reverts the table |
| `src/intel_rgbd/isp.py` | `76fc593cc` | `src/driver_realsense/isp.py` | none |
| `src/intel_rgbd/mujoco_scene.py` | `9325f2ee3` | `src/driver_realsense/mujoco_scene.py` | none |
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
untracked in bam_ws), `dist/`. `generic_rgbd_camera` stays in bam_ws and is used through a `[tool.uv.sources]` path.

**New here (not in bam_ws):** `options.py`, `driver.py`, `protocol.py`, `dora_node.py`, `gateway.py` and `cli.py`
(the last two from robotparts `templates/dora_driver/example_driver/` at robotparts HEAD
`bbf4a3f`, renamed), `dataflow.yml`, `bin/`, `tests/_real_gate.py`, `tests/test_options_contract.py`,
`tests/test_twin_options.py`, `tests/test_dora_service.py`, `examples/plot_01_twin_quickstart.py`.
