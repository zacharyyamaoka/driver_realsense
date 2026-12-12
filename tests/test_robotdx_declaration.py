"""The RobotDx declaration this package carries (robotdx/intel_rgbd.toml) loads in io-diagnostics' own loader and
runs this package's diagnostics module; the vendor console is an action behind the camera_free gate.

io-diagnostics is read, never edited: the loader runs in a subprocess from its checkout.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from driver_realsense import diagnostics

ROOT = Path(__file__).resolve().parents[1]
DECLARATION = ROOT / "robotdx" / "intel_rgbd.toml"


def _main_checkout(root: Path) -> Path:
    """The checkout the declaration deploys from: this repo's main working tree (a worktree's is the one it hangs off).
    WHY derived, not /home/bam/driver_realsense (2026-12-12): the suite runs from any checkout; the declaration names
    the main one, which a worktree reaches through git's common dir."""
    try:
        common = subprocess.run(["git", "-C", str(root), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                                capture_output=True, text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return root  # not a git checkout (an unpacked sdist): the declaration must name this tree itself
    return Path(common).parent


MAIN = _main_checkout(ROOT)
IO_DIAGNOSTICS = Path("/home/bam/io-diagnostics")


def test_the_declaration_runs_this_package_at_the_promised_period():
    declared = tomllib.loads(DECLARATION.read_text())
    assert declared["name"] == diagnostics.PLUGIN == "intel_rgbd"
    command = declared["command"]
    assert command[-3:] == ["python", "-m", "driver_realsense.diagnostics"]
    assert Path(command[command.index("--project") + 1]) == MAIN == Path(declared["cwd"])
    assert declared["period_s"] == diagnostics.DIAGNOSE_PERIOD_S and declared["timeout_s"] > 0


def test_io_diagnostics_own_loader_accepts_the_declaration(tmp_path):
    if not (IO_DIAGNOSTICS / "io_diagnostics" / "plugins.py").is_file():
        pytest.skip("io-diagnostics is not on this machine")
    (tmp_path / "intel_rgbd.toml").write_text(DECLARATION.read_text())
    probe = (
        "import json, sys; sys.path.insert(0, sys.argv[1]);"
        "from pathlib import Path; from io_diagnostics.plugins import load_plugins;"
        "specs, problems = load_plugins(Path(sys.argv[2]));"
        "print(json.dumps({'problems': problems, 'specs': [[s.name, list(s.command), str(s.cwd), s.enabled] for s in specs]}))"
    )
    completed = subprocess.run([sys.executable, "-c", probe, str(IO_DIAGNOSTICS), str(tmp_path)],
                               capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stderr
    loaded = json.loads(completed.stdout)
    assert loaded["problems"] == []
    [[name, command, cwd, enabled]] = loaded["specs"]
    assert name == "intel_rgbd" and command[-1] == "driver_realsense.diagnostics" and cwd == str(MAIN) and enabled


def test_open_console_is_an_action_behind_the_camera_free_gate():
    action = diagnostics.ACTION_BY_NAME["open_console"]
    assert "realsense-viewer" in action["description"]
    assert diagnostics.CAMERA_FREE in action["preconditions"]
    described = {entry["name"]: entry for entry in diagnostics.describe()["actions"]}
    assert "open_console" in described
