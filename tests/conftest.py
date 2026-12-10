import os

# WHY before anything imports mujoco: EGL gives robot_models' MujocoScene an OpenGL context with no display (the GPU
# outside the sandbox, Mesa's software renderer inside it), so the twin's default scene takes its fast path and
# tests/_gl_oracle.py (MuJoCo's own renderer, the second ruler) can run. A caller-set MUJOCO_GL still wins.
os.environ.setdefault("MUJOCO_GL", "egl")
# WHY Agg: the gallery examples end in plt.show() (every card is a figure); tests run them, and an interactive backend
# would open a window and block the run.
os.environ.setdefault("MPLBACKEND", "Agg")

import pytest  # noqa: E402

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

from driver_realsense import RealSenseCamera, RealSenseDigitalTwin  # noqa: E402
from driver_realsense.mujoco_scene import OwnedMujocoScene  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _real_gate import DEVICE_SERIALS, SKIP_REASON  # noqa: E402

_REAL = pytest.param(
    "real",
    marks=pytest.mark.skipif(not DEVICE_SERIALS, reason=SKIP_REASON),
)


@pytest.fixture(scope="session")
def shared_scene():
    scene = OwnedMujocoScene()
    yield scene
    scene.close()


@pytest.fixture(params=["twin", _REAL])
def sensor(request, shared_scene):
    """The same contract suite runs against the twin and the physical D435."""

    if request.param == "twin":
        built = RealSenseDigitalTwin(shared_scene)
    else:
        built = RealSenseCamera(DEVICE_SERIALS[0])
    yield built
    built.stop()


@pytest.fixture
def twin(shared_scene):
    return RealSenseDigitalTwin(shared_scene)
