import pytest

import sys
from pathlib import Path

from driver_realsense import RealSenseCamera, RealSenseDigitalTwin
from driver_realsense.mujoco_scene import OwnedMujocoScene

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
