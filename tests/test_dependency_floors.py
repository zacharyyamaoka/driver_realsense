"""The sim extra must not let robot_models fall below the runtime floor.

WHY (2026-12-10): the runtime dependency and the robot-models extra moved to robot-models-lib>=0.9.0 (camera_model
signature, PEP 0013) while `sim` still said >=0.8.0, so `pip install driver_realsense[sim]` advertised a floor the
twin cannot run on.
"""

import re
import tomllib
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def robot_models_floor(requirements: list[str]) -> tuple[int, ...]:
    floors = [
        tuple(int(part) for part in match.group(1).split("."))
        for requirement in requirements
        if (match := re.fullmatch(r"robot-models-lib(?:\[[^\]]*\])?>=([0-9.]+)", requirement.replace(" ", "")))
    ]
    assert len(floors) == 1, f"expected exactly one robot-models-lib>= requirement in {requirements}"
    return floors[0]


def test_sim_extra_robot_models_floor_matches_runtime_floor():
    project = tomllib.loads(PYPROJECT.read_text())["project"]
    runtime_floor = robot_models_floor(project["dependencies"])
    sim_floor = robot_models_floor(project["optional-dependencies"]["sim"])
    assert sim_floor >= runtime_floor, f"sim extra floor {sim_floor} is below runtime floor {runtime_floor}"


def test_every_extra_and_dev_group_keeps_robot_models_at_the_runtime_floor():
    data = tomllib.loads(PYPROJECT.read_text())
    project = data["project"]
    runtime_floor = robot_models_floor(project["dependencies"])
    groups = {f"extra {name}": requirements for name, requirements in project["optional-dependencies"].items()}
    groups.update({f"group {name}": requirements for name, requirements in data.get("dependency-groups", {}).items()})
    for where, requirements in groups.items():
        strings = [requirement for requirement in requirements if isinstance(requirement, str)]
        if any(requirement.replace(" ", "").startswith("robot-models-lib") for requirement in strings):
            floor = robot_models_floor([r for r in strings if r.replace(" ", "").startswith("robot-models-lib")])
            assert floor >= runtime_floor, f"{where} floor {floor} is below runtime floor {runtime_floor}"
