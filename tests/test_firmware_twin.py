"""The firmware twin's pure core: data in, data out, no scene, no clock (Zach, 2026-12-10: "we want to follow like
functional programming so really the contract than is just like the data types that the driver needs to accept and
produce?").

The twin copies what runs ON the camera: the option table (range, step, refusals, couplings) and the ISP's onboard
loops (auto exposure, auto white balance). Everything here runs without a scene, a renderer or a sleep.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from driver_realsense import (
    FirmwareTwin,
    OptionOutOfRangeError,
    RealSenseDigitalTwin,
    RealsenseConfig,
    Scene,
    open_camera,
)
from driver_realsense import firmware_twin as fw

MANUAL = RealsenseConfig().manual()


class FlatScene:
    """A robot_models Scene: uniform grey (128 in sRGB, read at the D435's default exposure) on a plane 1.0 m away."""

    def look(self, camera, camera_pose=None):
        from robot_models.sensors.camera_model import SceneView

        shape = (camera.height, camera.width)
        return SceneView(radiance=np.full((*shape, 3), (128 / 255) ** 2.2), depth_m=np.full(shape, 1.0))

    def default_camera(self, width, height, **others):
        from robot_models.sensors.camera_model import PinholeCameraModel

        return PinholeCameraModel(width, height, 600.0, 600.0, width / 2, height / 2, **others)


def started(model="D435", config=MANUAL):
    state, reply = fw.step(fw.initial_state(model), fw.Start(config))
    assert reply.ok, reply
    return state


# ---- names: firmware twin, old names still importable ------------------------------------------------------------
def test_the_firmware_twin_is_the_class_the_old_name_points_at():
    assert RealSenseDigitalTwin is FirmwareTwin
    from driver_realsense import twin

    assert twin.Scene is Scene  # the physics plug is robot_models' Scene (was this driver's Plant)
    assert twin.RealSenseDigitalTwin is FirmwareTwin and twin.quantize_config is fw.quantize_config


@pytest.mark.parametrize("backend", ["firmware_twin", "twin"])
def test_open_camera_takes_firmware_twin_and_keeps_twin_as_an_alias(backend):
    camera = open_camera(backend, scene=FlatScene(), model="D405")
    assert isinstance(camera, FirmwareTwin) and camera.model == "D405"


# ---- the data types are frozen -----------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "value",
    [
        fw.initial_state("D435"),
        fw.ConfSet("color.gain", 3),
        fw.ConfGet("color.gain"),
        fw.Start(MANUAL),
        fw.Apply(MANUAL),
        fw.Stop(),
        fw.HardwareReset(),
        fw.Reply(fw.Stop()),
        fw.Fault("OptionOutOfRange", "x"),
    ],
)
def test_every_contract_type_is_a_frozen_dataclass(value):
    assert dataclasses.is_dataclass(value) and type(value).__dataclass_params__.frozen
    names = [field.name for field in dataclasses.fields(value)] or ["anything"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(value, names[0], None)


def test_state_option_values_cannot_be_mutated_in_place():
    state = fw.initial_state("D435")
    with pytest.raises(TypeError):
        state.options[("color", "gain")] = 1.0  # type: ignore[index]


# ---- step: pure, refusals are data ---------------------------------------------------------------------------------
def test_step_never_mutates_its_input_and_returns_the_held_value():
    before = started()
    after, reply = fw.step(before, fw.ConfSet("color.white_balance", 3005))
    assert reply.ok and reply.value == 3000.0
    assert after.options[("color", "white_balance")] == 3000.0
    assert before == started()  # the input state is untouched
    assert fw.step(before, fw.ConfGet("color.white_balance"))[1].value == before.options[("color", "white_balance")]


def test_a_refused_write_is_a_fault_in_the_reply_and_the_state_is_unchanged():
    state = started()
    after, reply = fw.step(state, fw.ConfSet("color.gain", 500))
    assert not reply.ok and reply.fault.code == "OptionOutOfRange" and "outside [0, 128]" in reply.fault.message
    assert after == state
    with pytest.raises(OptionOutOfRangeError):
        reply.fault.raise_()


@pytest.mark.parametrize(
    "command,code",
    [
        (fw.ConfSet("depth.asic_temperature", 1), "OptionReadOnly"),
        (fw.ConfSet("depth.no_such_option", 1), "OptionNotSupported"),
        (fw.ConfSet("exposure", 100), "OptionAmbiguous"),
        (fw.ConfSet("color.gain", float("nan")), "OptionOutOfRange"),
    ],
)
def test_every_refusal_has_a_code(command, code):
    assert fw.step(started(), command)[1].fault.code == code


def test_nothing_but_start_and_reset_works_before_the_stream_starts():
    state = fw.initial_state("D435")
    for command in (fw.ConfGet("color.gain"), fw.ConfSet("color.gain", 3), fw.Apply(MANUAL)):
        after, reply = fw.step(state, command)
        assert reply.fault.code == "NotStreaming" and after == state


def test_coupling_laser_power_reenables_the_emitter():
    state = started(config=MANUAL.with_depth(emitter_enabled=False))
    assert state.options[("depth", "emitter_enabled")] == 0.0
    state, reply = fw.step(state, fw.ConfSet("laser_power", 200))
    assert reply.value == 210.0 and state.options[("depth", "emitter_enabled")] == 1.0


def test_start_pushes_in_the_real_order_so_emitter_off_is_the_last_word():
    state = started(config=MANUAL.with_depth(laser_power=300, emitter_enabled=False))
    assert state.options[("depth", "laser_power")] == 300.0
    assert state.options[("depth", "emitter_enabled")] == 0.0


def test_hardware_reset_reverts_every_option_and_stops_the_stream():
    state = started(config=MANUAL.with_color(exposure=250))
    state, reply = fw.step(state, fw.HardwareReset())
    assert reply.ok and not state.streaming and state.config is None
    assert state.options == fw.initial_state("D435").options


def test_apply_with_a_new_stream_shape_says_it_restarted():
    state = started()
    _, same = fw.step(state, fw.Apply(MANUAL.with_color(gain=10)))
    _, shape = fw.step(state, fw.Apply(MANUAL.with_color(width=1280, height=720)))
    assert same.ok and not same.restarted and shape.ok and shape.restarted


# ---- the onboard loops ---------------------------------------------------------------------------------------------
def test_auto_exposure_is_a_pure_step_toward_the_target():
    auto = RealsenseConfig()  # auto exposure + auto white balance
    state = started(config=auto)
    dark = np.full((8, 8, 3), 0.01)
    after, exposure, white_balance_k = fw.auto_step(state, dark, auto.color)
    assert exposure == state.auto_exposure  # this frame used the value the loop held
    assert after.auto_exposure > state.auto_exposure  # and the loop opens up for the next one
    assert 2800.0 <= white_balance_k <= 6500.0
    again = fw.auto_step(state, dark, auto.color)
    assert again[0] == after and again[1:] == (exposure, white_balance_k)  # same in, same out


def test_manual_exposure_bypasses_the_loop():
    state = started()
    after, exposure, white_balance_k = fw.auto_step(state, np.full((4, 4, 3), 0.5), MANUAL.color)
    assert (exposure, white_balance_k) == (MANUAL.color.exposure, MANUAL.color.white_balance_k)
    assert after.auto_exposure == state.auto_exposure


# ---- the class is a thin shell over step ---------------------------------------------------------------------------
def test_the_class_state_is_what_step_returns():
    camera = FirmwareTwin(FlatScene())
    camera.start(MANUAL)
    expected, _ = fw.step(fw.step(fw.initial_state("D435"), fw.Start(MANUAL))[0], fw.ConfSet("color.gain", 40))
    camera.conf_set("color.gain", 40)
    assert camera.state.options == expected.options and camera.state.config == expected.config


# ---- the model and the scene are plugs; physics is robot_models' --------------------------------------------------
def test_robot_models_ideal_scene_is_a_scene_the_firmware_twin_develops():
    pytest.importorskip("robot_models")
    from driver_realsense import IdealScene

    scene = IdealScene(depth_m=0.7)
    assert isinstance(scene, Scene)
    camera = FirmwareTwin(scene)
    camera.start(MANUAL.with_color(width=64, height=48).with_depth(width=64, height=48))
    frame = camera.capture()
    assert frame.rgb.shape == (48, 64, 3)
    valid = frame.depth_m[frame.depth_m > 0]
    assert valid.size and abs(float(np.median(valid)) - 0.7) < 0.02
    assert camera.description.color_intrinsics.width == 64


def test_the_mujoco_scene_is_robot_models_mujoco_scene():
    # WHY this replaced "is marked as moving to robot_models": it moved (PEP 0008); what stays is a subclass that only
    # owns a world's clock, its boot keyframe and a calibrated mount, and it draws nothing itself (no GL renderer).
    from robot_models.mujoco_world import MujocoScene, MujocoWorld

    from driver_realsense import mujoco_scene

    assert issubclass(mujoco_scene.OwnedMujocoScene, MujocoScene)
    scene = mujoco_scene.OwnedMujocoScene()
    assert isinstance(scene.world, MujocoWorld) and isinstance(scene, Scene)
    assert "Renderer" not in inspect_source(mujoco_scene)
    # and the firmware twin itself never imports it at module level
    top = [line for line in inspect_source(fw).splitlines() if line.startswith(("import ", "from "))]
    assert not any("mujoco" in line for line in top)


def inspect_source(module) -> str:
    import inspect

    return inspect.getsource(module)
