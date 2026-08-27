from dataclasses import replace
from math import cos, radians, sin

import mujoco
import pytest
from mahjong_sim.config import load_config
from mahjong_sim.grasp import SingleTileGrasp
from mahjong_sim.perception import VirtualInitialTilePerception
from mahjong_sim.scene import build_scene


def test_contact_aware_grasp_lifts_tile() -> None:
    observed_steps = 0

    def observe_step() -> None:
        nonlocal observed_steps
        observed_steps += 1

    result = SingleTileGrasp(build_scene(), after_step=observe_step).run()

    assert result.success
    assert observed_steps > 1_000
    assert result.bilateral_contact
    assert result.lift_delta >= 0.05
    assert result.contact_penetration < 0.003
    assert 0.10 < result.closure_fraction < 0.40


@pytest.mark.parametrize(
    ("x_offset", "y_offset"),
    [(-0.005, 0.0), (0.005, 0.0), (0.0, -0.005), (0.0, 0.005)],
)
def test_grasp_tracks_small_tile_position_offsets(x_offset: float, y_offset: float) -> None:
    scene = build_scene()
    joint_id = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_JOINT, "draw_tile_freejoint")
    qpos_address = scene.model.jnt_qposadr[joint_id]
    scene.data.qpos[qpos_address] += x_offset
    scene.data.qpos[qpos_address + 1] += y_offset
    mujoco.mj_forward(scene.model, scene.data)

    result = SingleTileGrasp(scene).run()

    assert result.success
    assert result.lift_delta >= 0.05
    assert result.contact_penetration < 0.003


@pytest.mark.parametrize("mass", [0.0075, 0.009])
def test_grasp_covers_specified_tile_mass_range(mass: float) -> None:
    config = load_config()
    config = replace(config, tile=replace(config.tile, nominal_mass=mass))

    result = SingleTileGrasp(build_scene(config)).run()

    assert result.success
    assert result.lift_delta >= 0.05


@pytest.mark.parametrize("yaw_degrees", [-5.0, 5.0])
def test_grasp_tolerates_small_tile_yaw(yaw_degrees: float) -> None:
    scene = build_scene()
    joint_id = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_JOINT, "draw_tile_freejoint")
    qpos_address = scene.model.jnt_qposadr[joint_id]
    half_yaw = radians(yaw_degrees) / 2
    scene.data.qpos[qpos_address + 3 : qpos_address + 7] = [
        cos(half_yaw),
        0.0,
        0.0,
        sin(half_yaw),
    ]
    mujoco.mj_forward(scene.model, scene.data)

    result = SingleTileGrasp(scene).run()

    assert result.success
    assert result.lift_delta >= 0.05


def test_grasp_uses_fixed_camera_pose_for_offset_and_yaw() -> None:
    scene = build_scene()
    joint_id = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_JOINT, "draw_tile_freejoint")
    qpos_address = scene.model.jnt_qposadr[joint_id]
    scene.data.qpos[qpos_address] += 0.005
    half_yaw = radians(10.0) / 2
    scene.data.qpos[qpos_address + 3 : qpos_address + 7] = [
        cos(half_yaw),
        0.0,
        0.0,
        sin(half_yaw),
    ]
    mujoco.mj_forward(scene.model, scene.data)
    pipeline = VirtualInitialTilePerception(scene)

    result = SingleTileGrasp(
        scene,
        initial_observer=lambda: pipeline.observe().observation,
    ).run()

    assert result.success
    assert result.planning_pose_source == "perception"
    assert result.initial_observation is not None
    assert result.initial_observation.success
    assert result.lift_delta >= 0.05
