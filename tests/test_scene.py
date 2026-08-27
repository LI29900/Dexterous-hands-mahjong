import mujoco
import numpy as np
import pytest
from mahjong_sim.scene import build_scene


@pytest.fixture(scope="module")
def scene():
    return build_scene()


def test_robot_and_environment_compile(scene) -> None:
    model = scene.model

    assert model.nu == 29  # FR3: 7, Sharpa Wave: 22
    assert model.njnt == 30  # Robot joints plus one free tile joint
    assert model.nq == 36
    assert model.nv == 35
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "fr3_link7") >= 0
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "sharpa/right_hand_C_MC") >= 0
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "overhead_camera") >= 0
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "rack_camera") >= 0
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "discard_camera") >= 0
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "inspection_camera") >= 0
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "discard_zone_visual") >= 0
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "draw_tile_face_ring_1") >= 0


def test_tile_uses_configured_geometry_and_mass(scene) -> None:
    model = scene.model
    geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "draw_tile_collision")
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "draw_tile")

    assert model.geom_size[geom_id] == pytest.approx([0.011, 0.0155, 0.021])
    assert model.body_mass[body_id] == pytest.approx(0.00825)


def test_headless_simulation_remains_stable(scene) -> None:
    model = scene.model
    data = scene.data

    for _ in range(round(1.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)

    tile_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "draw_tile")
    assert np.all(np.isfinite(data.qpos))
    assert np.all(np.isfinite(data.qvel))
    assert data.xpos[tile_body_id, 2] == pytest.approx(0.021, abs=0.002)


def test_rack_center_slot_clears_tile_width(scene) -> None:
    model = scene.model
    lower_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "tile_rack_divider_1")
    upper_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "tile_rack_divider_2")
    tile_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "draw_tile_collision")
    clear_width = (
        model.geom_pos[upper_id, 1]
        - model.geom_size[upper_id, 1]
        - model.geom_pos[lower_id, 1]
        - model.geom_size[lower_id, 1]
    )
    tile_width = 2 * model.geom_size[tile_id, 1]

    assert clear_width == pytest.approx(0.036)
    assert clear_width - tile_width >= 0.004
