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
