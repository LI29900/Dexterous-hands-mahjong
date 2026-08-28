import mujoco
import numpy as np
import pytest
from mahjong_sim.sorting_scene import build_sorting_scene


@pytest.fixture(scope="module")
def sorting_scene():
    return build_sorting_scene(seed=20260828)


def test_sorting_scene_compiles_without_physical_rack(sorting_scene) -> None:
    model = sorting_scene.model

    assert model.nu == 29
    assert model.njnt == 42
    assert model.nq == 120
    assert model.nv == 107
    assert len(sorting_scene.tile_names) == 13
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "sorting_overhead_camera") >= 0
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "sorting_inspection_camera") >= 0
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "tile_rack_base") == -1
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "sorting_final_target_12") >= 0


def test_all_tiles_have_collision_face_and_back_visuals(sorting_scene) -> None:
    model = sorting_scene.model

    for tile in sorting_scene.episode_spec.tiles:
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, tile.track_id) >= 0
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{tile.track_id}_collision") >= 0
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{tile.track_id}_back") >= 0
        assert (
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{tile.track_id}_face_ring_0") >= 0
        )


def test_face_down_tiles_settle_stably_on_table(sorting_scene) -> None:
    model = sorting_scene.model
    data = sorting_scene.data

    for _ in range(round(0.5 / model.opt.timestep)):
        mujoco.mj_step(model, data)

    heights = []
    for tile_name in sorting_scene.tile_names:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, tile_name)
        heights.append(float(data.xpos[body_id, 2]))

    assert np.all(np.isfinite(data.qpos))
    assert np.all(np.isfinite(data.qvel))
    assert heights == pytest.approx([0.011] * 13, abs=0.0015)
