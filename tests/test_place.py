from dataclasses import replace

import mujoco
import numpy as np
import pytest
from mahjong_sim.config import load_config
from mahjong_sim.perception import TileObservation
from mahjong_sim.place import TileObservePlace
from mahjong_sim.scene import RACK_BASE_TOP, RACK_SLOT_CENTER, build_scene


def test_grasp_observe_and_place_cycle_racks_tile() -> None:
    scene = build_scene()
    result = TileObservePlace(scene).run()
    expected_height = RACK_BASE_TOP + scene.config.tile.length / 2

    assert result.success
    assert result.grasp.success
    assert result.observation_bilateral_contact
    assert result.observation_tile_position[2] > 0.30
    assert result.released_from_hand
    assert result.final_tile_position[:2] == pytest.approx(RACK_SLOT_CENTER, abs=0.012)
    assert result.final_tile_position[2] == pytest.approx(expected_height, abs=0.004)
    assert result.rack_xy_error < 0.012
    assert result.rack_height_error < 0.004
    assert result.upright_score > 0.95
    assert result.planning_pose_source == "simulation_truth"


@pytest.mark.parametrize("mass", [0.0075, 0.009])
def test_place_cycle_covers_specified_tile_mass_range(mass: float) -> None:
    config = load_config()
    config = replace(config, tile=replace(config.tile, nominal_mass=mass))

    result = TileObservePlace(build_scene(config)).run()

    assert result.success
    assert result.released_from_hand
    assert result.rack_xy_error < 0.012
    assert result.rack_height_error < 0.004


def test_rack_target_responds_to_perceived_tile_position() -> None:
    scene = build_scene()
    tile_body_id = mujoco.mj_name2id(
        scene.model,
        mujoco.mjtObj.mjOBJ_BODY,
        "draw_tile",
    )
    injected_bias = np.array([0.004, 0.0, 0.0])

    def biased_observation() -> TileObservation:
        return TileObservation(
            success=True,
            tile_class="three_dots",
            circle_count=3,
            position=scene.data.xpos[tile_body_id].copy() + injected_bias,
            rotation=scene.data.xmat[tile_body_id].reshape(3, 3).copy(),
            geometry_rms=0.0,
            confidence=1.0,
            tile_mask_pixels=10_000,
            tile_bbox_xyxy=(0, 0, 1, 1),
            circle_centroids_xy=np.zeros((3, 2)),
            circle_areas=(1, 1, 1),
        )

    result = TileObservePlace(scene, on_observation=biased_observation).run()

    assert result.success
    assert result.planning_pose_source == "perception"
    assert result.final_tile_position[0] == pytest.approx(
        RACK_SLOT_CENTER[0] - injected_bias[0],
        abs=0.002,
    )
