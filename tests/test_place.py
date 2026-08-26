from dataclasses import replace

import pytest
from mahjong_sim.config import load_config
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


@pytest.mark.parametrize("mass", [0.0075, 0.009])
def test_place_cycle_covers_specified_tile_mass_range(mass: float) -> None:
    config = load_config()
    config = replace(config, tile=replace(config.tile, nominal_mass=mass))

    result = TileObservePlace(build_scene(config)).run()

    assert result.success
    assert result.released_from_hand
    assert result.rack_xy_error < 0.012
    assert result.rack_height_error < 0.004
