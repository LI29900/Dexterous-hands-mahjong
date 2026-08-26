from dataclasses import replace

import pytest
from mahjong_sim.config import load_config
from mahjong_sim.cycle import FullTileCycle
from mahjong_sim.scene import DISCARD_CENTER, build_scene


def test_complete_tile_cycle_discards_face_up() -> None:
    scene = build_scene()
    result = FullTileCycle(scene).run()

    assert result.success
    assert result.failure_stage is None
    assert result.phases == (
        "draw_to_rack",
        "rack_pick",
        "discard_transit",
        "face_up_rotation",
        "discard_release",
        "complete",
    )
    assert result.rack_place.success
    assert result.rack_pick is not None and result.rack_pick.success
    assert result.rack_pick.contact_penetration < 0.003
    assert result.released_from_hand
    assert result.final_tile_position[:2] == pytest.approx(DISCARD_CENTER, abs=0.015)
    assert result.final_tile_position[2] == pytest.approx(scene.config.tile.height / 2, abs=0.004)
    assert result.face_up_score > 0.95
    assert result.maximum_environment_penetration < 0.001


@pytest.mark.parametrize("mass", [0.0075, 0.009])
def test_complete_cycle_covers_specified_tile_mass_range(mass: float) -> None:
    config = load_config()
    config = replace(config, tile=replace(config.tile, nominal_mass=mass))

    result = FullTileCycle(build_scene(config)).run()

    assert result.success
    assert result.failure_stage is None
    assert result.discard_xy_error < 0.015
    assert result.discard_height_error < 0.004
    assert result.face_up_score > 0.95
    assert result.maximum_environment_penetration < 0.001
