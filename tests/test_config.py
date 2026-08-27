from dataclasses import replace

import pytest
from mahjong_sim.config import load_config


def test_mvp_tile_dimensions_and_mass() -> None:
    tile = load_config().tile

    assert tile.length == pytest.approx(0.042)
    assert tile.width == pytest.approx(0.031)
    assert tile.height == pytest.approx(0.022)
    assert tile.nominal_mass == pytest.approx(0.00825)
    assert tile.minimum_mass == pytest.approx(0.0075)
    assert tile.maximum_mass == pytest.approx(0.009)
    assert tile.face_class == "three_dots"
    assert tile.half_size == pytest.approx((0.011, 0.0155, 0.021))


def test_robot_variant_is_frozen() -> None:
    config = load_config()

    assert config.arm_model == "franka_research_3"
    assert config.hand_model == "sharpa_wave"
    assert config.hand_side == "right"


def test_virtual_perception_configuration() -> None:
    perception = load_config().perception

    assert perception.camera_name == "inspection_camera"
    assert perception.initial_camera_name == "initial_tile_camera"
    assert perception.image_width == 640
    assert perception.image_height == 480
    assert perception.tile_color_threshold.minimum_rgb == pytest.approx((65, 55, 40))
    assert perception.tile_color_threshold.minimum_component_area == 1_000
    assert perception.tile_color_threshold.maximum_depth_deviation == pytest.approx(0.02)


def test_unknown_configured_tile_face_is_rejected() -> None:
    tile = replace(load_config().tile, face_class="ten_dots")

    with pytest.raises(ValueError, match="Unsupported tile class"):
        tile.validate()
