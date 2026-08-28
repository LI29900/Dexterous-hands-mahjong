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


def test_randomization_and_acceptance_configuration() -> None:
    config = load_config()

    assert config.randomization.initial_xy_offset == pytest.approx(0.005)
    assert config.randomization.initial_yaw_degrees == pytest.approx(10.0)
    assert config.randomization.tile_friction_minimum == pytest.approx(0.55)
    assert config.randomization.tile_friction_maximum == pytest.approx(0.75)
    assert config.randomization.control_latency_minimum == pytest.approx(0.0)
    assert config.randomization.control_latency_maximum == pytest.approx(0.020)
    assert config.randomization.camera_position_bias == pytest.approx(0.001)
    assert config.randomization.camera_rotation_bias_degrees == pytest.approx(0.25)
    assert config.randomization.rgb_noise_standard_deviation_minimum == pytest.approx(0.0)
    assert config.randomization.rgb_noise_standard_deviation_maximum == pytest.approx(3.0)
    assert config.randomization.depth_noise_standard_deviation_minimum == pytest.approx(0.0)
    assert config.randomization.depth_noise_standard_deviation_maximum == pytest.approx(0.0005)
    assert config.randomization.arm_control_gain_scale_minimum == pytest.approx(0.90)
    assert config.randomization.arm_control_gain_scale_maximum == pytest.approx(1.10)
    assert config.acceptance.single_tile_trials == 100
    assert config.acceptance.single_tile_success_rate == pytest.approx(0.95)
    assert config.acceptance.full_cycle_trials == 100
    assert config.acceptance.full_cycle_success_rate == pytest.approx(0.90)


def test_thirteen_tile_sorting_contract() -> None:
    sorting = load_config().sorting

    assert sorting.tile_count == 13
    assert sorting.max_copies_per_class == 4
    assert sorting.source_workspace.x == pytest.approx((0.50, 0.72))
    assert sorting.source_workspace.y == pytest.approx((-0.34, 0.02))
    assert sorting.minimum_tile_clearance == pytest.approx(0.008)
    assert sorting.staging.capacity == 15
    assert sorting.final_row.spacing == pytest.approx(0.0325)
    assert sorting.final_row.maximum_gap == pytest.approx(0.003)
    assert sorting.maximum_retries_per_tile == 2
    assert sorting.maximum_total_retries == 5
    assert sorting.acceptance_trials == 500
    assert sorting.acceptance_success_rate == pytest.approx(0.90)
