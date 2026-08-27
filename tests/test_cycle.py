from dataclasses import replace

import numpy as np
import pytest
from mahjong_sim.config import load_config
from mahjong_sim.cycle import FullTileCycle
from mahjong_sim.perception import (
    InitialTileObservation,
    TileObservation,
    VirtualInitialTilePerception,
    VirtualTilePerception,
)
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
    assert result.planning_pose_source == "simulation_truth"
    assert result.visual_planning_updates == 0
    assert result.observations == ()


def test_complete_cycle_uses_three_visual_planning_updates() -> None:
    scene = build_scene(tile_class="nine_dots")
    pipeline = VirtualTilePerception(scene)
    initial_pipeline = VirtualInitialTilePerception(scene)

    result = FullTileCycle(
        scene,
        observer=lambda: pipeline.observe().observation,
        initial_observer=lambda: initial_pipeline.observe().observation,
    ).run()

    assert result.success
    assert result.failure_stage is None
    assert result.phases == (
        "initial_observation",
        "draw_to_rack",
        "rack_pick",
        "rack_observation",
        "discard_transit",
        "face_up_rotation",
        "discard_release",
        "complete",
    )
    assert result.planning_pose_source == "perception"
    assert result.visual_planning_updates == 3
    assert result.initial_observation is not None
    assert result.initial_observation.success
    assert result.rack_place.grasp.planning_pose_source == "perception"
    assert len(result.observations) == 2
    assert all(observation.success for observation in result.observations)
    assert result.observations[-1].tile_class == "nine_dots"
    assert result.discard_xy_error < 0.015


def test_cycle_stops_before_motion_when_initial_localization_fails() -> None:
    failed_observation = InitialTileObservation(
        success=False,
        position=None,
        rotation=None,
        yaw_radians=None,
        geometry_rms=float("inf"),
        confidence=0.0,
        tile_mask_pixels=0,
        tile_bbox_xyxy=None,
    )

    result = FullTileCycle(
        build_scene(),
        initial_observer=lambda: failed_observation,
    ).run()

    assert not result.success
    assert result.failure_stage == "initial_perception"
    assert result.phases == ("initial_observation", "draw_to_rack")
    assert not result.rack_place.grasp.success
    assert result.rack_place.grasp.planning_pose_source == "perception_failed"
    assert result.rack_pick is None
    assert result.visual_planning_updates == 0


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


def test_cycle_stops_after_failed_observation() -> None:
    failed_observation = TileObservation(
        success=False,
        tile_class="unknown",
        circle_count=0,
        position=None,
        rotation=None,
        geometry_rms=float("inf"),
        confidence=0.0,
        tile_mask_pixels=0,
        tile_bbox_xyxy=None,
        circle_centroids_xy=np.empty((0, 2)),
        circle_areas=(),
    )

    result = FullTileCycle(
        build_scene(),
        observer=lambda: failed_observation,
    ).run()

    assert not result.success
    assert result.failure_stage == "perception"
    assert result.phases == ("draw_to_rack",)
    assert result.rack_place.success
    assert result.rack_pick is None


def test_cycle_stops_when_rack_regrasp_observation_fails() -> None:
    scene = build_scene()
    pipeline = VirtualTilePerception(scene)
    observation_calls = 0

    def observer() -> TileObservation:
        nonlocal observation_calls
        observation_calls += 1
        if observation_calls == 1:
            return pipeline.observe().observation
        return TileObservation(
            success=False,
            tile_class="unknown",
            circle_count=0,
            position=None,
            rotation=None,
            geometry_rms=float("inf"),
            confidence=0.0,
            tile_mask_pixels=0,
            tile_bbox_xyxy=None,
            circle_centroids_xy=np.empty((0, 2)),
            circle_areas=(),
        )

    result = FullTileCycle(scene, observer=observer).run()

    assert not result.success
    assert result.failure_stage == "rack_perception"
    assert result.phases == ("draw_to_rack", "rack_pick", "rack_observation")
    assert result.rack_pick is not None and result.rack_pick.success
    assert result.visual_planning_updates == 1
    assert len(result.observations) == 2
