import mujoco
import numpy as np
import pytest
from mahjong_sim.perception import (
    VirtualTilePerception,
    estimate_rigid_transform,
    render_debug_overlay,
)
from mahjong_sim.place import TileObservePlace
from mahjong_sim.scene import build_scene


def test_rigid_transform_fit_recovers_known_pose() -> None:
    source = np.array(
        [
            [0.01, -0.01, 0.02],
            [0.01, 0.01, 0.01],
            [0.01, 0.00, -0.02],
            [-0.01, 0.00, 0.00],
        ]
    )
    angle = np.deg2rad(23.0)
    rotation = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    position = np.array([0.4, -0.2, 0.3])
    target = source @ rotation.T + position

    estimated_position, estimated_rotation, rms = estimate_rigid_transform(source, target)

    assert estimated_position == pytest.approx(position, abs=1e-10)
    assert estimated_rotation == pytest.approx(rotation, abs=1e-10)
    assert rms < 1e-10


def test_virtual_rgbd_observation_classifies_and_estimates_pose() -> None:
    scene = build_scene()
    pipeline = VirtualTilePerception(scene)
    diagnostics: dict[str, object] = {}

    def observe() -> None:
        capture = pipeline.observe()
        body_id = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, "draw_tile")
        diagnostics["capture"] = capture
        diagnostics["truth_position"] = scene.data.xpos[body_id].copy()
        diagnostics["truth_rotation"] = scene.data.xmat[body_id].reshape(3, 3).copy()

    place_result = TileObservePlace(scene, on_observation=observe).run()
    capture = diagnostics["capture"]
    observation = capture.observation
    truth_position = diagnostics["truth_position"]
    truth_rotation = diagnostics["truth_rotation"]
    rotation_delta = observation.rotation.T @ truth_rotation
    angle_error = np.arccos(np.clip((np.trace(rotation_delta) - 1) / 2, -1.0, 1.0))

    assert place_result.success
    assert observation.success
    assert observation.tile_class == "three_dots"
    assert observation.marker_count == 3
    assert observation.tile_mask_pixels > 5_000
    assert observation.confidence > 0.95
    assert observation.registration_rms < 0.0005
    assert observation.position == pytest.approx(truth_position, abs=0.001)
    assert np.rad2deg(angle_error) < 1.0
    assert render_debug_overlay(capture).shape == (480, 640, 3)
