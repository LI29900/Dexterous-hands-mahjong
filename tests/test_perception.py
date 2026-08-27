import mujoco
import numpy as np
import pytest
from mahjong_sim.perception import (
    VirtualTilePerception,
    fit_minimum_area_rectangle,
    render_debug_overlay,
)
from mahjong_sim.place import TileObservePlace
from mahjong_sim.scene import build_scene
from mahjong_sim.tile_faces import CIRCLE_TILE_CLASSES, CIRCLE_TILE_FACES


def test_minimum_area_rectangle_recovers_tile_face() -> None:
    length = 0.042
    width = 0.031
    base = np.array(
        [
            [-length / 2, -width / 2],
            [length / 2, -width / 2],
            [length / 2, width / 2],
            [-length / 2, width / 2],
            [0.0, -width / 2],
            [length / 2, 0.0],
            [0.0, width / 2],
            [-length / 2, 0.0],
        ]
    )
    angle = np.deg2rad(23.0)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    center = np.array([0.4, -0.2])
    points = base @ rotation.T + center

    rectangle = fit_minimum_area_rectangle(points)

    assert rectangle.center == pytest.approx(center, abs=1e-10)
    assert rectangle.length == pytest.approx(length, abs=1e-10)
    assert rectangle.width == pytest.approx(width, abs=1e-10)
    assert abs(rectangle.long_axis @ rotation[:, 0]) == pytest.approx(1.0)


@pytest.mark.parametrize("tile_class", CIRCLE_TILE_CLASSES)
def test_virtual_rgbd_observation_classifies_and_estimates_pose(tile_class: str) -> None:
    scene = build_scene(tile_class=tile_class)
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
    assert observation.tile_class == tile_class
    assert observation.circle_count == len(CIRCLE_TILE_FACES[tile_class].pips)
    assert observation.tile_mask_pixels > 5_000
    assert observation.confidence > 0.95
    assert observation.geometry_rms < 0.0005
    assert observation.position == pytest.approx(truth_position, abs=0.001)
    assert np.rad2deg(angle_error) < 1.0
    assert render_debug_overlay(capture).shape == (480, 640, 3)


@pytest.mark.parametrize("yaw_degrees", [-5.0, 5.0])
def test_virtual_perception_tolerates_tile_yaw(yaw_degrees: float) -> None:
    scene = build_scene()
    tile_joint_id = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_JOINT, "draw_tile_freejoint")
    qpos_address = scene.model.jnt_qposadr[tile_joint_id]
    half_yaw = np.deg2rad(yaw_degrees) / 2
    scene.data.qpos[qpos_address + 3 : qpos_address + 7] = [
        np.cos(half_yaw),
        0.0,
        0.0,
        np.sin(half_yaw),
    ]
    mujoco.mj_forward(scene.model, scene.data)
    pipeline = VirtualTilePerception(scene)
    diagnostics: dict[str, object] = {}

    def observe() -> None:
        capture = pipeline.observe()
        body_id = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, "draw_tile")
        diagnostics["observation"] = capture.observation
        diagnostics["truth_position"] = scene.data.xpos[body_id].copy()
        diagnostics["truth_rotation"] = scene.data.xmat[body_id].reshape(3, 3).copy()

    place_result = TileObservePlace(scene, on_observation=observe).run()
    observation = diagnostics["observation"]
    truth_position = diagnostics["truth_position"]
    truth_rotation = diagnostics["truth_rotation"]
    rotation_delta = observation.rotation.T @ truth_rotation
    angle_error = np.arccos(np.clip((np.trace(rotation_delta) - 1) / 2, -1.0, 1.0))

    assert place_result.success
    assert observation.success
    assert observation.circle_count == 3
    assert observation.position == pytest.approx(truth_position, abs=0.001)
    assert np.rad2deg(angle_error) < 1.0
