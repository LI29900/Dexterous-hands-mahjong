import mujoco
import numpy as np
import pytest
from mahjong_sim.config import TileColorThreshold
from mahjong_sim.perception import (
    RgbdTilePerception,
    VirtualInitialTilePerception,
    VirtualTilePerception,
    VirtualWorkspaceTilePerception,
    fit_minimum_area_rectangle,
    render_debug_overlay,
    render_initial_debug_overlay,
)
from mahjong_sim.place import TileObservePlace
from mahjong_sim.randomization import TrialParameters
from mahjong_sim.scene import build_scene
from mahjong_sim.tile_faces import CIRCLE_TILE_CLASSES, CIRCLE_TILE_FACES


def _render_tile_truth_mask(scene) -> np.ndarray:
    renderer = mujoco.Renderer(scene.model, height=480, width=640)
    try:
        renderer.enable_segmentation_rendering()
        renderer.update_scene(scene.data, camera="inspection_camera")
        segmentation = renderer.render().copy()
    finally:
        renderer.close()
    tile_geom_id = mujoco.mj_name2id(
        scene.model,
        mujoco.mjtObj.mjOBJ_GEOM,
        "draw_tile_collision",
    )
    return (segmentation[:, :, 0] == tile_geom_id) & (
        segmentation[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
    )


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


@pytest.mark.parametrize(
    ("x_offset", "y_offset", "yaw_degrees"),
    [(-0.005, 0.0, -10.0), (0.005, 0.0, 10.0), (0.0, 0.005, 0.0)],
)
def test_fixed_rgbd_camera_localizes_initial_tile(
    x_offset: float,
    y_offset: float,
    yaw_degrees: float,
) -> None:
    scene = build_scene()
    tile_joint_id = mujoco.mj_name2id(
        scene.model,
        mujoco.mjtObj.mjOBJ_JOINT,
        "draw_tile_freejoint",
    )
    qpos_address = scene.model.jnt_qposadr[tile_joint_id]
    scene.data.qpos[qpos_address] += x_offset
    scene.data.qpos[qpos_address + 1] += y_offset
    half_yaw = np.deg2rad(yaw_degrees) / 2
    scene.data.qpos[qpos_address + 3 : qpos_address + 7] = [
        np.cos(half_yaw),
        0.0,
        0.0,
        np.sin(half_yaw),
    ]
    mujoco.mj_forward(scene.model, scene.data)

    capture = VirtualInitialTilePerception(scene).observe()
    observation = capture.observation
    tile_body_id = mujoco.mj_name2id(
        scene.model,
        mujoco.mjtObj.mjOBJ_BODY,
        "draw_tile",
    )
    truth_position = scene.data.xpos[tile_body_id].copy()
    yaw_error = np.rad2deg(observation.yaw_radians) - yaw_degrees

    assert observation.success
    assert observation.position == pytest.approx(truth_position, abs=0.001)
    assert abs(yaw_error) < 2.0
    assert observation.geometry_rms < 0.001
    assert observation.confidence > 0.55
    assert observation.tile_mask_pixels > 8_000
    assert not hasattr(capture.frame, "segmentation")
    assert render_initial_debug_overlay(capture).shape == (480, 640, 3)


@pytest.mark.parametrize(
    ("x_position", "y_position", "yaw_degrees"),
    [
        (0.44, -0.12, -80.0),
        (0.44, 0.12, -45.0),
        (0.52, 0.00, 0.0),
        (0.60, -0.12, 45.0),
        (0.60, 0.12, 80.0),
    ],
)
def test_workspace_rgbd_selects_a_view_for_broad_tile_poses(
    x_position: float,
    y_position: float,
    yaw_degrees: float,
) -> None:
    scene = build_scene()
    tile_joint_id = mujoco.mj_name2id(
        scene.model,
        mujoco.mjtObj.mjOBJ_JOINT,
        "draw_tile_freejoint",
    )
    qpos_address = scene.model.jnt_qposadr[tile_joint_id]
    scene.data.qpos[qpos_address] = x_position
    scene.data.qpos[qpos_address + 1] = y_position
    half_yaw = np.deg2rad(yaw_degrees) / 2
    scene.data.qpos[qpos_address + 3 : qpos_address + 7] = [
        np.cos(half_yaw),
        0.0,
        0.0,
        np.sin(half_yaw),
    ]
    mujoco.mj_forward(scene.model, scene.data)

    pipeline = VirtualWorkspaceTilePerception(scene)
    capture = pipeline.observe()
    observation = capture.observation
    body_id = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, "draw_tile")

    assert len(pipeline.last_candidates) == 3
    assert observation.success
    assert observation.position == pytest.approx(scene.data.xpos[body_id], abs=0.002)
    assert observation.yaw_radians is not None
    assert observation.confidence > 0.04


def test_randomized_sensor_noise_and_calibration_are_reproducible() -> None:
    parameters = TrialParameters(
        base_seed=22,
        trial_index=5,
        tile_class="three_dots",
        tile_mass=0.00825,
        initial_x_offset=0.0,
        initial_y_offset=0.0,
        initial_yaw_degrees=0.0,
        tile_sliding_friction=0.65,
        control_latency_seconds=0.0,
        camera_position_bias=(0.001, -0.0005, 0.00025),
        camera_rotation_bias_degrees=(0.2, -0.1, 0.15),
        rgb_noise_standard_deviation=2.5,
        depth_noise_standard_deviation=0.0004,
        perception_noise_seed=12345,
    )
    first_scene = build_scene(trial_parameters=parameters)
    second_scene = build_scene(trial_parameters=parameters)

    first_capture = VirtualInitialTilePerception(first_scene).observe()
    second_capture = VirtualInitialTilePerception(second_scene).observe()
    true_camera_position = first_scene.data.cam_xpos[
        VirtualInitialTilePerception(first_scene).camera_id
    ]
    tile_body_id = mujoco.mj_name2id(
        first_scene.model,
        mujoco.mjtObj.mjOBJ_BODY,
        "draw_tile",
    )
    truth_position = first_scene.data.xpos[tile_body_id]

    assert np.array_equal(first_capture.frame.rgb, second_capture.frame.rgb)
    assert np.array_equal(first_capture.frame.depth, second_capture.frame.depth)
    assert first_capture.frame.camera_position == pytest.approx(
        true_camera_position + parameters.camera_position_bias
    )
    assert first_capture.observation.success
    assert first_capture.observation.position is not None
    position_error = np.linalg.norm(first_capture.observation.position - truth_position)
    assert 0.0002 < position_error < 0.005


@pytest.mark.parametrize("tile_class", CIRCLE_TILE_CLASSES)
def test_virtual_rgbd_observation_classifies_and_estimates_pose(tile_class: str) -> None:
    scene = build_scene(tile_class=tile_class)
    pipeline = VirtualTilePerception(scene)
    diagnostics: dict[str, object] = {}

    def observe() -> None:
        capture = pipeline.observe()
        body_id = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, "draw_tile")
        diagnostics["capture"] = capture
        diagnostics["truth_mask"] = _render_tile_truth_mask(scene)
        diagnostics["truth_position"] = scene.data.xpos[body_id].copy()
        diagnostics["truth_rotation"] = scene.data.xmat[body_id].reshape(3, 3).copy()

    place_result = TileObservePlace(scene, on_observation=observe).run()
    capture = diagnostics["capture"]
    observation = capture.observation
    truth_position = diagnostics["truth_position"]
    truth_rotation = diagnostics["truth_rotation"]
    detected_mask = pipeline.detect_tile_mask(capture.frame)
    generic_pipeline = RgbdTilePerception(
        width=640,
        height=480,
        tile_length=scene.config.tile.length,
        tile_width=scene.config.tile.width,
        tile_height=scene.config.tile.height,
        tile_color_threshold=scene.config.perception.tile_color_threshold,
    )
    generic_observation = generic_pipeline.analyze_frame(capture.frame).observation
    truth_mask = diagnostics["truth_mask"]
    mask_intersection = int(np.count_nonzero(detected_mask & truth_mask))
    mask_union = int(np.count_nonzero(detected_mask | truth_mask))
    rotation_delta = observation.rotation.T @ truth_rotation
    angle_error = np.arccos(np.clip((np.trace(rotation_delta) - 1) / 2, -1.0, 1.0))

    assert place_result.success
    assert observation.success
    assert observation.tile_class == tile_class
    assert generic_observation.tile_class == tile_class
    assert generic_observation.position == pytest.approx(observation.position)
    assert observation.circle_count == len(CIRCLE_TILE_FACES[tile_class].pips)
    assert observation.tile_mask_pixels > 5_000
    assert observation.confidence > 0.80
    assert not hasattr(capture.frame, "segmentation")
    assert mask_intersection / mask_union > 0.94
    assert observation.geometry_rms < 0.0005
    assert observation.position == pytest.approx(truth_position, abs=0.001)
    assert np.rad2deg(angle_error) < 1.0
    assert render_debug_overlay(capture).shape == (480, 640, 3)


def test_tile_color_threshold_rejects_invalid_calibration() -> None:
    with pytest.raises(ValueError, match="minimum_component_area"):
        TileColorThreshold(
            minimum_rgb=(90, 75, 45),
            minimum_red_green_ratio=1.01,
            minimum_green_blue_ratio=1.04,
            minimum_red_blue_difference=22,
            minimum_component_area=0,
            maximum_depth_deviation=0.02,
        ).validate()


@pytest.mark.parametrize("light_scale", [0.6, 1.25])
def test_rgb_detector_tolerates_lighting_variation(light_scale: float) -> None:
    scene = build_scene()
    scene.model.light_diffuse[:] *= light_scale
    scene.model.light_ambient[:] *= light_scale
    scene.model.vis.headlight.diffuse[:] *= light_scale
    scene.model.vis.headlight.ambient[:] *= light_scale
    pipeline = VirtualTilePerception(scene)
    captures = []
    truth_positions = []

    def observe() -> None:
        captures.append(pipeline.observe())
        body_id = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, "draw_tile")
        truth_positions.append(scene.data.xpos[body_id].copy())

    place_result = TileObservePlace(
        scene,
        on_observation=observe,
    ).run()
    observation = captures[0].observation

    assert place_result.success
    assert observation.success
    assert observation.tile_class == "three_dots"
    assert observation.circle_count == 3
    assert observation.geometry_rms < 0.0008
    assert observation.position == pytest.approx(truth_positions[0], abs=0.001)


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
