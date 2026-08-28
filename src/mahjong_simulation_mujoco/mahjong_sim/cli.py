"""Command-line entry points for checking and running the simulation."""

import argparse
import json
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from mahjong_sim.autonomy import (
    AutonomousTilePolicy,
    AutonomyError,
    WorkspacePose,
    sample_workspace_pose,
    set_workspace_tile_pose,
)
from mahjong_sim.cycle import CycleResult, FullTileCycle
from mahjong_sim.evaluation import BenchmarkTask, TrialResult, run_benchmark
from mahjong_sim.grasp import SingleTileGrasp
from mahjong_sim.perception import (
    InitialPerceptionCapture,
    InitialTileObservation,
    PerceptionCapture,
    TileObservation,
    VirtualInitialTilePerception,
    VirtualTilePerception,
    render_debug_overlay,
    save_debug_overlay,
    save_initial_debug_overlay,
)
from mahjong_sim.place import PlaceResult, TileObservePlace
from mahjong_sim.scene import Scene, build_scene
from mahjong_sim.sorting_scene import build_sorting_scene
from mahjong_sim.sorting_task import sample_sorting_episode
from mahjong_sim.tile_faces import CIRCLE_TILE_CLASSES


def _model_summary(model: mujoco.MjModel) -> str:
    return "\n".join(
        (
            f"model: {model.names[: model.nnames].split(bytes([0]), 1)[0].decode()}",
            f"bodies: {model.nbody}",
            f"joints: {model.njnt}",
            f"position coordinates (nq): {model.nq}",
            f"actuators: {model.nu}",
            f"geometries: {model.ngeom}",
            f"cameras: {model.ncam}",
        )
    )


def check_scene(duration: float) -> int:
    """Compile the model, simulate briefly, and report numerical health."""

    scene = build_scene()
    steps = max(1, round(duration / scene.model.opt.timestep))
    for _ in range(steps):
        mujoco.mj_step(scene.model, scene.data)

    state_is_finite = bool(
        np.all(np.isfinite(scene.data.qpos)) and np.all(np.isfinite(scene.data.qvel))
    )
    tile_body_id = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, "draw_tile")
    tile_height = float(scene.data.xpos[tile_body_id, 2])

    print(_model_summary(scene.model))
    print(f"simulated_seconds: {scene.data.time:.3f}")
    print(f"state_finite: {state_is_finite}")
    print(f"tile_center_height_m: {tile_height:.5f}")
    return 0 if state_is_finite and tile_height > 0 else 1


def launch_viewer() -> int:
    """Launch the interactive MuJoCo viewer."""

    from mujoco import viewer

    scene = build_scene()
    with viewer.launch_passive(scene.model, scene.data) as window:
        while window.is_running():
            step_start = time.monotonic()
            mujoco.mj_step(scene.model, scene.data)
            window.sync()
            remaining = scene.model.opt.timestep - (time.monotonic() - step_start)
            if remaining > 0:
                time.sleep(remaining)
    return 0


def launch_sorting_viewer(seed: int) -> int:
    """Inspect and simulate the rack-free thirteen-tile initial state."""

    from mujoco import viewer

    scene = build_sorting_scene(seed=seed)
    print(f"sorting_seed: {seed}")
    print(f"tile_count: {len(scene.tile_names)}")
    print("initial_state: face_down_non_overlapping")
    with viewer.launch_passive(scene.model, scene.data) as window:
        camera_id = mujoco.mj_name2id(
            scene.model,
            mujoco.mjtObj.mjOBJ_CAMERA,
            "sorting_overview_camera",
        )
        window.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        window.cam.fixedcamid = camera_id
        while window.is_running():
            step_start = time.monotonic()
            mujoco.mj_step(scene.model, scene.data)
            window.sync()
            remaining = scene.model.opt.timestep - (time.monotonic() - step_start)
            if remaining > 0:
                time.sleep(remaining)
    return 0


def check_sorting_resets(trials: int, seed: int) -> int:
    """Exercise the deterministic sampler without compiling thousands of scenes."""

    started = time.monotonic()
    for trial_index in range(trials):
        sample_sorting_episode(seed + trial_index)
    print(f"sorting_reset_trials: {trials}")
    print("sorting_reset_failures: 0")
    print(f"elapsed_seconds: {time.monotonic() - started:.3f}")
    return 0


def save_snapshot(scene: Scene, output: Path, camera: str, width: int, height: int) -> None:
    """Save the current state of a scene through MuJoCo's offscreen renderer."""

    renderer = mujoco.Renderer(scene.model, height=height, width=width)
    try:
        renderer.update_scene(scene.data, camera=camera)
        rgb = renderer.render()
    finally:
        renderer.close()

    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(output)
    print(f"snapshot: {output.resolve()}")
    print(f"camera: {camera}")
    print(f"resolution: {width}x{height}")


def render_snapshot(output: Path, camera: str, width: int, height: int) -> int:
    """Render one deterministic RGB snapshot using MuJoCo's offscreen renderer."""

    save_snapshot(build_scene(), output, camera, width, height)
    return 0


def run_grasp_demo(output: Path | None, camera: str, width: int, height: int) -> int:
    """Execute one contact-aware tile grasp and optionally render the result."""

    scene = build_scene()
    pipeline = VirtualInitialTilePerception(scene)
    captures: list[InitialPerceptionCapture] = []

    def observe_initial_tile() -> InitialTileObservation:
        capture = pipeline.observe()
        captures.append(capture)
        return capture.observation

    result = SingleTileGrasp(scene, initial_observer=observe_initial_tile).run()
    print(f"grasp_success: {result.success}")
    print(f"planning_pose_source: {result.planning_pose_source}")
    print(f"bilateral_contact: {result.bilateral_contact}")
    print(f"tile_start_height_m: {result.tile_start_height:.5f}")
    print(f"tile_final_height_m: {result.tile_final_height:.5f}")
    print(f"lift_delta_m: {result.lift_delta:.5f}")
    print(f"contact_penetration_m: {result.contact_penetration:.5f}")
    print(f"closure_fraction: {result.closure_fraction:.3f}")
    print(f"pregrasp_ik_iterations: {result.pregrasp_ik_iterations}")
    print(f"grasp_ik_iterations: {result.grasp_ik_iterations}")
    if result.initial_observation is not None:
        _print_initial_observation(result.initial_observation)
    if captures:
        perception_output = Path("outputs/initial-perception.png")
        save_initial_debug_overlay(captures[-1], perception_output)
        print(f"initial_perception_overlay: {perception_output.resolve()}")
    if output is not None:
        save_snapshot(scene, output, camera, width, height)
    return 0 if result.success else 1


def launch_grasp_viewer() -> int:
    """Play the complete grasp primitive in a synchronized interactive viewer."""

    from mujoco import viewer

    scene = build_scene()
    with viewer.launch_passive(scene.model, scene.data) as window:
        initial_camera_id = mujoco.mj_name2id(
            scene.model,
            mujoco.mjtObj.mjOBJ_CAMERA,
            "initial_tile_camera",
        )
        overview_camera_id = mujoco.mj_name2id(
            scene.model,
            mujoco.mjtObj.mjOBJ_CAMERA,
            "overview_camera",
        )
        window.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        window.cam.fixedcamid = initial_camera_id
        previous_sync = time.monotonic()
        pipeline = VirtualInitialTilePerception(scene)

        def observe_initial_tile() -> InitialTileObservation:
            observation = pipeline.observe().observation
            window.cam.fixedcamid = overview_camera_id
            return observation

        def sync_realtime() -> None:
            nonlocal previous_sync
            if not window.is_running():
                return
            window.sync()
            elapsed = time.monotonic() - previous_sync
            remaining = scene.model.opt.timestep - elapsed
            if remaining > 0:
                time.sleep(remaining)
            previous_sync = time.monotonic()

        grasp = SingleTileGrasp(
            scene,
            after_step=sync_realtime,
            initial_observer=observe_initial_tile,
        )
        result = grasp.run()
        print(f"grasp_success: {result.success}")
        print(f"planning_pose_source: {result.planning_pose_source}")
        print(f"lift_delta_m: {result.lift_delta:.5f}")
        print(f"contact_penetration_m: {result.contact_penetration:.5f}")
        print("Grasp playback finished. Close the MuJoCo window to exit.")

        while window.is_running():
            grasp.controller.step()
    return 0 if result.success else 1


def _print_place_result(result: PlaceResult) -> None:
    print(f"place_success: {result.success}")
    print(f"grasp_success: {result.grasp.success}")
    print(f"planning_pose_source: {result.planning_pose_source}")
    print(f"observation_bilateral_contact: {result.observation_bilateral_contact}")
    print(
        "observation_tile_position_m: "
        + " ".join(f"{value:.5f}" for value in result.observation_tile_position)
    )
    print(f"released_from_hand: {result.released_from_hand}")
    print(
        "final_tile_position_m: " + " ".join(f"{value:.5f}" for value in result.final_tile_position)
    )
    print(f"rack_xy_error_m: {result.rack_xy_error:.5f}")
    print(f"rack_height_error_m: {result.rack_height_error:.5f}")
    print(f"upright_score: {result.upright_score:.5f}")


def run_place_demo(output: Path | None, camera: str, width: int, height: int) -> int:
    """Execute grasp, observation, rack placement, and optional final rendering."""

    scene = build_scene()
    result = TileObservePlace(scene).run()
    _print_place_result(result)
    if output is not None:
        save_snapshot(scene, output, camera, width, height)
    return 0 if result.success else 1


def launch_place_viewer() -> int:
    """Play the complete grasp-to-rack cycle in a synchronized viewer."""

    from mujoco import viewer

    scene = build_scene()
    with viewer.launch_passive(scene.model, scene.data) as window:
        overview_id = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_CAMERA, "overview_camera")
        window.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        window.cam.fixedcamid = overview_id
        previous_sync = time.monotonic()

        def sync_realtime() -> None:
            nonlocal previous_sync
            if not window.is_running():
                return
            window.sync()
            elapsed = time.monotonic() - previous_sync
            remaining = scene.model.opt.timestep - elapsed
            if remaining > 0:
                time.sleep(remaining)
            previous_sync = time.monotonic()

        primitive = TileObservePlace(scene, after_step=sync_realtime)
        result = primitive.run()
        _print_place_result(result)
        rack_camera_id = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_CAMERA, "rack_camera")
        window.cam.fixedcamid = rack_camera_id
        print("Placement playback finished. Close the MuJoCo window to exit.")

        while window.is_running():
            primitive.controller.step()
    return 0 if result.success else 1


def _print_cycle_result(result: CycleResult) -> None:
    print(f"cycle_success: {result.success}")
    print(f"failure_stage: {result.failure_stage or 'none'}")
    print(f"phases: {','.join(result.phases)}")
    print(f"rack_place_success: {result.rack_place.success}")
    print(f"rack_pick_success: {result.rack_pick is not None and result.rack_pick.success}")
    print(f"planning_pose_source: {result.planning_pose_source}")
    print(f"visual_planning_updates: {result.visual_planning_updates}")
    if result.initial_observation is not None:
        _print_initial_observation(result.initial_observation)
    print(f"observation_count: {len(result.observations)}")
    if result.observation is not None:
        _print_observation(result.observation)
    print(
        "final_tile_position_m: " + " ".join(f"{value:.5f}" for value in result.final_tile_position)
    )
    print(f"discard_xy_error_m: {result.discard_xy_error:.5f}")
    print(f"discard_height_error_m: {result.discard_height_error:.5f}")
    print(f"face_up_score: {result.face_up_score:.5f}")
    print(f"released_from_hand: {result.released_from_hand}")
    print(f"maximum_environment_penetration_m: {result.maximum_environment_penetration:.5f}")


def _print_observation(observation: TileObservation) -> None:
    print(f"perception_success: {observation.success}")
    print("tile_detector: rgb_color_component")
    print(f"tile_class: {observation.tile_class}")
    print(f"circle_count: {observation.circle_count}")
    print(f"tile_mask_pixels: {observation.tile_mask_pixels}")
    print(f"perception_confidence: {observation.confidence:.5f}")
    print(f"geometry_rms_m: {observation.geometry_rms:.6f}")
    if observation.position is not None:
        print(
            "estimated_tile_position_m: "
            + " ".join(f"{value:.5f}" for value in observation.position)
        )


def _print_initial_observation(observation: InitialTileObservation) -> None:
    print(f"initial_perception_success: {observation.success}")
    print("initial_tile_detector: rgbd_fixed_camera")
    print(f"initial_tile_mask_pixels: {observation.tile_mask_pixels}")
    print(f"initial_perception_confidence: {observation.confidence:.5f}")
    print(f"initial_geometry_rms_m: {observation.geometry_rms:.6f}")
    if observation.yaw_radians is not None:
        print(f"initial_tile_yaw_deg: {np.rad2deg(observation.yaw_radians):.3f}")
    if observation.position is not None:
        print(
            "initial_estimated_tile_position_m: "
            + " ".join(f"{value:.5f}" for value in observation.position)
        )


def run_initial_perception_demo(output: Path, width: int, height: int) -> int:
    """Localize the upright draw tile from the calibrated fixed RGB-D camera."""

    scene = build_scene()
    capture = VirtualInitialTilePerception(scene, width=width, height=height).observe()
    _print_initial_observation(capture.observation)
    save_initial_debug_overlay(capture, output)
    print(f"initial_perception_overlay: {output.resolve()}")
    return 0 if capture.observation.success else 1


def run_benchmark_demo(
    task: BenchmarkTask,
    *,
    trials: int,
    seed: int,
    start_index: int,
    output: Path,
    require_acceptance: bool,
) -> int:
    """Run randomized trials, print progress, and save a reproducible JSON report."""

    completed = 0

    def print_trial(result: TrialResult) -> None:
        nonlocal completed
        completed += 1
        parameters = result.parameters
        print(
            f"sample={completed}/{trials} trial_index={parameters.trial_index} "
            f"class={parameters.tile_class} mass_g={parameters.tile_mass * 1_000:.3f} "
            f"xy_mm=({parameters.initial_x_offset * 1_000:.2f},"
            f"{parameters.initial_y_offset * 1_000:.2f}) "
            f"yaw_deg={parameters.initial_yaw_degrees:.2f} "
            f"friction={parameters.tile_sliding_friction:.3f} "
            f"latency_ms={parameters.control_latency_seconds * 1_000:.1f} "
            f"calib_mm={np.linalg.norm(parameters.camera_position_bias) * 1_000:.2f} "
            f"calib_deg={np.linalg.norm(parameters.camera_rotation_bias_degrees):.2f} "
            f"depth_noise_mm={parameters.depth_noise_standard_deviation * 1_000:.2f} "
            f"rgb_noise={parameters.rgb_noise_standard_deviation:.2f} "
            f"arm_gain={parameters.arm_control_gain_scale:.3f} "
            f"success={result.success} failure={result.failure_stage or 'none'}"
        )

    report = run_benchmark(
        task,
        trials=trials,
        base_seed=seed,
        start_trial_index=start_index,
        on_trial=print_trial,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"benchmark_task: {report.task}")
    print(f"base_seed: {report.base_seed}")
    print(f"successes: {report.success_count}/{report.trial_count}")
    print(f"success_rate: {report.success_rate:.3f}")
    print(f"wilson_95_interval: [{report.wilson_95_low:.3f}, {report.wilson_95_high:.3f}]")
    print(f"target_success_rate: {report.target_success_rate:.3f}")
    print(f"required_trial_count: {report.required_trial_count}")
    print(f"acceptance_passed: {report.accepted}")
    print(f"failure_counts: {report.failure_counts}")
    print(f"benchmark_report: {output.resolve()}")
    return 1 if require_acceptance and not report.accepted else 0


def _capture_tile_at_observation(
    tile_class: str | None,
    width: int,
    height: int,
) -> tuple[PerceptionCapture | None, PlaceResult]:
    """Run the physical observation motion and return its synchronized capture."""

    scene = build_scene(tile_class=tile_class)
    pipeline = VirtualTilePerception(scene, width=width, height=height)
    captures: list[PerceptionCapture] = []
    place_result = TileObservePlace(
        scene,
        on_observation=lambda: captures.append(pipeline.observe()),
    ).run()
    return (captures[0] if captures else None), place_result


def run_perception_demo(
    output: Path,
    width: int,
    height: int,
    tile_class: str | None = None,
) -> int:
    """Move to the observation pose and save an annotated RGB-D estimate."""

    capture, place_result = _capture_tile_at_observation(tile_class, width, height)
    if capture is None:
        print("perception_success: False")
        print("failure_stage: observation_callback")
        return 1
    _print_observation(capture.observation)
    save_debug_overlay(capture, output)
    print(f"perception_overlay: {output.resolve()}")
    return 0 if capture.observation.success and place_result.success else 1


def run_perception_suite(output: Path, width: int, height: int) -> int:
    """Recognize all nine circle tiles and save one annotated contact sheet."""

    overlays: list[Image.Image] = []
    suite_success = True
    for tile_class in CIRCLE_TILE_CLASSES:
        capture, place_result = _capture_tile_at_observation(tile_class, width, height)
        if capture is None:
            print(f"tile_class={tile_class} capture=False")
            suite_success = False
            continue
        observation = capture.observation
        case_success = bool(
            place_result.success and observation.success and observation.tile_class == tile_class
        )
        suite_success = suite_success and case_success
        print(
            f"tile_class={tile_class} detected={observation.tile_class} "
            f"circles={observation.circle_count} success={case_success}"
        )
        overlays.append(Image.fromarray(render_debug_overlay(capture)))

    if overlays:
        columns = 3
        rows = (len(overlays) + columns - 1) // columns
        sheet = Image.new("RGB", (columns * width, rows * height), color=(20, 20, 20))
        for index, overlay in enumerate(overlays):
            sheet.paste(overlay, ((index % columns) * width, (index // columns) * height))
        output.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(output)
        print(f"perception_suite: {output.resolve()}")
    return 0 if suite_success and len(overlays) == len(CIRCLE_TILE_CLASSES) else 1


def run_cycle_demo(
    output: Path | None,
    camera: str,
    width: int,
    height: int,
    *,
    use_perception: bool,
    perception_output: Path,
    initial_perception_output: Path,
    tile_class: str | None = None,
) -> int:
    """Execute the full tile task and optionally render its discard result."""

    scene = build_scene(tile_class=tile_class)
    captures: list[PerceptionCapture] = []
    initial_captures: list[InitialPerceptionCapture] = []
    observer = None
    initial_observer = None
    if use_perception:
        pipeline = VirtualTilePerception(scene)
        initial_pipeline = VirtualInitialTilePerception(scene)

        def observe_initial_tile() -> InitialTileObservation:
            capture = initial_pipeline.observe()
            initial_captures.append(capture)
            return capture.observation

        def observe_tile() -> TileObservation:
            capture = pipeline.observe()
            captures.append(capture)
            return capture.observation

        observer = observe_tile
        initial_observer = observe_initial_tile
    result = FullTileCycle(
        scene,
        observer=observer,
        initial_observer=initial_observer,
    ).run()
    _print_cycle_result(result)
    if initial_captures:
        save_initial_debug_overlay(initial_captures[-1], initial_perception_output)
        print(f"initial_perception_overlay: {initial_perception_output.resolve()}")
    if captures:
        save_debug_overlay(captures[-1], perception_output)
        print(f"perception_overlay: {perception_output.resolve()}")
    if output is not None:
        save_snapshot(scene, output, camera, width, height)
    return 0 if result.success else 1


def run_autonomous_place_demo(
    *,
    seed: int,
    tile_x: float | None,
    tile_y: float | None,
    tile_yaw_degrees: float | None,
    tile_class: str | None,
    output: Path | None,
    perception_output: Path,
    camera: str,
    width: int,
    height: int,
) -> int:
    """Find a tile over the broad workspace and autonomously place it in the rack."""

    sampled = sample_workspace_pose(seed)
    pose = WorkspacePose(
        x=sampled.x if tile_x is None else tile_x,
        y=sampled.y if tile_y is None else tile_y,
        yaw_degrees=sampled.yaw_degrees if tile_yaw_degrees is None else tile_yaw_degrees,
    )
    pose.validate()
    scene = build_scene(tile_class=tile_class)
    set_workspace_tile_pose(scene, pose)
    try:
        result = AutonomousTilePolicy(scene).run()
    except AutonomyError as error:
        print(f"autonomy_error: {error}")
        return 1

    observation = result.workspace_capture.observation
    save_initial_debug_overlay(result.workspace_capture, perception_output)
    print(f"trial_seed: {seed}")
    print(f"simulated_tile_pose: x={pose.x:.5f} y={pose.y:.5f} yaw_deg={pose.yaw_degrees:.2f}")
    print(f"selected_camera: {result.workspace_capture.frame.camera_name}")
    if observation.position is not None and observation.yaw_radians is not None:
        print(
            "perceived_tile_pose: "
            f"x={observation.position[0]:.5f} y={observation.position[1]:.5f} "
            f"yaw_deg={np.rad2deg(observation.yaw_radians):.2f}"
        )
    print(f"grasp_candidates: {result.grasp_candidate_count}")
    print(f"selected_grasp_yaw_deg: {np.rad2deg(result.selected_grasp_yaw_radians):.2f}")
    print(f"grasp_success: {result.place.grasp.success}")
    print(f"rack_place_success: {result.place.success}")
    print(f"planning_pose_source: {result.place.planning_pose_source}")
    print(f"rack_xy_error_m: {result.place.rack_xy_error:.6f}")
    print(f"workspace_perception_overlay: {perception_output.resolve()}")
    if output is not None:
        save_snapshot(scene, output, camera, width, height)
    return 0 if result.success else 1


def launch_cycle_viewer(tile_class: str | None = None) -> int:
    """Play the complete draw-to-rack-to-discard cycle in real time."""

    from mujoco import viewer

    scene = build_scene(tile_class=tile_class)
    pipeline = VirtualTilePerception(scene)
    initial_pipeline = VirtualInitialTilePerception(scene)
    captures: list[PerceptionCapture] = []
    initial_captures: list[InitialPerceptionCapture] = []

    def observe_initial_tile() -> InitialTileObservation:
        capture = initial_pipeline.observe()
        initial_captures.append(capture)
        return capture.observation

    def observe_tile() -> TileObservation:
        capture = pipeline.observe()
        captures.append(capture)
        return capture.observation

    with viewer.launch_passive(scene.model, scene.data) as window:
        previous_sync = time.monotonic()
        camera_by_phase = {
            "initial_observation": "initial_tile_camera",
            "draw_to_rack": "overview_camera",
            "rack_pick": "rack_camera",
            "rack_observation": "inspection_camera",
            "discard_transit": "overview_camera",
            "face_up_rotation": "overview_camera",
            "discard_release": "discard_camera",
            "complete": "discard_camera",
        }

        def select_phase_camera(phase: str) -> None:
            camera_id = mujoco.mj_name2id(
                scene.model,
                mujoco.mjtObj.mjOBJ_CAMERA,
                camera_by_phase[phase],
            )
            window.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            window.cam.fixedcamid = camera_id
            if window.is_running():
                window.sync()

        def sync_realtime() -> None:
            nonlocal previous_sync
            if not window.is_running():
                return
            window.sync()
            elapsed = time.monotonic() - previous_sync
            remaining = scene.model.opt.timestep - elapsed
            if remaining > 0:
                time.sleep(remaining)
            previous_sync = time.monotonic()

        primitive = FullTileCycle(
            scene,
            after_step=sync_realtime,
            on_phase=select_phase_camera,
            observer=observe_tile,
            initial_observer=observe_initial_tile,
        )
        result = primitive.run()
        _print_cycle_result(result)
        if captures:
            perception_output = Path("outputs/perception.png")
            save_debug_overlay(captures[-1], perception_output)
            print(f"perception_overlay: {perception_output.resolve()}")
        if initial_captures:
            initial_output = Path("outputs/initial-perception.png")
            save_initial_debug_overlay(initial_captures[-1], initial_output)
            print(f"initial_perception_overlay: {initial_output.resolve()}")
        print("Full-cycle playback finished. Close the MuJoCo window to exit.")

        if primitive.controller is not None:
            while window.is_running():
                primitive.controller.step()
    return 0 if result.success else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="FR3 + Sharpa Wave mahjong simulation")
    subparsers = parser.add_subparsers(dest="command", required=True)

    check = subparsers.add_parser("check", help="compile and run a headless smoke test")
    check.add_argument("--duration", type=float, default=1.0, help="simulation seconds")
    subparsers.add_parser("view", help="launch the interactive MuJoCo viewer")

    sort_view = subparsers.add_parser(
        "sort-view",
        help="inspect the rack-free thirteen-tile sorting scene",
    )
    sort_view.add_argument("--seed", type=int, default=20260828)

    sorting_snapshot = subparsers.add_parser(
        "sorting-snapshot",
        help="render a rack-free thirteen-tile initial-state snapshot",
    )
    sorting_snapshot.add_argument("--seed", type=int, default=20260828)
    sorting_snapshot.add_argument("--output", type=Path, default=Path("outputs/sorting-scene.png"))
    sorting_snapshot.add_argument("--camera", default="sorting_overview_camera")
    sorting_snapshot.add_argument("--width", type=int, default=1280)
    sorting_snapshot.add_argument("--height", type=int, default=720)

    reset_check = subparsers.add_parser(
        "sorting-reset-check",
        help="validate many legal thirteen-tile resets without rendering",
    )
    reset_check.add_argument("--trials", type=int, default=10000)
    reset_check.add_argument("--seed", type=int, default=20260828)

    render = subparsers.add_parser("render", help="save an offscreen scene snapshot")
    render.add_argument("--output", type=Path, default=Path("outputs/scene.png"))
    render.add_argument("--camera", default="overview_camera")
    render.add_argument("--width", type=int, default=1280)
    render.add_argument("--height", type=int, default=720)

    grasp = subparsers.add_parser("grasp", help="run the single-tile grasp primitive")
    grasp.add_argument("--output", type=Path, default=Path("outputs/grasp.png"))
    grasp.add_argument("--no-render", action="store_true")
    grasp.add_argument("--camera", default="grasp_camera")
    grasp.add_argument("--width", type=int, default=1280)
    grasp.add_argument("--height", type=int, default=720)
    subparsers.add_parser("grasp-view", help="play the grasp in the interactive MuJoCo viewer")

    place = subparsers.add_parser("place", help="run grasp, observation, and rack placement")
    place.add_argument("--output", type=Path, default=Path("outputs/place.png"))
    place.add_argument("--no-render", action="store_true")
    place.add_argument("--camera", default="rack_camera")
    place.add_argument("--width", type=int, default=1280)
    place.add_argument("--height", type=int, default=720)
    subparsers.add_parser(
        "place-view", help="play grasp through rack placement in the interactive viewer"
    )

    perceive = subparsers.add_parser(
        "perceive", help="classify and estimate the tile pose from virtual RGB-D"
    )
    perceive.add_argument("--output", type=Path, default=Path("outputs/perception.png"))
    perceive.add_argument("--width", type=int, default=640)
    perceive.add_argument("--height", type=int, default=480)
    perceive.add_argument(
        "--tile-class",
        choices=CIRCLE_TILE_CLASSES,
        default=None,
        help="circle-suit face to render; defaults to config/mvp.yaml",
    )

    perceive_initial = subparsers.add_parser(
        "perceive-initial",
        help="localize the upright draw tile from the fixed RGB-D camera",
    )
    perceive_initial.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/initial-perception.png"),
    )
    perceive_initial.add_argument("--width", type=int, default=640)
    perceive_initial.add_argument("--height", type=int, default=480)

    perceive_all = subparsers.add_parser(
        "perceive-all", help="recognize all circle-suit faces and save a contact sheet"
    )
    perceive_all.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/circle-suit-perception.png"),
    )
    perceive_all.add_argument("--width", type=int, default=640)
    perceive_all.add_argument("--height", type=int, default=480)

    cycle = subparsers.add_parser(
        "cycle", help="run the complete draw, rack, regrasp, and discard task"
    )
    cycle.add_argument("--output", type=Path, default=Path("outputs/cycle.png"))
    cycle.add_argument("--no-render", action="store_true")
    cycle.add_argument("--camera", default="discard_camera")
    cycle.add_argument("--width", type=int, default=1280)
    cycle.add_argument("--height", type=int, default=720)
    cycle.add_argument("--no-perception", action="store_true")
    cycle.add_argument(
        "--perception-output",
        type=Path,
        default=Path("outputs/perception.png"),
    )
    cycle.add_argument(
        "--initial-perception-output",
        type=Path,
        default=Path("outputs/initial-perception.png"),
    )
    cycle.add_argument(
        "--tile-class",
        choices=CIRCLE_TILE_CLASSES,
        default=None,
        help="circle-suit face to run; defaults to config/mvp.yaml",
    )
    cycle_view = subparsers.add_parser(
        "cycle-view", help="play the complete tile task in the interactive viewer"
    )
    cycle_view.add_argument(
        "--tile-class",
        choices=CIRCLE_TILE_CLASSES,
        default=None,
        help="circle-suit face to run; defaults to config/mvp.yaml",
    )
    autonomous_place = subparsers.add_parser(
        "autonomous-place",
        help="find an upright tile over the workspace and place it in the rack",
    )
    autonomous_place.add_argument("--seed", type=int, default=20260828)
    autonomous_place.add_argument("--tile-x", type=float, default=None)
    autonomous_place.add_argument("--tile-y", type=float, default=None)
    autonomous_place.add_argument("--tile-yaw-degrees", type=float, default=None)
    autonomous_place.add_argument(
        "--tile-class",
        choices=CIRCLE_TILE_CLASSES,
        default=None,
    )
    autonomous_place.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/autonomous-place.png"),
    )
    autonomous_place.add_argument(
        "--perception-output",
        type=Path,
        default=Path("outputs/autonomous-workspace-perception.png"),
    )
    autonomous_place.add_argument("--no-render", action="store_true")
    autonomous_place.add_argument("--camera", default="rack_camera")
    autonomous_place.add_argument("--width", type=int, default=1280)
    autonomous_place.add_argument("--height", type=int, default=720)
    benchmark = subparsers.add_parser(
        "benchmark",
        help="run reproducible randomized grasp or full-cycle trials",
    )
    benchmark.add_argument("--task", choices=("grasp", "cycle"), default="cycle")
    benchmark.add_argument("--trials", type=int, default=5)
    benchmark.add_argument("--seed", type=int, default=20260827)
    benchmark.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="zero-based first trial index; use with --trials 1 to replay a sample",
    )
    benchmark.add_argument("--output", type=Path, default=Path("outputs/benchmark.json"))
    benchmark.add_argument("--require-acceptance", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "check":
        if args.duration <= 0:
            raise SystemExit("--duration must be positive")
        return check_scene(args.duration)
    if args.command == "view":
        return launch_viewer()
    if args.command == "sort-view":
        return launch_sorting_viewer(args.seed)
    if args.command == "sorting-snapshot":
        if args.width <= 0 or args.height <= 0:
            raise SystemExit("--width and --height must be positive")
        save_snapshot(
            build_sorting_scene(seed=args.seed),
            args.output,
            args.camera,
            args.width,
            args.height,
        )
        return 0
    if args.command == "sorting-reset-check":
        if args.trials <= 0:
            raise SystemExit("--trials must be positive")
        return check_sorting_resets(args.trials, args.seed)
    if args.command == "render":
        if args.width <= 0 or args.height <= 0:
            raise SystemExit("--width and --height must be positive")
        return render_snapshot(args.output, args.camera, args.width, args.height)
    if args.command == "grasp":
        if args.width <= 0 or args.height <= 0:
            raise SystemExit("--width and --height must be positive")
        output = None if args.no_render else args.output
        return run_grasp_demo(output, args.camera, args.width, args.height)
    if args.command == "grasp-view":
        return launch_grasp_viewer()
    if args.command == "place":
        if args.width <= 0 or args.height <= 0:
            raise SystemExit("--width and --height must be positive")
        output = None if args.no_render else args.output
        return run_place_demo(output, args.camera, args.width, args.height)
    if args.command == "place-view":
        return launch_place_viewer()
    if args.command == "perceive":
        if args.width <= 0 or args.height <= 0:
            raise SystemExit("--width and --height must be positive")
        return run_perception_demo(args.output, args.width, args.height, args.tile_class)
    if args.command == "perceive-initial":
        if args.width <= 0 or args.height <= 0:
            raise SystemExit("--width and --height must be positive")
        return run_initial_perception_demo(args.output, args.width, args.height)
    if args.command == "perceive-all":
        if args.width <= 0 or args.height <= 0:
            raise SystemExit("--width and --height must be positive")
        return run_perception_suite(args.output, args.width, args.height)
    if args.command == "cycle":
        if args.width <= 0 or args.height <= 0:
            raise SystemExit("--width and --height must be positive")
        output = None if args.no_render else args.output
        return run_cycle_demo(
            output,
            args.camera,
            args.width,
            args.height,
            use_perception=not args.no_perception,
            perception_output=args.perception_output,
            initial_perception_output=args.initial_perception_output,
            tile_class=args.tile_class,
        )
    if args.command == "cycle-view":
        return launch_cycle_viewer(args.tile_class)
    if args.command == "autonomous-place":
        if args.width <= 0 or args.height <= 0:
            raise SystemExit("--width and --height must be positive")
        return run_autonomous_place_demo(
            seed=args.seed,
            tile_x=args.tile_x,
            tile_y=args.tile_y,
            tile_yaw_degrees=args.tile_yaw_degrees,
            tile_class=args.tile_class,
            output=None if args.no_render else args.output,
            perception_output=args.perception_output,
            camera=args.camera,
            width=args.width,
            height=args.height,
        )
    if args.command == "benchmark":
        if args.trials <= 0:
            raise SystemExit("--trials must be positive")
        if args.start_index < 0:
            raise SystemExit("--start-index cannot be negative")
        return run_benchmark_demo(
            args.task,
            trials=args.trials,
            seed=args.seed,
            start_index=args.start_index,
            output=args.output,
            require_acceptance=args.require_acceptance,
        )
    raise AssertionError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    sys.exit(main())
