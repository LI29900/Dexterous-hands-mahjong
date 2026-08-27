import mujoco
import numpy as np
import pytest
from mahjong_sim import evaluation
from mahjong_sim.config import load_config
from mahjong_sim.evaluation import TrialResult, run_benchmark, run_randomized_trial, wilson_interval
from mahjong_sim.motion import PositionController
from mahjong_sim.randomization import TrialParameters, sample_trial_parameters
from mahjong_sim.scene import TILE_INITIAL_POS, build_scene


def test_trial_sampling_is_reproducible_and_bounded() -> None:
    config = load_config()

    first = sample_trial_parameters(config, base_seed=1234, trial_index=7)
    repeated = sample_trial_parameters(config, base_seed=1234, trial_index=7)
    different = sample_trial_parameters(config, base_seed=1234, trial_index=8)

    assert first == repeated
    assert first != different
    assert config.tile.minimum_mass <= first.tile_mass <= config.tile.maximum_mass
    assert abs(first.initial_x_offset) <= config.randomization.initial_xy_offset
    assert abs(first.initial_y_offset) <= config.randomization.initial_xy_offset
    assert abs(first.initial_yaw_degrees) <= config.randomization.initial_yaw_degrees
    assert (
        config.randomization.tile_friction_minimum
        <= first.tile_sliding_friction
        <= config.randomization.tile_friction_maximum
    )
    assert (
        config.randomization.control_latency_minimum
        <= first.control_latency_seconds
        <= config.randomization.control_latency_maximum
    )
    assert all(
        abs(value) <= config.randomization.camera_position_bias
        for value in first.camera_position_bias
    )
    assert all(
        abs(value) <= config.randomization.camera_rotation_bias_degrees
        for value in first.camera_rotation_bias_degrees
    )
    assert (
        config.randomization.rgb_noise_standard_deviation_minimum
        <= first.rgb_noise_standard_deviation
        <= config.randomization.rgb_noise_standard_deviation_maximum
    )
    assert (
        config.randomization.depth_noise_standard_deviation_minimum
        <= first.depth_noise_standard_deviation
        <= config.randomization.depth_noise_standard_deviation_maximum
    )
    assert (
        config.randomization.arm_control_gain_scale_minimum
        <= first.arm_control_gain_scale
        <= config.randomization.arm_control_gain_scale_maximum
    )
    assert 0 <= first.perception_noise_seed < 2**32


def test_randomized_scene_applies_recorded_physics_and_pose() -> None:
    parameters = TrialParameters(
        base_seed=12,
        trial_index=3,
        tile_class="seven_dots",
        tile_mass=0.009,
        initial_x_offset=0.004,
        initial_y_offset=-0.003,
        initial_yaw_degrees=8.0,
        tile_sliding_friction=0.57,
        control_latency_seconds=0.018,
        arm_control_gain_scale=0.9,
    )

    reference_scene = build_scene()
    scene = build_scene(trial_parameters=parameters)
    body_id = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, "draw_tile")
    geom_id = mujoco.mj_name2id(
        scene.model,
        mujoco.mjtObj.mjOBJ_GEOM,
        "draw_tile_collision",
    )

    assert scene.tile_class == "seven_dots"
    assert scene.trial_parameters == parameters
    assert scene.control_latency_seconds == pytest.approx(0.018)
    assert scene.model.body_mass[body_id] == pytest.approx(0.009)
    assert scene.model.geom_friction[geom_id, 0] == pytest.approx(0.57)
    assert scene.model.actuator_gainprm[:7, 0] == pytest.approx(
        0.9 * reference_scene.model.actuator_gainprm[:7, 0]
    )
    assert scene.model.actuator_gainprm[7:, 0] == pytest.approx(
        reference_scene.model.actuator_gainprm[7:, 0]
    )
    assert scene.data.xpos[body_id, :2] == pytest.approx(TILE_INITIAL_POS[:2] + [0.004, -0.003])
    assert scene.data.xmat[body_id].reshape(3, 3)[1, 0] == pytest.approx(np.sin(np.deg2rad(8.0)))


def test_position_controller_delays_applied_commands() -> None:
    scene = build_scene()
    timestep = scene.model.opt.timestep
    controller = PositionController(
        scene.model,
        scene.data,
        control_latency_seconds=2 * timestep,
    )
    initial = scene.data.ctrl.copy()
    command = initial.copy()
    command[0] += 0.1
    scene.data.ctrl[:] = command

    controller.step()
    assert controller.last_applied_control == pytest.approx(initial)
    controller.step()
    assert controller.last_applied_control == pytest.approx(initial)
    controller.step()
    assert controller.last_applied_control == pytest.approx(command)
    assert scene.data.ctrl == pytest.approx(command)


def test_wilson_interval_and_benchmark_failure_aggregation(monkeypatch) -> None:
    config = load_config()

    def fake_trial(task, parameters, *, config=None):
        success = parameters.trial_index != 1
        return TrialResult(
            parameters=parameters,
            success=success,
            failure_stage=None if success else "grasp",
            error_message=None,
            elapsed_seconds=0.01,
            lift_delta=0.08 if success else 0.0,
            contact_penetration=0.001,
            initial_perception_confidence=0.9,
            discard_xy_error=None,
            discard_height_error=None,
            face_up_score=None,
            maximum_environment_penetration=None,
        )

    monkeypatch.setattr(evaluation, "run_randomized_trial", fake_trial)
    report = run_benchmark("grasp", trials=3, base_seed=99, config=config)
    interval = wilson_interval(2, 3)

    assert report.success_count == 2
    assert report.success_rate == pytest.approx(2 / 3)
    assert (report.wilson_95_low, report.wilson_95_high) == pytest.approx(interval)
    assert report.failure_counts == {"grasp": 1}
    assert not report.meets_required_trial_count
    assert not report.meets_success_rate
    assert not report.accepted
    assert report.to_dict()["base_seed"] == 99
    assert report.to_dict()["schema_version"] == 2


def test_benchmark_can_start_at_specific_trial(monkeypatch) -> None:
    config = load_config()
    observed_indices: list[int] = []

    def fake_trial(task, parameters, *, config=None):
        observed_indices.append(parameters.trial_index)
        return TrialResult(
            parameters=parameters,
            success=True,
            failure_stage=None,
            error_message=None,
            elapsed_seconds=0.01,
            lift_delta=0.08,
            contact_penetration=0.001,
            initial_perception_confidence=0.9,
            discard_xy_error=None,
            discard_height_error=None,
            face_up_score=None,
            maximum_environment_penetration=None,
        )

    monkeypatch.setattr(evaluation, "run_randomized_trial", fake_trial)
    report = run_benchmark(
        "grasp",
        trials=2,
        base_seed=99,
        start_trial_index=24,
        config=config,
    )

    assert observed_indices == [24, 25]
    assert [result.parameters.trial_index for result in report.trials] == [24, 25]


def test_randomized_visual_grasp_covers_combined_boundary() -> None:
    parameters = TrialParameters(
        base_seed=7,
        trial_index=0,
        tile_class="nine_dots",
        tile_mass=0.009,
        initial_x_offset=0.005,
        initial_y_offset=-0.005,
        initial_yaw_degrees=10.0,
        tile_sliding_friction=0.55,
        control_latency_seconds=0.020,
    )

    result = run_randomized_trial("grasp", parameters)

    assert result.success
    assert result.failure_stage is None
    assert result.lift_delta >= 0.05
    assert result.contact_penetration < 0.003


@pytest.mark.parametrize(
    ("base_seed", "trial_index"),
    [
        (20260827, 3),
        (20260827, 4),
        (20260827, 24),
        (20260827, 34),
        (20260828, 0),
        (20260829, 4),
        (20260831, 6),
        (20260831, 7),
        (20260831, 89),
    ],
)
def test_randomized_full_cycle_recovers_known_boundary_cases(
    base_seed: int,
    trial_index: int,
) -> None:
    config = load_config()
    parameters = sample_trial_parameters(
        config,
        base_seed=base_seed,
        trial_index=trial_index,
    )

    result = run_randomized_trial("cycle", parameters, config=config)

    assert result.success
    assert result.failure_stage is None
    assert result.discard_xy_error is not None and result.discard_xy_error < 0.015
    assert result.maximum_environment_penetration is not None
    assert result.maximum_environment_penetration < 0.001
