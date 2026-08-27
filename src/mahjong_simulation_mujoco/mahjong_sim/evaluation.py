"""Batch evaluation of randomized visual grasp and full-cycle trials."""

from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Literal

from mahjong_sim.config import SimulationConfig, load_config
from mahjong_sim.cycle import FullTileCycle
from mahjong_sim.grasp import SingleTileGrasp
from mahjong_sim.kinematics import IKError
from mahjong_sim.perception import VirtualInitialTilePerception, VirtualTilePerception
from mahjong_sim.randomization import TrialParameters, sample_trial_parameters
from mahjong_sim.scene import build_scene

BenchmarkTask = Literal["grasp", "cycle"]


@dataclass(frozen=True)
class TrialResult:
    """Parameters and measurable outcome for one randomized trial."""

    parameters: TrialParameters
    success: bool
    failure_stage: str | None
    error_message: str | None
    elapsed_seconds: float
    lift_delta: float
    contact_penetration: float
    initial_perception_confidence: float
    discard_xy_error: float | None
    discard_height_error: float | None
    face_up_score: float | None
    maximum_environment_penetration: float | None


@dataclass(frozen=True)
class BenchmarkReport:
    """Aggregate randomized-trial result with acceptance and uncertainty metrics."""

    task: BenchmarkTask
    base_seed: int
    trial_count: int
    required_trial_count: int
    success_count: int
    success_rate: float
    target_success_rate: float
    wilson_95_low: float
    wilson_95_high: float
    meets_required_trial_count: bool
    meets_success_rate: bool
    accepted: bool
    failure_counts: dict[str, int]
    trials: tuple[TrialResult, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable report without simulator objects or arrays."""

        payload = asdict(self)
        payload["schema_version"] = 2
        return payload


def wilson_interval(
    successes: int,
    trials: int,
    z_score: float = 1.959963984540054,
) -> tuple[float, float]:
    """Calculate a two-sided Wilson score interval for a binomial success rate."""

    if trials <= 0:
        raise ValueError("trials must be positive")
    if not 0 <= successes <= trials:
        raise ValueError("successes must be between zero and trials")
    proportion = successes / trials
    denominator = 1 + z_score**2 / trials
    center = (proportion + z_score**2 / (2 * trials)) / denominator
    half_width = (
        z_score
        * (proportion * (1 - proportion) / trials + z_score**2 / (4 * trials**2)) ** 0.5
        / denominator
    )
    return max(0.0, center - half_width), min(1.0, center + half_width)


def run_randomized_trial(
    task: BenchmarkTask,
    parameters: TrialParameters,
    *,
    config: SimulationConfig | None = None,
) -> TrialResult:
    """Run one visual trial from an explicit, fully recorded parameter sample."""

    if task not in ("grasp", "cycle"):
        raise ValueError(f"Unsupported benchmark task: {task}")
    scene = build_scene(config, trial_parameters=parameters)
    initial_pipeline = VirtualInitialTilePerception(scene)
    initial_observations = []

    def observe_initial_tile():
        observation = initial_pipeline.observe().observation
        initial_observations.append(observation)
        return observation

    started_at = perf_counter()
    if task == "grasp":
        try:
            result = SingleTileGrasp(
                scene,
                initial_observer=observe_initial_tile,
            ).run()
        except IKError as error:
            return TrialResult(
                parameters=parameters,
                success=False,
                failure_stage="ik_error",
                error_message=str(error),
                elapsed_seconds=perf_counter() - started_at,
                lift_delta=0.0,
                contact_penetration=0.0,
                initial_perception_confidence=(
                    0.0 if not initial_observations else initial_observations[-1].confidence
                ),
                discard_xy_error=None,
                discard_height_error=None,
                face_up_score=None,
                maximum_environment_penetration=None,
            )
        initial_observation = result.initial_observation
        failure_stage = None
        if not result.success:
            failure_stage = (
                "initial_perception"
                if result.planning_pose_source == "perception_failed"
                else "grasp"
            )
        return TrialResult(
            parameters=parameters,
            success=result.success,
            failure_stage=failure_stage,
            error_message=None,
            elapsed_seconds=perf_counter() - started_at,
            lift_delta=result.lift_delta,
            contact_penetration=result.contact_penetration,
            initial_perception_confidence=(
                0.0 if initial_observation is None else initial_observation.confidence
            ),
            discard_xy_error=None,
            discard_height_error=None,
            face_up_score=None,
            maximum_environment_penetration=None,
        )

    held_pipeline = VirtualTilePerception(scene)
    primitive = FullTileCycle(
        scene,
        initial_observer=observe_initial_tile,
        observer=lambda: held_pipeline.observe().observation,
    )
    try:
        result = primitive.run()
    except IKError as error:
        phase = primitive.phases[-1] if primitive.phases else "initialization"
        return TrialResult(
            parameters=parameters,
            success=False,
            failure_stage=f"ik_error:{phase}",
            error_message=str(error),
            elapsed_seconds=perf_counter() - started_at,
            lift_delta=0.0,
            contact_penetration=0.0,
            initial_perception_confidence=(
                0.0 if not initial_observations else initial_observations[-1].confidence
            ),
            discard_xy_error=None,
            discard_height_error=None,
            face_up_score=None,
            maximum_environment_penetration=None,
        )
    grasp = result.rack_place.grasp
    initial_observation = result.initial_observation
    return TrialResult(
        parameters=parameters,
        success=result.success,
        failure_stage=result.failure_stage,
        error_message=None,
        elapsed_seconds=perf_counter() - started_at,
        lift_delta=grasp.lift_delta,
        contact_penetration=grasp.contact_penetration,
        initial_perception_confidence=(
            0.0 if initial_observation is None else initial_observation.confidence
        ),
        discard_xy_error=result.discard_xy_error,
        discard_height_error=result.discard_height_error,
        face_up_score=result.face_up_score,
        maximum_environment_penetration=result.maximum_environment_penetration,
    )


def run_benchmark(
    task: BenchmarkTask,
    *,
    trials: int,
    base_seed: int,
    start_trial_index: int = 0,
    config: SimulationConfig | None = None,
    on_trial: Callable[[TrialResult], None] | None = None,
) -> BenchmarkReport:
    """Run a deterministic sequence of randomized trials and aggregate failures."""

    if task not in ("grasp", "cycle"):
        raise ValueError(f"Unsupported benchmark task: {task}")
    if trials <= 0:
        raise ValueError("trials must be positive")
    if start_trial_index < 0:
        raise ValueError("start_trial_index cannot be negative")
    config = config or load_config()
    results: list[TrialResult] = []
    for trial_index in range(start_trial_index, start_trial_index + trials):
        parameters = sample_trial_parameters(
            config,
            base_seed=base_seed,
            trial_index=trial_index,
        )
        result = run_randomized_trial(task, parameters, config=config)
        results.append(result)
        if on_trial is not None:
            on_trial(result)

    success_count = sum(result.success for result in results)
    success_rate = success_count / trials
    interval_low, interval_high = wilson_interval(success_count, trials)
    if task == "grasp":
        required_trial_count = config.acceptance.single_tile_trials
        target_success_rate = config.acceptance.single_tile_success_rate
    else:
        required_trial_count = config.acceptance.full_cycle_trials
        target_success_rate = config.acceptance.full_cycle_success_rate
    failure_counts = Counter(
        result.failure_stage or "unknown" for result in results if not result.success
    )
    meets_required_trial_count = trials >= required_trial_count
    meets_success_rate = success_rate >= target_success_rate
    return BenchmarkReport(
        task=task,
        base_seed=base_seed,
        trial_count=trials,
        required_trial_count=required_trial_count,
        success_count=success_count,
        success_rate=success_rate,
        target_success_rate=target_success_rate,
        wilson_95_low=interval_low,
        wilson_95_high=interval_high,
        meets_required_trial_count=meets_required_trial_count,
        meets_success_rate=meets_success_rate,
        accepted=meets_required_trial_count and meets_success_rate,
        failure_counts=dict(sorted(failure_counts.items())),
        trials=tuple(results),
    )
