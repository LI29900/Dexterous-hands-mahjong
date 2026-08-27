"""Reproducible domain-randomization samples for simulation evaluation."""

from dataclasses import dataclass

import numpy as np

from mahjong_sim.config import SimulationConfig
from mahjong_sim.tile_faces import CIRCLE_TILE_CLASSES


@dataclass(frozen=True)
class TrialParameters:
    """Complete physical and scene parameters for one reproducible trial."""

    base_seed: int
    trial_index: int
    tile_class: str
    tile_mass: float
    initial_x_offset: float
    initial_y_offset: float
    initial_yaw_degrees: float
    tile_sliding_friction: float
    control_latency_seconds: float
    camera_position_bias: tuple[float, float, float] = (0.0, 0.0, 0.0)
    camera_rotation_bias_degrees: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rgb_noise_standard_deviation: float = 0.0
    depth_noise_standard_deviation: float = 0.0
    arm_control_gain_scale: float = 1.0
    perception_noise_seed: int = 0


def sample_trial_parameters(
    config: SimulationConfig,
    *,
    base_seed: int,
    trial_index: int,
) -> TrialParameters:
    """Sample one trial independently from its base seed and zero-based index."""

    if trial_index < 0:
        raise ValueError("trial_index cannot be negative")
    randomization = config.randomization
    rng = np.random.default_rng(np.random.SeedSequence([base_seed, trial_index]))
    tile_class = CIRCLE_TILE_CLASSES[int(rng.integers(0, len(CIRCLE_TILE_CLASSES)))]
    return TrialParameters(
        base_seed=int(base_seed),
        trial_index=trial_index,
        tile_class=tile_class,
        tile_mass=float(rng.uniform(config.tile.minimum_mass, config.tile.maximum_mass)),
        initial_x_offset=float(
            rng.uniform(-randomization.initial_xy_offset, randomization.initial_xy_offset)
        ),
        initial_y_offset=float(
            rng.uniform(-randomization.initial_xy_offset, randomization.initial_xy_offset)
        ),
        initial_yaw_degrees=float(
            rng.uniform(-randomization.initial_yaw_degrees, randomization.initial_yaw_degrees)
        ),
        tile_sliding_friction=float(
            rng.uniform(
                randomization.tile_friction_minimum,
                randomization.tile_friction_maximum,
            )
        ),
        control_latency_seconds=float(
            rng.uniform(
                randomization.control_latency_minimum,
                randomization.control_latency_maximum,
            )
        ),
        camera_position_bias=tuple(
            float(value)
            for value in rng.uniform(
                -randomization.camera_position_bias,
                randomization.camera_position_bias,
                size=3,
            )
        ),
        camera_rotation_bias_degrees=tuple(
            float(value)
            for value in rng.uniform(
                -randomization.camera_rotation_bias_degrees,
                randomization.camera_rotation_bias_degrees,
                size=3,
            )
        ),
        rgb_noise_standard_deviation=float(
            rng.uniform(
                randomization.rgb_noise_standard_deviation_minimum,
                randomization.rgb_noise_standard_deviation_maximum,
            )
        ),
        depth_noise_standard_deviation=float(
            rng.uniform(
                randomization.depth_noise_standard_deviation_minimum,
                randomization.depth_noise_standard_deviation_maximum,
            )
        ),
        arm_control_gain_scale=float(
            rng.uniform(
                randomization.arm_control_gain_scale_minimum,
                randomization.arm_control_gain_scale_maximum,
            )
        ),
        perception_noise_seed=int(rng.integers(0, 2**32 - 1)),
    )
