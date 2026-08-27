"""Typed access to the MVP YAML configuration."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from mahjong_sim.paths import CONFIG_PATH
from mahjong_sim.tile_faces import get_circle_tile_face


@dataclass(frozen=True)
class TileConfig:
    """Physical parameters for one mahjong tile, expressed in SI units."""

    length: float
    width: float
    height: float
    nominal_mass: float
    minimum_mass: float
    maximum_mass: float
    face_class: str

    @property
    def half_size(self) -> tuple[float, float, float]:
        """MuJoCo box half-size for a standing tile: depth, width, height."""

        return (self.height / 2, self.width / 2, self.length / 2)

    def validate(self) -> None:
        dimensions = (self.length, self.width, self.height)
        if any(value <= 0 for value in dimensions):
            raise ValueError(f"Tile dimensions must be positive, got {dimensions}")
        if not 0 < self.minimum_mass <= self.nominal_mass <= self.maximum_mass:
            raise ValueError(
                "Tile masses must satisfy 0 < minimum <= nominal <= maximum, got "
                f"{self.minimum_mass}, {self.nominal_mass}, {self.maximum_mass}"
            )
        if not self.face_class:
            raise ValueError("Tile face_class cannot be empty")
        get_circle_tile_face(self.face_class)


@dataclass(frozen=True)
class TileColorThreshold:
    """Calibratable warm-ivory RGB limits for extracting a tile body."""

    minimum_rgb: tuple[float, float, float]
    minimum_red_green_ratio: float
    minimum_green_blue_ratio: float
    minimum_red_blue_difference: float
    minimum_component_area: int
    maximum_depth_deviation: float

    def validate(self) -> None:
        if len(self.minimum_rgb) != 3 or any(not 0 <= value <= 255 for value in self.minimum_rgb):
            raise ValueError("minimum_rgb must contain three values in [0, 255]")
        if self.minimum_red_green_ratio <= 0 or self.minimum_green_blue_ratio <= 0:
            raise ValueError("RGB ratios must be positive")
        if self.minimum_red_blue_difference < 0:
            raise ValueError("minimum_red_blue_difference cannot be negative")
        if self.minimum_component_area <= 0:
            raise ValueError("minimum_component_area must be positive")
        if self.maximum_depth_deviation <= 0:
            raise ValueError("maximum_depth_deviation must be positive")


@dataclass(frozen=True)
class PerceptionConfig:
    """Fixed virtual-camera and RGB detector configuration."""

    camera_name: str
    initial_camera_name: str
    image_width: int
    image_height: int
    tile_color_threshold: TileColorThreshold

    def validate(self) -> None:
        if not self.camera_name:
            raise ValueError("Perception camera_name cannot be empty")
        if not self.initial_camera_name:
            raise ValueError("Perception initial_camera_name cannot be empty")
        if self.image_width <= 0 or self.image_height <= 0:
            raise ValueError("Perception image dimensions must be positive")
        self.tile_color_threshold.validate()


@dataclass(frozen=True)
class RandomizationConfig:
    """Bounded distributions used by reproducible simulation trials."""

    initial_xy_offset: float
    initial_yaw_degrees: float
    tile_friction_minimum: float
    tile_friction_maximum: float
    control_latency_minimum: float
    control_latency_maximum: float
    camera_position_bias: float
    camera_rotation_bias_degrees: float
    rgb_noise_standard_deviation_minimum: float
    rgb_noise_standard_deviation_maximum: float
    depth_noise_standard_deviation_minimum: float
    depth_noise_standard_deviation_maximum: float
    arm_control_gain_scale_minimum: float
    arm_control_gain_scale_maximum: float

    def validate(self) -> None:
        if self.initial_xy_offset < 0 or self.initial_yaw_degrees < 0:
            raise ValueError("Initial pose randomization bounds cannot be negative")
        if not 0 < self.tile_friction_minimum <= self.tile_friction_maximum:
            raise ValueError("Tile friction bounds must satisfy 0 < minimum <= maximum")
        if not 0 <= self.control_latency_minimum <= self.control_latency_maximum:
            raise ValueError("Control latency bounds must satisfy 0 <= minimum <= maximum")
        if self.camera_position_bias < 0 or self.camera_rotation_bias_degrees < 0:
            raise ValueError("Camera calibration-error bounds cannot be negative")
        if not (
            0
            <= self.rgb_noise_standard_deviation_minimum
            <= self.rgb_noise_standard_deviation_maximum
        ):
            raise ValueError("RGB noise bounds must satisfy 0 <= minimum <= maximum")
        if not (
            0
            <= self.depth_noise_standard_deviation_minimum
            <= self.depth_noise_standard_deviation_maximum
        ):
            raise ValueError("Depth noise bounds must satisfy 0 <= minimum <= maximum")
        if not 0 < self.arm_control_gain_scale_minimum <= self.arm_control_gain_scale_maximum:
            raise ValueError("Arm control-gain bounds must satisfy 0 < minimum <= maximum")


@dataclass(frozen=True)
class AcceptanceConfig:
    """Required trial counts and raw success-rate thresholds."""

    single_tile_trials: int
    single_tile_success_rate: float
    full_cycle_trials: int
    full_cycle_success_rate: float

    def validate(self) -> None:
        if self.single_tile_trials <= 0 or self.full_cycle_trials <= 0:
            raise ValueError("Acceptance trial counts must be positive")
        if not 0 <= self.single_tile_success_rate <= 1:
            raise ValueError("single_tile_success_rate must be in [0, 1]")
        if not 0 <= self.full_cycle_success_rate <= 1:
            raise ValueError("full_cycle_success_rate must be in [0, 1]")


@dataclass(frozen=True)
class SimulationConfig:
    """Subset of project configuration needed to build the initial simulation."""

    arm_model: str
    hand_model: str
    hand_side: str
    tile: TileConfig
    perception: PerceptionConfig
    randomization: RandomizationConfig
    acceptance: AcceptanceConfig


def _required(mapping: dict[str, Any], key: str, source: Path) -> Any:
    try:
        return mapping[key]
    except KeyError as error:
        raise ValueError(f"Missing required key '{key}' in {source}") from error


def load_config(path: Path = CONFIG_PATH) -> SimulationConfig:
    """Load and validate the simulation configuration."""

    with path.open(encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)

    if not isinstance(raw, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")

    robot = _required(raw, "robot", path)
    tile_raw = _required(raw, "mahjong_tile", path)
    perception_raw = _required(raw, "perception", path)
    simulation_raw = _required(raw, "simulation", path)
    randomization_raw = _required(simulation_raw, "randomization", path)
    acceptance_raw = _required(raw, "acceptance", path)
    tile_color_raw = _required(perception_raw, "tile_color_threshold", path)
    size = _required(tile_raw, "size_m", path)
    mass = _required(tile_raw, "mass_kg", path)

    tile = TileConfig(
        length=float(_required(size, "length", path)),
        width=float(_required(size, "width", path)),
        height=float(_required(size, "height", path)),
        nominal_mass=float(_required(mass, "nominal", path)),
        minimum_mass=float(_required(mass, "minimum", path)),
        maximum_mass=float(_required(mass, "maximum", path)),
        face_class=str(_required(tile_raw, "face_class", path)),
    )
    tile.validate()
    minimum_rgb_raw = _required(tile_color_raw, "minimum_rgb", path)
    if not isinstance(minimum_rgb_raw, list) or len(minimum_rgb_raw) != 3:
        raise ValueError(f"tile_color_threshold.minimum_rgb must have three values in {path}")
    tile_color_threshold = TileColorThreshold(
        minimum_rgb=tuple(float(value) for value in minimum_rgb_raw),
        minimum_red_green_ratio=float(_required(tile_color_raw, "minimum_red_green_ratio", path)),
        minimum_green_blue_ratio=float(_required(tile_color_raw, "minimum_green_blue_ratio", path)),
        minimum_red_blue_difference=float(
            _required(tile_color_raw, "minimum_red_blue_difference", path)
        ),
        minimum_component_area=int(_required(tile_color_raw, "minimum_component_area", path)),
        maximum_depth_deviation=float(_required(tile_color_raw, "maximum_depth_deviation", path)),
    )
    perception = PerceptionConfig(
        camera_name=str(_required(perception_raw, "camera_name", path)),
        initial_camera_name=str(_required(perception_raw, "initial_camera_name", path)),
        image_width=int(_required(perception_raw, "image_width", path)),
        image_height=int(_required(perception_raw, "image_height", path)),
        tile_color_threshold=tile_color_threshold,
    )
    perception.validate()
    tile_friction_raw = _required(randomization_raw, "tile_sliding_friction", path)
    control_latency_raw = _required(randomization_raw, "control_latency_s", path)
    rgb_noise_raw = _required(randomization_raw, "rgb_noise_standard_deviation", path)
    depth_noise_raw = _required(
        randomization_raw,
        "depth_noise_standard_deviation_m",
        path,
    )
    arm_control_gain_raw = _required(randomization_raw, "arm_control_gain_scale", path)
    if not isinstance(tile_friction_raw, list) or len(tile_friction_raw) != 2:
        raise ValueError(f"tile_sliding_friction must contain [minimum, maximum] in {path}")
    if not isinstance(control_latency_raw, list) or len(control_latency_raw) != 2:
        raise ValueError(f"control_latency_s must contain [minimum, maximum] in {path}")
    if not isinstance(rgb_noise_raw, list) or len(rgb_noise_raw) != 2:
        raise ValueError(f"rgb_noise_standard_deviation must contain [minimum, maximum] in {path}")
    if not isinstance(depth_noise_raw, list) or len(depth_noise_raw) != 2:
        raise ValueError(
            f"depth_noise_standard_deviation_m must contain [minimum, maximum] in {path}"
        )
    if not isinstance(arm_control_gain_raw, list) or len(arm_control_gain_raw) != 2:
        raise ValueError(f"arm_control_gain_scale must contain [minimum, maximum] in {path}")
    randomization = RandomizationConfig(
        initial_xy_offset=float(_required(randomization_raw, "initial_xy_offset_m", path)),
        initial_yaw_degrees=float(_required(randomization_raw, "initial_yaw_degrees", path)),
        tile_friction_minimum=float(tile_friction_raw[0]),
        tile_friction_maximum=float(tile_friction_raw[1]),
        control_latency_minimum=float(control_latency_raw[0]),
        control_latency_maximum=float(control_latency_raw[1]),
        camera_position_bias=float(_required(randomization_raw, "camera_position_bias_m", path)),
        camera_rotation_bias_degrees=float(
            _required(randomization_raw, "camera_rotation_bias_degrees", path)
        ),
        rgb_noise_standard_deviation_minimum=float(rgb_noise_raw[0]),
        rgb_noise_standard_deviation_maximum=float(rgb_noise_raw[1]),
        depth_noise_standard_deviation_minimum=float(depth_noise_raw[0]),
        depth_noise_standard_deviation_maximum=float(depth_noise_raw[1]),
        arm_control_gain_scale_minimum=float(arm_control_gain_raw[0]),
        arm_control_gain_scale_maximum=float(arm_control_gain_raw[1]),
    )
    randomization.validate()
    acceptance = AcceptanceConfig(
        single_tile_trials=int(_required(acceptance_raw, "single_tile_trials", path)),
        single_tile_success_rate=float(_required(acceptance_raw, "single_tile_success_rate", path)),
        full_cycle_trials=int(_required(acceptance_raw, "full_cycle_trials", path)),
        full_cycle_success_rate=float(_required(acceptance_raw, "full_cycle_success_rate", path)),
    )
    acceptance.validate()

    config = SimulationConfig(
        arm_model=str(_required(_required(robot, "arm", path), "model", path)),
        hand_model=str(_required(_required(robot, "hand", path), "model", path)),
        hand_side=str(_required(_required(robot, "hand", path), "side", path)),
        tile=tile,
        perception=perception,
        randomization=randomization,
        acceptance=acceptance,
    )
    if config.arm_model != "franka_research_3":
        raise ValueError(f"Initial scene supports franka_research_3, got {config.arm_model}")
    if config.hand_model != "sharpa_wave" or config.hand_side != "right":
        raise ValueError("Initial scene supports the right Sharpa Wave hand")
    return config
