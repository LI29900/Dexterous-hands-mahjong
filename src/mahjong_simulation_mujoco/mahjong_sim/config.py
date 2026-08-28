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
class WorkspaceBounds:
    """Axis-aligned tabletop region expressed in world XY coordinates."""

    x: tuple[float, float]
    y: tuple[float, float]

    def validate(self) -> None:
        if len(self.x) != 2 or len(self.y) != 2:
            raise ValueError("Workspace x and y bounds must contain [minimum, maximum]")
        if self.x[0] >= self.x[1] or self.y[0] >= self.y[1]:
            raise ValueError("Workspace minimum bounds must be smaller than maximum bounds")


@dataclass(frozen=True)
class StagingConfig:
    """Virtual, non-contact staging-grid geometry."""

    origin: tuple[float, float]
    rows: int
    columns: int
    row_spacing: float
    column_spacing: float

    @property
    def capacity(self) -> int:
        return self.rows * self.columns

    def validate(self) -> None:
        if len(self.origin) != 2:
            raise ValueError("Staging origin must contain [x, y]")
        if self.rows <= 0 or self.columns <= 0:
            raise ValueError("Staging rows and columns must be positive")
        if self.row_spacing <= 0 or self.column_spacing <= 0:
            raise ValueError("Staging spacing must be positive")


@dataclass(frozen=True)
class FinalRowConfig:
    """Fixed, virtual target row and geometric acceptance tolerances."""

    center: tuple[float, float]
    spacing: float
    maximum_gap: float
    centerline_tolerance: float
    angle_tolerance_degrees: float

    def validate(self, tile_width: float) -> None:
        if len(self.center) != 2:
            raise ValueError("Final-row center must contain [x, y]")
        if self.spacing < tile_width:
            raise ValueError("Final-row spacing cannot be smaller than tile width")
        if self.spacing - tile_width > self.maximum_gap:
            raise ValueError("Configured final-row spacing exceeds maximum accepted gap")
        if self.maximum_gap < 0 or self.centerline_tolerance <= 0:
            raise ValueError("Final-row geometric tolerances are invalid")
        if not 0 < self.angle_tolerance_degrees <= 90:
            raise ValueError("Final-row angle tolerance must be in (0, 90]")


@dataclass(frozen=True)
class SortingConfig:
    """Multi-tile face-down sorting task contract."""

    tile_count: int
    max_copies_per_class: int
    source_workspace: WorkspaceBounds
    minimum_tile_clearance: float
    sampling_attempts: int
    staging: StagingConfig
    final_row: FinalRowConfig
    maximum_retries_per_tile: int
    maximum_total_retries: int
    acceptance_trials: int
    acceptance_success_rate: float

    def validate(self, tile: TileConfig) -> None:
        if self.tile_count <= 0:
            raise ValueError("Sorting tile_count must be positive")
        if not 1 <= self.max_copies_per_class <= 4:
            raise ValueError("Sorting max_copies_per_class must be in [1, 4]")
        if self.tile_count > 9 * self.max_copies_per_class:
            raise ValueError("Sorting tile_count exceeds the configured circle-suit deck")
        self.source_workspace.validate()
        if self.minimum_tile_clearance < 0 or self.sampling_attempts <= 0:
            raise ValueError("Sorting clearance and sampling-attempt values are invalid")
        self.staging.validate()
        if self.staging.capacity < self.tile_count:
            raise ValueError("Staging grid does not have enough slots for all tiles")
        if self.staging.column_spacing < tile.length + self.minimum_tile_clearance:
            raise ValueError("Staging column spacing cannot safely separate flat tiles")
        if self.staging.row_spacing < tile.width + self.minimum_tile_clearance:
            raise ValueError("Staging row spacing cannot safely separate flat tiles")
        self.final_row.validate(tile.width)
        if self.maximum_retries_per_tile < 0 or self.maximum_total_retries < 0:
            raise ValueError("Sorting retry limits cannot be negative")
        if self.acceptance_trials <= 0:
            raise ValueError("Sorting acceptance_trials must be positive")
        if not 0 <= self.acceptance_success_rate <= 1:
            raise ValueError("Sorting acceptance_success_rate must be in [0, 1]")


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
    sorting: SortingConfig


def _required(mapping: dict[str, Any], key: str, source: Path) -> Any:
    try:
        return mapping[key]
    except KeyError as error:
        raise ValueError(f"Missing required key '{key}' in {source}") from error


def _float_pair(value: Any, key: str, source: Path) -> tuple[float, float]:
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{key} must contain [first, second] in {source}")
    return (float(value[0]), float(value[1]))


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
    sorting_raw = _required(raw, "sorting", path)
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

    source_workspace_raw = _required(sorting_raw, "source_workspace_m", path)
    staging_raw = _required(sorting_raw, "staging", path)
    final_row_raw = _required(sorting_raw, "final_row", path)
    sorting_acceptance_raw = _required(sorting_raw, "acceptance", path)
    sorting = SortingConfig(
        tile_count=int(_required(sorting_raw, "tile_count", path)),
        max_copies_per_class=int(_required(sorting_raw, "max_copies_per_class", path)),
        source_workspace=WorkspaceBounds(
            x=_float_pair(_required(source_workspace_raw, "x", path), "source_workspace_m.x", path),
            y=_float_pair(_required(source_workspace_raw, "y", path), "source_workspace_m.y", path),
        ),
        minimum_tile_clearance=float(_required(sorting_raw, "minimum_tile_clearance_m", path)),
        sampling_attempts=int(_required(sorting_raw, "sampling_attempts", path)),
        staging=StagingConfig(
            origin=_float_pair(_required(staging_raw, "origin_m", path), "staging.origin_m", path),
            rows=int(_required(staging_raw, "rows", path)),
            columns=int(_required(staging_raw, "columns", path)),
            row_spacing=float(_required(staging_raw, "row_spacing_m", path)),
            column_spacing=float(_required(staging_raw, "column_spacing_m", path)),
        ),
        final_row=FinalRowConfig(
            center=_float_pair(
                _required(final_row_raw, "center_m", path),
                "final_row.center_m",
                path,
            ),
            spacing=float(_required(final_row_raw, "spacing_m", path)),
            maximum_gap=float(_required(final_row_raw, "maximum_gap_m", path)),
            centerline_tolerance=float(_required(final_row_raw, "centerline_tolerance_m", path)),
            angle_tolerance_degrees=float(
                _required(final_row_raw, "angle_tolerance_degrees", path)
            ),
        ),
        maximum_retries_per_tile=int(_required(sorting_raw, "maximum_retries_per_tile", path)),
        maximum_total_retries=int(_required(sorting_raw, "maximum_total_retries", path)),
        acceptance_trials=int(_required(sorting_acceptance_raw, "trials", path)),
        acceptance_success_rate=float(_required(sorting_acceptance_raw, "success_rate", path)),
    )
    sorting.validate(tile)

    config = SimulationConfig(
        arm_model=str(_required(_required(robot, "arm", path), "model", path)),
        hand_model=str(_required(_required(robot, "hand", path), "model", path)),
        hand_side=str(_required(_required(robot, "hand", path), "side", path)),
        tile=tile,
        perception=perception,
        randomization=randomization,
        acceptance=acceptance,
        sorting=sorting,
    )
    if config.arm_model != "franka_research_3":
        raise ValueError(f"Initial scene supports franka_research_3, got {config.arm_model}")
    if config.hand_model != "sharpa_wave" or config.hand_side != "right":
        raise ValueError("Initial scene supports the right Sharpa Wave hand")
    return config
