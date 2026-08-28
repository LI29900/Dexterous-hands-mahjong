"""Task contract, reproducible sampling, and evaluation for thirteen-tile sorting."""

from dataclasses import dataclass
from math import acos, cos, sin

import numpy as np

from mahjong_sim.config import SimulationConfig, SortingConfig, load_config
from mahjong_sim.tile_faces import CIRCLE_TILE_CLASSES

FACE_DOWN_ROLL_DEGREES = 90.0


@dataclass(frozen=True)
class TileSpawn:
    """Teacher-only identity and initial pose for one face-down tile."""

    track_id: str
    tile_class: str
    position: tuple[float, float, float]
    quaternion: tuple[float, float, float, float]
    yaw_degrees: float


@dataclass(frozen=True)
class SortingEpisodeSpec:
    """Reproducible teacher specification used to initialize and score an episode."""

    seed: int
    tiles: tuple[TileSpawn, ...]


@dataclass(frozen=True)
class RowTarget:
    """One virtual slot in the fixed final row."""

    slot_index: int
    tile_class: str
    position: tuple[float, float, float]
    quaternion: tuple[float, float, float, float]


@dataclass(frozen=True)
class PlacedTilePose:
    """Sensor-derived tile identity and pose supplied to the independent evaluator."""

    track_id: str
    tile_class: str
    position: tuple[float, float, float]
    quaternion: tuple[float, float, float, float]


@dataclass(frozen=True)
class RowEvaluation:
    """Detailed final-row result with no dependency on controller internals."""

    success: bool
    tile_count_correct: bool
    order_correct: bool
    gaps_valid: bool
    geometry_valid: bool
    maximum_gap: float
    mean_gap: float
    maximum_centerline_error: float
    row_center_error: float
    maximum_upright_error_degrees: float
    maximum_face_error_degrees: float


def _quaternion_multiply(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    lw, lx, ly, lz = left
    rw, rx, ry, rz = right
    quaternion = np.array(
        [
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        ],
        dtype=float,
    )
    quaternion /= np.linalg.norm(quaternion)
    return tuple(float(value) for value in quaternion)


def face_down_quaternion(yaw_degrees: float) -> tuple[float, float, float, float]:
    """Orient local +X (the decorated face) toward the tabletop."""

    half_yaw = np.deg2rad(yaw_degrees) / 2
    yaw = (cos(half_yaw), 0.0, 0.0, sin(half_yaw))
    half_roll = np.deg2rad(FACE_DOWN_ROLL_DEGREES) / 2
    face_down = (cos(half_roll), 0.0, sin(half_roll), 0.0)
    return _quaternion_multiply(yaw, face_down)


def _rectangle_axes(yaw_radians: float) -> tuple[np.ndarray, np.ndarray]:
    longitudinal = np.array([cos(yaw_radians), sin(yaw_radians)], dtype=float)
    lateral = np.array([-sin(yaw_radians), cos(yaw_radians)], dtype=float)
    return longitudinal, lateral


def oriented_tiles_overlap(
    first_xy: tuple[float, float],
    first_yaw_degrees: float,
    second_xy: tuple[float, float],
    second_yaw_degrees: float,
    *,
    tile_length: float,
    tile_width: float,
    clearance: float,
) -> bool:
    """Use a separating-axis test on clearance-expanded tile footprints."""

    first_axes = _rectangle_axes(np.deg2rad(first_yaw_degrees))
    second_axes = _rectangle_axes(np.deg2rad(second_yaw_degrees))
    delta = np.asarray(second_xy, dtype=float) - np.asarray(first_xy, dtype=float)
    half_length = tile_length / 2 + clearance / 2
    half_width = tile_width / 2 + clearance / 2

    for axis in (*first_axes, *second_axes):
        first_radius = half_length * abs(np.dot(first_axes[0], axis)) + half_width * abs(
            np.dot(first_axes[1], axis)
        )
        second_radius = half_length * abs(np.dot(second_axes[0], axis)) + half_width * abs(
            np.dot(second_axes[1], axis)
        )
        if abs(np.dot(delta, axis)) >= first_radius + second_radius:
            return False
    return True


def _sample_tile_classes(rng: np.random.Generator, sorting: SortingConfig) -> tuple[str, ...]:
    physical_deck = np.repeat(CIRCLE_TILE_CLASSES, sorting.max_copies_per_class)
    indices = rng.choice(len(physical_deck), size=sorting.tile_count, replace=False)
    return tuple(str(physical_deck[index]) for index in indices)


def sample_sorting_episode(
    seed: int,
    config: SimulationConfig | None = None,
) -> SortingEpisodeSpec:
    """Sample a deterministic legal thirteen-tile face-down initial state."""

    resolved_config = config or load_config()
    sorting = resolved_config.sorting
    tile = resolved_config.tile
    rng = np.random.default_rng(seed)
    classes = _sample_tile_classes(rng, sorting)
    radius = float(np.hypot(tile.length / 2, tile.width / 2))
    x_min, x_max = sorting.source_workspace.x
    y_min, y_max = sorting.source_workspace.y
    margin = radius + sorting.minimum_tile_clearance / 2
    if x_max - x_min <= 2 * margin or y_max - y_min <= 2 * margin:
        raise ValueError("Source workspace is too small for one randomly oriented tile")

    sampled: list[TileSpawn] = []
    for tile_index, tile_class in enumerate(classes):
        for _ in range(sorting.sampling_attempts):
            x = float(rng.uniform(x_min + margin, x_max - margin))
            y = float(rng.uniform(y_min + margin, y_max - margin))
            yaw_degrees = float(rng.uniform(-180.0, 180.0))
            if any(
                oriented_tiles_overlap(
                    (x, y),
                    yaw_degrees,
                    (other.position[0], other.position[1]),
                    other.yaw_degrees,
                    tile_length=tile.length,
                    tile_width=tile.width,
                    clearance=sorting.minimum_tile_clearance,
                )
                for other in sampled
            ):
                continue
            sampled.append(
                TileSpawn(
                    track_id=f"tile_{tile_index:02d}",
                    tile_class=tile_class,
                    position=(x, y, tile.height / 2),
                    quaternion=face_down_quaternion(yaw_degrees),
                    yaw_degrees=yaw_degrees,
                )
            )
            break
        else:
            raise RuntimeError(
                f"Unable to place tile {tile_index} after {sorting.sampling_attempts} attempts"
            )
    return SortingEpisodeSpec(seed=seed, tiles=tuple(sampled))


def staging_positions(config: SimulationConfig | None = None) -> tuple[tuple[float, float], ...]:
    """Return deterministic virtual staging-slot centers in row-major order."""

    staging = (config or load_config()).sorting.staging
    return tuple(
        (
            staging.origin[0] + column * staging.column_spacing,
            staging.origin[1] + row * staging.row_spacing,
        )
        for row in range(staging.rows)
        for column in range(staging.columns)
    )


def plan_final_row(
    tile_classes: tuple[str, ...] | list[str],
    config: SimulationConfig | None = None,
) -> tuple[RowTarget, ...]:
    """Assign recognized identities to the fixed ascending left-to-right row."""

    resolved_config = config or load_config()
    expected_count = resolved_config.sorting.tile_count
    if len(tile_classes) != expected_count:
        raise ValueError(f"Expected {expected_count} recognized tiles, got {len(tile_classes)}")
    order = {tile_class: index for index, tile_class in enumerate(CIRCLE_TILE_CLASSES)}
    try:
        sorted_classes = sorted(tile_classes, key=order.__getitem__)
    except KeyError as error:
        raise ValueError(f"Unsupported recognized tile class: {error.args[0]}") from error

    row = resolved_config.sorting.final_row
    first_y = row.center[1] - (expected_count - 1) * row.spacing / 2
    return tuple(
        RowTarget(
            slot_index=index,
            tile_class=tile_class,
            position=(
                row.center[0],
                first_y + index * row.spacing,
                resolved_config.tile.length / 2,
            ),
            quaternion=(1.0, 0.0, 0.0, 0.0),
        )
        for index, tile_class in enumerate(sorted_classes)
    )


def _quaternion_matrix(quaternion: tuple[float, float, float, float]) -> np.ndarray:
    values = np.asarray(quaternion, dtype=float)
    norm = float(np.linalg.norm(values))
    if norm == 0:
        raise ValueError("Tile quaternion cannot be zero")
    w, x, y, z = values / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def _angle_degrees(first: np.ndarray, second: np.ndarray) -> float:
    cosine = float(np.dot(first, second) / (np.linalg.norm(first) * np.linalg.norm(second)))
    return float(np.rad2deg(acos(np.clip(cosine, -1.0, 1.0))))


def evaluate_final_row(
    placed_tiles: tuple[PlacedTilePose, ...] | list[PlacedTilePose],
    config: SimulationConfig | None = None,
) -> RowEvaluation:
    """Evaluate identity order, gaps, uprightness, and alignment of a final row."""

    resolved_config = config or load_config()
    sorting = resolved_config.sorting
    expected_count = sorting.tile_count
    ordered = sorted(placed_tiles, key=lambda tile: tile.position[1])
    tile_count_correct = len(ordered) == expected_count
    class_order = {tile_class: index for index, tile_class in enumerate(CIRCLE_TILE_CLASSES)}
    try:
        ranks = [class_order[tile.tile_class] for tile in ordered]
    except KeyError:
        ranks = [-1]
    order_correct = (
        tile_count_correct and ranks == sorted(ranks) and all(rank >= 0 for rank in ranks)
    )

    gaps = [
        ordered[index + 1].position[1] - ordered[index].position[1] - resolved_config.tile.width
        for index in range(max(0, len(ordered) - 1))
    ]
    maximum_gap = max(gaps, default=float("inf"))
    mean_gap = float(np.mean(gaps)) if gaps else float("inf")
    gaps_valid = tile_count_correct and all(
        0 <= gap <= sorting.final_row.maximum_gap for gap in gaps
    )

    centerline_errors = [abs(tile.position[0] - sorting.final_row.center[0]) for tile in ordered]
    maximum_centerline_error = max(centerline_errors, default=float("inf"))
    row_center_error = (
        abs(float(np.mean([tile.position[1] for tile in ordered])) - sorting.final_row.center[1])
        if ordered
        else float("inf")
    )
    upright_errors: list[float] = []
    face_errors: list[float] = []
    for tile in ordered:
        rotation = _quaternion_matrix(tile.quaternion)
        upright_errors.append(_angle_degrees(rotation[:, 2], np.array([0.0, 0.0, 1.0])))
        face_errors.append(_angle_degrees(rotation[:, 0], np.array([1.0, 0.0, 0.0])))
    maximum_upright_error = max(upright_errors, default=float("inf"))
    maximum_face_error = max(face_errors, default=float("inf"))
    geometry_valid = bool(
        tile_count_correct
        and maximum_centerline_error <= sorting.final_row.centerline_tolerance
        and row_center_error <= sorting.final_row.centerline_tolerance
        and maximum_upright_error <= sorting.final_row.angle_tolerance_degrees
        and maximum_face_error <= sorting.final_row.angle_tolerance_degrees
    )
    return RowEvaluation(
        success=tile_count_correct and order_correct and gaps_valid and geometry_valid,
        tile_count_correct=tile_count_correct,
        order_correct=order_correct,
        gaps_valid=gaps_valid,
        geometry_valid=geometry_valid,
        maximum_gap=maximum_gap,
        mean_gap=mean_gap,
        maximum_centerline_error=maximum_centerline_error,
        row_center_error=row_center_error,
        maximum_upright_error_degrees=maximum_upright_error,
        maximum_face_error_degrees=maximum_face_error,
    )
