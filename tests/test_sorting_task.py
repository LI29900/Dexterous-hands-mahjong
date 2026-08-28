from collections import Counter

import numpy as np
import pytest
from mahjong_sim.config import load_config
from mahjong_sim.sorting_task import (
    PlacedTilePose,
    evaluate_final_row,
    oriented_tiles_overlap,
    plan_final_row,
    sample_sorting_episode,
    staging_positions,
)
from mahjong_sim.tile_faces import CIRCLE_TILE_CLASSES


def test_sorting_episode_is_deterministic_and_respects_physical_deck() -> None:
    first = sample_sorting_episode(20260828)
    second = sample_sorting_episode(20260828)

    assert first == second
    assert len(first.tiles) == 13
    assert max(Counter(tile.tile_class for tile in first.tiles).values()) <= 4
    assert len({tile.track_id for tile in first.tiles}) == 13


def test_sampled_tiles_are_face_down_in_bounds_and_clear() -> None:
    config = load_config()
    episode = sample_sorting_episode(7, config)
    workspace = config.sorting.source_workspace

    for tile in episode.tiles:
        assert workspace.x[0] < tile.position[0] < workspace.x[1]
        assert workspace.y[0] < tile.position[1] < workspace.y[1]
        w, x, y, z = tile.quaternion
        rotation = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )
        assert rotation[:, 0] == pytest.approx([0.0, 0.0, -1.0], abs=1e-12)

    for index, first in enumerate(episode.tiles):
        for second in episode.tiles[index + 1 :]:
            assert not oriented_tiles_overlap(
                first.position[:2],
                first.yaw_degrees,
                second.position[:2],
                second.yaw_degrees,
                tile_length=config.tile.length,
                tile_width=config.tile.width,
                clearance=config.sorting.minimum_tile_clearance,
            )


def test_virtual_staging_grid_has_safe_capacity_and_spacing() -> None:
    config = load_config()
    positions = staging_positions(config)

    assert len(positions) == 15
    assert positions[0] == pytest.approx(config.sorting.staging.origin)
    assert positions[1][0] - positions[0][0] == pytest.approx(config.sorting.staging.column_spacing)
    assert positions[5][1] - positions[0][1] == pytest.approx(config.sorting.staging.row_spacing)


def test_final_row_plan_sorts_classes_and_uses_tight_fixed_slots() -> None:
    classes = (
        "nine_dots",
        "one_dot",
        "three_dots",
        "one_dot",
        "eight_dots",
        "two_dots",
        "four_dots",
        "six_dots",
        "five_dots",
        "seven_dots",
        "four_dots",
        "two_dots",
        "six_dots",
    )
    targets = plan_final_row(classes)
    order = {tile_class: index for index, tile_class in enumerate(CIRCLE_TILE_CLASSES)}

    assert [order[target.tile_class] for target in targets] == sorted(
        order[tile_class] for tile_class in classes
    )
    assert targets[-1].position[1] - targets[0].position[1] == pytest.approx(12 * 0.0325)
    assert all(target.quaternion == (1.0, 0.0, 0.0, 0.0) for target in targets)


def test_independent_row_evaluator_accepts_only_complete_sorted_geometry() -> None:
    classes = tuple(CIRCLE_TILE_CLASSES) + ("nine_dots",) * 4
    targets = plan_final_row(classes)
    placed = tuple(
        PlacedTilePose(
            track_id=f"placed_{index:02d}",
            tile_class=target.tile_class,
            position=target.position,
            quaternion=target.quaternion,
        )
        for index, target in enumerate(targets)
    )

    result = evaluate_final_row(placed)

    assert result.success
    assert result.maximum_gap == pytest.approx(0.0015)
    assert result.mean_gap == pytest.approx(0.0015)

    wrong_order = list(placed)
    wrong_order[0] = PlacedTilePose(
        track_id=wrong_order[0].track_id,
        tile_class="nine_dots",
        position=wrong_order[0].position,
        quaternion=wrong_order[0].quaternion,
    )
    assert not evaluate_final_row(wrong_order).success

    tilted = list(placed)
    tilted[0] = PlacedTilePose(
        track_id=tilted[0].track_id,
        tile_class=tilted[0].tile_class,
        position=tilted[0].position,
        quaternion=(0.9961947, 0.0871557, 0.0, 0.0),
    )
    assert not evaluate_final_row(tilted).success
