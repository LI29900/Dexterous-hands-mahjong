import numpy as np
import pytest
from mahjong_sim.tile_faces import (
    CIRCLE_COUNT_TO_CLASS,
    CIRCLE_TILE_CLASSES,
    CIRCLE_TILE_FACES,
    get_circle_tile_face,
)


def test_circle_suit_defines_exactly_one_through_nine() -> None:
    assert len(CIRCLE_TILE_CLASSES) == 9
    assert set(CIRCLE_COUNT_TO_CLASS) == set(range(1, 10))

    for expected_count, tile_class in enumerate(CIRCLE_TILE_CLASSES, start=1):
        face = CIRCLE_TILE_FACES[tile_class]
        assert face.tile_class == tile_class
        assert len(face.pips) == expected_count
        assert CIRCLE_COUNT_TO_CLASS[expected_count] == tile_class


def test_all_circle_rings_fit_inside_the_configured_tile_face() -> None:
    half_width = 0.031 / 2
    half_length = 0.042 / 2

    for face in CIRCLE_TILE_FACES.values():
        for pip in face.pips:
            assert abs(pip.horizontal) + pip.radius < half_width
            assert abs(pip.vertical) + pip.radius < half_length

        for first_index, first in enumerate(face.pips):
            for second in face.pips[first_index + 1 :]:
                separation = np.hypot(
                    first.horizontal - second.horizontal,
                    first.vertical - second.vertical,
                )
                assert separation > first.radius + second.radius


def test_unknown_circle_tile_class_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported tile class"):
        get_circle_tile_face("ten_dots")
