"""Code-native visual definitions for the circle-suit mahjong tiles."""

from dataclasses import dataclass

RGBA = tuple[float, float, float, float]

GREEN: RGBA = (0.02, 0.48, 0.19, 1.0)
RED: RGBA = (0.72, 0.04, 0.04, 1.0)
BLUE: RGBA = (0.04, 0.20, 0.68, 1.0)


@dataclass(frozen=True)
class CirclePip:
    """One colored coin ring in tile-local face coordinates."""

    horizontal: float
    vertical: float
    radius: float
    color: RGBA

    @property
    def hole_radius(self) -> float:
        """Keep a consistent annulus width across differently sized faces."""

        return self.radius * 0.56


@dataclass(frozen=True)
class CircleTileFace:
    """A named circle-suit face composed of visually independent rings."""

    tile_class: str
    pips: tuple[CirclePip, ...]


def _pip(horizontal: float, vertical: float, radius: float, color: RGBA) -> CirclePip:
    return CirclePip(horizontal, vertical, radius, color)


_X = 0.0082
_Z = 0.0118

CIRCLE_TILE_FACES: dict[str, CircleTileFace] = {
    "one_dot": CircleTileFace(
        "one_dot",
        (_pip(0.0, 0.0, 0.0072, GREEN),),
    ),
    "two_dots": CircleTileFace(
        "two_dots",
        (
            _pip(0.0, 0.0090, 0.0042, GREEN),
            _pip(0.0, -0.0090, 0.0042, BLUE),
        ),
    ),
    "three_dots": CircleTileFace(
        "three_dots",
        (
            _pip(-0.0085, 0.0120, 0.0042, GREEN),
            _pip(0.0, 0.0, 0.0042, RED),
            _pip(0.0085, -0.0120, 0.0042, BLUE),
        ),
    ),
    "four_dots": CircleTileFace(
        "four_dots",
        tuple(
            _pip(horizontal, vertical, 0.0037, GREEN)
            for vertical in (_Z, -_Z)
            for horizontal in (-_X, _X)
        ),
    ),
    "five_dots": CircleTileFace(
        "five_dots",
        (
            *tuple(
                _pip(horizontal, vertical, 0.0035, GREEN)
                for vertical in (_Z, -_Z)
                for horizontal in (-_X, _X)
            ),
            _pip(0.0, 0.0, 0.0035, RED),
        ),
    ),
    "six_dots": CircleTileFace(
        "six_dots",
        tuple(
            _pip(horizontal, vertical, 0.00325, color)
            for horizontal, color in ((-_X, GREEN), (_X, RED))
            for vertical in (_Z, 0.0, -_Z)
        ),
    ),
    "seven_dots": CircleTileFace(
        "seven_dots",
        (
            _pip(-_X, 0.0136, 0.0028, RED),
            _pip(0.0, 0.0068, 0.0028, RED),
            _pip(_X, 0.0, 0.0028, RED),
            _pip(-_X, 0.0, 0.0028, GREEN),
            _pip(-_X, -0.0136, 0.0028, GREEN),
            _pip(_X, -0.0068, 0.0028, GREEN),
            _pip(_X, -0.0136, 0.0028, GREEN),
        ),
    ),
    "eight_dots": CircleTileFace(
        "eight_dots",
        tuple(
            _pip(horizontal, vertical, 0.0030, BLUE)
            for vertical in (_Z, 0.0039, -0.0039, -_Z)
            for horizontal in (-_X, _X)
        ),
    ),
    "nine_dots": CircleTileFace(
        "nine_dots",
        tuple(
            _pip(horizontal, vertical, 0.0030, color)
            for horizontal, color in ((-_X, GREEN), (0.0, RED), (_X, BLUE))
            for vertical in (_Z, 0.0, -_Z)
        ),
    ),
}

CIRCLE_TILE_CLASSES = tuple(CIRCLE_TILE_FACES)
CIRCLE_COUNT_TO_CLASS = {
    len(face.pips): tile_class for tile_class, face in CIRCLE_TILE_FACES.items()
}


def get_circle_tile_face(tile_class: str) -> CircleTileFace:
    """Resolve a supported face name or raise a user-facing configuration error."""

    try:
        return CIRCLE_TILE_FACES[tile_class]
    except KeyError as error:
        supported = ", ".join(CIRCLE_TILE_CLASSES)
        raise ValueError(
            f"Unsupported tile class '{tile_class}'; choose one of: {supported}"
        ) from error
