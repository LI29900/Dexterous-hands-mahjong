"""RGB-D tile detection, classification, and marker-free pose estimation."""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from mahjong_sim.config import TileColorThreshold
from mahjong_sim.scene import Scene
from mahjong_sim.tile_faces import CIRCLE_COUNT_TO_CLASS


@dataclass(frozen=True)
class CameraFrame:
    """Synchronized RGB, metric depth, and calibration data."""

    rgb: np.ndarray
    depth: np.ndarray
    camera_name: str
    camera_position: np.ndarray
    camera_rotation: np.ndarray
    vertical_fov_degrees: float


@dataclass(frozen=True)
class TileObservation:
    """Image-derived tile identity and world-frame pose estimate."""

    success: bool
    tile_class: str
    circle_count: int
    position: np.ndarray | None
    rotation: np.ndarray | None
    geometry_rms: float
    confidence: float
    tile_mask_pixels: int
    tile_bbox_xyxy: tuple[int, int, int, int] | None
    circle_centroids_xy: np.ndarray
    circle_areas: tuple[int, ...]


@dataclass(frozen=True)
class PerceptionCapture:
    """One raw camera frame, its RGB tile mask, and interpreted observation."""

    frame: CameraFrame
    tile_mask: np.ndarray
    observation: TileObservation


@dataclass(frozen=True)
class InitialTileObservation:
    """Pose of one upright draw tile before the hand approaches it."""

    success: bool
    position: np.ndarray | None
    rotation: np.ndarray | None
    yaw_radians: float | None
    geometry_rms: float
    confidence: float
    tile_mask_pixels: int
    tile_bbox_xyxy: tuple[int, int, int, int] | None


@dataclass(frozen=True)
class InitialPerceptionCapture:
    """Raw fixed-camera frame and its initial draw-tile localization."""

    frame: CameraFrame
    tile_mask: np.ndarray
    observation: InitialTileObservation


@dataclass(frozen=True)
class MinimumAreaRectangle:
    """Two-dimensional oriented rectangle fit."""

    center: np.ndarray
    long_axis: np.ndarray
    width_axis: np.ndarray
    length: float
    width: float


def _convex_hull(points: np.ndarray) -> np.ndarray:
    unique_points = sorted(map(tuple, np.unique(np.asarray(points, dtype=float), axis=0)))
    if len(unique_points) < 3:
        raise ValueError("At least three unique points are required for a convex hull")

    def cross(
        origin: tuple[float, float],
        first: tuple[float, float],
        second: tuple[float, float],
    ) -> float:
        return (first[0] - origin[0]) * (second[1] - origin[1]) - (first[1] - origin[1]) * (
            second[0] - origin[0]
        )

    lower: list[tuple[float, float]] = []
    for point in unique_points:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper: list[tuple[float, float]] = []
    for point in reversed(unique_points):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    return np.asarray(lower[:-1] + upper[:-1])


def fit_minimum_area_rectangle(points: np.ndarray) -> MinimumAreaRectangle:
    """Fit a minimum-area rectangle to two-dimensional boundary samples."""

    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points must have shape (N, 2)")
    hull = _convex_hull(points)
    best: tuple[float, np.ndarray, np.ndarray, float, float, float, float] | None = None
    for index in range(len(hull)):
        edge = hull[(index + 1) % len(hull)] - hull[index]
        edge_norm = float(np.linalg.norm(edge))
        if edge_norm <= 1e-12:
            continue
        first_axis = edge / edge_norm
        second_axis = np.array([-first_axis[1], first_axis[0]])
        first_projection = hull @ first_axis
        second_projection = hull @ second_axis
        first_extent = float(first_projection.max() - first_projection.min())
        second_extent = float(second_projection.max() - second_projection.min())
        candidate = (
            first_extent * second_extent,
            first_axis,
            second_axis,
            first_extent,
            second_extent,
            float((first_projection.min() + first_projection.max()) / 2),
            float((second_projection.min() + second_projection.max()) / 2),
        )
        if best is None or candidate[0] < best[0]:
            best = candidate
    if best is None:
        raise RuntimeError("No minimum-area rectangle candidate was generated")

    _, first_axis, second_axis, first_extent, second_extent, first_center, second_center = best
    center = first_center * first_axis + second_center * second_axis
    if first_extent >= second_extent:
        return MinimumAreaRectangle(
            center=center,
            long_axis=first_axis,
            width_axis=second_axis,
            length=first_extent,
            width=second_extent,
        )
    return MinimumAreaRectangle(
        center=center,
        long_axis=second_axis,
        width_axis=first_axis,
        length=second_extent,
        width=first_extent,
    )


def estimate_box_pose(
    face_points_world: np.ndarray,
    *,
    camera_position: np.ndarray,
    tile_length: float,
    tile_width: float,
    tile_height: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Estimate a standing box pose from its visible rectangular face."""

    points = np.asarray(face_points_world, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 4:
        raise ValueError("face_points_world must have shape (N, 3) with N >= 4")
    origin = points.mean(axis=0)
    covariance = np.cov(points - origin, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    face_normal = eigenvectors[:, 0]
    if face_normal @ (camera_position - origin) < 0:
        face_normal = -face_normal

    plane_basis = eigenvectors[:, 1:3]
    plane_points = (points - origin) @ plane_basis
    rectangle = fit_minimum_area_rectangle(plane_points)
    long_axis = plane_basis @ rectangle.long_axis
    if long_axis[2] < 0:
        long_axis = -long_axis
    width_axis = np.cross(long_axis, face_normal)
    width_axis /= np.linalg.norm(width_axis)
    face_normal = np.cross(width_axis, long_axis)
    face_normal /= np.linalg.norm(face_normal)
    rotation = np.column_stack((face_normal, width_axis, long_axis))

    face_center = origin + plane_basis @ rectangle.center
    position = face_center - face_normal * tile_height / 2
    plane_residual = (points - origin) @ face_normal
    geometry_rms = float(
        np.sqrt(
            np.mean(
                [
                    (rectangle.length - tile_length) ** 2,
                    (rectangle.width - tile_width) ** 2,
                    float(np.mean(plane_residual**2)),
                ]
            )
        )
    )
    return position, rotation, geometry_rms


def _connected_components(mask: np.ndarray, minimum_area: int) -> list[np.ndarray]:
    seen = np.zeros(mask.shape, dtype=bool)
    components: list[np.ndarray] = []
    height, width = mask.shape
    for start_y, start_x in zip(*np.nonzero(mask), strict=True):
        if seen[start_y, start_x]:
            continue
        stack = [(int(start_y), int(start_x))]
        seen[start_y, start_x] = True
        pixels: list[tuple[int, int]] = []
        while stack:
            y_position, x_position = stack.pop()
            pixels.append((y_position, x_position))
            for y_offset, x_offset in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                neighbor_y = y_position + y_offset
                neighbor_x = x_position + x_offset
                if (
                    0 <= neighbor_y < height
                    and 0 <= neighbor_x < width
                    and mask[neighbor_y, neighbor_x]
                    and not seen[neighbor_y, neighbor_x]
                ):
                    seen[neighbor_y, neighbor_x] = True
                    stack.append((neighbor_y, neighbor_x))
        if len(pixels) >= minimum_area:
            components.append(np.asarray(pixels, dtype=int))
    return components


class RgbdTilePerception:
    """Simulator-independent tile classifier and 6D pose estimator."""

    def __init__(
        self,
        *,
        width: int,
        height: int,
        tile_length: float,
        tile_width: float,
        tile_height: float,
        tile_color_threshold: TileColorThreshold,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")
        if min(tile_length, tile_width, tile_height) <= 0:
            raise ValueError("tile dimensions must be positive")
        self.width = width
        self.height = height
        self.tile_length = tile_length
        self.tile_width = tile_width
        self.tile_height = tile_height
        self.tile_color_threshold = tile_color_threshold
        self.tile_color_threshold.validate()

    def detect_tile_mask(self, frame: CameraFrame) -> np.ndarray:
        """Extract the largest warm-ivory RGB component as the visible tile body."""

        threshold = self.tile_color_threshold
        rgb = frame.rgb.astype(float)
        red, green, blue = np.moveaxis(rgb, 2, 0)
        candidate_mask = (
            (red >= threshold.minimum_rgb[0])
            & (green >= threshold.minimum_rgb[1])
            & (blue >= threshold.minimum_rgb[2])
            & (red >= green * threshold.minimum_red_green_ratio)
            & (green >= blue * threshold.minimum_green_blue_ratio)
            & ((red - blue) >= threshold.minimum_red_blue_difference)
            & np.isfinite(frame.depth)
            & (frame.depth > 0)
        )
        components = _connected_components(
            candidate_mask,
            minimum_area=threshold.minimum_component_area,
        )
        tile_mask = np.zeros(candidate_mask.shape, dtype=bool)
        if components:
            largest = max(components, key=len)
            component_depth = frame.depth[largest[:, 0], largest[:, 1]]
            median_depth = float(np.median(component_depth))
            depth_inliers = largest[
                np.abs(component_depth - median_depth) <= threshold.maximum_depth_deviation
            ]
            depth_mask = np.zeros(candidate_mask.shape, dtype=bool)
            depth_mask[depth_inliers[:, 0], depth_inliers[:, 1]] = True
            depth_components = _connected_components(
                depth_mask,
                minimum_area=threshold.minimum_component_area,
            )
            if depth_components:
                largest_depth_component = max(depth_components, key=len)
                tile_mask[
                    largest_depth_component[:, 0],
                    largest_depth_component[:, 1],
                ] = True
        return tile_mask

    def _circle_components(
        self,
        frame: CameraFrame,
        tile_bbox: tuple[int, int, int, int] | None,
    ) -> list[np.ndarray]:
        if tile_bbox is None:
            return []
        x_min, y_min, x_max, y_max = tile_bbox
        box_width = x_max - x_min + 1
        box_height = y_max - y_min + 1
        horizontal_margin = max(8.0, 0.12 * box_width)
        vertical_margin = max(8.0, 0.08 * box_height)
        region = np.zeros((self.height, self.width), dtype=bool)
        region[y_min : y_max + 1, x_min : x_max + 1] = True

        rgb = frame.rgb.astype(float)
        maximum = rgb.max(axis=2)
        minimum = rgb.min(axis=2)
        chroma = maximum - minimum
        color_mask = region & (maximum > 35) & (chroma > 25) & (chroma > 0.20 * maximum)
        candidates = _connected_components(color_mask, minimum_area=40)
        filtered: list[np.ndarray] = []
        for component in candidates:
            component_y = component[:, 0]
            component_x = component[:, 1]
            component_width = int(component_x.max() - component_x.min() + 1)
            component_height = int(component_y.max() - component_y.min() + 1)
            centroid_y, centroid_x = component.mean(axis=0)
            aspect_ratio = component_width / component_height
            if (
                len(component) <= 2_000
                and 0.55 <= aspect_ratio <= 1.8
                and x_min + horizontal_margin <= centroid_x <= x_max - horizontal_margin
                and y_min + vertical_margin <= centroid_y <= y_max - vertical_margin
            ):
                filtered.append(component)
        return filtered

    def _unproject_tile(self, frame: CameraFrame, tile_mask: np.ndarray) -> np.ndarray:
        y_positions, x_positions = np.nonzero(tile_mask)
        depth_samples: list[np.ndarray] = []
        for y_offset in (-1, 0, 1):
            for x_offset in (-1, 0, 1):
                neighbor_y = np.clip(y_positions + y_offset, 0, self.height - 1)
                neighbor_x = np.clip(x_positions + x_offset, 0, self.width - 1)
                valid_neighbor = tile_mask[neighbor_y, neighbor_x]
                depth_samples.append(
                    np.where(
                        valid_neighbor,
                        frame.depth[neighbor_y, neighbor_x],
                        np.nan,
                    )
                )
        # Median filtering only within the detected body suppresses depth noise
        # without blending the tile boundary with the background.
        depth = np.nanmedian(np.stack(depth_samples), axis=0)
        focal_length = self.height / (2 * np.tan(np.deg2rad(frame.vertical_fov_degrees) / 2))
        camera_points = np.column_stack(
            (
                (x_positions + 0.5 - self.width / 2) * depth / focal_length,
                -(y_positions + 0.5 - self.height / 2) * depth / focal_length,
                -depth,
            )
        )
        return frame.camera_position + camera_points @ frame.camera_rotation.T

    def detect_upright_top_mask(self, frame: CameraFrame) -> np.ndarray:
        """Extract a tile top from calibrated depth without simulator labels."""

        y_positions, x_positions = np.indices(frame.depth.shape)
        depth = frame.depth
        focal_length = self.height / (2 * np.tan(np.deg2rad(frame.vertical_fov_degrees) / 2))
        camera_points = np.stack(
            (
                (x_positions + 0.5 - self.width / 2) * depth / focal_length,
                -(y_positions + 0.5 - self.height / 2) * depth / focal_length,
                -depth,
            ),
            axis=-1,
        )
        world_points = frame.camera_position + camera_points @ frame.camera_rotation.T
        expected_top_height = self.tile_length
        candidate_mask = (
            np.isfinite(depth)
            & (depth > 0)
            & (world_points[:, :, 0] >= 0.34)
            & (world_points[:, :, 0] <= 0.72)
            & (world_points[:, :, 1] >= -0.20)
            & (world_points[:, :, 1] <= 0.20)
            & (world_points[:, :, 2] >= expected_top_height - 0.006)
            & (world_points[:, :, 2] <= expected_top_height + 0.006)
        )
        components = _connected_components(candidate_mask, minimum_area=100)
        tile_mask = np.zeros(candidate_mask.shape, dtype=bool)
        if components:
            largest = max(components, key=len)
            tile_mask[largest[:, 0], largest[:, 1]] = True
        return tile_mask

    def analyze_frame(self, frame: CameraFrame) -> PerceptionCapture:
        """Detect and interpret one calibrated RGB-D frame."""

        if frame.rgb.shape != (self.height, self.width, 3):
            raise ValueError(
                f"RGB frame shape must be {(self.height, self.width, 3)}, got {frame.rgb.shape}"
            )
        if frame.depth.shape != (self.height, self.width):
            raise ValueError(
                f"Depth frame shape must be {(self.height, self.width)}, got {frame.depth.shape}"
            )
        tile_mask = self.detect_tile_mask(frame)
        y_positions, x_positions = np.nonzero(tile_mask)
        tile_pixels = int(tile_mask.sum())
        bbox = None
        if tile_pixels:
            bbox = (
                int(x_positions.min()),
                int(y_positions.min()),
                int(x_positions.max()),
                int(y_positions.max()),
            )

        components = self._circle_components(frame, bbox)
        circle_centroids = np.asarray(
            [[component[:, 1].mean(), component[:, 0].mean()] for component in components],
            dtype=float,
        ).reshape((-1, 2))
        circle_areas = tuple(len(component) for component in components)
        circle_count = len(components)
        tile_class = CIRCLE_COUNT_TO_CLASS.get(circle_count, "unknown")
        position: np.ndarray | None = None
        rotation: np.ndarray | None = None
        geometry_rms = float("inf")
        if tile_pixels >= 1_000:
            face_points = self._unproject_tile(frame, tile_mask)
            position, rotation, geometry_rms = estimate_box_pose(
                face_points,
                camera_position=frame.camera_position,
                tile_length=self.tile_length,
                tile_width=self.tile_width,
                tile_height=self.tile_height,
            )

        success = bool(
            tile_class != "unknown"
            and position is not None
            and rotation is not None
            and geometry_rms <= 0.001
        )
        confidence = 0.0
        if success:
            confidence = min(1.0, tile_pixels / 5_000) * max(0.0, 1 - geometry_rms / 0.001)
        observation = TileObservation(
            success=success,
            tile_class=tile_class,
            circle_count=circle_count,
            position=position,
            rotation=rotation,
            geometry_rms=geometry_rms,
            confidence=float(confidence),
            tile_mask_pixels=tile_pixels,
            tile_bbox_xyxy=bbox,
            circle_centroids_xy=circle_centroids,
            circle_areas=circle_areas,
        )
        return PerceptionCapture(frame=frame, tile_mask=tile_mask, observation=observation)

    def analyze_initial_frame(self, frame: CameraFrame) -> InitialPerceptionCapture:
        """Localize an upright tile without requiring its circle face to be classified."""

        if frame.rgb.shape != (self.height, self.width, 3):
            raise ValueError(
                f"RGB frame shape must be {(self.height, self.width, 3)}, got {frame.rgb.shape}"
            )
        if frame.depth.shape != (self.height, self.width):
            raise ValueError(
                f"Depth frame shape must be {(self.height, self.width)}, got {frame.depth.shape}"
            )
        tile_mask = self.detect_tile_mask(frame)
        y_positions, x_positions = np.nonzero(tile_mask)
        tile_pixels = int(tile_mask.sum())
        bbox = None
        if tile_pixels:
            bbox = (
                int(x_positions.min()),
                int(y_positions.min()),
                int(x_positions.max()),
                int(y_positions.max()),
            )

        position: np.ndarray | None = None
        rotation: np.ndarray | None = None
        yaw_radians: float | None = None
        geometry_rms = float("inf")
        if tile_pixels >= self.tile_color_threshold.minimum_component_area:
            face_points = self._unproject_tile(frame, tile_mask)
            position, rotation, geometry_rms = estimate_box_pose(
                face_points,
                camera_position=frame.camera_position,
                tile_length=self.tile_length,
                tile_width=self.tile_width,
                tile_height=self.tile_height,
            )
            yaw_radians = float(np.arctan2(rotation[1, 0], rotation[0, 0]))

        maximum_geometry_rms = 0.002
        success = bool(
            position is not None
            and rotation is not None
            and yaw_radians is not None
            and geometry_rms <= maximum_geometry_rms
        )
        confidence = 0.0
        if success:
            pixel_confidence = min(1.0, tile_pixels / 8_000)
            geometry_confidence = max(0.0, 1 - geometry_rms / maximum_geometry_rms)
            confidence = pixel_confidence * geometry_confidence
        observation = InitialTileObservation(
            success=success,
            position=position,
            rotation=rotation,
            yaw_radians=yaw_radians,
            geometry_rms=geometry_rms,
            confidence=float(confidence),
            tile_mask_pixels=tile_pixels,
            tile_bbox_xyxy=bbox,
        )
        return InitialPerceptionCapture(
            frame=frame,
            tile_mask=tile_mask,
            observation=observation,
        )

    def analyze_upright_top_frame(self, frame: CameraFrame) -> InitialPerceptionCapture:
        """Localize an upright tile from its rectangular top surface."""

        if frame.rgb.shape != (self.height, self.width, 3):
            raise ValueError(
                f"RGB frame shape must be {(self.height, self.width, 3)}, got {frame.rgb.shape}"
            )
        if frame.depth.shape != (self.height, self.width):
            raise ValueError(
                f"Depth frame shape must be {(self.height, self.width)}, got {frame.depth.shape}"
            )
        tile_mask = self.detect_upright_top_mask(frame)
        y_positions, x_positions = np.nonzero(tile_mask)
        tile_pixels = int(tile_mask.sum())
        bbox = None
        if tile_pixels:
            bbox = (
                int(x_positions.min()),
                int(y_positions.min()),
                int(x_positions.max()),
                int(y_positions.max()),
            )

        position: np.ndarray | None = None
        rotation: np.ndarray | None = None
        yaw_radians: float | None = None
        geometry_rms = float("inf")
        if tile_pixels >= 100:
            top_points = self._unproject_tile(frame, tile_mask)
            rectangle = fit_minimum_area_rectangle(top_points[:, :2])
            top_height = float(np.median(top_points[:, 2]))
            position = np.array(
                [
                    rectangle.center[0],
                    rectangle.center[1],
                    top_height - self.tile_length / 2,
                ]
            )
            width_axis_xy = rectangle.long_axis.copy()
            face_axis_xy = np.array([width_axis_xy[1], -width_axis_xy[0]])
            if face_axis_xy[0] < 0:
                face_axis_xy = -face_axis_xy
                width_axis_xy = -width_axis_xy
            rotation = np.array(
                [
                    [face_axis_xy[0], width_axis_xy[0], 0.0],
                    [face_axis_xy[1], width_axis_xy[1], 0.0],
                    [0.0, 0.0, 1.0],
                ]
            )
            yaw_radians = float(np.arctan2(face_axis_xy[1], face_axis_xy[0]))
            plane_residual = top_points[:, 2] - top_height
            geometry_rms = float(
                np.sqrt(
                    np.mean(
                        [
                            (rectangle.length - self.tile_width) ** 2,
                            (rectangle.width - self.tile_height) ** 2,
                            float(np.mean(plane_residual**2)),
                        ]
                    )
                )
            )

        maximum_geometry_rms = 0.002
        success = bool(
            position is not None
            and rotation is not None
            and yaw_radians is not None
            and geometry_rms <= maximum_geometry_rms
        )
        confidence = 0.0
        if success:
            pixel_confidence = min(1.0, tile_pixels / 1_500)
            geometry_confidence = max(0.0, 1 - geometry_rms / maximum_geometry_rms)
            confidence = pixel_confidence * geometry_confidence
        observation = InitialTileObservation(
            success=success,
            position=position,
            rotation=rotation,
            yaw_radians=yaw_radians,
            geometry_rms=geometry_rms,
            confidence=float(confidence),
            tile_mask_pixels=tile_pixels,
            tile_bbox_xyxy=bbox,
        )
        return InitialPerceptionCapture(
            frame=frame,
            tile_mask=tile_mask,
            observation=observation,
        )


def _rotation_from_rpy_degrees(rpy_degrees: tuple[float, float, float]) -> np.ndarray:
    """Return a world-frame XYZ Euler calibration-bias rotation."""

    roll, pitch, yaw = np.deg2rad(rpy_degrees)
    rotation_x = np.array(
        [[1.0, 0.0, 0.0], [0.0, np.cos(roll), -np.sin(roll)], [0.0, np.sin(roll), np.cos(roll)]]
    )
    rotation_y = np.array(
        [
            [np.cos(pitch), 0.0, np.sin(pitch)],
            [0.0, 1.0, 0.0],
            [-np.sin(pitch), 0.0, np.cos(pitch)],
        ]
    )
    rotation_z = np.array(
        [[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]]
    )
    return rotation_z @ rotation_y @ rotation_x


def _make_perception_rng(scene: Scene, camera_id: int) -> np.random.Generator | None:
    parameters = scene.trial_parameters
    if parameters is None:
        return None
    return np.random.default_rng(
        np.random.SeedSequence([parameters.perception_noise_seed, camera_id])
    )


def _capture_virtual_rgbd_frame(
    scene: Scene,
    *,
    camera_name: str,
    camera_id: int,
    width: int,
    height: int,
    noise_rng: np.random.Generator | None,
) -> CameraFrame:
    """Render one synchronized simulator frame with real-camera-shaped calibration data."""

    model = scene.model
    data = scene.data
    renderer = mujoco.Renderer(model, height=height, width=width)
    try:
        renderer.update_scene(data, camera=camera_name)
        rgb = renderer.render().copy()
        renderer.enable_depth_rendering()
        depth = renderer.render().copy()
        renderer.disable_depth_rendering()
    finally:
        renderer.close()
    camera_position = data.cam_xpos[camera_id].copy()
    camera_rotation = data.cam_xmat[camera_id].reshape(3, 3).copy()
    parameters = scene.trial_parameters
    if parameters is not None:
        if noise_rng is None:
            raise RuntimeError("Randomized perception requires a deterministic noise generator")
        if parameters.rgb_noise_standard_deviation > 0:
            rgb = np.clip(
                np.rint(
                    rgb.astype(float)
                    + noise_rng.normal(
                        0.0,
                        parameters.rgb_noise_standard_deviation,
                        size=rgb.shape,
                    )
                ),
                0,
                255,
            ).astype(np.uint8)
        if parameters.depth_noise_standard_deviation > 0:
            valid_depth = np.isfinite(depth) & (depth > 0)
            depth[valid_depth] += noise_rng.normal(
                0.0,
                parameters.depth_noise_standard_deviation,
                size=int(np.count_nonzero(valid_depth)),
            )
            depth[valid_depth] = np.maximum(depth[valid_depth], 1e-6)
        camera_position += np.asarray(parameters.camera_position_bias)
        camera_rotation = (
            _rotation_from_rpy_degrees(parameters.camera_rotation_bias_degrees) @ camera_rotation
        )
    return CameraFrame(
        rgb=rgb,
        depth=depth,
        camera_name=camera_name,
        camera_position=camera_position,
        camera_rotation=camera_rotation,
        vertical_fov_degrees=float(model.cam_fovy[camera_id]),
    )


class VirtualTilePerception(RgbdTilePerception):
    """MuJoCo RGB-D frame source connected to the generic perception pipeline."""

    def __init__(
        self,
        scene: Scene,
        *,
        camera_name: str | None = None,
        width: int | None = None,
        height: int | None = None,
        tile_color_threshold: TileColorThreshold | None = None,
    ) -> None:
        camera_name = camera_name or scene.config.perception.camera_name
        width = scene.config.perception.image_width if width is None else width
        height = scene.config.perception.image_height if height is None else height
        super().__init__(
            width=width,
            height=height,
            tile_length=scene.config.tile.length,
            tile_width=scene.config.tile.width,
            tile_height=scene.config.tile.height,
            tile_color_threshold=(
                tile_color_threshold or scene.config.perception.tile_color_threshold
            ),
        )
        self.scene = scene
        self.camera_name = camera_name
        self.camera_id = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if self.camera_id < 0:
            raise KeyError(f"Camera not found: {camera_name}")
        self.noise_rng = _make_perception_rng(scene, self.camera_id)

    def capture_frame(self) -> CameraFrame:
        """Render synchronized RGB and metric depth without simulator labels."""

        return _capture_virtual_rgbd_frame(
            self.scene,
            camera_name=self.camera_name,
            camera_id=self.camera_id,
            width=self.width,
            height=self.height,
            noise_rng=self.noise_rng,
        )

    def observe(self) -> PerceptionCapture:
        """Capture, classify, and estimate the visible tile's world-frame pose."""

        return self.analyze_frame(self.capture_frame())


class VirtualInitialTilePerception(RgbdTilePerception):
    """Fixed-extrinsic MuJoCo RGB-D source for the first tabletop grasp."""

    def __init__(
        self,
        scene: Scene,
        *,
        camera_name: str | None = None,
        width: int | None = None,
        height: int | None = None,
        tile_color_threshold: TileColorThreshold | None = None,
    ) -> None:
        camera_name = camera_name or scene.config.perception.initial_camera_name
        width = scene.config.perception.image_width if width is None else width
        height = scene.config.perception.image_height if height is None else height
        super().__init__(
            width=width,
            height=height,
            tile_length=scene.config.tile.length,
            tile_width=scene.config.tile.width,
            tile_height=scene.config.tile.height,
            tile_color_threshold=(
                tile_color_threshold or scene.config.perception.tile_color_threshold
            ),
        )
        self.scene = scene
        self.camera_name = camera_name
        self.camera_id = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if self.camera_id < 0:
            raise KeyError(f"Camera not found: {camera_name}")
        self.noise_rng = _make_perception_rng(scene, self.camera_id)

    def capture_frame(self) -> CameraFrame:
        return _capture_virtual_rgbd_frame(
            self.scene,
            camera_name=self.camera_name,
            camera_id=self.camera_id,
            width=self.width,
            height=self.height,
            noise_rng=self.noise_rng,
        )

    def observe(self) -> InitialPerceptionCapture:
        """Capture and localize the upright draw tile before approach."""

        return self.analyze_initial_frame(self.capture_frame())


class VirtualOverheadTilePerception(VirtualInitialTilePerception):
    """Fixed overhead RGB-D source for arbitrary upright-tile yaw."""

    def __init__(
        self,
        scene: Scene,
        *,
        width: int = 960,
        height: int = 720,
    ) -> None:
        super().__init__(
            scene,
            camera_name="overhead_camera",
            width=width,
            height=height,
        )

    def observe(self) -> InitialPerceptionCapture:
        return self.analyze_upright_top_frame(self.capture_frame())


class VirtualWorkspaceTilePerception:
    """Select the strongest upright-tile observation from fixed workspace cameras."""

    DEFAULT_CAMERA_NAMES = ("workspace_x_camera", "workspace_y_camera")

    def __init__(
        self,
        scene: Scene,
        *,
        camera_names: tuple[str, ...] = DEFAULT_CAMERA_NAMES,
        width: int = 960,
        height: int = 720,
    ) -> None:
        if not camera_names:
            raise ValueError("camera_names cannot be empty")
        side_pipelines = tuple(
            VirtualInitialTilePerception(
                scene,
                camera_name=camera_name,
                width=width,
                height=height,
            )
            for camera_name in camera_names
        )
        self.pipelines = (VirtualOverheadTilePerception(scene, width=width, height=height),) + (
            side_pipelines
        )
        self.last_candidates: tuple[InitialPerceptionCapture, ...] = ()

    @staticmethod
    def _quality(capture: InitialPerceptionCapture) -> tuple[float, float, int]:
        observation = capture.observation
        return (
            float(observation.success),
            observation.confidence,
            observation.tile_mask_pixels,
        )

    def observe(self) -> InitialPerceptionCapture:
        """Capture every fixed view and return the best image-derived pose."""

        self.last_candidates = tuple(pipeline.observe() for pipeline in self.pipelines)
        return max(self.last_candidates, key=self._quality)


def _project_world_point(frame: CameraFrame, point: np.ndarray) -> tuple[float, float]:
    camera_point = frame.camera_rotation.T @ (point - frame.camera_position)
    depth = -camera_point[2]
    focal_length = frame.rgb.shape[0] / (2 * np.tan(np.deg2rad(frame.vertical_fov_degrees) / 2))
    x_pixel = frame.rgb.shape[1] / 2 + focal_length * camera_point[0] / depth
    y_pixel = frame.rgb.shape[0] / 2 - focal_length * camera_point[1] / depth
    return float(x_pixel), float(y_pixel)


def render_debug_overlay(capture: PerceptionCapture) -> np.ndarray:
    """Draw the tile ROI, circle detections, and marker-free pose axes."""

    observation = capture.observation
    annotated_rgb = capture.frame.rgb.copy()
    mask = capture.tile_mask
    interior = np.zeros(mask.shape, dtype=bool)
    interior[1:-1, 1:-1] = (
        mask[1:-1, 1:-1] & mask[:-2, 1:-1] & mask[2:, 1:-1] & mask[1:-1, :-2] & mask[1:-1, 2:]
    )
    annotated_rgb[mask & ~interior] = (255, 0, 255)
    image = Image.fromarray(annotated_rgb)
    draw = ImageDraw.Draw(image)
    if observation.tile_bbox_xyxy is not None:
        draw.rectangle(observation.tile_bbox_xyxy, outline=(255, 220, 0), width=2)
    for x_position, y_position in observation.circle_centroids_xy:
        radius = 7
        draw.ellipse(
            (
                x_position - radius,
                y_position - radius,
                x_position + radius,
                y_position + radius,
            ),
            outline=(0, 255, 255),
            width=2,
        )

    if observation.position is not None and observation.rotation is not None:
        origin = _project_world_point(capture.frame, observation.position)
        for axis, color in enumerate(((255, 0, 0), (0, 255, 0), (0, 128, 255))):
            endpoint = observation.position + 0.035 * observation.rotation[:, axis]
            draw.line((origin, _project_world_point(capture.frame, endpoint)), fill=color, width=3)
    label = (
        f"class={observation.tile_class} circles={observation.circle_count} "
        f"confidence={observation.confidence:.3f}"
    )
    draw.rectangle((8, 8, 8 + 7 * len(label), 28), fill=(0, 0, 0))
    draw.text((12, 12), label, fill=(255, 255, 255))
    return np.asarray(image).copy()


def save_debug_overlay(capture: PerceptionCapture, output: Path) -> None:
    """Save an annotated RGB observation frame."""

    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(render_debug_overlay(capture)).save(output)


def render_initial_debug_overlay(capture: InitialPerceptionCapture) -> np.ndarray:
    """Draw the initial tile mask, ROI, pose axes, and grasp-localization confidence."""

    observation = capture.observation
    annotated_rgb = capture.frame.rgb.copy()
    mask = capture.tile_mask
    interior = np.zeros(mask.shape, dtype=bool)
    interior[1:-1, 1:-1] = (
        mask[1:-1, 1:-1] & mask[:-2, 1:-1] & mask[2:, 1:-1] & mask[1:-1, :-2] & mask[1:-1, 2:]
    )
    annotated_rgb[mask & ~interior] = (255, 0, 255)
    image = Image.fromarray(annotated_rgb)
    draw = ImageDraw.Draw(image)
    if observation.tile_bbox_xyxy is not None:
        draw.rectangle(observation.tile_bbox_xyxy, outline=(255, 220, 0), width=2)
    if observation.position is not None and observation.rotation is not None:
        origin = _project_world_point(capture.frame, observation.position)
        for axis, color in enumerate(((255, 0, 0), (0, 255, 0), (0, 128, 255))):
            endpoint = observation.position + 0.035 * observation.rotation[:, axis]
            draw.line((origin, _project_world_point(capture.frame, endpoint)), fill=color, width=3)
    yaw_degrees = (
        "n/a"
        if observation.yaw_radians is None
        else f"{np.rad2deg(observation.yaw_radians):.2f}deg"
    )
    label = (
        f"initial_pose={observation.success} yaw={yaw_degrees} "
        f"confidence={observation.confidence:.3f}"
    )
    draw.rectangle((8, 8, 8 + 7 * len(label), 28), fill=(0, 0, 0))
    draw.text((12, 12), label, fill=(255, 255, 255))
    return np.asarray(image).copy()


def save_initial_debug_overlay(capture: InitialPerceptionCapture, output: Path) -> None:
    """Save an annotated fixed-camera localization frame."""

    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(render_initial_debug_overlay(capture)).save(output)
