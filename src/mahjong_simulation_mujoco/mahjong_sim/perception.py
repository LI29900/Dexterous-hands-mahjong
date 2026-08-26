"""Virtual RGB-D tile classification and pose estimation."""

from dataclasses import dataclass
from itertools import permutations
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from mahjong_sim.scene import (
    TILE_FACE_MARKER_HALF_THICKNESS,
    TILE_FACE_MARKER_SITE_OFFSET,
    TILE_FACE_MARKERS_YZ,
    Scene,
)


@dataclass(frozen=True)
class CameraFrame:
    """Synchronized RGB, metric depth, segmentation, and calibration data."""

    rgb: np.ndarray
    depth: np.ndarray
    segmentation: np.ndarray
    camera_name: str
    camera_position: np.ndarray
    camera_rotation: np.ndarray
    vertical_fov_degrees: float


@dataclass(frozen=True)
class TileObservation:
    """Image-derived tile identity and world-frame pose estimate."""

    success: bool
    tile_class: str
    marker_count: int
    position: np.ndarray | None
    rotation: np.ndarray | None
    registration_rms: float
    confidence: float
    tile_mask_pixels: int
    tile_bbox_xyxy: tuple[int, int, int, int] | None
    marker_centroids_xy: np.ndarray
    marker_areas: tuple[int, ...]


@dataclass(frozen=True)
class PerceptionCapture:
    """One raw virtual-camera frame and its interpreted observation."""

    frame: CameraFrame
    observation: TileObservation


def estimate_rigid_transform(
    source_points: np.ndarray,
    target_points: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit a proper rigid transform from corresponding three-dimensional points."""

    source = np.asarray(source_points, dtype=float)
    target = np.asarray(target_points, dtype=float)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
        raise ValueError("source_points and target_points must have matching shape (N, 3)")
    if source.shape[0] < 3:
        raise ValueError("At least three point correspondences are required")

    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    covariance = (source - source_center).T @ (target - target_center)
    left, _, right_transposed = np.linalg.svd(covariance)
    rotation = right_transposed.T @ left.T
    if np.linalg.det(rotation) < 0:
        right_transposed[-1] *= -1
        rotation = right_transposed.T @ left.T
    position = target_center - rotation @ source_center
    residual = source @ rotation.T + position - target
    rms = float(np.sqrt(np.mean(np.sum(residual**2, axis=1))))
    return position, rotation, rms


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


class VirtualTilePerception:
    """Estimate a marked tile pose from MuJoCo-rendered RGB-D data."""

    def __init__(
        self,
        scene: Scene,
        *,
        camera_name: str | None = None,
        width: int | None = None,
        height: int | None = None,
    ) -> None:
        camera_name = camera_name or scene.config.perception.camera_name
        width = scene.config.perception.image_width if width is None else width
        height = scene.config.perception.image_height if height is None else height
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")
        self.scene = scene
        self.camera_name = camera_name
        self.width = width
        self.height = height
        self.camera_id = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if self.camera_id < 0:
            raise KeyError(f"Camera not found: {camera_name}")
        self.tile_geom_id = mujoco.mj_name2id(
            scene.model, mujoco.mjtObj.mjOBJ_GEOM, "draw_tile_collision"
        )

    def capture_frame(self) -> CameraFrame:
        """Render synchronized RGB, metric depth, and object segmentation."""

        model = self.scene.model
        data = self.scene.data
        renderer = mujoco.Renderer(model, height=self.height, width=self.width)
        try:
            renderer.update_scene(data, camera=self.camera_name)
            rgb = renderer.render().copy()
            renderer.enable_depth_rendering()
            depth = renderer.render().copy()
            renderer.disable_depth_rendering()
            renderer.enable_segmentation_rendering()
            segmentation = renderer.render().copy()
        finally:
            renderer.close()
        return CameraFrame(
            rgb=rgb,
            depth=depth,
            segmentation=segmentation,
            camera_name=self.camera_name,
            camera_position=data.cam_xpos[self.camera_id].copy(),
            camera_rotation=data.cam_xmat[self.camera_id].reshape(3, 3).copy(),
            vertical_fov_degrees=float(model.cam_fovy[self.camera_id]),
        )

    def _tile_mask(self, frame: CameraFrame) -> np.ndarray:
        return (frame.segmentation[:, :, 0] == self.tile_geom_id) & (
            frame.segmentation[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        )

    def _marker_components(
        self,
        frame: CameraFrame,
        tile_mask: np.ndarray,
    ) -> list[np.ndarray]:
        y_positions, x_positions = np.nonzero(tile_mask)
        if not len(x_positions):
            return []
        x_min = max(0, int(x_positions.min()) - 15)
        y_min = max(0, int(y_positions.min()) - 15)
        x_max = min(self.width - 1, int(x_positions.max()) + 15)
        y_max = min(self.height - 1, int(y_positions.max()) + 15)
        region = np.zeros(tile_mask.shape, dtype=bool)
        region[y_min : y_max + 1, x_min : x_max + 1] = True

        red = frame.rgb[:, :, 0].astype(float)
        green = frame.rgb[:, :, 1].astype(float)
        blue = frame.rgb[:, :, 2].astype(float)
        marker_mask = region & (red > 50) & (red > 2 * green) & (red > 2 * blue)
        return [
            component
            for component in _connected_components(marker_mask, minimum_area=20)
            if len(component) <= 2_000
        ]

    def _unproject_markers(
        self,
        frame: CameraFrame,
        components: list[np.ndarray],
    ) -> np.ndarray:
        focal_length = self.height / (2 * np.tan(np.deg2rad(frame.vertical_fov_degrees) / 2))
        world_points: list[np.ndarray] = []
        for component in components:
            centroid_y, centroid_x = component.mean(axis=0)
            depth = float(np.median(frame.depth[component[:, 0], component[:, 1]]))
            camera_point = np.array(
                [
                    (centroid_x + 0.5 - self.width / 2) * depth / focal_length,
                    -(centroid_y + 0.5 - self.height / 2) * depth / focal_length,
                    -depth,
                ]
            )
            world_points.append(frame.camera_position + frame.camera_rotation @ camera_point)
        return np.asarray(world_points)

    def _estimate_marker_pose(
        self,
        marker_world_points: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        marker_x = (
            self.scene.config.tile.height / 2
            + TILE_FACE_MARKER_SITE_OFFSET
            + TILE_FACE_MARKER_HALF_THICKNESS
        )
        marker_local_points = np.column_stack(
            (
                np.full(len(TILE_FACE_MARKERS_YZ), marker_x),
                TILE_FACE_MARKERS_YZ,
            )
        )
        best: tuple[np.ndarray, np.ndarray, float] | None = None
        for ordering in permutations(range(len(marker_world_points))):
            candidate = estimate_rigid_transform(
                marker_local_points,
                marker_world_points[list(ordering)],
            )
            if best is None or candidate[2] < best[2]:
                best = candidate
        if best is None:
            raise RuntimeError("No marker correspondence candidate was generated")
        return best

    def observe(self) -> PerceptionCapture:
        """Classify the visible tile and estimate its world-frame 6D pose."""

        frame = self.capture_frame()
        tile_mask = self._tile_mask(frame)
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

        components = self._marker_components(frame, tile_mask)
        marker_centroids = np.asarray(
            [[component[:, 1].mean(), component[:, 0].mean()] for component in components],
            dtype=float,
        ).reshape((-1, 2))
        marker_areas = tuple(len(component) for component in components)
        marker_count = len(components)
        tile_class = (
            self.scene.config.perception.marked_tile_class if marker_count == 3 else "unknown"
        )
        position: np.ndarray | None = None
        rotation: np.ndarray | None = None
        registration_rms = float("inf")
        if marker_count == 3:
            marker_world_points = self._unproject_markers(frame, components)
            position, rotation, registration_rms = self._estimate_marker_pose(marker_world_points)

        success = bool(
            tile_class == self.scene.config.perception.marked_tile_class
            and position is not None
            and rotation is not None
            and registration_rms <= 0.001
            and tile_pixels >= 1_000
        )
        confidence = 0.0
        if success:
            confidence = min(1.0, tile_pixels / 5_000) * max(0.0, 1 - registration_rms / 0.001)
        observation = TileObservation(
            success=success,
            tile_class=tile_class,
            marker_count=marker_count,
            position=position,
            rotation=rotation,
            registration_rms=registration_rms,
            confidence=float(confidence),
            tile_mask_pixels=tile_pixels,
            tile_bbox_xyxy=bbox,
            marker_centroids_xy=marker_centroids,
            marker_areas=marker_areas,
        )
        return PerceptionCapture(frame=frame, observation=observation)


def _project_world_point(frame: CameraFrame, point: np.ndarray) -> tuple[float, float]:
    camera_point = frame.camera_rotation.T @ (point - frame.camera_position)
    depth = -camera_point[2]
    focal_length = frame.rgb.shape[0] / (2 * np.tan(np.deg2rad(frame.vertical_fov_degrees) / 2))
    x_pixel = frame.rgb.shape[1] / 2 + focal_length * camera_point[0] / depth
    y_pixel = frame.rgb.shape[0] / 2 - focal_length * camera_point[1] / depth
    return float(x_pixel), float(y_pixel)


def render_debug_overlay(capture: PerceptionCapture) -> np.ndarray:
    """Draw the tile ROI, marker detections, and estimated pose axes."""

    observation = capture.observation
    image = Image.fromarray(capture.frame.rgb.copy())
    draw = ImageDraw.Draw(image)
    if observation.tile_bbox_xyxy is not None:
        draw.rectangle(observation.tile_bbox_xyxy, outline=(255, 220, 0), width=2)
    for x_position, y_position in observation.marker_centroids_xy:
        radius = 6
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
        f"class={observation.tile_class} markers={observation.marker_count} "
        f"confidence={observation.confidence:.3f}"
    )
    draw.rectangle((8, 8, 8 + 7 * len(label), 28), fill=(0, 0, 0))
    draw.text((12, 12), label, fill=(255, 255, 255))
    return np.asarray(image).copy()


def save_debug_overlay(capture: PerceptionCapture, output: Path) -> None:
    """Save an annotated RGB observation frame."""

    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(render_debug_overlay(capture)).save(output)
