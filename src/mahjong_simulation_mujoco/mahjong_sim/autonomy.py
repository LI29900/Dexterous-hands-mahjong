"""Goal-driven autonomous tile acquisition over a bounded tabletop workspace."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import mujoco
import numpy as np

from mahjong_sim.grasp import FR3_JOINT_NAMES, GRASP_WRIST_ROTATION, SingleTileGrasp
from mahjong_sim.kinematics import IKError, IKResult, solve_site_pose_with_retries
from mahjong_sim.motion import PositionController
from mahjong_sim.perception import (
    InitialPerceptionCapture,
    InitialTileObservation,
    PerceptionCapture,
    TileObservation,
    VirtualTilePerception,
    VirtualWorkspaceTilePerception,
)
from mahjong_sim.place import PlaceResult, TileObservePlace
from mahjong_sim.scene import Scene

WORKSPACE_X_BOUNDS = (0.44, 0.60)
WORKSPACE_Y_BOUNDS = (-0.12, 0.12)
WORKSPACE_YAW_BOUNDS_DEGREES = (-90.0, 90.0)
SCAN_WRIST_POSITION = np.array([0.32, -0.34, 0.55], dtype=float)
SCAN_CLEARANCE = 0.12


class AutonomyError(RuntimeError):
    """Raised when the autonomous policy cannot produce a safe executable plan."""


@dataclass(frozen=True)
class WorkspacePose:
    """One reproducible upright tile pose in the autonomous work area."""

    x: float
    y: float
    yaw_degrees: float

    def validate(self) -> None:
        if not WORKSPACE_X_BOUNDS[0] <= self.x <= WORKSPACE_X_BOUNDS[1]:
            raise ValueError(f"x={self.x} is outside workspace bounds {WORKSPACE_X_BOUNDS}")
        if not WORKSPACE_Y_BOUNDS[0] <= self.y <= WORKSPACE_Y_BOUNDS[1]:
            raise ValueError(f"y={self.y} is outside workspace bounds {WORKSPACE_Y_BOUNDS}")
        if (
            not WORKSPACE_YAW_BOUNDS_DEGREES[0]
            <= self.yaw_degrees
            <= (WORKSPACE_YAW_BOUNDS_DEGREES[1])
        ):
            raise ValueError(
                f"yaw={self.yaw_degrees} is outside bounds {WORKSPACE_YAW_BOUNDS_DEGREES}"
            )


@dataclass(frozen=True)
class AutonomousPickPlaceResult:
    """Policy decisions, observations, and final task outcome."""

    place: PlaceResult
    workspace_capture: InitialPerceptionCapture
    selected_grasp_yaw_radians: float
    grasp_candidate_count: int
    scan_lift_ik: IKResult
    scan_pose_ik: IKResult
    handheld_captures: tuple[PerceptionCapture, ...]

    @property
    def success(self) -> bool:
        return self.place.success


def sample_workspace_pose(seed: int) -> WorkspacePose:
    """Draw a reproducible pose uniformly over the supported work area."""

    rng = np.random.default_rng(seed)
    return WorkspacePose(
        x=float(rng.uniform(*WORKSPACE_X_BOUNDS)),
        y=float(rng.uniform(*WORKSPACE_Y_BOUNDS)),
        yaw_degrees=float(rng.uniform(*WORKSPACE_YAW_BOUNDS_DEGREES)),
    )


def set_workspace_tile_pose(scene: Scene, pose: WorkspacePose) -> None:
    """Configure a simulation trial without exposing its pose to the policy."""

    pose.validate()
    joint_id = mujoco.mj_name2id(
        scene.model,
        mujoco.mjtObj.mjOBJ_JOINT,
        "draw_tile_freejoint",
    )
    qpos_address = scene.model.jnt_qposadr[joint_id]
    scene.data.qpos[qpos_address] = pose.x
    scene.data.qpos[qpos_address + 1] = pose.y
    half_yaw = np.deg2rad(pose.yaw_degrees) / 2
    scene.data.qpos[qpos_address + 3 : qpos_address + 7] = [
        np.cos(half_yaw),
        0.0,
        0.0,
        np.sin(half_yaw),
    ]
    mujoco.mj_forward(scene.model, scene.data)


def _wrap_angle(angle: float) -> float:
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


class AutonomousTilePolicy:
    """Observe, choose a reachable grasp, and execute the full tile task."""

    def __init__(
        self,
        scene: Scene,
        *,
        after_step: Callable[[], None] | None = None,
        on_phase: Callable[[str], None] | None = None,
    ) -> None:
        self.scene = scene
        self.after_step = after_step
        self.on_phase = on_phase
        self.workspace_perception = VirtualWorkspaceTilePerception(scene)
        self.handheld_perception = VirtualTilePerception(scene)
        self.handheld_captures: list[PerceptionCapture] = []
        self.controller = PositionController(scene.model, scene.data, after_step=after_step)
        self.wrist_site_id = mujoco.mj_name2id(
            scene.model,
            mujoco.mjtObj.mjOBJ_SITE,
            "sharpa/wrist_site",
        )

    def _move_wrist(
        self,
        position: np.ndarray,
        rotation: np.ndarray,
        duration: float,
    ) -> IKResult:
        solution = solve_site_pose_with_retries(
            self.scene.model,
            self.scene.data.qpos,
            site_name="sharpa/wrist_site",
            joint_names=FR3_JOINT_NAMES,
            target_position=position,
            target_rotation=rotation,
        )
        target = self.scene.data.ctrl.copy()
        target[: len(FR3_JOINT_NAMES)] = solution.joint_positions
        self.controller.move_to(target, duration)
        return solution

    def _move_to_scan_pose(self) -> tuple[IKResult, IKResult]:
        if self.on_phase is not None:
            self.on_phase("workspace_scan")
        current_position = self.scene.data.site_xpos[self.wrist_site_id].copy()
        current_rotation = self.scene.data.site_xmat[self.wrist_site_id].reshape(3, 3).copy()
        lift_position = current_position.copy()
        lift_position[2] = max(current_position[2] + SCAN_CLEARANCE, 0.48)
        lift = self._move_wrist(lift_position, current_rotation, 1.5)
        scan = self._move_wrist(SCAN_WRIST_POSITION, GRASP_WRIST_ROTATION, 2.0)
        self.controller.hold(0.25)
        return lift, scan

    def _select_grasp_observation(
        self,
        observation: InitialTileObservation,
    ) -> tuple[InitialTileObservation, int]:
        if (
            not observation.success
            or observation.position is None
            or observation.yaw_radians is None
        ):
            raise AutonomyError("Workspace RGB-D perception did not return a valid tile pose")
        planner = SingleTileGrasp(self.scene)
        candidates: list[tuple[float, float]] = []
        for yaw in (
            observation.yaw_radians,
            _wrap_angle(observation.yaw_radians + np.pi),
        ):
            try:
                plan = planner.plan(tile_position=observation.position, tile_yaw_radians=yaw)
            except IKError:
                continue
            joint_distance = float(
                np.linalg.norm(plan.pregrasp.joint_positions - self.scene.data.qpos[:7])
            )
            candidates.append((joint_distance, yaw))
        if not candidates:
            raise AutonomyError("No reachable antipodal grasp candidate was found")
        # The overhead estimator resolves the top rectangle's antipodal
        # ambiguity toward +X, matching the supported [-90, 90] face-yaw range.
        # Prefer that signed visual estimate; use the opposite face only if the
        # primary grasp is unreachable.
        _, selected_yaw = candidates[0]
        return replace(observation, yaw_radians=selected_yaw), len(candidates)

    def _observe_handheld(self) -> TileObservation:
        capture = self.handheld_perception.observe()
        self.handheld_captures.append(capture)
        return capture.observation

    def run(self) -> AutonomousPickPlaceResult:
        """Run the autonomous policy without using the configured tile truth pose."""

        scan_lift, scan_pose = self._move_to_scan_pose()
        workspace_capture = self.workspace_perception.observe()
        selected_observation, candidate_count = self._select_grasp_observation(
            workspace_capture.observation
        )
        if self.on_phase is not None:
            self.on_phase("autonomous_pick_place")
        place = TileObservePlace(
            self.scene,
            after_step=self.after_step,
            on_observation=self._observe_handheld,
            initial_observer=lambda: selected_observation,
        ).run()
        return AutonomousPickPlaceResult(
            place=place,
            workspace_capture=workspace_capture,
            selected_grasp_yaw_radians=float(selected_observation.yaw_radians),
            grasp_candidate_count=candidate_count,
            scan_lift_ik=scan_lift,
            scan_pose_ik=scan_pose,
            handheld_captures=tuple(self.handheld_captures),
        )
