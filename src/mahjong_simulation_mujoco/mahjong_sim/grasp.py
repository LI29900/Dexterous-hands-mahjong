"""Contact-aware single-tile grasp primitive."""

from collections.abc import Callable
from dataclasses import dataclass

import mujoco
import numpy as np

from mahjong_sim.kinematics import IKResult, solve_site_pose_with_retries
from mahjong_sim.motion import PositionController, quintic_smoothstep
from mahjong_sim.perception import InitialTileObservation
from mahjong_sim.scene import FR3_HOME_QPOS, Scene

FR3_JOINT_NAMES = tuple(f"fr3_joint{index}" for index in range(1, 8))
HAND_ACTUATOR_NAMES = (
    "sharpa/right_thumb_CMC_FE",
    "sharpa/right_thumb_CMC_AA",
    "sharpa/right_thumb_MCP_FE",
    "sharpa/right_thumb_MCP_AA",
    "sharpa/right_thumb_IP",
    "sharpa/right_index_MCP_FE",
    "sharpa/right_index_MCP_AA",
    "sharpa/right_index_PIP",
    "sharpa/right_index_DIP",
    "sharpa/right_middle_MCP_FE",
    "sharpa/right_middle_MCP_AA",
    "sharpa/right_middle_PIP",
    "sharpa/right_middle_DIP",
    "sharpa/right_ring_MCP_FE",
    "sharpa/right_ring_MCP_AA",
    "sharpa/right_ring_PIP",
    "sharpa/right_ring_DIP",
    "sharpa/right_pinky_CMC",
    "sharpa/right_pinky_MCP_FE",
    "sharpa/right_pinky_MCP_AA",
    "sharpa/right_pinky_PIP",
    "sharpa/right_pinky_DIP",
)

# Verified collision-free preparation pose. Thumb and index form a 50 mm aperture;
# the remaining fingers are folded away from the tabletop and each other.
HAND_PREPARE_QPOS = np.array(
    [
        0.646,
        0.257,
        0.058,
        0.216,
        0.129,
        0.007,
        0.177,
        1.274,
        1.093,
        0.731,
        0.147,
        0.809,
        0.702,
        0.733,
        0.162,
        1.093,
        0.886,
        0.070,
        0.777,
        0.293,
        1.699,
        1.146,
    ],
    dtype=float,
)
PINCH_CLOSED_QPOS = np.array(
    [0.81664, 0.14316, 0.27421, 0.349, 0.33813, -0.07312, -0.18134, 1.30412, 1.09767],
    dtype=float,
)
PINCH_MIDPOINT_HAND = np.array([0.0462, 0.0493, 0.1348], dtype=float)
GRASP_WRIST_ROTATION = np.diag([-1.0, 1.0, -1.0])


@dataclass(frozen=True)
class TileContactState:
    thumb: bool
    index: bool
    minimum_distance: float

    @property
    def bilateral(self) -> bool:
        return self.thumb and self.index


@dataclass(frozen=True)
class GraspPlan:
    pregrasp: IKResult
    grasp: IKResult
    grasp_point: np.ndarray


@dataclass(frozen=True)
class GraspResult:
    success: bool
    tile_start_height: float
    tile_final_height: float
    lift_delta: float
    bilateral_contact: bool
    contact_penetration: float
    closure_fraction: float
    pregrasp_ik_iterations: int
    grasp_ik_iterations: int
    planning_pose_source: str
    initial_observation: InitialTileObservation | None


def set_named_actuators(
    model: mujoco.MjModel,
    target: np.ndarray,
    names: tuple[str, ...],
    values: np.ndarray,
) -> None:
    if len(names) != len(values):
        raise ValueError("Actuator names and values must have equal length")
    for name, value in zip(names, values, strict=True):
        actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        if actuator_id < 0:
            raise KeyError(f"Actuator not found: {name}")
        target[actuator_id] = value


def tile_contact_state(model: mujoco.MjModel, data: mujoco.MjData) -> TileContactState:
    """Read bilateral fingertip contact with the draw tile."""

    thumb = False
    index = False
    minimum_distance = 0.0
    for contact in data.contact:
        first = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom[0]) or ""
        second = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom[1]) or ""
        pair = f"{first} {second}"
        if "draw_tile_collision" not in pair:
            continue
        if "sharpa/right_thumb_fingertip_collision" in pair:
            thumb = True
            minimum_distance = min(minimum_distance, float(contact.dist))
        if "sharpa/right_index_fingertip_collision" in pair:
            index = True
            minimum_distance = min(minimum_distance, float(contact.dist))
    return TileContactState(thumb, index, minimum_distance)


class SingleTileGrasp:
    """Plan and execute one deterministic thumb-index tile grasp."""

    def __init__(
        self,
        scene: Scene,
        *,
        after_step: Callable[[], None] | None = None,
        initial_observer: Callable[[], InitialTileObservation] | None = None,
        configured_tile_position: np.ndarray | None = None,
        configured_tile_yaw_radians: float = 0.0,
    ) -> None:
        if initial_observer is not None and configured_tile_position is not None:
            raise ValueError("initial_observer and configured_tile_position are mutually exclusive")
        self.scene = scene
        self.controller = PositionController(
            scene.model,
            scene.data,
            control_latency_seconds=scene.control_latency_seconds,
            after_step=after_step,
        )
        self.initial_observer = initial_observer
        self.configured_tile_position = configured_tile_position
        self.configured_tile_yaw_radians = configured_tile_yaw_radians
        self.tile_body_id = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, "draw_tile")

    def plan(
        self,
        *,
        tile_position: np.ndarray | None = None,
        tile_yaw_radians: float | None = None,
    ) -> GraspPlan:
        model = self.scene.model
        data = self.scene.data
        if tile_position is None:
            tile_position = data.xpos[self.tile_body_id].copy()
        else:
            tile_position = np.asarray(tile_position, dtype=float)
            if tile_position.shape != (3,) or not np.all(np.isfinite(tile_position)):
                raise ValueError("tile_position must contain three finite values")
        yaw = 0.0 if tile_yaw_radians is None else float(tile_yaw_radians)
        if not np.isfinite(yaw):
            raise ValueError("tile_yaw_radians must be finite")
        yaw_rotation = np.array(
            [
                [np.cos(yaw), -np.sin(yaw), 0.0],
                [np.sin(yaw), np.cos(yaw), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        wrist_rotation = yaw_rotation @ GRASP_WRIST_ROTATION
        grasp_point = tile_position.copy()
        grasp_point[2] += self.scene.config.tile.length / 4

        wrist_grasp = grasp_point - wrist_rotation @ PINCH_MIDPOINT_HAND
        wrist_pregrasp = wrist_grasp + np.array([0.0, 0.0, 0.08])
        fallback_qpos = data.qpos.copy()
        fallback_qpos[: len(FR3_JOINT_NAMES)] = FR3_HOME_QPOS
        pregrasp = solve_site_pose_with_retries(
            model,
            data.qpos,
            site_name="sharpa/wrist_site",
            joint_names=FR3_JOINT_NAMES,
            target_position=wrist_pregrasp,
            target_rotation=wrist_rotation,
            fallback_qpos=fallback_qpos,
        )

        grasp_initial = data.qpos.copy()
        grasp_initial[:7] = pregrasp.joint_positions
        grasp = solve_site_pose_with_retries(
            model,
            grasp_initial,
            site_name="sharpa/wrist_site",
            joint_names=FR3_JOINT_NAMES,
            target_position=wrist_grasp,
            target_rotation=wrist_rotation,
            fallback_qpos=fallback_qpos,
        )
        return GraspPlan(pregrasp=pregrasp, grasp=grasp, grasp_point=grasp_point)

    def _close_until_bilateral_contact(self, duration: float = 2.0) -> float:
        model = self.scene.model
        data = self.scene.data
        start = data.ctrl.copy()
        closed = start.copy()
        set_named_actuators(
            model,
            closed,
            HAND_ACTUATOR_NAMES[:9],
            PINCH_CLOSED_QPOS,
        )

        steps = max(1, round(duration / model.opt.timestep))
        closure_fraction = 1.0
        for step_index in range(steps):
            phase = (step_index + 1) / steps
            closure_fraction = quintic_smoothstep(phase)
            data.ctrl[:] = start + closure_fraction * (closed - start)
            self.controller.step()
            if tile_contact_state(model, data).bilateral:
                break
        return closure_fraction

    def reinforce_contact(self, duration: float = 0.04, fraction: float = 0.06) -> None:
        """Add a small fraction of the remaining closure after contact is established."""

        if duration <= 0:
            raise ValueError("duration must be positive")
        if not 0 <= fraction <= 1:
            raise ValueError("fraction must be in [0, 1]")
        model = self.scene.model
        data = self.scene.data
        start = data.ctrl.copy()
        closed = start.copy()
        set_named_actuators(
            model,
            closed,
            HAND_ACTUATOR_NAMES[:9],
            PINCH_CLOSED_QPOS,
        )
        steps = max(1, round(duration / model.opt.timestep))
        for step_index in range(steps):
            blend = fraction * (step_index + 1) / steps
            data.ctrl[:] = start + blend * (closed - start)
            self.controller.step()

    def run(self) -> GraspResult:
        """Execute prepare, pregrasp, descend, contact-close, and lift."""

        model = self.scene.model
        data = self.scene.data
        tile_start_height = float(data.xpos[self.tile_body_id, 2])
        initial_observation = None
        planning_pose_source = "simulation_truth"
        if self.initial_observer is not None:
            initial_observation = self.initial_observer()
            if (
                not initial_observation.success
                or initial_observation.position is None
                or initial_observation.yaw_radians is None
            ):
                return GraspResult(
                    success=False,
                    tile_start_height=tile_start_height,
                    tile_final_height=tile_start_height,
                    lift_delta=0.0,
                    bilateral_contact=False,
                    contact_penetration=0.0,
                    closure_fraction=0.0,
                    pregrasp_ik_iterations=0,
                    grasp_ik_iterations=0,
                    planning_pose_source="perception_failed",
                    initial_observation=initial_observation,
                )
            planning_pose_source = "perception"
            plan = self.plan(
                tile_position=initial_observation.position,
                tile_yaw_radians=initial_observation.yaw_radians,
            )
        elif self.configured_tile_position is not None:
            planning_pose_source = "configured_target"
            plan = self.plan(
                tile_position=self.configured_tile_position,
                tile_yaw_radians=self.configured_tile_yaw_radians,
            )
        else:
            plan = self.plan()

        target = data.ctrl.copy()
        set_named_actuators(model, target, HAND_ACTUATOR_NAMES, HAND_PREPARE_QPOS)
        self.controller.move_to(target, 2.0)

        target[:7] = plan.pregrasp.joint_positions
        self.controller.move_to(target, 3.0)

        target[:7] = plan.grasp.joint_positions
        self.controller.move_to(target, 2.0)

        closure_fraction = self._close_until_bilateral_contact()
        contact = tile_contact_state(model, data)
        if contact.bilateral:
            self.reinforce_contact()

        target = data.ctrl.copy()
        target[:7] = plan.pregrasp.joint_positions
        self.controller.move_to(target, 2.0)

        final_contact = tile_contact_state(model, data)
        tile_final_height = float(data.xpos[self.tile_body_id, 2])
        lift_delta = tile_final_height - tile_start_height
        success = final_contact.bilateral and lift_delta >= 0.05
        return GraspResult(
            success=success,
            tile_start_height=tile_start_height,
            tile_final_height=tile_final_height,
            lift_delta=lift_delta,
            bilateral_contact=final_contact.bilateral,
            contact_penetration=max(0.0, -final_contact.minimum_distance),
            closure_fraction=closure_fraction,
            pregrasp_ik_iterations=plan.pregrasp.iterations,
            grasp_ik_iterations=plan.grasp.iterations,
            planning_pose_source=planning_pose_source,
            initial_observation=initial_observation,
        )
