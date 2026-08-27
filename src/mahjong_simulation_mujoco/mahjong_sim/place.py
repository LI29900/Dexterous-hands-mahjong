"""Observe and rack-place a tile after a successful grasp."""

from collections.abc import Callable
from dataclasses import dataclass

import mujoco
import numpy as np

from mahjong_sim.grasp import (
    FR3_JOINT_NAMES,
    GRASP_WRIST_ROTATION,
    HAND_ACTUATOR_NAMES,
    HAND_PREPARE_QPOS,
    GraspResult,
    SingleTileGrasp,
    set_named_actuators,
    tile_contact_state,
)
from mahjong_sim.kinematics import IKResult, solve_site_pose_with_retries
from mahjong_sim.perception import InitialTileObservation, TileObservation
from mahjong_sim.scene import (
    FR3_HOME_QPOS,
    RACK_BASE_TOP,
    RACK_RAIL_TOP,
    RACK_SLOT_CENTER,
    Scene,
)

OBSERVATION_WRIST_POSITION = np.array([0.55, -0.10, 0.50], dtype=float)
PREPLACE_CLEARANCE = 0.10
RELEASE_CLEARANCE = 0.009


@dataclass(frozen=True)
class PlaceResult:
    """Outcome and measurable acceptance values for one grasp-to-rack cycle."""

    success: bool
    grasp: GraspResult
    observation_bilateral_contact: bool
    observation_tile_position: np.ndarray
    final_tile_position: np.ndarray
    rack_xy_error: float
    rack_height_error: float
    upright_score: float
    released_from_hand: bool
    observation_ik_iterations: int
    preplace_ik_iterations: int
    release_ik_iterations: int
    planning_pose_source: str


def tile_has_hand_contact(model: mujoco.MjModel, data: mujoco.MjData) -> bool:
    """Return whether any Sharpa hand collision geom still touches the tile."""

    for contact in data.contact:
        first = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom[0]) or ""
        second = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom[1]) or ""
        pair = f"{first} {second}"
        if "draw_tile_collision" in pair and "sharpa/" in pair:
            return True
    return False


class TileObservePlace:
    """Execute grasp, fixed observation, rack release, and hand retreat."""

    def __init__(
        self,
        scene: Scene,
        *,
        after_step: Callable[[], None] | None = None,
        on_observation: Callable[[], TileObservation | None] | None = None,
        initial_observer: Callable[[], InitialTileObservation] | None = None,
    ) -> None:
        self.scene = scene
        self.grasp = SingleTileGrasp(
            scene,
            after_step=after_step,
            initial_observer=initial_observer,
        )
        self.controller = self.grasp.controller
        self.on_observation = on_observation
        self.tile_body_id = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, "draw_tile")
        self.wrist_site_id = mujoco.mj_name2id(
            scene.model, mujoco.mjtObj.mjOBJ_SITE, "sharpa/wrist_site"
        )

    def _move_wrist(self, target_position: np.ndarray, duration: float) -> IKResult:
        model = self.scene.model
        data = self.scene.data
        home_seed = data.qpos.copy()
        home_seed[: len(FR3_JOINT_NAMES)] = FR3_HOME_QPOS
        solution = solve_site_pose_with_retries(
            model,
            data.qpos,
            site_name="sharpa/wrist_site",
            joint_names=FR3_JOINT_NAMES,
            target_position=target_position,
            target_rotation=GRASP_WRIST_ROTATION,
            fallback_qpos=home_seed,
        )
        target = data.ctrl.copy()
        target[: len(FR3_JOINT_NAMES)] = solution.joint_positions
        self.controller.move_to(target, duration)
        return solution

    def run(self) -> PlaceResult:
        """Run the deterministic end-to-end tile observation and placement cycle."""

        model = self.scene.model
        data = self.scene.data
        grasp_result = self.grasp.run()
        if not grasp_result.success:
            position = data.xpos[self.tile_body_id].copy()
            return PlaceResult(
                success=False,
                grasp=grasp_result,
                observation_bilateral_contact=False,
                observation_tile_position=position,
                final_tile_position=position,
                rack_xy_error=float("inf"),
                rack_height_error=float("inf"),
                upright_score=float(data.xmat[self.tile_body_id].reshape(3, 3)[2, 2]),
                released_from_hand=not tile_has_hand_contact(model, data),
                observation_ik_iterations=0,
                preplace_ik_iterations=0,
                release_ik_iterations=0,
                planning_pose_source="simulation_truth",
            )

        observation_ik = self._move_wrist(OBSERVATION_WRIST_POSITION, 2.5)
        self.controller.hold(0.5)
        observation_contact = tile_contact_state(model, data).bilateral
        if observation_contact:
            # Restore a small pinch margin before the long transfer to the
            # rack. The same reinforcement protects the later face-up motion.
            self.grasp.reinforce_contact(duration=0.12, fraction=0.06)
            self.controller.hold(0.1)
        observation_position = data.xpos[self.tile_body_id].copy()
        tile_observation = None
        if self.on_observation is not None:
            tile_observation = self.on_observation()
        wrist_rotation = data.site_xmat[self.wrist_site_id].reshape(3, 3).copy()
        wrist_position = data.site_xpos[self.wrist_site_id].copy()
        if (
            tile_observation is not None
            and tile_observation.success
            and tile_observation.position is not None
        ):
            tile_offset_hand = wrist_rotation.T @ (tile_observation.position - wrist_position)
            planning_pose_source = "perception"
        else:
            tile_offset_hand = wrist_rotation.T @ (observation_position - wrist_position)
            planning_pose_source = "simulation_truth"
        if not observation_contact:
            return PlaceResult(
                success=False,
                grasp=grasp_result,
                observation_bilateral_contact=False,
                observation_tile_position=observation_position,
                final_tile_position=observation_position,
                rack_xy_error=float("inf"),
                rack_height_error=float("inf"),
                upright_score=float(data.xmat[self.tile_body_id].reshape(3, 3)[2, 2]),
                released_from_hand=not tile_has_hand_contact(model, data),
                observation_ik_iterations=observation_ik.iterations,
                preplace_ik_iterations=0,
                release_ik_iterations=0,
                planning_pose_source=planning_pose_source,
            )

        release_tile_position = np.array(
            [
                RACK_SLOT_CENTER[0],
                RACK_SLOT_CENTER[1],
                RACK_RAIL_TOP + self.scene.config.tile.length / 2 + RELEASE_CLEARANCE,
            ]
        )
        release_wrist = release_tile_position - GRASP_WRIST_ROTATION @ tile_offset_hand
        preplace_wrist = release_wrist + np.array([0.0, 0.0, PREPLACE_CLEARANCE])

        preplace_ik = self._move_wrist(preplace_wrist, 2.5)
        release_ik = self._move_wrist(release_wrist, 2.0)

        open_target = data.ctrl.copy()
        set_named_actuators(
            model,
            open_target,
            HAND_ACTUATOR_NAMES[:9],
            HAND_PREPARE_QPOS[:9],
        )
        self.controller.move_to(open_target, 1.2)
        self.controller.hold(1.0)

        self._move_wrist(preplace_wrist, 1.5)
        self.controller.hold(0.5)

        # Evaluate release after the hand has cleared the rack. With control
        # latency, a harmless fingertip touch can remain at the end of opening
        # even though the tile is correctly placed and separates on retreat.
        released = not tile_has_hand_contact(model, data)
        final_position = data.xpos[self.tile_body_id].copy()
        rack_xy_error = float(np.linalg.norm(final_position[:2] - RACK_SLOT_CENTER))
        expected_height = RACK_BASE_TOP + self.scene.config.tile.length / 2
        rack_height_error = abs(float(final_position[2] - expected_height))
        upright_score = float(data.xmat[self.tile_body_id].reshape(3, 3)[2, 2])
        success = bool(
            grasp_result.success
            and observation_contact
            and released
            and rack_xy_error <= 0.012
            and rack_height_error <= 0.004
            and upright_score >= 0.95
        )
        return PlaceResult(
            success=success,
            grasp=grasp_result,
            observation_bilateral_contact=observation_contact,
            observation_tile_position=observation_position,
            final_tile_position=final_position,
            rack_xy_error=rack_xy_error,
            rack_height_error=rack_height_error,
            upright_score=upright_score,
            released_from_hand=released,
            observation_ik_iterations=observation_ik.iterations,
            preplace_ik_iterations=preplace_ik.iterations,
            release_ik_iterations=release_ik.iterations,
            planning_pose_source=planning_pose_source,
        )
