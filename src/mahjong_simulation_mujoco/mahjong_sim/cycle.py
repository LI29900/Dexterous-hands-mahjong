"""Complete deterministic draw, rack, regrasp, and discard cycle."""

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
from mahjong_sim.kinematics import IKError, IKResult, solve_site_pose
from mahjong_sim.motion import PositionController
from mahjong_sim.perception import InitialTileObservation, TileObservation
from mahjong_sim.place import PlaceResult, TileObservePlace, tile_has_hand_contact
from mahjong_sim.scene import (
    DISCARD_CENTER,
    FR3_HOME_QPOS,
    RACK_BASE_TOP,
    RACK_SLOT_CENTER,
    Scene,
)

TRANSIT_WRIST_POSITION = np.array([0.55, -0.10, 0.50], dtype=float)
DISCARD_HIGH_TILE_POSITION = np.array([DISCARD_CENTER[0], DISCARD_CENTER[1], 0.30])
DISCARD_RELEASE_HEIGHT = 0.060
DISCARD_RETREAT_CLEARANCE = 0.12
DISCARD_RELEASE_XY_OFFSET = np.array([0.0, 0.012])
DISCARD_FACE_UP_ROTATION = np.array(
    [
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
    ]
)


@dataclass(frozen=True)
class HeldTileTransform:
    """Measured tile pose relative to the wrist after the rack grasp."""

    position_in_wrist: np.ndarray
    rotation_in_wrist: np.ndarray


@dataclass(frozen=True)
class CycleResult:
    """Outcome and acceptance measurements for the complete single-tile cycle."""

    success: bool
    failure_stage: str | None
    phases: tuple[str, ...]
    rack_place: PlaceResult
    rack_pick: GraspResult | None
    initial_observation: InitialTileObservation | None
    observation: TileObservation | None
    observations: tuple[TileObservation, ...]
    planning_pose_source: str
    visual_planning_updates: int
    final_tile_position: np.ndarray
    discard_xy_error: float
    discard_height_error: float
    face_up_score: float
    released_from_hand: bool
    maximum_environment_penetration: float
    transit_ik_iterations: int
    upright_transport_ik_iterations: int
    face_up_ik_iterations: int
    release_ik_iterations: int


class FullTileCycle:
    """Orchestrate one draw-to-rack-to-face-up-discard task."""

    def __init__(
        self,
        scene: Scene,
        *,
        after_step: Callable[[], None] | None = None,
        on_phase: Callable[[str], None] | None = None,
        observer: Callable[[], TileObservation] | None = None,
        initial_observer: Callable[[], InitialTileObservation] | None = None,
    ) -> None:
        self.scene = scene
        self.external_after_step = after_step
        self.on_phase = on_phase
        self.observer = observer
        self.initial_observer = initial_observer
        self.observation: TileObservation | None = None
        self.observations: list[TileObservation] = []
        self.visual_planning_updates = 0
        self.controller: PositionController | None = None
        self.maximum_environment_penetration = 0.0
        self.phases: list[str] = []
        self.tile_body_id = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_BODY, "draw_tile")
        self.wrist_site_id = mujoco.mj_name2id(
            scene.model, mujoco.mjtObj.mjOBJ_SITE, "sharpa/wrist_site"
        )

    def _after_step(self) -> None:
        model = self.scene.model
        data = self.scene.data
        for contact in data.contact:
            names = " ".join(
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
                for geom_id in (contact.geom[0], contact.geom[1])
            )
            if "sharpa/" in names and ("tabletop" in names or "tile_rack" in names):
                self.maximum_environment_penetration = max(
                    self.maximum_environment_penetration,
                    max(0.0, -float(contact.dist)),
                )
        if self.external_after_step is not None:
            self.external_after_step()

    def _phase(self, name: str) -> None:
        self.phases.append(name)
        if self.on_phase is not None:
            self.on_phase(name)

    def _observe_tile(self) -> TileObservation | None:
        if self.observer is not None:
            self.observation = self.observer()
            self.observations.append(self.observation)
        return self.observation

    def _move_wrist(
        self,
        target_position: np.ndarray,
        target_rotation: np.ndarray,
        duration: float,
    ) -> IKResult:
        if self.controller is None:
            raise RuntimeError("Cycle controller is not initialized")
        model = self.scene.model
        data = self.scene.data
        solution: IKResult | None = None
        last_error: IKError | None = None
        # Reachable poses near a singular basin can require stronger damping.
        # The ordered retries are deterministic and preserve the same target.
        home_seed = data.qpos.copy()
        home_seed[: len(FR3_JOINT_NAMES)] = FR3_HOME_QPOS
        for initial_qpos in (data.qpos, home_seed):
            for damping, max_iterations in ((5e-4, 500), (1e-3, 1_500), (5e-3, 1_500)):
                try:
                    solution = solve_site_pose(
                        model,
                        initial_qpos,
                        site_name="sharpa/wrist_site",
                        joint_names=FR3_JOINT_NAMES,
                        target_position=target_position,
                        target_rotation=target_rotation,
                        max_iterations=max_iterations,
                        damping=damping,
                    )
                    break
                except IKError as error:
                    last_error = error
            if solution is not None:
                break
        if solution is None:
            if last_error is None:
                raise RuntimeError("IK retry loop produced no result or error")
            raise last_error
        target = data.ctrl.copy()
        target[: len(FR3_JOINT_NAMES)] = solution.joint_positions
        self.controller.move_to(target, duration)
        return solution

    def _held_tile_transform(
        self,
        observation: TileObservation | None = None,
    ) -> tuple[HeldTileTransform, str]:
        data = self.scene.data
        wrist_rotation = data.site_xmat[self.wrist_site_id].reshape(3, 3).copy()
        if (
            observation is not None
            and observation.success
            and observation.position is not None
            and observation.rotation is not None
        ):
            tile_position = observation.position
            tile_rotation = observation.rotation
            source = "perception"
        else:
            tile_position = data.xpos[self.tile_body_id].copy()
            tile_rotation = data.xmat[self.tile_body_id].reshape(3, 3).copy()
            source = "simulation_truth"
        transform = HeldTileTransform(
            position_in_wrist=wrist_rotation.T
            @ (tile_position - data.site_xpos[self.wrist_site_id]),
            rotation_in_wrist=wrist_rotation.T @ tile_rotation,
        )
        return transform, source

    def _move_tile(
        self,
        target_position: np.ndarray,
        target_rotation: np.ndarray,
        held_transform: HeldTileTransform,
        duration: float,
    ) -> tuple[IKResult, np.ndarray, np.ndarray]:
        wrist_rotation = target_rotation @ held_transform.rotation_in_wrist.T
        wrist_position = target_position - wrist_rotation @ held_transform.position_in_wrist
        solution = self._move_wrist(wrist_position, wrist_rotation, duration)
        return solution, wrist_position, wrist_rotation

    def _result(
        self,
        *,
        rack_place: PlaceResult,
        rack_pick: GraspResult | None,
        failure_stage: str | None,
        transit_iterations: int = 0,
        upright_iterations: int = 0,
        face_up_iterations: int = 0,
        release_iterations: int = 0,
    ) -> CycleResult:
        model = self.scene.model
        data = self.scene.data
        final_position = data.xpos[self.tile_body_id].copy()
        discard_xy_error = float(np.linalg.norm(final_position[:2] - DISCARD_CENTER))
        expected_height = self.scene.config.tile.height / 2
        discard_height_error = abs(float(final_position[2] - expected_height))
        face_up_score = float(data.xmat[self.tile_body_id].reshape(3, 3)[2, 0])
        released = not tile_has_hand_contact(model, data)
        initial_observation = rack_place.grasp.initial_observation
        initial_visual_ok = bool(
            self.initial_observer is None
            or (
                initial_observation is not None
                and initial_observation.success
                and rack_place.grasp.planning_pose_source == "perception"
            )
        )
        held_visual_ok = bool(
            self.observer is None
            or (
                len(self.observations) >= 2
                and all(observation.success for observation in self.observations)
            )
        )
        expected_visual_updates = int(self.initial_observer is not None) + 2 * int(
            self.observer is not None
        )
        accepted = bool(
            rack_place.success
            and rack_pick is not None
            and rack_pick.success
            and initial_visual_ok
            and held_visual_ok
            and self.visual_planning_updates == expected_visual_updates
            and rack_pick.contact_penetration <= 0.003
            and released
            and discard_xy_error <= 0.015
            and discard_height_error <= 0.004
            and face_up_score >= 0.95
            and self.maximum_environment_penetration <= 0.001
        )
        if failure_stage is None and not accepted:
            failure_stage = "acceptance"
        return CycleResult(
            success=accepted and failure_stage is None,
            failure_stage=failure_stage,
            phases=tuple(self.phases),
            rack_place=rack_place,
            rack_pick=rack_pick,
            initial_observation=initial_observation,
            observation=self.observation,
            observations=tuple(self.observations),
            planning_pose_source=(
                "perception" if self.visual_planning_updates else "simulation_truth"
            ),
            visual_planning_updates=self.visual_planning_updates,
            final_tile_position=final_position,
            discard_xy_error=discard_xy_error,
            discard_height_error=discard_height_error,
            face_up_score=face_up_score,
            released_from_hand=released,
            maximum_environment_penetration=self.maximum_environment_penetration,
            transit_ik_iterations=transit_iterations,
            upright_transport_ik_iterations=upright_iterations,
            face_up_ik_iterations=face_up_iterations,
            release_ik_iterations=release_iterations,
        )

    def run(self) -> CycleResult:
        """Execute and validate one complete single-tile task."""

        if self.initial_observer is not None:
            self._phase("initial_observation")
        self._phase("draw_to_rack")
        place_primitive = TileObservePlace(
            self.scene,
            after_step=self._after_step,
            on_observation=self._observe_tile if self.observer is not None else None,
            initial_observer=self.initial_observer,
        )
        self.controller = place_primitive.controller
        rack_place = place_primitive.run()
        if rack_place.planning_pose_source == "perception":
            self.visual_planning_updates += 1
        if rack_place.grasp.planning_pose_source == "perception":
            self.visual_planning_updates += 1
        if not rack_place.success:
            return self._result(
                rack_place=rack_place,
                rack_pick=None,
                failure_stage=(
                    "initial_perception"
                    if rack_place.grasp.planning_pose_source == "perception_failed"
                    else "draw_to_rack"
                ),
            )
        if self.observer is not None and (
            self.observation is None
            or not self.observation.success
            or self.observation.position is None
            or self.observation.rotation is None
        ):
            return self._result(
                rack_place=rack_place,
                rack_pick=None,
                failure_stage="perception",
            )

        self._phase("rack_pick")
        rack_tile_position = np.array(
            [
                RACK_SLOT_CENTER[0],
                RACK_SLOT_CENTER[1],
                RACK_BASE_TOP + self.scene.config.tile.length / 2,
            ]
        )
        rack_grasp = SingleTileGrasp(
            self.scene,
            after_step=self._after_step,
            configured_tile_position=rack_tile_position,
        )
        self.controller = rack_grasp.controller
        rack_pick = rack_grasp.run()
        if not rack_pick.success:
            return self._result(
                rack_place=rack_place,
                rack_pick=rack_pick,
                failure_stage="rack_pick",
            )

        if self.observer is not None:
            self._phase("rack_observation")
            transit = self._move_wrist(
                TRANSIT_WRIST_POSITION,
                GRASP_WRIST_ROTATION,
                2.5,
            )
            self.controller.hold(0.5)
            rack_observation = self._observe_tile()
            if (
                rack_observation is None
                or not rack_observation.success
                or rack_observation.position is None
                or rack_observation.rotation is None
            ):
                return self._result(
                    rack_place=rack_place,
                    rack_pick=rack_pick,
                    failure_stage="rack_perception",
                    transit_iterations=transit.iterations,
                )
            held_transform, held_pose_source = self._held_tile_transform(rack_observation)
            if held_pose_source == "perception":
                self.visual_planning_updates += 1
            upright_rotation = rack_observation.rotation.copy()
            self._phase("discard_transit")
        else:
            self._phase("discard_transit")
            transit = self._move_wrist(
                TRANSIT_WRIST_POSITION,
                GRASP_WRIST_ROTATION,
                2.5,
            )
            held_transform, _ = self._held_tile_transform()
            upright_rotation = self.scene.data.xmat[self.tile_body_id].reshape(3, 3).copy()
        upright, _, _ = self._move_tile(
            DISCARD_HIGH_TILE_POSITION,
            upright_rotation,
            held_transform,
            3.0,
        )

        self._phase("face_up_rotation")
        # Re-establish pinch margin before changing wrist orientation. Under
        # heavier, higher-friction samples the tile can otherwise leave the
        # fingertips during the rotation, making any later reinforcement moot.
        rack_grasp.reinforce_contact(duration=0.12, fraction=0.06)
        face_up, _, _ = self._move_tile(
            DISCARD_HIGH_TILE_POSITION,
            DISCARD_FACE_UP_ROTATION,
            held_transform,
            3.0,
        )
        if not tile_contact_state(self.scene.model, self.scene.data).bilateral:
            return self._result(
                rack_place=rack_place,
                rack_pick=rack_pick,
                failure_stage="face_up_contact",
                transit_iterations=transit.iterations,
                upright_iterations=upright.iterations,
                face_up_iterations=face_up.iterations,
            )

        self._phase("discard_release")
        release_tile_position = np.array(
            [
                DISCARD_CENTER[0] + DISCARD_RELEASE_XY_OFFSET[0],
                DISCARD_CENTER[1] + DISCARD_RELEASE_XY_OFFSET[1],
                DISCARD_RELEASE_HEIGHT,
            ]
        )
        release, release_wrist, release_rotation = self._move_tile(
            release_tile_position,
            DISCARD_FACE_UP_ROTATION,
            held_transform,
            2.5,
        )
        self.controller.hold(0.5)

        open_target = self.scene.data.ctrl.copy()
        set_named_actuators(
            self.scene.model,
            open_target,
            HAND_ACTUATOR_NAMES[:9],
            HAND_PREPARE_QPOS[:9],
        )
        self.controller.move_to(open_target, 0.4)
        self.controller.hold(1.5)
        self._move_wrist(
            release_wrist + np.array([0.0, 0.0, DISCARD_RETREAT_CLEARANCE]),
            release_rotation,
            1.5,
        )
        self.controller.hold(0.5)

        self._phase("complete")
        return self._result(
            rack_place=rack_place,
            rack_pick=rack_pick,
            failure_stage=None,
            transit_iterations=transit.iterations,
            upright_iterations=upright.iterations,
            face_up_iterations=face_up.iterations,
            release_iterations=release.iterations,
        )
