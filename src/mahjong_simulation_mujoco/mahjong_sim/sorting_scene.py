"""Independent rack-free MuJoCo scene for the thirteen-tile sorting task."""

from dataclasses import dataclass

import mujoco
import numpy as np

from mahjong_sim.config import SimulationConfig, load_config
from mahjong_sim.paths import FR3_MODEL_PATH, SHARPA_RIGHT_MODEL_PATH
from mahjong_sim.scene import FR3_HOME_QPOS
from mahjong_sim.sorting_task import SortingEpisodeSpec, plan_final_row, sample_sorting_episode
from mahjong_sim.tile_faces import get_circle_tile_face


@dataclass(frozen=True)
class SortingScene:
    """Compiled multi-tile scene; episode_spec remains teacher/evaluator-only data."""

    model: mujoco.MjModel
    data: mujoco.MjData
    config: SimulationConfig
    episode_spec: SortingEpisodeSpec

    @property
    def tile_names(self) -> tuple[str, ...]:
        return tuple(tile.track_id for tile in self.episode_spec.tiles)


def _require_model_assets() -> None:
    missing = [path for path in (FR3_MODEL_PATH, SHARPA_RIGHT_MODEL_PATH) if not path.is_file()]
    if missing:
        missing_text = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(
            "MuJoCo model assets are missing. Run "
            f"'git submodule update --init --recursive --depth 1'. Missing: {missing_text}"
        )


def _camera_xyaxes(
    position: tuple[float, float, float],
    target: tuple[float, float, float],
) -> list[float]:
    backward = np.asarray(position, dtype=float) - np.asarray(target, dtype=float)
    backward /= np.linalg.norm(backward)
    right = np.cross(np.array([0.0, 0.0, 1.0]), backward)
    right /= np.linalg.norm(right)
    up = np.cross(backward, right)
    return [*(float(value) for value in right), *(float(value) for value in up)]


def _add_tile(
    world: mujoco.MjsBody,
    config: SimulationConfig,
    *,
    name: str,
    tile_class: str,
    position: tuple[float, float, float],
    quaternion: tuple[float, float, float, float],
) -> None:
    tile = world.add_body(name=name, pos=position, quat=quaternion)
    tile.add_freejoint(name=f"{name}_freejoint")
    tile.add_geom(
        name=f"{name}_collision",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=config.tile.half_size,
        mass=config.tile.nominal_mass,
        rgba=[0.94, 0.89, 0.72, 1.0],
        friction=[0.65, 0.01, 0.001],
        solref=[0.008, 1.0],
        condim=4,
    )
    tile.add_site(
        name=f"{name}_center",
        size=[0.002],
        rgba=[1.0, 0.1, 0.1, 0.0],
    )
    tile.add_site(
        name=f"{name}_back",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-config.tile.height / 2 - 0.00015, 0.0, 0.0],
        size=[0.00015, config.tile.width * 0.48, config.tile.length * 0.48],
        rgba=[0.04, 0.34, 0.55, 1.0],
    )
    face = get_circle_tile_face(tile_class)
    for index, pip in enumerate(face.pips):
        tile.add_site(
            name=f"{name}_face_ring_{index}",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[config.tile.height / 2 + 0.00015, pip.horizontal, pip.vertical],
            quat=[0.70710678, 0.0, 0.70710678, 0.0],
            size=[pip.radius, 0.00015, 0.0],
            rgba=pip.color,
        )
        tile.add_site(
            name=f"{name}_face_hole_{index}",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[config.tile.height / 2 + 0.00035, pip.horizontal, pip.vertical],
            quat=[0.70710678, 0.0, 0.70710678, 0.0],
            size=[pip.hole_radius, 0.0001, 0.0],
            rgba=[0.94, 0.89, 0.72, 1.0],
        )


def _add_virtual_regions(world: mujoco.MjsBody, config: SimulationConfig) -> None:
    workspace = config.sorting.source_workspace
    workspace_center = (
        (workspace.x[0] + workspace.x[1]) / 2,
        (workspace.y[0] + workspace.y[1]) / 2,
    )
    half_x = (workspace.x[1] - workspace.x[0]) / 2
    half_y = (workspace.y[1] - workspace.y[0]) / 2
    source_boundaries = (
        (workspace_center[0] - half_x, workspace_center[1], 0.001, half_y),
        (workspace_center[0] + half_x, workspace_center[1], 0.001, half_y),
        (workspace_center[0], workspace_center[1] - half_y, half_x, 0.001),
        (workspace_center[0], workspace_center[1] + half_y, half_x, 0.001),
    )
    for index, (x, y, x_size, y_size) in enumerate(source_boundaries):
        world.add_geom(
            name=f"sorting_source_boundary_{index}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[x, y, 0.0002],
            size=[x_size, y_size, 0.0001],
            rgba=[0.05, 0.38, 0.72, 0.65],
            contype=0,
            conaffinity=0,
        )
    for index, (x, y) in enumerate(_staging_positions(config)):
        world.add_geom(
            name=f"sorting_staging_target_{index:02d}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[x, y, 0.00008],
            size=[config.tile.length / 2, config.tile.width / 2, 0.00004],
            rgba=[0.95, 0.69, 0.12, 0.16],
            contype=0,
            conaffinity=0,
        )
    placeholder_classes = tuple("one_dot" for _ in range(config.sorting.tile_count))
    for target in plan_final_row(placeholder_classes, config):
        world.add_geom(
            name=f"sorting_final_target_{target.slot_index:02d}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[target.position[0], target.position[1], 0.00008],
            size=[config.tile.height / 2, config.tile.width / 2, 0.00004],
            rgba=[0.75, 0.10, 0.08, 0.22],
            contype=0,
            conaffinity=0,
        )


def _staging_positions(config: SimulationConfig) -> tuple[tuple[float, float], ...]:
    staging = config.sorting.staging
    return tuple(
        (
            staging.origin[0] + column * staging.column_spacing,
            staging.origin[1] + row * staging.row_spacing,
        )
        for row in range(staging.rows)
        for column in range(staging.columns)
    )


def _add_environment(
    spec: mujoco.MjSpec,
    config: SimulationConfig,
    episode_spec: SortingEpisodeSpec,
) -> None:
    world = spec.worldbody
    world.add_geom(
        name="tabletop",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.42, 0.0, -0.025],
        size=[0.7, 0.55, 0.025],
        rgba=[0.08, 0.34, 0.22, 1.0],
        friction=[0.7, 0.02, 0.002],
        contype=1,
        conaffinity=1,
    )
    _add_virtual_regions(world, config)
    for tile in episode_spec.tiles:
        _add_tile(
            world,
            config,
            name=tile.track_id,
            tile_class=tile.tile_class,
            position=tile.position,
            quaternion=tile.quaternion,
        )

    world.add_camera(
        name="sorting_overhead_camera",
        pos=[0.56, 0.0, 1.35],
        quat=[1.0, 0.0, 0.0, 0.0],
        fovy=48.0,
    )
    inspection_position = (0.92, 0.0, 0.30)
    inspection_target = (0.50, 0.0, 0.28)
    world.add_camera(
        name="sorting_inspection_camera",
        pos=inspection_position,
        xyaxes=_camera_xyaxes(inspection_position, inspection_target),
        fovy=28.0,
    )
    world.add_camera(
        name="sorting_overview_camera",
        pos=[1.15, -1.0, 0.9],
        xyaxes=[0.66, 0.75, 0.0, -0.36, 0.32, 0.88],
        fovy=50.0,
    )
    world.add_light(
        name="sorting_key_light",
        pos=[0.2, -0.2, 1.5],
        dir=[0.1, 0.1, -1.0],
        diffuse=[0.85, 0.85, 0.85],
        specular=[0.2, 0.2, 0.2],
        castshadow=1,
    )


def build_sorting_spec(
    episode_spec: SortingEpisodeSpec,
    config: SimulationConfig | None = None,
) -> mujoco.MjSpec:
    """Compose the FR3, right Sharpa hand, and rack-free sorting environment."""

    _require_model_assets()
    resolved_config = config or load_config()
    if len(episode_spec.tiles) != resolved_config.sorting.tile_count:
        raise ValueError(
            f"Episode contains {len(episode_spec.tiles)} tiles; "
            f"expected {resolved_config.sorting.tile_count}"
        )
    arm = mujoco.MjSpec.from_file(str(FR3_MODEL_PATH))
    hand = mujoco.MjSpec.from_file(str(SHARPA_RIGHT_MODEL_PATH))
    arm.option.impratio = 10.0
    arm.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    arm.visual.global_.offwidth = 1920
    arm.visual.global_.offheight = 1080
    arm.modelname = "fr3_sharpa_mahjong_sorting"
    arm.attach(hand, site=arm.site("attachment_site"), prefix="sharpa/")
    arm.add_exclude(
        name="wrist_mount_exclusion",
        bodyname1="fr3_link7",
        bodyname2="sharpa/right_hand_C_MC",
    )
    _add_environment(arm, resolved_config, episode_spec)
    return arm


def _initialize_data(model: mujoco.MjModel) -> mujoco.MjData:
    data = mujoco.MjData(model)
    for index, value in enumerate(FR3_HOME_QPOS, start=1):
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"fr3_joint{index}")
        data.qpos[model.jnt_qposadr[joint_id]] = value
    for actuator_id in range(model.nu):
        joint_id = model.actuator_trnid[actuator_id, 0]
        data.ctrl[actuator_id] = data.qpos[model.jnt_qposadr[joint_id]]
    mujoco.mj_forward(model, data)
    return data


def build_sorting_scene(
    *,
    seed: int = 20260828,
    config: SimulationConfig | None = None,
    episode_spec: SortingEpisodeSpec | None = None,
) -> SortingScene:
    """Compile a reproducible thirteen-tile face-down sorting scene."""

    resolved_config = config or load_config()
    resolved_episode = episode_spec or sample_sorting_episode(seed, resolved_config)
    model = build_sorting_spec(resolved_episode, resolved_config).compile()
    data = _initialize_data(model)
    return SortingScene(
        model=model,
        data=data,
        config=resolved_config,
        episode_spec=resolved_episode,
    )
