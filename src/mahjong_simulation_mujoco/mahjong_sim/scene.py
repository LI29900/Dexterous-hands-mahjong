"""Build the initial FR3 + Sharpa Wave mahjong scene."""

from dataclasses import dataclass

import mujoco
import numpy as np

from mahjong_sim.config import SimulationConfig, load_config
from mahjong_sim.paths import FR3_MODEL_PATH, SHARPA_RIGHT_MODEL_PATH
from mahjong_sim.tile_faces import get_circle_tile_face

FR3_HOME_QPOS = np.array([0.0, -0.35, 0.0, -1.95, 0.0, 1.65, 0.785], dtype=float)
TILE_INITIAL_POS = np.array([0.52, 0.0, 0.0215], dtype=float)
TILE_INITIAL_QUAT = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
RACK_SLOT_CENTER = np.array([0.42, -0.26], dtype=float)
RACK_BASE_TOP = 0.018
RACK_RAIL_TOP = 0.022
DISCARD_CENTER = np.array([0.65, 0.18], dtype=float)


@dataclass(frozen=True)
class Scene:
    """Compiled MuJoCo model and initialized runtime data."""

    model: mujoco.MjModel
    data: mujoco.MjData
    config: SimulationConfig
    tile_class: str


def _require_model_assets() -> None:
    missing = [path for path in (FR3_MODEL_PATH, SHARPA_RIGHT_MODEL_PATH) if not path.is_file()]
    if missing:
        missing_text = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(
            "MuJoCo model assets are missing. Run "
            f"'git submodule update --init --recursive --depth 1'. Missing: {missing_text}"
        )


def _add_environment(spec: mujoco.MjSpec, config: SimulationConfig, tile_class: str) -> None:
    world = spec.worldbody

    # The tabletop top surface is z=0, matching the FR3 base mounting plane.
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

    # A shallow rack establishes 36 mm clear slots for a 31 mm-wide tile. Its
    # 4 mm rails locate the tile while letting the fingers re-enter the slot.
    world.add_geom(
        name="tile_rack_base",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.42, -0.26, 0.009],
        size=[0.18, 0.08, 0.009],
        rgba=[0.18, 0.18, 0.2, 1.0],
        friction=[0.8, 0.02, 0.002],
    )
    for index, y_offset in enumerate((-0.06, -0.02, 0.02, 0.06)):
        world.add_geom(
            name=f"tile_rack_divider_{index}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[0.42, -0.26 + y_offset, 0.020],
            size=[0.18, 0.002, 0.002],
            rgba=[0.24, 0.24, 0.27, 1.0],
        )

    world.add_geom(
        name="discard_zone_visual",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[DISCARD_CENTER[0], DISCARD_CENTER[1], 0.00005],
        size=[0.08, 0.07, 0.00005],
        rgba=[0.48, 0.08, 0.06, 1.0],
        contype=0,
        conaffinity=0,
    )

    tile = world.add_body(name="draw_tile", pos=TILE_INITIAL_POS)
    tile.add_freejoint(name="draw_tile_freejoint")
    tile.add_geom(
        name="draw_tile_collision",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=config.tile.half_size,
        mass=config.tile.nominal_mass,
        rgba=[0.94, 0.89, 0.72, 1.0],
        friction=[0.65, 0.01, 0.001],
        solref=[0.008, 1.0],
        condim=4,
    )
    tile.add_site(
        name="draw_tile_center",
        size=[0.003],
        rgba=[1.0, 0.1, 0.1, 0.8],
    )
    # The authentic circle-suit pattern is visual-only and does not change the
    # tile mass or collision geometry.
    face = get_circle_tile_face(tile_class)
    for index, pip in enumerate(face.pips):
        tile.add_site(
            name=f"draw_tile_face_ring_{index}",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[config.tile.height / 2 + 0.00015, pip.horizontal, pip.vertical],
            quat=[0.70710678, 0.0, 0.70710678, 0.0],
            size=[pip.radius, 0.00015, 0.0],
            rgba=pip.color,
        )
        tile.add_site(
            name=f"draw_tile_face_hole_{index}",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=[config.tile.height / 2 + 0.00035, pip.horizontal, pip.vertical],
            quat=[0.70710678, 0.0, 0.70710678, 0.0],
            size=[pip.hole_radius, 0.0001, 0.0],
            rgba=[0.94, 0.89, 0.72, 1.0],
        )

    world.add_camera(
        name="overhead_camera",
        pos=[0.42, 0.0, 1.35],
        quat=[1.0, 0.0, 0.0, 0.0],
        fovy=48.0,
    )
    # Fixed external RGB-D view of the draw area. Unlike a target-body camera,
    # its calibrated extrinsics do not change when the tile moves.
    world.add_camera(
        name="initial_tile_camera",
        pos=[0.95, 0.0, 0.13],
        xyaxes=[
            0.0,
            1.0,
            0.0,
            -0.24359690,
            0.0,
            0.96987656,
        ],
        fovy=20.0,
    )
    world.add_camera(
        name="overview_camera",
        pos=[1.15, -1.0, 0.9],
        xyaxes=[0.66, 0.75, 0.0, -0.36, 0.32, 0.88],
        fovy=50.0,
    )
    world.add_camera(
        name="grasp_camera",
        pos=[0.82, -0.48, 0.34],
        mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY,
        targetbody="draw_tile",
        fovy=32.0,
    )
    world.add_camera(
        name="inspection_camera",
        pos=[0.88, -0.05, 0.36],
        mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY,
        targetbody="draw_tile",
        fovy=24.0,
    )
    world.add_camera(
        name="rack_camera",
        pos=[0.78, -0.68, 0.30],
        xyaxes=[0.75, 0.66, 0.0, -0.30, 0.35, 0.89],
        fovy=34.0,
    )
    world.add_camera(
        name="discard_camera",
        pos=[0.92, -0.15, 0.30],
        mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY,
        targetbody="draw_tile",
        fovy=32.0,
    )
    world.add_light(
        name="key_light",
        pos=[0.2, -0.2, 1.5],
        dir=[0.1, 0.1, -1.0],
        diffuse=[0.85, 0.85, 0.85],
        specular=[0.2, 0.2, 0.2],
        castshadow=1,
    )


def build_spec(
    config: SimulationConfig | None = None,
    *,
    tile_class: str | None = None,
) -> mujoco.MjSpec:
    """Compose robot assets and environment into one editable MuJoCo spec."""

    _require_model_assets()
    config = config or load_config()
    tile_class = tile_class or config.tile.face_class
    get_circle_tile_face(tile_class)

    arm = mujoco.MjSpec.from_file(str(FR3_MODEL_PATH))
    hand = mujoco.MjSpec.from_file(str(SHARPA_RIGHT_MODEL_PATH))

    # Preserve the hand's compliant elliptic contact settings during attachment.
    arm.option.impratio = 10.0
    arm.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    arm.visual.global_.offwidth = 1920
    arm.visual.global_.offheight = 1080
    arm.modelname = "fr3_sharpa_mahjong_mvp"
    arm.attach(hand, site=arm.site("attachment_site"), prefix="sharpa/")
    arm.add_exclude(
        name="wrist_mount_exclusion",
        bodyname1="fr3_link7",
        bodyname2="sharpa/right_hand_C_MC",
    )

    _add_environment(arm, config, tile_class)
    return arm


def _set_joint_position(
    model: mujoco.MjModel, data: mujoco.MjData, name: str, value: float
) -> None:
    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if joint_id < 0:
        raise KeyError(f"Joint not found: {name}")
    data.qpos[model.jnt_qposadr[joint_id]] = value


def initialize_data(model: mujoco.MjModel) -> mujoco.MjData:
    """Create deterministic initial state and matching position-control targets."""

    data = mujoco.MjData(model)
    for index, value in enumerate(FR3_HOME_QPOS, start=1):
        _set_joint_position(model, data, f"fr3_joint{index}", float(value))

    tile_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "draw_tile_freejoint")
    tile_qpos_adr = model.jnt_qposadr[tile_joint_id]
    data.qpos[tile_qpos_adr : tile_qpos_adr + 3] = TILE_INITIAL_POS
    data.qpos[tile_qpos_adr + 3 : tile_qpos_adr + 7] = TILE_INITIAL_QUAT

    # Every imported robot actuator is a joint position actuator.
    for actuator_id in range(model.nu):
        joint_id = model.actuator_trnid[actuator_id, 0]
        data.ctrl[actuator_id] = data.qpos[model.jnt_qposadr[joint_id]]

    mujoco.mj_forward(model, data)
    return data


def build_scene(
    config: SimulationConfig | None = None,
    *,
    tile_class: str | None = None,
) -> Scene:
    """Compile and initialize the complete MVP scene."""

    resolved_config = config or load_config()
    resolved_tile_class = tile_class or resolved_config.tile.face_class
    model = build_spec(resolved_config, tile_class=resolved_tile_class).compile()
    data = initialize_data(model)
    return Scene(
        model=model,
        data=data,
        config=resolved_config,
        tile_class=resolved_tile_class,
    )
