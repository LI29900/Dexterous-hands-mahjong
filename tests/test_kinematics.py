import numpy as np
from mahjong_sim.grasp import SingleTileGrasp
from mahjong_sim.kinematics import orientation_error
from mahjong_sim.scene import build_scene


def test_orientation_error_is_zero_for_equal_rotations() -> None:
    assert np.allclose(orientation_error(np.eye(3), np.eye(3)), 0)


def test_grasp_poses_have_converged_ik_solutions() -> None:
    scene = build_scene()
    plan = SingleTileGrasp(scene).plan()

    assert plan.pregrasp.position_error <= 3e-4
    assert plan.pregrasp.orientation_error <= 3e-3
    assert plan.grasp.position_error <= 3e-4
    assert plan.grasp.orientation_error <= 3e-3

    for joint_id, position in enumerate(plan.grasp.joint_positions):
        lower, upper = scene.model.jnt_range[joint_id]
        assert lower < position < upper
