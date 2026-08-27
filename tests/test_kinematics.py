import numpy as np
import pytest
from mahjong_sim import kinematics
from mahjong_sim.grasp import SingleTileGrasp
from mahjong_sim.kinematics import IKError, IKResult, orientation_error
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


def test_site_pose_retry_advances_damping_then_fallback_seed(monkeypatch) -> None:
    scene = build_scene()
    initial = scene.data.qpos.copy()
    fallback = initial.copy()
    fallback[0] += 0.1
    calls: list[tuple[np.ndarray, float, int]] = []
    expected = IKResult(np.arange(7, dtype=float), 12, 1e-4, 1e-3)

    def fake_solve(model, initial_qpos, **kwargs):
        calls.append(
            (
                np.asarray(initial_qpos).copy(),
                kwargs["damping"],
                kwargs["max_iterations"],
            )
        )
        if len(calls) < 4:
            raise IKError("retry")
        return expected

    monkeypatch.setattr(kinematics, "solve_site_pose", fake_solve)
    result = kinematics.solve_site_pose_with_retries(
        scene.model,
        initial,
        site_name="sharpa/wrist_site",
        joint_names=("fr3_joint1",),
        target_position=np.zeros(3),
        target_rotation=np.eye(3),
        fallback_qpos=fallback,
    )

    assert result is expected
    assert [(damping, iterations) for _, damping, iterations in calls] == [
        (5e-4, 500),
        (1e-3, 1_500),
        (5e-3, 1_500),
        (5e-4, 500),
    ]
    assert calls[0][0] == pytest.approx(initial)
    assert calls[3][0] == pytest.approx(fallback)
