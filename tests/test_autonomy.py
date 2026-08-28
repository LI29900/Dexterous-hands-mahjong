import numpy as np
import pytest
from mahjong_sim.autonomy import (
    AutonomousTilePolicy,
    WorkspacePose,
    sample_workspace_pose,
    set_workspace_tile_pose,
)
from mahjong_sim.scene import build_scene


def test_workspace_pose_sampling_is_reproducible() -> None:
    assert sample_workspace_pose(20260828) == sample_workspace_pose(20260828)
    sample_workspace_pose(20260828).validate()


@pytest.mark.parametrize(
    "pose",
    [
        WorkspacePose(0.46, -0.08, -70.0),
        WorkspacePose(0.52, 0.00, 0.0),
        WorkspacePose(0.58, 0.08, 70.0),
    ],
)
def test_autonomous_policy_completes_from_broad_workspace_poses(pose: WorkspacePose) -> None:
    scene = build_scene(tile_class="three_dots")
    set_workspace_tile_pose(scene, pose)

    result = AutonomousTilePolicy(scene).run()

    observation = result.workspace_capture.observation
    assert result.success
    assert observation.success
    assert observation.position is not None
    assert observation.position[:2] == pytest.approx([pose.x, pose.y], abs=0.002)
    assert result.grasp_candidate_count >= 1
    assert np.isfinite(result.selected_grasp_yaw_radians)
    assert result.place.grasp.planning_pose_source == "perception"
    assert result.place.planning_pose_source == "perception"
