"""Small, dependency-free inverse kinematics utilities for MuJoCo sites."""

from collections.abc import Sequence
from dataclasses import dataclass

import mujoco
import numpy as np


class IKError(RuntimeError):
    """Raised when a requested site pose cannot be reached within tolerance."""


@dataclass(frozen=True)
class IKResult:
    """Joint solution and convergence diagnostics."""

    joint_positions: np.ndarray
    iterations: int
    position_error: float
    orientation_error: float


def orientation_error(current: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return a world-frame angular error compatible with MuJoCo's site Jacobian."""

    return 0.5 * sum(
        (np.cross(current[:, axis], target[:, axis]) for axis in range(3)),
        start=np.zeros(3),
    )


def solve_site_pose(
    model: mujoco.MjModel,
    initial_qpos: np.ndarray,
    *,
    site_name: str,
    joint_names: Sequence[str],
    target_position: np.ndarray,
    target_rotation: np.ndarray,
    max_iterations: int = 500,
    damping: float = 5e-4,
    step_size: float = 0.65,
    max_joint_step: float = 0.04,
    joint_limit_margin: float = 0.025,
    position_tolerance: float = 3e-4,
    orientation_tolerance: float = 3e-3,
) -> IKResult:
    """Solve a six-dimensional site pose with damped least squares."""

    target_position = np.asarray(target_position, dtype=float)
    target_rotation = np.asarray(target_rotation, dtype=float)
    if target_position.shape != (3,):
        raise ValueError("target_position must have shape (3,)")
    if target_rotation.shape != (3, 3):
        raise ValueError("target_rotation must have shape (3, 3)")
    if not np.allclose(target_rotation.T @ target_rotation, np.eye(3), atol=1e-6):
        raise ValueError("target_rotation must be orthonormal")
    if not np.isclose(np.linalg.det(target_rotation), 1.0, atol=1e-6):
        raise ValueError("target_rotation must have determinant +1")

    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    if site_id < 0:
        raise KeyError(f"Site not found: {site_name}")

    joint_ids: list[int] = []
    dof_addresses: list[int] = []
    qpos_addresses: list[int] = []
    for name in joint_names:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint_id < 0:
            raise KeyError(f"Joint not found: {name}")
        if model.jnt_type[joint_id] not in (
            mujoco.mjtJoint.mjJNT_HINGE,
            mujoco.mjtJoint.mjJNT_SLIDE,
        ):
            raise ValueError(f"IK only supports scalar joints, got {name}")
        joint_ids.append(joint_id)
        dof_addresses.append(int(model.jnt_dofadr[joint_id]))
        qpos_addresses.append(int(model.jnt_qposadr[joint_id]))

    data = mujoco.MjData(model)
    data.qpos[:] = np.asarray(initial_qpos, dtype=float)
    data.qvel[:] = 0
    jacobian_position = np.zeros((3, model.nv))
    jacobian_rotation = np.zeros((3, model.nv))

    position_norm = float("inf")
    orientation_norm = float("inf")
    for iteration in range(1, max_iterations + 1):
        mujoco.mj_forward(model, data)
        current_rotation = data.site_xmat[site_id].reshape(3, 3)
        position_delta = target_position - data.site_xpos[site_id]
        rotation_delta = orientation_error(current_rotation, target_rotation)
        position_norm = float(np.linalg.norm(position_delta))
        orientation_norm = float(np.linalg.norm(rotation_delta))
        if position_norm <= position_tolerance and orientation_norm <= orientation_tolerance:
            return IKResult(
                joint_positions=data.qpos[qpos_addresses].copy(),
                iterations=iteration,
                position_error=position_norm,
                orientation_error=orientation_norm,
            )

        mujoco.mj_jacSite(model, data, jacobian_position, jacobian_rotation, site_id)
        jacobian = np.vstack(
            (
                jacobian_position[:, dof_addresses],
                jacobian_rotation[:, dof_addresses],
            )
        )
        error = np.concatenate((position_delta, rotation_delta))
        delta = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + damping * np.eye(6), error)
        delta = np.clip(delta, -max_joint_step, max_joint_step)

        for index, (joint_id, qpos_address) in enumerate(
            zip(joint_ids, qpos_addresses, strict=True)
        ):
            lower, upper = model.jnt_range[joint_id]
            data.qpos[qpos_address] = np.clip(
                data.qpos[qpos_address] + step_size * delta[index],
                lower + joint_limit_margin,
                upper - joint_limit_margin,
            )

    raise IKError(
        f"IK failed for {site_name} after {max_iterations} iterations: "
        f"position error={position_norm:.6f} m, "
        f"orientation error={orientation_norm:.6f} rad"
    )


def solve_site_pose_with_retries(
    model: mujoco.MjModel,
    initial_qpos: np.ndarray,
    *,
    site_name: str,
    joint_names: Sequence[str],
    target_position: np.ndarray,
    target_rotation: np.ndarray,
    fallback_qpos: np.ndarray | None = None,
) -> IKResult:
    """Retry a site-pose solve across deterministic damping and seed choices."""

    seeds = [np.asarray(initial_qpos, dtype=float)]
    if fallback_qpos is not None:
        seeds.append(np.asarray(fallback_qpos, dtype=float))
    last_error: IKError | None = None
    for seed in seeds:
        for damping, max_iterations in ((5e-4, 500), (1e-3, 1_500), (5e-3, 1_500)):
            try:
                return solve_site_pose(
                    model,
                    seed,
                    site_name=site_name,
                    joint_names=joint_names,
                    target_position=target_position,
                    target_rotation=target_rotation,
                    max_iterations=max_iterations,
                    damping=damping,
                )
            except IKError as error:
                last_error = error
    if last_error is None:
        raise RuntimeError("IK retry loop produced no result or error")
    raise last_error
