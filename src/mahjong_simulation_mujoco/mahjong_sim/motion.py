"""Deterministic low-level motion helpers for the simulation."""

from collections.abc import Callable

import mujoco
import numpy as np


def quintic_smoothstep(value: float) -> float:
    """Zero-velocity and zero-acceleration interpolation over [0, 1]."""

    value = float(np.clip(value, 0.0, 1.0))
    return value**3 * (10 + value * (-15 + 6 * value))


class PositionController:
    """Advance position actuators with bias-force compensation and smooth targets."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        *,
        compensated_dofs: int = 29,
        after_step: Callable[[], None] | None = None,
    ) -> None:
        self.model = model
        self.data = data
        self.compensated_dofs = compensated_dofs
        self.after_step = after_step

    def step(self) -> None:
        """Advance one step while compensating robot bias forces."""

        mujoco.mj_step1(self.model, self.data)
        self.data.qfrc_applied[:] = 0
        self.data.qfrc_applied[: self.compensated_dofs] = self.data.qfrc_bias[
            : self.compensated_dofs
        ]
        mujoco.mj_step2(self.model, self.data)
        if self.after_step is not None:
            self.after_step()

    def move_to(
        self,
        target: np.ndarray,
        duration: float,
        *,
        after_step: Callable[[], None] | None = None,
    ) -> None:
        """Interpolate all actuator controls to a target over a fixed duration."""

        target = np.asarray(target, dtype=float)
        if target.shape != (self.model.nu,):
            raise ValueError(f"target must have shape ({self.model.nu},)")
        if duration <= 0:
            raise ValueError("duration must be positive")

        start = self.data.ctrl.copy()
        steps = max(1, round(duration / self.model.opt.timestep))
        for step_index in range(steps):
            phase = (step_index + 1) / steps
            blend = quintic_smoothstep(phase)
            self.data.ctrl[:] = start + blend * (target - start)
            self.step()
            if after_step is not None:
                after_step()

    def hold(self, duration: float) -> None:
        """Hold current controls for a duration."""

        if duration < 0:
            raise ValueError("duration cannot be negative")
        for _ in range(round(duration / self.model.opt.timestep)):
            self.step()
