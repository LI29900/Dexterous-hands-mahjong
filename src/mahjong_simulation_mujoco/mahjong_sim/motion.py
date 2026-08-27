"""Deterministic low-level motion helpers for the simulation."""

from collections import deque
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
        control_latency_seconds: float = 0.0,
        after_step: Callable[[], None] | None = None,
    ) -> None:
        if control_latency_seconds < 0:
            raise ValueError("control_latency_seconds cannot be negative")
        self.model = model
        self.data = data
        self.compensated_dofs = compensated_dofs
        self.after_step = after_step
        self.control_latency_seconds = float(control_latency_seconds)
        self.latency_steps = round(self.control_latency_seconds / model.opt.timestep)
        self._delayed_controls = deque(
            (data.ctrl.copy() for _ in range(self.latency_steps)),
            maxlen=self.latency_steps + 1,
        )
        self.last_applied_control = data.ctrl.copy()

    def step(self) -> None:
        """Advance one step while compensating robot bias forces."""

        commanded_control = self.data.ctrl.copy()
        if self.latency_steps:
            self._delayed_controls.append(commanded_control)
            applied_control = self._delayed_controls.popleft()
        else:
            applied_control = commanded_control
        self.data.ctrl[:] = applied_control
        self.last_applied_control = applied_control.copy()
        mujoco.mj_step1(self.model, self.data)
        self.data.qfrc_applied[:] = 0
        self.data.qfrc_applied[: self.compensated_dofs] = self.data.qfrc_bias[
            : self.compensated_dofs
        ]
        mujoco.mj_step2(self.model, self.data)
        self.data.ctrl[:] = commanded_control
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
