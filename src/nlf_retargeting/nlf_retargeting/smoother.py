"""dt-aware One-Euro pre-filter and 60 Hz critically-damped C1 trajectory smoother."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def _alpha(cutoff_hz: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * max(cutoff_hz, 1e-3))
    return 1.0 / (1.0 + tau / max(dt, 1e-4))


class OneEuroJointFilter:
    """Adaptive One-Euro filter with per-step slew limit matching human_mapping."""

    def __init__(
        self,
        num_joints: int,
        min_cutoff_hz: float = 2.0,
        beta: float = 0.35,
        d_cutoff_hz: float = 1.0,
        max_rate_deg: float = 280.0,
    ) -> None:
        self.num_joints = num_joints
        self.min_cutoff_hz = min_cutoff_hz
        self.beta = beta
        self.d_cutoff_hz = d_cutoff_hz
        self.max_rate_rad = math.radians(max_rate_deg)
        self._x: np.ndarray | None = None
        self._dx = np.zeros(num_joints, dtype=np.float64)

    def reset(self, seed: Sequence[float] | None = None) -> None:
        self._dx.fill(0.0)
        self._x = None if seed is None else np.asarray(seed, dtype=np.float64).copy()

    def update(self, q_raw: Sequence[float], dt: float) -> np.ndarray:
        q = np.asarray(q_raw, dtype=np.float64)
        dt = float(np.clip(dt, 1e-3, 0.2))
        if self._x is None:
            self._x = q.copy()
            self._dx.fill(0.0)
            return self._x.copy()

        # Clamp single-frame jumps before derivative estimation.
        max_step = self.max_rate_rad * dt
        delta = np.clip(q - self._x, -max_step, max_step)
        q_clamped = self._x + delta

        dq = delta / dt
        a_d = _alpha(self.d_cutoff_hz, dt)
        self._dx = a_d * dq + (1.0 - a_d) * self._dx

        cutoff = self.min_cutoff_hz + self.beta * np.abs(self._dx)
        tau = 1.0 / (2.0 * math.pi * np.maximum(cutoff, 1e-3))
        a = 1.0 / (1.0 + tau / dt)
        self._x = a * q_clamped + (1.0 - a) * self._x
        return self._x.copy()


class CriticallyDampedSmoother:
    """Critically-damped (zeta=1.0) C1 position/velocity interpolator for 60 Hz output."""

    def __init__(
        self,
        natural_freq_rad_s: float,
        max_vel_rad_s: float,
        max_accel_rad_s2: float,
        q_init: Sequence[float],
        q_min: Sequence[float],
        q_max: Sequence[float],
    ) -> None:
        self.omega = float(natural_freq_rad_s)
        self.max_vel = float(max_vel_rad_s)
        self.max_accel = float(max_accel_rad_s2)
        self.q_min = np.asarray(q_min, dtype=np.float64)
        self.q_max = np.asarray(q_max, dtype=np.float64)
        self.q = np.clip(np.asarray(q_init, dtype=np.float64), self.q_min, self.q_max)
        self.qd = np.zeros_like(self.q)

    def snap(self, q: Sequence[float]) -> None:
        self.q = np.clip(np.asarray(q, dtype=np.float64), self.q_min, self.q_max)
        self.qd.fill(0.0)

    def settled_at(
        self,
        target: Sequence[float],
        pos_tol: float = 1e-3,
        vel_tol: float = 5e-3,
    ) -> bool:
        tgt = np.asarray(target, dtype=np.float64)
        return bool(
            np.all(np.abs(self.q - tgt) <= pos_tol)
            and np.all(np.abs(self.qd) <= vel_tol)
        )

    def step(self, target: Sequence[float], dt: float) -> tuple[np.ndarray, np.ndarray]:
        dt = float(np.clip(dt, 1e-4, 0.1))
        tgt = np.clip(np.asarray(target, dtype=np.float64), self.q_min, self.q_max)
        a = (self.omega * self.omega) * (tgt - self.q) - (2.0 * self.omega) * self.qd
        a = np.clip(a, -self.max_accel, self.max_accel)
        qd_next = np.clip(self.qd + a * dt, -self.max_vel, self.max_vel)
        q_next = self.q + 0.5 * (self.qd + qd_next) * dt

        below = q_next <= self.q_min
        above = q_next >= self.q_max
        q_next = np.where(below, self.q_min, q_next)
        q_next = np.where(above, self.q_max, q_next)
        qd_next = np.where(below & (qd_next < 0.0), 0.0, qd_next)
        qd_next = np.where(above & (qd_next > 0.0), 0.0, qd_next)

        self.q = q_next
        self.qd = qd_next
        return self.q.copy(), self.qd.copy()
