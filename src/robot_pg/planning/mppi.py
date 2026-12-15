"""Model predictive path integral control, with NumPy only.

The planner never sees the dynamics. `Dynamics` maps a start state and a batch
of control sequences to the batch of state sequences. The oracle and a learned
model both fit that shape.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from robot_pg.contract import Array

Dynamics = Callable[[Array, Array], Array]
"""`z0 (nz,)`, `U (K, H, nu)` to `Z (K, H, nz)`. `Z[:, h]` follows control step h."""

Cost = Callable[[Array, Array], Array]
"""`Z (K, H, nz)`, `U (K, H, nu)` to `(K,)`."""


@dataclass(frozen=True)
class MppiConfig:
    """`horizon` counts control steps. `sigma`, `u_min` and `u_max` are a scalar
    or one value per action dimension. `iters` updates run in each `plan`."""

    samples: int
    horizon: int
    lam: float
    sigma: float | Array
    u_min: float | Array
    u_max: float | Array
    iters: int = 1


class Mppi:
    def __init__(
        self, dynamics: Dynamics, cost: Cost, config: MppiConfig, nu: int, seed: int
    ) -> None:
        self._dynamics, self._cost, self._config = dynamics, cost, config
        shape = (nu,)
        self._sigma = np.broadcast_to(np.asarray(config.sigma, dtype=np.float64), shape)
        self._lo = np.broadcast_to(np.asarray(config.u_min, dtype=np.float64), shape)
        self._hi = np.broadcast_to(np.asarray(config.u_max, dtype=np.float64), shape)
        self._u = np.zeros((config.horizon, nu))
        self._rng = np.random.default_rng(seed)

    def plan(self, z0: Array) -> Array:
        """The first action of the updated sequence. The warm start then moves
        one step left and repeats its last row."""
        c, u = self._config, self._u
        for _ in range(c.iters):
            eps = self._rng.standard_normal((c.samples, *u.shape)) * self._sigma
            v = np.clip(u + eps, self._lo, self._hi)
            s = self._cost(self._dynamics(z0, v), v)
            w = np.exp(-(s - s.min()) / c.lam)
            u = ((w / w.sum())[:, None, None] * v).sum(axis=0)
        action = u[0].copy()
        u[:-1] = u[1:].copy()
        self._u = u
        return action
