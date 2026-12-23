"""Minimum-snap paths through points (Mellinger and Kumar, 2011).

Each segment is a degree 7 polynomial in its own time, scaled to 0..1. That
keeps the linear system well conditioned.
"""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from robot_pg.contract import Array

N = 8


def _basis(tau: Array, order: int) -> Array:
    """(..., N): the `order`th derivative of 1, tau, ..., tau^7."""
    k = np.arange(N)
    factor = np.array([math.perm(int(i), order) if i >= order else 0 for i in k])
    return factor * np.asarray(tau)[..., None] ** np.maximum(k - order, 0)


@dataclass(frozen=True)
class PolyPath:
    """Segment i lasts `durations[i]` s. `coeffs` is (segments, N, 3). Before the
    start and after the end the path rests at its end point."""

    durations: Array
    coeffs: Array

    @property
    def total_s(self) -> float:
        return float(np.sum(self.durations))

    def at(self, t: Array) -> Array:
        """(T, 5, 3): position, velocity, acceleration, jerk and snap."""
        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        starts = np.concatenate([[0.0], np.cumsum(self.durations)])
        seg = np.clip(np.searchsorted(starts, t, side="right") - 1, 0, len(self.durations) - 1)
        span = self.durations[seg]
        tau = np.clip((t - starts[seg]) / span, 0.0, 1.0)
        rest = (t < 0) | (t > starts[-1])
        out = np.empty((len(t), 5, 3))
        for order in range(5):
            row = np.einsum("tk,tka->ta", _basis(tau, order), self.coeffs[seg])
            out[:, order] = row / span[:, None] ** order
            if order:
                out[rest, order] = 0.0
        return out

    def values(self, ticks: NDArray[np.int64], dt: float) -> Array:
        return self.at(np.asarray(ticks) * dt)

    def stretched(self, factor: float) -> "PolyPath":
        """The same curve, `factor` times as slow."""
        return PolyPath(self.durations * factor, self.coeffs)


def min_snap(points: Array, durations: Array) -> PolyPath:
    """The path through `points` with the least integral of squared snap. It is
    at rest, with zero acceleration and jerk, at both ends."""
    points = np.asarray(points, dtype=np.float64)
    durations = np.asarray(durations, dtype=np.float64)
    segs = len(points) - 1
    if segs < 1 or len(durations) != segs or not (durations > 0).all():
        raise ValueError("need one positive duration between each pair of points")
    i = np.arange(4, N)
    fall = np.array([math.perm(int(k), 4) for k in i])
    block = np.zeros((N, N))
    block[4:, 4:] = np.outer(fall, fall) / (i[:, None] + i[None, :] - 7)
    cost = np.zeros((segs * N, segs * N))
    rows, rhs = [], []

    def row(seg: int, tau: float, order: int) -> Array:
        out = np.zeros(segs * N)
        out[seg * N : (seg + 1) * N] = _basis(np.array(tau), order) / durations[seg] ** order
        return out

    for s in range(segs):
        cost[s * N : (s + 1) * N, s * N : (s + 1) * N] = block / durations[s] ** 7
        rows += [row(s, 0.0, 0), row(s, 1.0, 0)]
        rhs += [points[s], points[s + 1]]
    for order in (1, 2, 3):
        rows += [row(0, 0.0, order), row(segs - 1, 1.0, order)]
        rhs += [np.zeros(3), np.zeros(3)]
    for s in range(segs - 1):
        for order in (1, 2, 3, 4):
            rows.append(row(s, 1.0, order) - row(s + 1, 0.0, order))
            rhs.append(np.zeros(3))
    a, b = np.array(rows), np.array(rhs)
    kkt = np.block([[cost, a.T], [a, np.zeros((len(a), len(a)))]])
    full = np.concatenate([np.zeros((segs * N, 3)), b])
    solved = np.linalg.solve(kkt, full)[: segs * N]
    return PolyPath(durations, solved.reshape(segs, N, 3))
