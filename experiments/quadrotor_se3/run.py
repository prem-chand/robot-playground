"""The SE(3) controller against the cascade: fast paths, and recovery from a large tilt.

uv run --extra dev --extra viz python experiments/quadrotor_se3/run.py
"""

import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from robot_pg import lab
from robot_pg.controllers import drive
from robot_pg.controllers.quadrotor import QuadrotorCascade, rotation
from robot_pg.controllers.quadrotor_se3 import GeometricSE3
from robot_pg.robots import ROBOTS
from robot_pg.scenarios import SCENARIOS, Lissajous
from robot_pg.trajectory import Trajectory

OUT = Path(__file__).parent
SEEDS = range(5)
WORKERS = 4
MASS, INERTIA, MAX_THRUST = 1.0, (0.01, 0.01, 0.02), 8.0
MOTORS = [(0.1, 0.1, -0.016), (0.1, -0.1, 0.016), (-0.1, -0.1, -0.016), (-0.1, 0.1, 0.016)]
ERROR_LIMIT_M = 0.1
SETTLE_S = 6.0
# Name, controller, and tilt_first.
VARIANTS = {
    "cascade, clip": ("cascade", False),
    "cascade, tilt first": ("cascade", True),
    "SE(3), clip": ("se3", False),
    "SE(3), tilt first": ("se3", True),
}
COLORS = ("#eb6834", "#c99700", "#7a52c7", "#2a78d6")
ANGLES = (30, 60, 90, 120, 150, 175)
HOVER = np.array([0.0, 0.0, 5.0])


def block(variant: str, max_tilt: float = 1.4) -> QuadrotorCascade | GeometricSE3:
    """On the paths the cascade gets all four derivatives and a high tilt limit."""
    kind, tilt_first = VARIANTS[variant]
    if kind == "se3":
        return GeometricSE3(MASS, INERTIA, MOTORS, MAX_THRUST, tilt_first=tilt_first)
    return QuadrotorCascade(
        MASS, INERTIA, MOTORS, MAX_THRUST,
        max_tilt_rad=max_tilt, feedforward=4, tilt_first=tilt_first,
    )


def path(shape: str, speed: float) -> Lissajous:
    """`quadrotor.circle` or `quadrotor.figure8` with `speed` m/s at its fastest."""
    ref = SCENARIOS[f"quadrotor.{shape}"].reference
    assert isinstance(ref, Lissajous)
    top = max(
        math.hypot(*(a * h * math.cos(h * u + p)
                     for a, h, p in zip(ref.amplitude, ref.harmonics, ref.phase, strict=True)))
        for u in np.linspace(0, 2 * math.pi, 721)
    )
    return replace(ref, period_s=2 * math.pi * top / speed)


def fly(variant: str, ref: Lissajous, seed: int) -> Trajectory:
    """One run of two full periods after the settle time."""
    seconds = math.ceil((SETTLE_S + 2 * ref.period_s) * 500) / 500
    scenario = replace(SCENARIOS["quadrotor.circle"], duration=seconds, reference=ref)
    episode = ROBOTS["quadrotor"].episode(scenario, seed)
    return drive(episode.model(), episode, {"fly": block(variant)}, ("thrust",), seconds)


def rms(variant: str, shape: str, speed: float, seed: int) -> float:
    ref = path(shape, speed)
    traj = fly(variant, ref, seed)
    want = ref.values(np.arange(len(traj)), traj.dt)[:, 0]
    err = np.linalg.norm(traj.signals["base_pos"] - want, axis=1)
    return float(np.sqrt(np.mean(err[-round(2 * ref.period_s / traj.dt) :] ** 2)))


def top_speed(variant: str, shape: str, seed: int, steps: int = 8) -> float:
    """Fastest speed in m/s with an RMS error under the limit, by bisection."""
    lo, hi = 1.0, 7.0
    for _ in range(steps):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if rms(variant, shape, mid, seed) < ERROR_LIMIT_M else (lo, mid)
    return lo


def recover(variant: str, angle_deg: float, seed: int) -> dict[str, float]:
    """Start 5 m up, tilted by `angle_deg`, with a hover reference. The seed draws
    the direction of the tilt. Seed 0 is a pure roll. The cascade keeps its
    default tilt limit."""
    heading = 0.0 if seed == 0 else float(np.random.default_rng(seed).uniform(0, 2 * math.pi))
    half = math.radians(angle_deg) / 2
    tilt = [math.cos(half), math.sin(half) * math.cos(heading), math.sin(half) * math.sin(heading), 0]
    ref = np.zeros((5, 3))
    ref[0] = HOVER
    fly_block = block(variant, max_tilt=0.5)

    def policy(obs: lab.Obs) -> np.ndarray:
        return fly_block.step({**obs, "ref_flat": ref})["thrust"]

    def fail(obs: lab.Obs) -> str | None:
        return "hit the floor" if obs["base_pos"][2] < 0.1 else None

    run = lab.rollout(
        ROBOTS["quadrotor"].model(), policy, 8.0, qpos0=np.array([*HOVER, *tilt]), fail=fail
    )
    end = run.qpos[-1]
    upright = rotation(end[3:7])[2, 2] > math.cos(0.1)
    back = not run.failed and upright and float(np.linalg.norm(end[:3] - HOVER)) < 0.2
    return {"recovered": float(back), "height lost (m)": float(HOVER[2] - run.qpos[:, 2].min())}


def main() -> None:
    shapes = ("circle", "figure8")
    result: dict = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        jobs = [(n, s, v, k) for n in VARIANTS for s in shapes for v in (2.0, 3.0) for k in SEEDS]
        got = iter(pool.map(rms, *zip(*jobs, strict=True)))
        result["RMS error (m), median of 5 seeds"] = {
            n: {f"{s} {v:g} m/s": float(np.median([next(got) for _ in SEEDS]))
                for s in shapes for v in (2.0, 3.0)}
            for n in VARIANTS
        }
        jobs = [(n, s, k) for n in VARIANTS for s in shapes for k in SEEDS]
        got = iter(pool.map(top_speed, *zip(*jobs, strict=True)))
        result["top speed at 0.1 m (m/s), per seed"] = {
            n: {s: [round(next(got), 3) for _ in SEEDS] for s in shapes} for n in VARIANTS
        }
        jobs = [(n, a, k) for n in VARIANTS for a in ANGLES for k in SEEDS]
        got = iter(pool.map(recover, *zip(*jobs, strict=True)))
        rec = {n: {a: [next(got) for _ in SEEDS] for a in ANGLES} for n in VARIANTS}
        result["recoveries of 5 by start tilt (deg)"] = {
            n: {str(a): int(sum(r["recovered"] for r in rows)) for a, rows in by.items()}
            for n, by in rec.items()
        }
        result["median height lost (m) by start tilt (deg)"] = {
            n: {str(a): round(float(np.median([r["height lost (m)"] for r in rows])), 2)
                for a, rows in by.items()}
            for n, by in rec.items()
        }
        speeds = np.round(np.arange(1.0, 5.51, 0.25), 2)
        jobs = [(n, "circle", float(v), 0) for n in VARIANTS for v in speeds]
        curve = np.array(list(pool.map(rms, *zip(*jobs, strict=True)))).reshape(len(VARIANTS), -1)
    (OUT / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    plot(speeds, curve, rec)


def plot(speeds: np.ndarray, curve: np.ndarray, rec: dict) -> None:
    fig = Figure(figsize=(12, 4.2), layout="constrained")
    left, right = fig.subplots(1, 2)
    width = 0.2
    for i, (name, color) in enumerate(zip(VARIANTS, COLORS, strict=True)):
        left.plot(speeds, curve[i], "o-", color=color, ms=4, lw=1.2, label=name)
        lost = [float(np.median([r["height lost (m)"] for r in rec[name][a]])) for a in ANGLES]
        x = np.arange(len(ANGLES)) + (i - 1.5) * width
        right.bar(x, lost, width, color=color, label=name)
        for xi, a, h in zip(x, ANGLES, lost, strict=True):
            if not all(r["recovered"] for r in rec[name][a]):
                right.text(xi, h + 0.05, "✗", ha="center", fontsize=9)
    left.axhline(ERROR_LIMIT_M, color="#0b0b0b", ls=":", lw=1)
    left.set(yscale="log", xlabel="speed on the 1 m circle (m/s)", ylabel="RMS position error (m)",
             title="Fast circle (seed 0)")
    right.set(xticks=np.arange(len(ANGLES)), xticklabels=[str(a) for a in ANGLES],
              xlabel="start tilt (deg)", ylabel="height lost (m)",
              title="Recovery to hover. ✗: at least one seed fails.")
    for ax in (left, right):
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25, lw=0.5)
    fig.savefig(OUT / "compare.png", dpi=130)


if __name__ == "__main__":
    main()
