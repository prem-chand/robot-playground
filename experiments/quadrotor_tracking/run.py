"""Quadrotor trajectory tracking: what each feedforward term buys, and the top speed.

uv run --extra dev --extra viz python experiments/quadrotor_tracking/run.py
"""

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from robot_pg import lab
from robot_pg.controllers import drive
from robot_pg.controllers.quadrotor import GRAVITY, QuadrotorCascade
from robot_pg.robots import ROBOTS
from robot_pg.scenarios import SCENARIOS, Lissajous
from robot_pg.trajectory import Trajectory

OUT = Path(__file__).parent
SEEDS = range(5)
WORKERS = 4
LEVELS = range(5)
NAMES = ("position only", "+ velocity", "+ acceleration", "+ jerk", "+ snap")
# The block's default gains. The linear model reads the same numbers.
KP_POS, KD_VEL, KP_ATT, KD_RATE = 2.0, 4.0, 60.0, 12.0
MASS, INERTIA, MAX_THRUST = 1.0, (0.01, 0.01, 0.02), 8.0
MOTORS = [(0.1, 0.1, -0.016), (0.1, -0.1, 0.016), (-0.1, -0.1, -0.016), (-0.1, 0.1, 0.016)]
TILT, HIGH_TILT = 0.5, 1.2
SETTLE_S = 6.0
ERROR_LIMIT_M = 0.1
INK, MUTED = "#0b0b0b", "#52514e"
COLORS = ("#eb6834", "#c99700", "#2a78d6", "#7a52c7", "#2f9e44")


def response(level: int, w: float) -> complex:
    """Position over reference at `w` rad/s for one horizontal axis of the
    small-tilt model: x'' = g theta, with the block's two loops and feedforward."""
    s, kpd = 1j * w, KD_VEL * KP_POS
    num = KP_ATT * kpd
    num += KP_ATT * KD_VEL * s if level >= 1 else 0
    num += KP_ATT * s**2 if level >= 2 else 0
    num += KD_RATE * s**3 if level >= 3 else 0
    num += s**4 if level >= 4 else 0
    den = s**4 + KD_RATE * s**3 + KP_ATT * s**2 + KP_ATT * KD_VEL * s + KP_ATT * kpd
    return num / den


def predicted_rms(ref: Lissajous, level: int) -> float:
    w = 2 * math.pi / ref.period_s
    power = sum(
        (a * abs(1 - response(level, h * w))) ** 2 / 2
        for a, h in zip(ref.amplitude, ref.harmonics, strict=True)
    )
    return math.sqrt(power)


def circle(speed: float, ramp_s: float = 2.0) -> Lissajous:
    """The radius 1 m circle of `quadrotor.circle` at `speed` m/s."""
    ref = SCENARIOS["quadrotor.circle"].reference
    assert isinstance(ref, Lissajous)
    return replace(ref, period_s=2 * math.pi / speed, ramp_s=ramp_s)


def figure8(speed: float) -> Lissajous:
    """The path of `quadrotor.figure8` with `speed` m/s at its fastest point."""
    ref = SCENARIOS["quadrotor.figure8"].reference
    assert isinstance(ref, Lissajous)
    top = math.hypot(*(a * h for a, h in zip(ref.amplitude, ref.harmonics, strict=True)))
    return replace(ref, period_s=2 * math.pi * top / speed)


def fly(ref: Lissajous, level: int, seed: int, tilt: float = TILT) -> Trajectory:
    """One run of two full periods after the settle time."""
    base = SCENARIOS["quadrotor.circle"]
    seconds = math.ceil((SETTLE_S + max(ref.ramp_s - 2.0, 0.0) + 2 * ref.period_s) * 500) / 500
    episode = ROBOTS["quadrotor"].episode(replace(base, duration=seconds, reference=ref), seed)
    block = QuadrotorCascade(
        MASS, INERTIA, MOTORS, MAX_THRUST, max_tilt_rad=tilt, feedforward=level
    )
    return drive(episode.model(), episode, {"fly": block}, ("thrust",), seconds)


def errors(traj: Trajectory, ref: Lissajous) -> np.ndarray:
    want = ref.values(np.arange(len(traj)), traj.dt)[:, 0]
    return np.linalg.norm(traj.signals["base_pos"] - want, axis=1)


def rms(ref: Lissajous, level: int, seed: int, tilt: float = TILT) -> float:
    traj = fly(ref, level, seed, tilt)
    tail = errors(traj, ref)[-round(2 * ref.period_s / traj.dt) :]
    return float(np.sqrt(np.mean(tail**2)))


def top_speed(level: int, tilt: float, seed: int, steps: int = 9) -> float:
    """Fastest circle in m/s with an RMS error under the limit, by bisection."""
    lo, hi = 0.05, 6.0
    for _ in range(steps):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if rms(circle(mid), level, seed, tilt) < ERROR_LIMIT_M else (lo, mid)
    return lo


def linear_top_speed(level: int) -> float:
    speeds = np.arange(0.05, 6.0, 0.005)
    bad = [v for v in speeds if predicted_rms(circle(float(v)), level) >= ERROR_LIMIT_M]
    return float(bad[0]) if bad else math.inf


def bounds() -> dict[str, float]:
    """Fastest 1 m circle in m/s that the tilt limit or the four motors allow."""
    thrust = math.sqrt((4 * MAX_THRUST / MASS) ** 2 - GRAVITY**2)
    return {
        f"tilt {TILT} rad": math.sqrt(GRAVITY * math.tan(TILT)),
        f"tilt {HIGH_TILT} rad": math.sqrt(GRAVITY * math.tan(HIGH_TILT)),
        "motor thrust": math.sqrt(thrust),
    }


def predictions() -> dict:
    shapes = {"circle": circle, "figure-eight": figure8}
    return {
        "speed bound (m/s)": bounds(),
        "linear RMS error (m)": {
            f"{shape} {v:g} m/s": [round(predicted_rms(make(v), n), 4) for n in LEVELS]
            for shape, make in shapes.items()
            for v in (1.0, 2.0)
        },
        "linear top speed at 0.1 m (m/s)": [linear_top_speed(n) for n in LEVELS],
    }


def main() -> None:
    result = predictions()
    shapes = {"circle": circle, "figure-eight": figure8}
    with ProcessPoolExecutor(WORKERS) as pool:
        jobs = [(make(v), n, s) for make in shapes.values() for v in (1.0, 2.0)
                for n in LEVELS for s in SEEDS]
        got = iter(pool.map(rms, *zip(*jobs, strict=True)))
        result["measured RMS error (m), median of 5 seeds"] = {}
        result["measured RMS error (m), per seed"] = {}
        for shape in shapes:
            for v in (1.0, 2.0):
                per = [[round(next(got), 4) for _ in SEEDS] for _ in LEVELS]
                key = f"{shape} {v:g} m/s"
                result["measured RMS error (m), per seed"][key] = per
                result["measured RMS error (m), median of 5 seeds"][key] = [
                    float(np.median(p)) for p in per
                ]
        jobs = [(n, t, s) for t in (TILT, HIGH_TILT) for n in LEVELS for s in SEEDS]
        got = iter(pool.map(top_speed, *zip(*jobs, strict=True)))
        result["measured top speed at 0.1 m (m/s), per seed"] = {
            f"tilt {t} rad": [[round(next(got), 3) for _ in SEEDS] for _ in LEVELS]
            for t in (TILT, HIGH_TILT)
        }
        ramps = (2.0, 4.0, 6.0, 8.0)
        caps = (TILT, 0.8)
        jobs = [(circle(2.0, r), 2, 0, c) for c in caps for r in ramps]
        got = iter(pool.map(rms, *zip(*jobs, strict=True)))
        result["circle 2 m/s, + acceleration, RMS error (m) by ramp (s), seed 0"] = {
            f"tilt {c} rad": {f"{r:g}": round(next(got), 3) for r in ramps} for c in caps
        }
        speeds = np.round(np.arange(0.5, 3.01, 0.25), 2)
        jobs = [(circle(float(v)), n, 0, TILT) for n in LEVELS for v in speeds]
        curve = np.array(list(pool.map(rms, *zip(*jobs, strict=True)))).reshape(len(LEVELS), -1)
    (OUT / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    plot_error(speeds, curve)
    plot_paths()
    plot_lock()
    video()


def plot_error(speeds: np.ndarray, curve: np.ndarray) -> None:
    fig = Figure(figsize=(8, 5), layout="constrained")
    ax = fig.subplots()
    fine = np.linspace(speeds[0], speeds[-1], 200)
    for n, (name, color) in enumerate(zip(NAMES, COLORS, strict=True)):
        line = [max(predicted_rms(circle(float(v)), n), 1e-4) for v in fine]
        ax.plot(fine, line, color=color, lw=1.2)
        ax.plot(speeds, np.maximum(curve[n], 1e-4), "o", color=color, ms=5, label=name)
    ax.axvline(bounds()[f"tilt {TILT} rad"], color=MUTED, ls="--", lw=1, label="tilt limit bound")
    ax.axhline(ERROR_LIMIT_M, color=INK, ls=":", lw=1, label="0.1 m")
    ax.set(yscale="log", xlabel="speed on the 1 m circle (m/s)", ylabel="RMS position error (m)",
           title="Dots: MuJoCo, seed 0. Lines: linear model (+ snap is zero there).")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, lw=0.5)
    fig.savefig(OUT / "error_vs_speed.png", dpi=130)


def plot_paths() -> None:
    ref = figure8(2.0)
    fig = Figure(figsize=(13, 3.4), layout="constrained")
    for ax, n in zip(fig.subplots(1, 3), (0, 2, 4), strict=True):
        traj = fly(ref, n, 0)
        tail = round(ref.period_s / traj.dt)
        want = ref.values(np.arange(len(traj)), traj.dt)[-tail:, 0]
        pos = traj.signals["base_pos"][-tail:]
        ax.plot(want[:, 0], want[:, 1], color=MUTED, ls="--", lw=1, label="path")
        ax.plot(pos[:, 0], pos[:, 1], color=COLORS[n], lw=1.6, label="drone")
        for i in range(0, tail, tail // 12):
            ax.plot(*np.stack([want[i, :2], pos[i, :2]]).T, color=INK, lw=0.8, marker=".", ms=4)
        ax.set(title=NAMES[n], xlabel="x (m)", ylabel="y (m)", aspect="equal")
        ax.legend(fontsize=7, loc="upper right")
    fig.suptitle("Figure-eight at 2 m/s. Black ties join the path and the drone at the same instant.")
    fig.savefig(OUT / "figure8_paths.png", dpi=130)


def plot_lock() -> None:
    fig = Figure(figsize=(8, 3.6), layout="constrained")
    ax = fig.subplots()
    for ramp, color in ((2.0, COLORS[0]), (6.0, COLORS[4])):
        ref = circle(2.0, ramp)
        traj = fly(ref, 2, 0)
        ax.plot(traj.time, errors(traj, ref), color=color, lw=1.4, label=f"{ramp:g} s ramp")
    ax.set(xlabel="time (s)", ylabel="position error (m)",
           title="2 m/s circle, + acceleration, tilt limit 0.5 rad")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, lw=0.5)
    fig.savefig(OUT / "lock_up.png", dpi=130)


def video() -> None:
    ref = figure8(2.0)
    traj = fly(ref, 4, 0)
    model = ROBOTS["quadrotor"].model()
    qpos = ROBOTS["quadrotor"].qpos(traj.signals)
    run = lab.Run(traj.time, qpos, np.zeros((len(traj), model.nv)), traj.ctrl, None)
    lab.video(model, run, OUT / "figure8.mp4")


if __name__ == "__main__":
    if "--predict" in sys.argv:
        print(json.dumps(predictions(), indent=2))
    else:
        main()
