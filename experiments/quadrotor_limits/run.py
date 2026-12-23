"""Quadrotor limits: motor lag, control delay, wind, payload, pushes and sensor noise.

uv run --extra dev --extra viz python experiments/quadrotor_limits/run.py

`--predict` prints the linear model. `--pushes` redoes only the large pushes.
"""

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from scipy import signal

from robot_pg import lab
from robot_pg.controllers.quadrotor import GRAVITY, QuadrotorCascade
from robot_pg.controllers.quadrotor_se3 import GeometricSE3
from robot_pg.robots import ROBOTS
from robot_pg.scenarios import SCENARIOS, Lissajous

OUT = Path(__file__).parent
SEEDS = range(5)
WORKERS = 4
DT = 0.002
MASS, INERTIA, MAX_THRUST = 1.0, (0.01, 0.01, 0.02), 8.0
MOTORS = [(0.1, 0.1, -0.016), (0.1, -0.1, 0.016), (-0.1, -0.1, -0.016), (-0.1, 0.1, 0.016)]
# Both controllers' default gains. The linear model reads the same numbers.
KP_POS, KD_VEL, KP_ATT, KD_RATE = 2.0, 4.0, 60.0, 12.0
KI = 8.0
# Assumed values for a small quadrotor with a good position fix.
LAG_S, DELAY_S = 0.03, 0.01
NOISE = {"base_pos": 0.005, "base_linvel_body": 0.02, "attitude": 0.005, "base_angvel_body": 0.01}
KINDS = ("cascade", "SE(3)")
COLORS = {"cascade": "#eb6834", "SE(3)": "#2a78d6"}
NOMINAL = {"lag_s": LAG_S, "delay_s": DELAY_S, "noise": 1.0}
PUSHES = (5.0, 10.0, 20.0, 30.0)
# Name, and the controller settings under a large push.
PUSHED = {
    "cascade": {"kind": "cascade"},
    "cascade, tilt 1.2": {"kind": "cascade", "tilt": 1.2},
    "SE(3)": {"kind": "SE(3)"},
    "SE(3), min lift": {"kind": "SE(3)", "min_lift": 0.2},
    "SE(3), tilt 1.2": {"kind": "SE(3)", "max_tilt": 1.2},
}
HOVER = Lissajous((0.0, 0.0, 1.0), (0.0, 0.0, 0.0), (1, 1, 1), (0.0, 0.0, 0.0), 1.0, 1.0)


@dataclass(frozen=True)
class Case:
    """One flight."""

    kind: str
    seed: int = 0
    lag_s: float = 0.0
    delay_s: float = 0.0
    noise: float = 0.0
    ki: float = 0.0
    payload_kg: float = 0.0
    wind_n: float = 0.0
    push_ns: float = 0.0
    tilt: float = 0.5
    tilt_first: bool = False
    min_lift: float | None = None
    max_tilt: float | None = None


def block(case: Case) -> QuadrotorCascade | GeometricSE3:
    """The controller does not know about a payload. SE(3) has no tilt limit and
    always keeps roll and pitch first when the motors saturate."""
    if case.kind == "SE(3)":
        return GeometricSE3(MASS, INERTIA, MOTORS, MAX_THRUST, ki=case.ki,
                             min_lift=case.min_lift, max_tilt_rad=case.max_tilt)
    return QuadrotorCascade(
        MASS, INERTIA, MOTORS, MAX_THRUST, feedforward=4, ki=case.ki,
        max_tilt_rad=case.tilt, tilt_first=case.tilt_first,
    )


@cache
def model(lag_s: float, payload_kg: float):
    def edit(spec) -> None:
        if lag_s > 0:
            lab.motor_lag(lag_s)(spec)
        if payload_kg:
            spec.body("x2").mass += payload_kg

    return lab.load("quadrotor", edit)


def fly(case: Case, ref: Lissajous, seconds: float) -> tuple[lab.Run, np.ndarray]:
    """The run and, for each of its rows, the distance to the reference. The seed
    draws the start offset, the start yaw, and the noise."""
    rng = np.random.default_rng(case.seed)
    start = ref.values(np.array([0]), DT)[0, 0]
    offset = rng.uniform(-0.03, 0.03, 3)
    half = rng.uniform(-math.radians(5), math.radians(5)) / 2
    qpos0 = np.array([*(start + offset), math.cos(half), 0.0, 0.0, math.sin(half)])
    ctl = block(case)

    def policy(obs: lab.Obs) -> np.ndarray:
        tick = round(obs["t"] / DT)
        seen = dict(obs) | {"ref_flat": ref.values(np.array([tick]), DT)[0]}
        if case.noise:
            for name in ("base_pos", "base_linvel_body", "base_angvel_body"):
                seen[name] = obs[name] + case.noise * NOISE[name] * rng.standard_normal(3)
            turn = case.noise * NOISE["attitude"] * rng.standard_normal(3) / 2
            seen["base_quat"] = _turn(obs["base_quat"], turn)
        return ctl.step(seen)["thrust"]

    pushes = []
    if case.wind_n:
        pushes.append(lab.Push("x2", 0.0, seconds, (case.wind_n, 0.0, 0.0)))
    if case.push_ns:
        pushes.append(lab.Push("x2", 2.0, 0.1, (case.push_ns / 0.1, 0.0, 0.0)))
    run = lab.rollout(
        model(case.lag_s, case.payload_kg), policy, seconds, seed=case.seed, qpos0=qpos0,
        latency_s=case.delay_s, pushes=pushes,
        fail=lambda obs: "hit the floor" if obs["base_pos"][2] < 0.1 else None,
    )
    want = ref.values(np.arange(len(run.t)), DT)[:, 0]
    return run, np.linalg.norm(run.qpos[:, :3] - want, axis=1)


def _turn(q: np.ndarray, half: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    a, b, c = half
    out = np.array(
        [w - x * a - y * b - z * c, x + w * a + y * c - z * b,
         y + w * b - x * c + z * a, z + w * c + x * b - y * a]
    )
    return out / np.linalg.norm(out)


# The linear model of one horizontal axis. With motor lag tau and delay T,
# X / X_ref = e^-sT (s^4 + M) / (tau s^5 + s^4 + e^-sT M).


def m_poly(kind: str) -> np.poly1d:
    kpd = KD_VEL * KP_POS
    if kind == "cascade":
        return np.poly1d([KD_RATE, KP_ATT, KP_ATT * KD_VEL, KP_ATT * kpd])
    q = np.poly1d([1, KD_RATE, KP_ATT]) * np.poly1d([1, KD_VEL, kpd])
    return np.poly1d(q.coeffs[1:])


def max_lag(kind: str) -> float:
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        roots = np.roots((np.poly1d([mid, 1, 0, 0, 0, 0]) + m_poly(kind)).coeffs)
        lo, hi = (mid, hi) if roots.real.max() < 0 else (lo, mid)
    return lo


def max_delay(kind: str, lag_s: float = 0.0) -> float:
    w = np.logspace(0, 3, 300_000)
    loop = m_poly(kind)(1j * w) / ((1j * w) ** 4 * (1 + 1j * lag_s * w))
    i = int(np.flatnonzero(np.abs(loop) < 1)[0])
    return float(np.angle(-loop[i]) / w[i])


def tracking_rms(kind: str, ref: Lissajous, lag_s: float, delay_s: float) -> float:
    power = 0.0
    for amp, harmonic in zip(ref.amplitude, ref.harmonics, strict=True):
        s = 1j * harmonic * 2 * math.pi / ref.period_s
        late = np.exp(-s * delay_s)
        m = m_poly(kind)(s)
        gap = 1 - late * (s**4 + m) / (lag_s * s**5 + s**4 + late * m)
        power += (amp * abs(gap)) ** 2 / 2
    return math.sqrt(power)


def wind_offset(kind: str, force_n: float) -> float:
    kpd = KD_VEL * KP_POS
    extra = (KD_RATE * KD_VEL + kpd) / KP_ATT if kind == "SE(3)" else 0.0
    return force_n / (MASS * kpd) * (1 + extra)


def push_peak(kind: str, impulse_ns: float) -> float:
    """Largest distance from hover after the push, with no lag and no delay."""
    kpd = KD_VEL * KP_POS
    num = [1.0, KD_RATE, KP_ATT]
    if kind == "SE(3)":
        num = [1.0, KD_RATE + KD_VEL, KP_ATT + KD_RATE * KD_VEL + kpd]
    den = (np.poly1d([1, 0, 0, 0, 0]) + m_poly(kind)).coeffs
    t = np.arange(0.0, 8.0, 0.001)
    force = np.where(t < 0.1, impulse_ns / 0.1, 0.0)
    _, x, _ = signal.lsim((num, den), force / MASS, t)
    return float(np.abs(x).max())


def figure8(speed: float = 2.0) -> Lissajous:
    ref = SCENARIOS["quadrotor.figure8"].reference
    assert isinstance(ref, Lissajous)
    top = math.hypot(*(a * h for a, h in zip(ref.amplitude, ref.harmonics, strict=True)))
    return replace(ref, period_s=2 * math.pi * top / speed)


def predictions() -> dict:
    ref = figure8()
    return {
        "max motor lag (ms)": {k: round(1e3 * max_lag(k), 1) for k in KINDS},
        "max delay (ms)": {k: round(1e3 * max_delay(k), 1) for k in KINDS},
        "max delay with 30 ms lag (ms)": {k: round(1e3 * max_delay(k, LAG_S), 1) for k in KINDS},
        "offset in 1 N wind (cm)": {k: round(100 * wind_offset(k, 1.0), 1) for k in KINDS},
        "drop with 0.2 kg unknown payload (cm)": round(100 * 0.2 * GRAVITY / (MASS * KD_VEL * KP_POS), 1),
        "peak after a 1 N s push (cm)": {k: round(100 * push_peak(k, 1.0), 1) for k in KINDS},
        "figure-eight 2 m/s, lag 30 ms and delay 10 ms, RMS (cm)": {
            k: round(100 * tracking_rms(k, ref, LAG_S, DELAY_S), 2) for k in KINDS
        },
        "figure-eight speed at 10 cm RMS, lag 30 ms and delay 10 ms (m/s)": {
            k: round(linear_top_speed(k, LAG_S, DELAY_S), 2) for k in KINDS
        },
    }


def linear_top_speed(kind: str, lag_s: float, delay_s: float) -> float:
    """Ignores the motor and tilt limits."""
    lo, hi = 0.5, 20.0
    for _ in range(30):
        mid = (lo + hi) / 2
        under = tracking_rms(kind, figure8(mid), lag_s, delay_s) < 0.1
        lo, hi = (mid, hi) if under else (lo, mid)
    return lo


# Measurements.


def settles(case: Case) -> bool:
    """A hover from a small offset settles if its error shrinks."""
    run, err = fly(case, HOVER, 12.0)
    n = round(3.0 / DT)
    return not run.failed and float(err[-n:].max()) < float(err[n : 2 * n].max()) + 1e-3


def lag_limit(kind: str, seed: int) -> float:
    lo, hi = 0.0, 0.4
    for _ in range(8):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if settles(Case(kind, seed, lag_s=mid)) else (lo, mid)
    return lo


def delay_limit(kind: str, seed: int, lag_s: float = 0.0) -> float:
    """In whole ticks."""
    lo, hi = 0, 200
    while hi - lo > 1:
        mid = (lo + hi) // 2
        stable = settles(Case(kind, seed, lag_s=lag_s, delay_s=mid * DT))
        lo, hi = (mid, hi) if stable else (lo, mid)
    return lo * DT


def offset(case: Case) -> float:
    """Distance from the hover point at the end of 12 s."""
    return float(fly(case, HOVER, 12.0)[1][-1])


def peak(case: Case) -> float:
    _, err = fly(case, HOVER, 10.0)
    return float(err[round(2.0 / DT) :].max())


def pushed(case: Case) -> tuple[float, float, bool]:
    """Peak distance in m after the push, the seconds from the push until the drone
    stays within 10 cm, and whether it hit the floor. The time is infinite after a
    crash or if the return takes more than 58 s."""
    run, err = fly(case, HOVER, 60.0)
    if run.failed or err[-1] > 0.1:
        return float(err.max()), math.inf, run.failed
    return float(err.max()), float(np.flatnonzero(err > 0.1)[-1] * DT - 2.0), False


def rms(case: Case, speed: float = 2.0) -> float:
    ref = figure8(speed)
    seconds = math.ceil((6.0 + 2 * ref.period_s) / DT) * DT
    run, err = fly(case, ref, seconds)
    if run.failed:
        return math.inf
    return float(np.sqrt(np.mean(err[-round(2 * ref.period_s / DT) :] ** 2)))


def top_speed(case: Case) -> float:
    """Fastest figure-eight in m/s with an RMS error under 10 cm, by bisection."""
    lo, hi = 1.0, 7.0
    for _ in range(8):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if rms(case, mid) < 0.1 else (lo, mid)
    return lo


def large_pushes(pool: ProcessPoolExecutor) -> dict:
    table: dict = {}
    for label, extra in (("clean", {}), ("lag, delay and noise", NOMINAL)):
        table[label] = {}
        for name, settings in PUSHED.items():
            rows = {}
            for push in PUSHES:
                cases = [Case(seed=s, push_ns=push, **settings, **extra) for s in SEEDS]
                peaks, backs, crashed = zip(*pool.map(pushed, cases), strict=True)
                back = median(list(backs))
                rows[f"{push:g} N s"] = {
                    "peak (m)": round(median(list(peaks)), 2),
                    "back within 10 cm (s)": round(back, 2) if math.isfinite(back) else None,
                    "crashed, of 5": sum(crashed),
                }
            table[label][name] = rows
    return table


def median(values: list[float]) -> float:
    return round(float(np.median(values)), 4)


def pushes_only() -> None:
    result = json.loads((OUT / "result.json").read_text())
    with ProcessPoolExecutor(WORKERS) as pool:
        result["large pushes"] = large_pushes(pool)
    (OUT / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["large pushes"], indent=2))


def main() -> None:
    result: dict = {"prediction": predictions()}
    with ProcessPoolExecutor(WORKERS) as pool:
        for name, fn in (("max motor lag (ms)", lag_limit), ("max delay (ms)", delay_limit)):
            got = iter(pool.map(fn, *zip(*[(k, s) for k in KINDS for s in SEEDS], strict=True)))
            result[name] = {k: round(1e3 * median([next(got) for _ in SEEDS]), 1) for k in KINDS}
        jobs = [(k, s, LAG_S) for k in KINDS for s in SEEDS]
        got = iter(pool.map(delay_limit, *zip(*jobs, strict=True)))
        result["max delay with 30 ms lag (ms)"] = {
            k: round(1e3 * median([next(got) for _ in SEEDS]), 1) for k in KINDS
        }

        for name, fn, extra in (
            ("offset in 1 N wind (cm)", offset, {"wind_n": 1.0}),
            ("drop with 0.2 kg unknown payload (cm)", offset, {"payload_kg": 0.2}),
            ("peak after a 1 N s push (cm)", peak, {"push_ns": 1.0}),
        ):
            table = {}
            for kind in KINDS:
                for ki in (0.0, KI):
                    cases = [Case(kind, s, ki=ki, **extra) for s in SEEDS]
                    table[f"{kind}, ki {ki:g}"] = round(100 * median(list(pool.map(fn, cases))), 2)
            result[name] = table

        result["large pushes"] = large_pushes(pool)

        best = {"cascade": {"tilt": 1.2, "tilt_first": True}, "SE(3)": {}}
        table = {}
        for label, extra in (("clean", {}), ("lag, delay and noise", NOMINAL)):
            table[label] = {}
            for kind in KINDS:
                cases = [Case(kind, s, **extra, **best[kind]) for s in SEEDS]
                table[label][kind] = [round(v, 2) for v in pool.map(top_speed, cases)]
        result["figure-eight top speed at 10 cm RMS (m/s), per seed"] = table

        flights = {
            "clean": {},
            "lag 30 ms": {"lag_s": LAG_S},
            "delay 10 ms": {"delay_s": DELAY_S},
            "noise": {"noise": 1.0},
            "all three": NOMINAL,
            "all three and ki": NOMINAL | {"ki": KI},
        }
        result["figure-eight 2 m/s RMS error (cm)"] = {
            label: {
                k: round(100 * median(list(pool.map(rms, [Case(k, s, **kw) for s in SEEDS]))), 2)
                for k in KINDS
            }
            for label, kw in flights.items()
        }
        noises = (0.0, 1.0, 2.0, 4.0, 8.0)
        lags = (0.0, 0.02, 0.04, 0.06, 0.08, 0.1)
        by_noise = {k: list(pool.map(rms, [Case(k, noise=n) for n in noises])) for k in KINDS}
        by_lag = {k: list(pool.map(rms, [Case(k, lag_s=v) for v in lags])) for k in KINDS}
        result["figure-eight 2 m/s RMS error (cm) by motor lag in ms, seed 0"] = {
            k: {f"{1e3 * v:g}": round(100 * e, 2) for v, e in zip(lags, by_lag[k], strict=True)}
            for k in KINDS
        }
        result["figure-eight 2 m/s RMS error (cm) by noise multiple, seed 0"] = {
            k: dict(zip(map(str, noises), [round(100 * v, 2) for v in by_noise[k]], strict=True))
            for k in KINDS
        }
    (OUT / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    plot(lags, by_lag, noises, by_noise)


def plot(lags, by_lag, noises, by_noise) -> None:
    fig = Figure(figsize=(11, 4), layout="constrained")
    left, right = fig.subplots(1, 2)
    ref = figure8()
    fine = np.linspace(0.0, lags[-1], 100)
    for kind, color in COLORS.items():
        model_line = [100 * tracking_rms(kind, ref, float(v), 0.0) for v in fine]
        left.plot(1e3 * fine, model_line, color=color, lw=1.2, label=f"{kind}, linear model")
        left.plot(1e3 * np.array(lags), 100 * np.array(by_lag[kind]), "o", color=color,
                  label=f"{kind}, MuJoCo")
        right.plot(noises, 100 * np.array(by_noise[kind]), "o-", color=color, label=kind)
    left.set(xlabel="motor lag (ms)", ylabel="RMS error (cm)", ylim=(0, None),
             title="Figure-eight at 2 m/s")
    right.set(xlabel="sensor noise (multiple of the assumed level)", ylabel="RMS error (cm)",
              ylim=(0, None), title="Figure-eight at 2 m/s")
    for ax in (left, right):
        ax.legend(fontsize=8)
        ax.grid(alpha=0.25, lw=0.5)
    fig.savefig(OUT / "errors.png", dpi=130)


if __name__ == "__main__":
    ROBOTS["quadrotor"].model()
    if "--predict" in sys.argv:
        print(json.dumps(predictions(), indent=2))
    elif "--pushes" in sys.argv:
        pushes_only()
    else:
        main()
