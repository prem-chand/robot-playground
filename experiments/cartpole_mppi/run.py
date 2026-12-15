"""Cart-pole MPPI on the true MuJoCo dynamics: LQR check, push limit, swing-up, latency.

uv run --extra dev --extra viz python experiments/cartpole_mppi/run.py            # full run
uv run --extra dev --extra viz python experiments/cartpole_mppi/run.py --measure  # timing.json
uv run --extra dev --extra viz python experiments/cartpole_mppi/run.py --probe    # probe.json
uv run --extra dev --extra viz python experiments/cartpole_mppi/run.py --quick    # smoke test
"""

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import control
import mujoco
import numpy as np
from matplotlib.figure import Figure
from scipy.linalg import solve_discrete_are

from robot_pg import lab
from robot_pg.contract import Array
from robot_pg.planning import Mppi, MppiConfig, Oracle

ROOT = Path(__file__).parents[2]
OUT = Path(__file__).parent
LQR_RESULT = ROOT / "experiments" / "cartpole_lqr" / "result.json"
WORK = ROOT / "runs" / "cartpole_mppi"
QUICK_OUT = ROOT / "runs" / "cartpole_mppi_quick"

CONTROL_DT = 0.02
SUBSTEPS = 10
U_MAX = 20.0
Q, R = np.diag([1.0, 10.0, 0.1, 0.1]), np.array([[0.01]])
PUSH_S = 0.1
RAIL, RAIL_SOFT, RAIL_WEIGHT = 3.0, 2.5, 1e4
PUSH_HI = 4.0
PLAN_SEED = 1000
CHECK_SIGMA, CHECK_LAM = 0.3, 0.009
# Each state has |K_c z0| above 2.4 N, so the relative gap does not blow up by cancellation.
CHECK_STATES = np.array(
    [[0.05, 0.03, 0.0, 0.0], [-0.03, 0.03, 0.0, 0.1], [0.02, -0.04, -0.2, 0.15]]
)
INK, MUTED, BLUE, ORANGE, GREEN = "#0b0b0b", "#52514e", "#2a78d6", "#eb6834", "#2c8a5b"
NOW_LABEL = "latency 0 (compute not charged)"

MODEL = lab.load("cartpole")
NOISE = {"qpos": 1e-3, "qvel": 1e-2}


def draw(seed: int) -> tuple[np.ndarray, float, float]:
    """Initial offset, push sign, and push start for one seed."""
    rng = np.random.default_rng(seed)
    q0 = np.array([rng.uniform(-0.05, 0.05), rng.uniform(-0.02, 0.02)])
    return q0, float(rng.choice([-1.0, 1.0])), 1.0 + float(rng.uniform(0.0, 0.2))


def control_period_lqr(model: mujoco.MjModel) -> tuple[Array, Array, Array, Array]:
    """A_c, B_c, P and K_c over one control period, from the 2 ms linearization."""
    a, b = lab.linearize(model)
    a_c = np.linalg.matrix_power(a, SUBSTEPS)
    b_c = sum((np.linalg.matrix_power(a, i) @ b for i in range(SUBSTEPS)), np.zeros_like(b))
    p = solve_discrete_are(a_c, b_c, Q, R)
    return a_c, b_c, p, np.linalg.solve(R + b_c.T @ p @ b_c, b_c.T @ p @ a_c)


A_C, B_C, P, K_C = control_period_lqr(MODEL)


def wrap(theta: Array | float) -> Array | float:
    return theta - 2 * math.pi * np.round(np.asarray(theta) / (2 * math.pi))


def error(z: Array) -> Array:
    """`2 sin(theta / 2)` matches theta to second order at upright, but its period is 4 pi. Wrapping theta first makes the error 2 pi periodic with the right sign."""
    return np.stack([z[..., 0], 2 * np.sin(wrap(z[..., 1]) / 2), z[..., 2], z[..., 3]], axis=-1)


def cost(z: Array, u: Array) -> Array:
    e = error(z)
    stage = ((e[:, :-1] ** 2) @ np.diag(Q)).sum(axis=1)
    end = np.einsum("ki,ij,kj->k", e[:, -1], P, e[:, -1])
    beyond = np.maximum(np.abs(z[..., 0]) - RAIL_SOFT, 0.0)
    return stage + end + R[0, 0] * np.square(u).sum(axis=(1, 2)) + RAIL_WEIGHT * np.square(beyond).sum(axis=1)


@dataclass(frozen=True)
class Config:
    samples: int
    horizon_s: float
    lam: float
    sigma: float
    latency_s: float = 0.0

    @property
    def mppi(self) -> MppiConfig:
        return MppiConfig(self.samples, round(self.horizon_s / CONTROL_DT), self.lam, self.sigma, -U_MAX, U_MAX)


def latency_label(latency_s: float, measured_s: float | None) -> str:
    if latency_s == 0.0:
        return NOW_LABEL
    ms = f"latency {latency_s * 1e3:.0f} ms"
    return f"{ms} (measured)" if latency_s == measured_s else ms


def config_label(cfg: Config, measured_s: float | None) -> str:
    head = f"K={cfg.samples}, horizon {cfg.horizon_s:g} s, sigma {cfg.sigma:g} N, lam {cfg.lam:.3g}"
    return f"{head}, {latency_label(cfg.latency_s, measured_s)}"


def row_label(task: str, cfg: Config, measured_s: float | None) -> str:
    return f"{task}: {config_label(cfg, measured_s)}"


def fail_lqr(obs: lab.Obs) -> str | None:
    if abs(wrap(obs["qpos"][1])) > math.pi / 2:
        return "pole fell"
    return fail_rail(obs)


def fail_rail(obs: lab.Obs) -> str | None:
    return "cart left the rail" if abs(obs["qpos"][0]) > RAIL else None


FAIL = {"lqr": fail_lqr, "rail": fail_rail}


def recovered(run: lab.Run) -> bool:
    return bool(not run.failed and abs(wrap(run.qpos[-1, 1])) < 0.05)


def swung_up(run: lab.Run) -> bool:
    last = round(1.0 / MODEL.opt.timestep)
    th, thd, x = wrap(run.qpos[-last:, 1]), run.qvel[-last:, 1], run.qpos[-last:, 0]
    return bool(not run.failed and (np.abs(th) < 0.1).all() and (np.abs(thd) < 0.5).all() and (np.abs(x) < RAIL).all())


def mppi_run(cfg: Config, seed: int, q0: Array, seconds: float, fail: Callable, pushes=(), nthread: int = 1) -> lab.Run:
    with Oracle(MODEL, SUBSTEPS, nthread) as oracle:
        mppi = Mppi(oracle, cost, cfg.mppi, nu=1, seed=PLAN_SEED + seed)

        def policy(obs: lab.Obs) -> Array:
            return mppi.plan(np.r_[obs["qpos"], obs["qvel"]])

        return lab.rollout(
            MODEL, policy, seconds, seed=seed, qpos0=q0, latency_s=cfg.latency_s,
            control_dt=CONTROL_DT, pushes=pushes, obs_noise=NOISE, fail=fail,
        )


def lqr_run(seed: int, q0: Array, seconds: float, fail: Callable, pushes=()) -> lab.Run:
    def policy(obs: lab.Obs) -> Array:
        z = np.r_[obs["qpos"], obs["qvel"]]
        z[1] = wrap(z[1])
        return -K_C @ z

    return lab.rollout(
        MODEL, policy, seconds, seed=seed, qpos0=q0, control_dt=CONTROL_DT,
        pushes=pushes, obs_noise=NOISE, fail=fail,
    )


def push_run(cfg: Config | None, impulse: float, seed: int, seconds: float, rule: str, nthread: int = 1) -> lab.Run:
    """`cfg` None is the LQR at the control period."""
    q0, sign, at = draw(seed)
    pushes = [lab.Push("pole", at, PUSH_S, (sign * impulse / PUSH_S, 0.0, 0.0))]
    if cfg is None:
        return lqr_run(seed, q0, seconds, FAIL[rule], pushes)
    return mppi_run(cfg, seed, q0, seconds, FAIL[rule], pushes, nthread)


def swing_run(cfg: Config, seed: int, seconds: float, nthread: int = 1) -> lab.Run:
    q0, _, _ = draw(seed)
    return mppi_run(cfg, seed, q0 + np.array([0.0, math.pi]), seconds, fail_rail, nthread=nthread)


@dataclass(frozen=True)
class PushLimit:
    """Bisection on the impulse. Returns the limit and whether no probe ever failed."""

    cfg: Config | None
    rule: str
    seed: int
    seconds: float
    steps: int

    def run(self) -> tuple[float, bool]:
        lo, hi, failed = 0.0, PUSH_HI, False
        for _ in range(self.steps):
            mid = (lo + hi) / 2
            if recovered(push_run(self.cfg, mid, self.seed, self.seconds, self.rule)):
                lo = mid
            else:
                hi, failed = mid, True
        return lo, not failed

    @property
    def weight(self) -> float:
        return work(self.cfg, self.seconds) * self.steps * 0.6


@dataclass(frozen=True)
class SwingUp:
    cfg: Config
    seed: int
    seconds: float

    def run(self) -> bool:
        return swung_up(swing_run(self.cfg, self.seed, self.seconds))

    @property
    def weight(self) -> float:
        return work(self.cfg, self.seconds)


@dataclass(frozen=True)
class LqrGap:
    """Relative gap of the first action to `-K_c z0` after `iters` updates at a frozen state."""

    samples: int
    horizon: int
    state: int
    iters: int
    seed: int

    def run(self) -> float:
        z0 = CHECK_STATES[self.state]
        config = MppiConfig(self.samples, self.horizon, CHECK_LAM, CHECK_SIGMA, -U_MAX, U_MAX, self.iters)
        with Oracle(MODEL, SUBSTEPS) as oracle:
            action = Mppi(oracle, cost, config, nu=1, seed=self.seed).plan(z0)
        want = -K_C @ z0
        return float(abs(action[0] - want[0]) / abs(want[0]))

    @property
    def weight(self) -> float:
        return self.samples * self.horizon * CONTROL_DT * self.iters


@dataclass(frozen=True)
class Probe:
    """Swing-up from the nominal hang and a push below the LQR limit, at one sigma and lam."""

    cfg: Config
    seed: int
    impulse: float
    seconds: float

    def run(self) -> tuple[bool, bool, float]:
        """Swing-up success, push recovery, and the RMS tilt over the last second of the swing-up."""
        hang = mppi_run(self.cfg, self.seed, np.array([0.0, math.pi]), self.seconds, fail_rail)
        _, sign, at = draw(self.seed)
        pushes = [lab.Push("pole", at, PUSH_S, (sign * self.impulse / PUSH_S, 0.0, 0.0))]
        push = mppi_run(self.cfg, self.seed, np.zeros(2), self.seconds, fail_lqr, pushes)
        last = round(1.0 / MODEL.opt.timestep)
        hold = math.pi if hang.failed else float(np.sqrt(np.mean(wrap(hang.qpos[-last:, 1]) ** 2)))
        return swung_up(hang), recovered(push), hold

    @property
    def weight(self) -> float:
        return work(self.cfg, self.seconds) * 2


@dataclass(frozen=True)
class ProbePush:
    """Stage 2 of the probe. A push of the `draw` sign and time at a small impulse. Returns
    whether the pole stayed up under the LQR rule, and whether it also ended upright."""

    cfg: Config
    seed: int
    impulse: float
    seconds: float

    def run(self) -> tuple[bool, bool]:
        run_ = push_run(self.cfg, self.impulse, self.seed, self.seconds, "lqr")
        return not run_.failed, recovered(run_)

    @property
    def weight(self) -> float:
        return work(self.cfg, self.seconds) * 0.6


Job = PushLimit | SwingUp | LqrGap | Probe | ProbePush


def work(cfg: Config | None, seconds: float) -> float:
    """Relative cost of one episode: samples times horizon seconds, for each plan."""
    return 0.01 if cfg is None else cfg.samples * cfg.horizon_s * seconds / CONTROL_DT


def run_job(job: Job) -> Any:
    return job.run()


def job_key(job: Job) -> str:
    return type(job).__name__ + json.dumps(asdict(job), sort_keys=True)


def code_hash() -> str:
    files = [Path(__file__), ROOT / "src/robot_pg/planning/mppi.py", ROOT / "src/robot_pg/planning/oracle.py",
             ROOT / "src/robot_pg/lab.py", ROOT / "src/robot_pg/robots/cartpole/cartpole.xml"]
    return hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()[:12]


def run_all(jobs: Sequence[Job], workers: int, work_dir: Path) -> dict[Job, Any]:
    """Run each job once, biggest first. Finished jobs go to a cache that a rerun reads, and
    a change to this script or the planner starts a new cache."""
    work_dir.mkdir(parents=True, exist_ok=True)
    path = work_dir / f"jobs-{code_hash()}.jsonl"
    done: dict[str, Any] = {}
    if path.exists():
        done = dict(json.loads(line) for line in path.read_text().splitlines())
    todo = sorted({job_key(j): j for j in jobs if job_key(j) not in done}.values(), key=lambda j: -j.weight)
    print(f"{len(jobs)} jobs, {len(done)} cached, {len(todo)} to run on {workers} workers", flush=True)
    start = time.time()
    with ProcessPoolExecutor(workers) as pool, path.open("a") as cache:
        futures = {pool.submit(run_job, j): j for j in todo}
        for n, future in enumerate(as_completed(futures), 1):
            key, value = job_key(futures[future]), future.result()
            done[key] = value
            cache.write(json.dumps([key, value]) + "\n")
            cache.flush()
            print(f"  [{n}/{len(todo)}] {time.time() - start:.0f} s", flush=True)
    return {j: done[job_key(j)] for j in jobs}


@dataclass(frozen=True)
class Profile:
    """Every size in one place, so `--quick` runs the same code as the full run. Each task has its
    own default `Config`, and each sweep moves one factor around the default of its task."""

    name: str
    push: Config
    swing: Config
    k_values: tuple[int, ...]
    push_horizons_s: tuple[float, ...]
    push_lams: tuple[float, ...]
    swing_horizons_s: tuple[float, ...]
    swing_lams: tuple[float, ...]
    push_seeds: tuple[int, ...]
    swing_seeds: tuple[int, ...]
    swing_sweep_seeds: tuple[int, ...]
    seconds: float
    steps: int
    check_ks: tuple[int, ...]
    check_horizons: tuple[int, ...]
    check_iters: int
    probe_sigmas: tuple[float, ...]
    probe_lams: tuple[float, ...]
    probe_seeds: tuple[int, ...]
    probe_impulses: tuple[float, ...]
    work_dir: Path
    out: Path


# The push default is the operator probe (NOTES.md). The swing-up default is the choice of `--probe`.
FULL = Profile(
    "full", Config(256, 0.2, 10.0, 6.0), Config(256, 1.5, 1000.0, 12.0),
    (64, 256, 1024), (0.1, 0.2, 0.5, 1.0), (3.0, 10.0, 30.0), (0.5, 1.0, 1.5, 3.0), (300.0, 1000.0, 3000.0),
    tuple(range(5)), tuple(range(50)), tuple(range(10)), 6.0, 10, (64, 256, 1024, 4096), (10, 75), 60,
    (3.0, 6.0, 12.0), (30.0, 100.0, 300.0, 1000.0), (1000, 1001, 1002), (0.1, 0.3), WORK, OUT,
)
QUICK = Profile(
    "quick", Config(16, 0.1, 10.0, 6.0), Config(16, 0.3, 1000.0, 12.0),
    (8, 16, 32), (0.1, 0.2, 0.3), (3.0, 10.0, 30.0), (0.2, 0.3, 0.4), (300.0, 1000.0, 3000.0),
    (0,), (0, 1), (0,), 2.0, 3, (8, 16, 32, 64), (5,), 5,
    (4.0, 8.0), (1.0,), (1000,), (0.1,), QUICK_OUT, QUICK_OUT,
)


def measured_latency() -> float:
    path = OUT / "timing.json"
    if not path.exists():
        raise SystemExit("timing.json is missing. Run with --measure first.")
    return float(json.loads(path.read_text())["latency_s"])


def sweep_configs(p: Profile, measured_s: float) -> dict[str, dict[str, list[Config]]]:
    """Rows of each task, grouped by the factor that moves. The default row comes first."""
    push, swing = p.push, p.swing
    return {
        "push": {
            "default": [push],
            "samples": [replace(push, samples=k) for k in p.k_values if k != push.samples],
            "horizon": [replace(push, horizon_s=h) for h in p.push_horizons_s if h != push.horizon_s],
            "lam": [replace(push, lam=x) for x in p.push_lams if x != push.lam],
            "latency": [replace(push, latency_s=t) for t in (0.02, 0.06, measured_s)],
        },
        "swing-up": {
            "default": [swing],
            "samples": [replace(swing, samples=k) for k in p.k_values if k != swing.samples],
            "horizon": [replace(swing, horizon_s=h) for h in p.swing_horizons_s if h != swing.horizon_s],
            "lam": [replace(swing, lam=x) for x in p.swing_lams if x != swing.lam],
        },
    }


def rows_of(sweeps: dict[str, dict[str, list[Config]]], task: str) -> list[Config]:
    return [c for group in sweeps[task].values() for c in group]


def swing_seeds(p: Profile, cfg: Config) -> tuple[int, ...]:
    """The default row gets the full set of start states. A sweep row gets the short set."""
    return p.swing_seeds if cfg == p.swing else p.swing_sweep_seeds


def checks() -> dict:
    k_ctl, p_ctl, _ = control.dlqr(A_C, B_C, Q, R)
    riccati = A_C.T @ P @ A_C - P - A_C.T @ P @ B_C @ K_C + Q
    z0, u = np.array([1e-3, 1e-3, 1e-3, 1e-3]), 0.1
    with Oracle(MODEL, SUBSTEPS) as oracle:
        mj = oracle(z0, np.full((1, 1, 1), u))[0, 0]
    lin = A_C @ z0 + B_C[:, 0] * u
    return {
        "K_c": K_C.ravel().tolist(),
        "max |K_c - K_python_control|": float(np.abs(K_C - k_ctl).max()),
        "max |P - P_python_control|": float(np.abs(P - p_ctl).max()),
        "max |Riccati residual|": float(np.abs(riccati).max()),
        "max |MuJoCo 10 steps - (A_c z + B_c u)| / max |A_c z + B_c u|, z = 1e-3, u = 0.1 N": float(
            np.abs(mj - lin).max() / np.abs(lin).max()
        ),
    }


def build_jobs(p: Profile, sweeps: dict[str, dict[str, list[Config]]]) -> list[Job]:
    """A job key holds the whole `Config`, so a row with other settings never reads another row's cache."""
    jobs: list[Job] = []
    for rule in ("lqr", "rail"):
        jobs += [PushLimit(None, rule, s, p.seconds, p.steps) for s in p.push_seeds]
    jobs += [PushLimit(p.push, "rail", s, p.seconds, p.steps) for s in p.push_seeds]
    jobs += [PushLimit(c, "lqr", s, p.seconds, p.steps) for c in rows_of(sweeps, "push") for s in p.push_seeds]
    jobs += [SwingUp(c, s, p.seconds) for c in rows_of(sweeps, "swing-up") for s in swing_seeds(p, c)]
    jobs += [LqrGap(k, h, i, p.check_iters, i) for k in p.check_ks for h in p.check_horizons for i in range(len(CHECK_STATES))]
    return jobs


def lqr_2ms_limits() -> list[float]:
    return json.loads(LQR_RESULT.read_text())["push limit J* (N s), per seed"]


def default_record(c: Config, measured_s: float) -> dict[str, Any]:
    return {
        "samples": c.samples, "horizon_s": c.horizon_s, "lam": c.lam, "sigma": c.sigma,
        "latency": latency_label(c.latency_s, measured_s),
    }


def full_run(p: Profile, workers: int) -> None:
    measured_s = measured_latency()
    sweeps = sweep_configs(p, measured_s)
    result: dict[str, Any] = {"profile": p.name, "checks": checks()}
    print(json.dumps(result["checks"], indent=2))
    out = run_all(build_jobs(p, sweeps), workers, p.work_dir)

    result["defaults"] = {
        "push default": default_record(p.push, measured_s),
        "swing-up default": default_record(p.swing, measured_s),
        "control_dt_s": CONTROL_DT, "seeds, push": list(p.push_seeds),
        "seeds, swing-up, default row": list(p.swing_seeds),
        "seeds, swing-up, sweep rows": list(p.swing_sweep_seeds),
        "episode_s": p.seconds, "bisection steps": p.steps, "bisection bracket (N s)": [0.0, PUSH_HI],
    }
    probe_file = p.out / "probe.json"
    result["probe"] = json.loads(probe_file.read_text()) if probe_file.exists() else None
    result["timing"] = json.loads((OUT / "timing.json").read_text())

    gap = {
        f"horizon {h} steps": {
            f"K={k}": [out[LqrGap(k, h, i, p.check_iters, i)] for i in range(len(CHECK_STATES))]
            for k in p.check_ks
        }
        for h in p.check_horizons
    }
    result[f"LQR check, relative gap of the first action to -K_c z0, {NOW_LABEL}, sigma {CHECK_SIGMA}, lam {CHECK_LAM}, {p.check_iters} updates, 3 states"] = gap

    lqr2 = lqr_2ms_limits()
    result["LQR at 2 ms, push limit, LQR rule (N s), per seed, quoted from cartpole_lqr/result.json"] = lqr2
    for rule, name in (("lqr", "LQR rule"), ("rail", "rail only")):
        limits = [out[PushLimit(None, rule, s, p.seconds, p.steps)][0] for s in p.push_seeds]
        result[f"LQR at 20 ms, push limit, {name} (N s), per seed"] = limits

    push_table: dict[str, dict] = {}
    for c in rows_of(sweeps, "push"):
        lat = latency_label(c.latency_s, measured_s)
        pushes = [out[PushLimit(c, "lqr", s, p.seconds, p.steps)] for s in p.push_seeds]
        row: dict[str, Any] = {
            f"push limit, LQR rule, {lat} (N s), per seed": [x for x, _ in pushes],
            f"push limit, LQR rule, {lat} (N s), median": float(np.median([x for x, _ in pushes])),
            f"push limit, LQR rule, {lat}, bisection hit the bracket top (no failure), per seed": [s for _, s in pushes],
        }
        if c == p.push:
            rail = [out[PushLimit(c, "rail", s, p.seconds, p.steps)] for s in p.push_seeds]
            row[f"push limit, rail only, {lat} (N s), per seed"] = [x for x, _ in rail]
            row[f"push limit, rail only, {lat} (N s), median"] = float(np.median([x for x, _ in rail]))
            row[f"push limit, rail only, {lat}, bisection hit the bracket top (no failure), per seed"] = [s for _, s in rail]
        push_table[row_label("push", c, measured_s)] = row
    result["MPPI push rows"] = push_table

    swing_table: dict[str, dict] = {}
    for c in rows_of(sweeps, "swing-up"):
        lat = latency_label(c.latency_s, measured_s)
        wins = [out[SwingUp(c, s, p.seconds)] for s in swing_seeds(p, c)]
        swing_table[row_label("swing-up", c, measured_s)] = {
            f"swing-up successes, {lat}, of {len(wins)} start states": int(sum(wins)),
        }
    result["MPPI swing-up rows"] = swing_table
    result["sweep membership"] = {
        task: {k: [row_label(task, c, measured_s) for c in v] for k, v in groups.items()} for task, groups in sweeps.items()
    }

    p.out.mkdir(parents=True, exist_ok=True)
    (p.out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    plot(p, result, sweeps, measured_s, lqr2)
    videos(p, result, measured_s)


def plot(p: Profile, result: dict, sweeps: dict[str, dict[str, list[Config]]], measured_s: float, lqr2: list[float]) -> None:
    fig = Figure(figsize=(26, 8), layout="constrained")
    ax1, ax2, ax3 = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1, 1.8, 1.8]})

    gap = next(v for k, v in result.items() if k.startswith("LQR check"))
    for (h, rows), color in zip(gap.items(), (BLUE, ORANGE), strict=False):
        ks = [int(k[2:]) for k in rows]
        ax1.plot(ks, [np.median(v) for v in rows.values()], "o-", color=color, label=f"MPPI on the oracle, {h}, {NOW_LABEL}")
        ax1.plot(np.repeat(ks, 3), np.ravel(list(rows.values())), ".", color=color, alpha=0.4)
    ks = np.array([int(k[2:]) for k in next(iter(gap.values()))])
    first = np.median(next(iter(gap.values()))[f"K={ks[0]}"])
    ax1.plot(ks, first * np.sqrt(ks[0] / ks), ":", color=MUTED, label="1/sqrt(K) from the first point")
    ax1.axhline(0.02, color=GREEN, ls="--", lw=1, label="prediction: below 2% at K = 4096")
    ax1.set(xscale="log", yscale="log", xlabel="samples K", ylabel="|u - (-K_c z0)| / |K_c z0|", title="LQR check")
    ax1.set_xticks(ks, [str(k) for k in ks])
    ax1.minorticks_off()
    ax1.legend(fontsize=7, loc="lower left")

    push_rows = rows_of(sweeps, "push")
    labels = [row_label("push", c, measured_s) for c in push_rows]
    table = result["MPPI push rows"]
    y = np.arange(len(push_rows))[::-1]
    for yy, c, label in zip(y, push_rows, labels, strict=True):
        lat = latency_label(c.latency_s, measured_s)
        d = table[label][f"push limit, LQR rule, {lat} (N s), per seed"]
        ax2.plot(d, [yy] * len(d), ".", color=BLUE, alpha=0.5)
        ax2.plot([table[label][f"push limit, LQR rule, {lat} (N s), median"]], [yy], "|", color=BLUE, ms=12, mew=2)
    ax2.axvline(float(np.median(lqr2)), color=MUTED, ls="--", lw=1, label=f"LQR 2 ms, LQR rule: {np.median(lqr2):.3f} N s")
    lqr20 = result["LQR at 20 ms, push limit, LQR rule (N s), per seed"]
    ax2.axvline(float(np.median(lqr20)), color=ORANGE, ls="-.", lw=1, label=f"LQR 20 ms, LQR rule: {np.median(lqr20):.3f} N s")
    ax2.set(yticks=y, yticklabels=labels, xlabel="push limit, LQR rule (N s, bar = median of seeds)", title="MPPI push limit")
    ax2.tick_params(axis="y", labelsize=6)
    ax2.legend(fontsize=7, loc="lower right")

    swing_rows = rows_of(sweeps, "swing-up")
    y = np.arange(len(swing_rows))[::-1]
    labels, rates = [], []
    for c in swing_rows:
        lat = latency_label(c.latency_s, measured_s)
        n = len(swing_seeds(p, c))
        label = row_label("swing-up", c, measured_s)
        wins = result["MPPI swing-up rows"][label][f"swing-up successes, {lat}, of {n} start states"]
        labels.append(f"{label} ({n} start states)")
        rates.append(wins / n)
    ax3.barh(y, rates, color=BLUE)
    for yy, c, r in zip(y, swing_rows, rates, strict=True):
        n = len(swing_seeds(p, c))
        ax3.text(r, yy, f" {round(r * n)} of {n}", va="center", fontsize=7)
    ax3.set(yticks=y, yticklabels=labels, xlim=(0, 1.15), xlabel="swing-up success rate", title="MPPI swing-up")
    ax3.tick_params(axis="y", labelsize=6)
    for ax in (ax1, ax2, ax3):
        ax.grid(alpha=0.25, lw=0.5)
    fig.savefig(p.out / "limits.png", dpi=130)
    print(f"plot {p.out / 'limits.png'}")


def videos(p: Profile, result: dict, measured_s: float) -> None:
    n = os.cpu_count() or 1
    lab.video(MODEL, swing_run(p.swing, 0, p.seconds, nthread=n), p.out / "swing_up.mp4")
    row = result["MPPI push rows"][row_label("push", p.push, measured_s)]
    limit = row[f"push limit, LQR rule, {NOW_LABEL} (N s), per seed"][0]
    lab.video(MODEL, push_run(p.push, 0.95 * limit, 0, p.seconds, "lqr", nthread=n), p.out / "push_at_limit.mp4")


def cpu_usage() -> str:
    """The last `CPU usage` line of macOS `top`. On this laptop the load average read 7 to 8
    while `top` showed about 80% idle, so the two disagree. Both go in timing.json."""
    try:
        text = subprocess.run(["top", "-l", "2", "-n", "0", "-s", "2"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"
    return next((x for x in reversed(text.splitlines()) if x.startswith("CPU usage")), "unavailable")


def measure_one(cfg: Config, runs: int, warm: int, threads: tuple[int, ...]) -> dict[str, dict[str, dict]]:
    """Time `plan` and the rollout alone for one config, 1 thread against all threads, interleaved."""
    z0 = np.array([0.0, math.pi, 0.0, 0.0])
    ms: dict[int, dict[str, list[float]]] = {t: {"plan": [], "rollout": []} for t in threads}
    with Oracle(MODEL, SUBSTEPS, threads[0]) as one, Oracle(MODEL, SUBSTEPS, threads[1]) as many:
        oracles = dict(zip(threads, (one, many), strict=True))
        planners = {t: Mppi(o, cost, cfg.mppi, nu=1, seed=PLAN_SEED) for t, o in oracles.items()}
        u = np.random.default_rng(0).uniform(-U_MAX, U_MAX, (cfg.samples, cfg.mppi.horizon, 1))
        for i in range(warm + runs):
            for t in threads:
                t0 = time.perf_counter()
                action = planners[t].plan(z0)
                t1 = time.perf_counter()
                z = oracles[t](z0, u)
                t2 = time.perf_counter()
                assert action.shape == (1,) and np.isfinite(action).all() and np.isfinite(z).all()
                if i >= warm:
                    ms[t]["plan"].append((t1 - t0) * 1e3)
                    ms[t]["rollout"].append((t2 - t1) * 1e3)
    return {
        f"{t} threads": {
            what: {"median": statistics.median(v), "min": min(v), "max": max(v), "runs": v}
            for what, v in ms[t].items()
        }
        for t in threads
    }


def measure(runs: int = 9, warm: int = 2) -> None:
    """Time one plan at each default. The latency constant is the 12-thread plan time at the push default."""
    load_before, usage_before = os.getloadavg(), cpu_usage()
    threads = (1, os.cpu_count() or 1)
    configs = {"push default": FULL.push, "swing-up default": FULL.swing}
    summary = {
        name: {
            "what": f"one Mppi.plan, K={c.samples}, horizon {c.horizon_s:g} s (H={c.mppi.horizon}), 1 update, in ms",
            "ms": measure_one(c, runs, warm, threads),
        }
        for name, c in configs.items()
    }
    fast = summary["push default"]["ms"][f"{threads[1]} threads"]["plan"]["median"]
    load_after, usage_after = os.getloadavg(), cpu_usage()
    result = {
        "latency_s": fast / 1e3,
        "latency basis": f"median plan time at the push default on {threads[1]} threads. The sweep rounds it to 2 ms ticks.",
        "cpu_count": os.cpu_count(),
        "CPU usage before the runs (top)": usage_before,
        "CPU usage after the runs (top)": usage_after,
        "load average before (1, 5, 15 min)": load_before,
        "load average after (1, 5, 15 min)": load_after,
        "runs for each thread count": runs,
        "configs": summary,
    }
    (OUT / "timing.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def probe(p: Profile, workers: int) -> None:
    """Pick sigma and lam. Stage 1: swing-ups from the nominal hang, and pushes of 0.8 N s. Stage 2:
    pushes of the small impulses. Stage 1 gave no push recovery at any pair, so stage 2 added the small
    pushes. The score is the swing-up successes plus the pushes that left the pole up."""
    hard = 0.8
    grid = [Config(p.swing.samples, p.swing.horizon_s, lam, s) for s in p.probe_sigmas for lam in p.probe_lams]
    jobs: list[Job] = [Probe(c, seed, hard, p.seconds) for c in grid for seed in p.probe_seeds]
    jobs += [ProbePush(c, seed, i, p.seconds) for c in grid for seed in p.probe_seeds for i in p.probe_impulses]
    out = run_all(jobs, workers, p.work_dir)
    swing_key = f"swing-up successes, {NOW_LABEL}"
    rms_key = f"mean RMS tilt, last second of the swing-up, {NOW_LABEL} (rad)"
    score_key = f"probe score, swing-up successes plus pushes survived, {NOW_LABEL}"
    rows = []
    for c in grid:
        stage1 = [out[Probe(c, seed, hard, p.seconds)] for seed in p.probe_seeds]
        stage2 = [out[ProbePush(c, seed, i, p.seconds)] for seed in p.probe_seeds for i in p.probe_impulses]
        swing = sum(g[0] for g in stage1)
        up = sum(g[0] for g in stage2)
        rows.append({
            "sigma": c.sigma, "lam": c.lam,
            swing_key: swing,
            f"push recoveries at {hard} N s, LQR rule, {NOW_LABEL}": sum(g[1] for g in stage1),
            f"pushes survived at {list(p.probe_impulses)} N s, LQR rule, {NOW_LABEL}": up,
            f"pushes recovered at {list(p.probe_impulses)} N s, LQR rule, {NOW_LABEL}": sum(g[1] for g in stage2),
            score_key: swing + up,
            rms_key: float(np.mean([g[2] for g in stage1])),
        })
    best = max(rows, key=lambda r: (r[score_key], -r[rms_key]))
    result = {
        "what": f"{NOW_LABEL}. K={p.swing.samples}, horizon {p.swing.horizon_s} s, seeds {list(p.probe_seeds)}. Stage 1: swing-ups from "
        f"the nominal hang, and pushes of {hard} N s. Stage 2: pushes of {list(p.probe_impulses)} N s. Both with the LQR rule. "
        "Score is the swing-up successes plus the pushes survived. A tie goes to the lower RMS tilt.",
        "rows": rows,
        "chosen": {"sigma": best["sigma"], "lam": best["lam"]},
    }
    path = p.out / "probe.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny sizes, output in runs/")
    ap.add_argument("--measure", action="store_true", help="time one plan and write timing.json")
    ap.add_argument("--probe", action="store_true", help="pick sigma and lam and write probe.json")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()
    profile = QUICK if args.quick else FULL
    if args.measure:
        measure()
    elif args.probe:
        probe(profile, args.workers)
    else:
        full_run(profile, args.workers)


if __name__ == "__main__":
    main()
