"""Unitree G1 standing: push limits of a pose hold and a capture-point balance.

uv run --extra dev --extra viz python experiments/g1_stand/run.py
"""

import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
from matplotlib.figure import Figure

from robot_pg import lab

OUT = Path(__file__).parent
SEEDS = range(5)
WORKERS = 6
PUSH_S = 0.1
SECONDS = 4.0
NOISE = {"qpos": 1e-3, "qvel": 1e-2}
DIRECTIONS = {"forward": (1.0, 0.0), "backward": (-1.0, 0.0), "sideways": (0.0, 1.0)}
# Offset in rad on the hold target per m of capture-point error (x, y).
GAINS = {
    "left_ankle_pitch_joint": (2.0, 0.0),
    "right_ankle_pitch_joint": (2.0, 0.0),
    "left_hip_roll_joint": (0.0, 1.0),
    "right_hip_roll_joint": (0.0, 1.0),
}
PREDICTED = {
    "author: hold": {"backward": (10.0, 20.0)},
    "Claude: hold": {"backward": (5.0, 6.5), "forward": (11.0, 14.0), "sideways": (14.0, 18.0)},
}
INK, MUTED, BLUE, ORANGE, GREEN = "#0b0b0b", "#52514e", "#2a78d6", "#eb6834", "#2f9e44"

MODEL = lab.load("g1")
HOME = lab.home(MODEL)
CTRL = MODEL.key_ctrl[0].copy()
MASS = float(MODEL.body_subtreemass[1])
COM0 = HOME.subtree_com[1].copy()
OMEGA = math.sqrt(-MODEL.opt.gravity[2] / COM0[2])
ACT = [MODEL.actuator(i).name for i in range(MODEL.nu)]
ROWS = [(ACT.index(name), kx, ky) for name, (kx, ky) in GAINS.items()]

FOOT_GEOMS = [
    g for g in range(MODEL.ngeom)
    if MODEL.body(MODEL.geom_bodyid[g]).name.endswith("ankle_roll_link")
    and MODEL.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE
]

_scratch = mujoco.MjData(MODEL)
_jac = np.zeros((3, MODEL.nv))


def capture_error(qpos: np.ndarray, qvel: np.ndarray) -> np.ndarray:
    """Capture point c + v / omega minus the home center of mass, in the world xy."""
    _scratch.qpos[:] = qpos
    mujoco.mj_kinematics(MODEL, _scratch)
    mujoco.mj_comPos(MODEL, _scratch)
    mujoco.mj_jacSubtreeCom(MODEL, _scratch, _jac, 1)
    return _scratch.subtree_com[1, :2] + (_jac @ qvel)[:2] / OMEGA - COM0[:2]


def hold(obs: lab.Obs) -> np.ndarray:
    return CTRL


def balance(obs: lab.Obs) -> np.ndarray:
    e = capture_error(obs["qpos"], obs["qvel"])
    u = CTRL.copy()
    for i, kx, ky in ROWS:
        u[i] += kx * e[0] + ky * e[1]
    return u


CONTROLLERS = {"hold": hold, "balance": balance}


def tilt(qpos: np.ndarray) -> float:
    """Angle in rad between the pelvis z axis and the world z axis."""
    x, y = qpos[4:6]
    return math.acos(min(1.0, max(-1.0, 1.0 - 2.0 * (x * x + y * y))))


def fail(obs: lab.Obs) -> str | None:
    if obs["qpos"][2] < 0.6:
        return "pelvis below 0.6 m"
    if tilt(obs["qpos"]) > 0.6:
        return "pelvis tilt over 0.6 rad"
    return None


def draw(seed: int) -> tuple[np.ndarray, float, float]:
    """Start qpos, sideways push sign, and push start for one seed."""
    rng = np.random.default_rng(seed)
    q0 = MODEL.key_qpos[0].copy()
    q0[7:] += rng.uniform(-0.01, 0.01, MODEL.nq - 7)
    return q0, float(rng.choice([-1.0, 1.0])), 1.0 + float(rng.uniform(0.0, 0.2))


def push_of(direction: str, impulse: float, seed: int) -> lab.Push:
    _, side, at = draw(seed)
    fx, fy = DIRECTIONS[direction]
    if direction == "sideways":
        fy *= side
    f = impulse / PUSH_S
    return lab.Push("pelvis", at, PUSH_S, (fx * f, fy * f, 0.0))


def push_run(controller: str, direction: str, impulse: float, seed: int) -> lab.Run:
    q0, _, _ = draw(seed)
    return lab.rollout(
        MODEL, CONTROLLERS[controller], SECONDS, seed=seed, qpos0=q0, obs_noise=NOISE,
        fail=fail, pushes=[push_of(direction, impulse, seed)],
    )


def stood(run: lab.Run) -> bool:
    return not run.failed and run.qpos[-1, 2] > 0.75 and tilt(run.qpos[-1]) < 0.1


def stands(impulse: float, seed: int, controller: str, direction: str) -> float:
    return float(stood(push_run(controller, direction, impulse, seed)))


def limit(controller: str, direction: str, seed: int, steps: int = 14) -> float:
    """Largest impulse in N s that the robot stands after, by bisection on 0 to 40."""
    lo, hi = 0.0, 40.0
    for _ in range(steps):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if stands(mid, seed, controller, direction) else (lo, mid)
    return lo


def support() -> dict[str, float]:
    """Distance in m from the home center of mass to the edge of the support
    polygon in each push direction. The polygon spans the 8 foot contact spheres."""
    pts = HOME.geom_xpos[FOOT_GEOMS, :2]
    return {
        "forward": float(pts[:, 0].max() - COM0[0]),
        "backward": float(COM0[0] - pts[:, 0].min()),
        "sideways": float(pts[:, 1].max() - COM0[1]),
    }


def capture_bound(d: float) -> float:
    """Largest impulse in N s that a linear inverted pendulum can absorb with the
    center of pressure held at the edge, d m from the center of mass, from the
    start of a push of PUSH_S. The limit is J = m omega d * wT / (1 - exp(-wT))."""
    wt = OMEGA * PUSH_S
    return MASS * OMEGA * d * wt / (1.0 - math.exp(-wt))


def ground_check(controller: str, direction: str, impulse: float, seed: int) -> dict:
    """Replay a run and read the contact forces at each tick.

    The window starts at the push and ends at the fall, or at the end of the
    run. In it: the peak ratio of the center of pressure to the support edge
    along the push, both from the home center of mass at the same tick, the foot
    slip of the foot-sphere centers since the push started, and the peak ankle
    effort. Before the push: the spread (std) of the center of pressure along
    the push, from 0.2 s to the push start.
    """
    run = push_run(controller, direction, impulse, seed)
    push = push_of(direction, impulse, seed)
    axis = np.array(push.force[:2]) / np.linalg.norm(push.force[:2])
    d = mujoco.MjData(MODEL)
    pelvis = MODEL.body("pelvis").id
    ankles = [ACT.index(f"{s}_ankle_{j}_joint") for s in ("left", "right") for j in ("pitch", "roll")]
    force = np.zeros(6)
    rest, ratio, foot_xy, effort = [], [], [], 0.0
    for k in range(len(run.t)):
        t = run.t[k]
        if t < 0.2:
            continue
        d.qpos[:], d.qvel[:], d.ctrl[:] = run.qpos[k], run.qvel[k], run.ctrl[k]
        d.xfrc_applied[:] = 0.0
        if push.at_s <= t < push.at_s + push.duration_s:
            d.xfrc_applied[pelvis, :3] = push.force
        mujoco.mj_forward(MODEL, d)
        fz, moment = 0.0, np.zeros(2)
        for c in range(d.ncon):
            mujoco.mj_contactForce(MODEL, d, c, force)
            fz += force[0]
            moment += force[0] * d.contact[c].pos[:2]
        cop = float((moment / fz - COM0[:2]) @ axis) if fz > 1.0 else math.nan
        if t < push.at_s:
            rest.append(cop)
            continue
        edge = float(((d.geom_xpos[FOOT_GEOMS, :2] - COM0[:2]) @ axis).max())
        ratio.append(cop / edge)
        foot_xy.append(d.geom_xpos[FOOT_GEOMS, :2].reshape(2, 4, 2).mean(axis=1))
        effort = max(effort, float(np.abs(d.actuator_force[ankles]).max()))
    return {
        "center of pressure spread before the push (mm)": 1e3 * float(np.nanstd(rest)),
        "peak center of pressure / support edge in the push window": float(np.nanmax(ratio)),
        "foot slip since the push started (mm)": 1e3 * float(np.abs(np.array(foot_xy) - foot_xy[0]).max()),
        "peak ankle effort in the push window (N m)": effort,
        "stood": stood(run),
        "fell at (s)": run.failed_at,
    }


def main() -> None:
    d = support()
    bounds = {k: capture_bound(v) for k, v in d.items()}
    result: dict = {
        "mass (kg)": MASS, "center of mass height (m)": float(COM0[2]), "omega (1/s)": OMEGA,
        "edge distance (m)": d, "capture bound (N s)": bounds,
        "gains (rad per m of capture error, x and y)": GAINS,
    }
    jobs = [(c, k, s) for c in CONTROLLERS for k in DIRECTIONS for s in SEEDS]
    with ProcessPoolExecutor(WORKERS) as pool:
        limits = list(pool.map(limit, *zip(*jobs, strict=True)))
    j_star = {c: {k: [] for k in DIRECTIONS} for c in CONTROLLERS}
    for (c, k, _), j in zip(jobs, limits, strict=True):
        j_star[c][k].append(round(j, 3))
    result["push limit J* (N s), per seed"] = j_star
    result["median J* / capture bound"] = {
        c: {k: round(float(np.median(v)) / bounds[k], 3) for k, v in by.items()}
        for c, by in j_star.items()
    }
    result["ground check, seed 0"] = {
        f"{c} {k} at {f:g} J*": ground_check(c, k, f * j_star[c][k][0], 0)
        for c in CONTROLLERS for k in DIRECTIONS for f in (0.98, 1.05)
    }
    impulses = np.round(np.arange(0.0, 30.01, 1.0), 2)
    grid = {
        (c, k): lab.sweep(stands, SEEDS, WORKERS, impulse=impulses.tolist(), controller=[c], direction=[k])[:, 0, 0]
        for c in CONTROLLERS for k in DIRECTIONS
    }
    (OUT / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    plot(impulses, grid, j_star, bounds)
    for c in CONTROLLERS:
        j = float(np.median(j_star[c]["backward"]))
        lab.video(MODEL, push_run(c, "backward", 0.95 * j, 0), OUT / f"{c}_backward_stands.mp4")
        lab.video(MODEL, push_run(c, "backward", 1.10 * j, 0), OUT / f"{c}_backward_falls.mp4")
    j = float(np.median(j_star["balance"]["forward"]))
    lab.video(MODEL, push_run("hold", "forward", 0.95 * j, 0), OUT / "hold_forward_at_balance_limit.mp4")
    lab.video(MODEL, push_run("balance", "forward", 0.95 * j, 0), OUT / "balance_forward_at_balance_limit.mp4")


def plot(impulses, grid, j_star, bounds) -> None:
    fig = Figure(figsize=(13, 3.8), layout="constrained")
    for ax, k in zip(fig.subplots(1, 3), DIRECTIONS, strict=True):
        for c, color in (("hold", BLUE), ("balance", GREEN)):
            lab.band(ax, impulses, grid[c, k], f"{c}: fraction standing", color)
            ax.axvline(float(np.median(j_star[c][k])), color=color, lw=1, ls="-.",
                       label=f"{c} J* {np.median(j_star[c][k]):.2f} N s")
        ax.axvline(bounds[k], color=ORANGE, lw=1.6, label=f"capture bound {bounds[k]:.2f} N s")
        for who, style in (("author: hold", "--"), ("Claude: hold", ":")):
            if k in PREDICTED[who]:
                lo, hi = PREDICTED[who][k]
                ax.axvspan(lo, hi, color=MUTED, alpha=0.12 if style == "--" else 0.06)
                ax.axvline(lo, color=MUTED, ls=style, lw=1, label=f"{who}: {lo:g} to {hi:g}")
        ax.set(xlabel=f"{k} push on the pelvis (N s, over {PUSH_S} s)", ylabel="stands after the push",
               title=f"{k.capitalize()} push", ylim=(-0.05, 1.05))
        ax.legend(fontsize=7, loc="lower left")
        ax.grid(alpha=0.25, lw=0.5)
    fig.savefig(OUT / "limits.png", dpi=130)
    print(f"plot {OUT / 'limits.png'}")


if __name__ == "__main__":
    main()
