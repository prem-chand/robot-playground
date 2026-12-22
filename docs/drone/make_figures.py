"""Make every figure, video and result table of the drone docs from the simulator.

    uv run --extra viz python docs/drone/make_figures.py          # all
    uv run --extra viz python docs/drone/make_figures.py dynamics  # one group

Groups: diagrams, dynamics, control, tracking, videos. The videos need OpenGL.
The tracking group reads the results that the scripts in `experiments/` saved.
"""

import json
import math
import sys
from pathlib import Path

import matplotlib
import mujoco
import numpy as np
from scipy.signal import StateSpace, lsim

from robot_pg import lab
from robot_pg.controllers import drive
from robot_pg.controllers.quadrotor import GRAVITY, QuadrotorCascade, body_inertia
from robot_pg.robots import ROBOTS, Episode
from robot_pg.scenarios import SCENARIOS, Scenario, Waypoints

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).parent
FIGURES = HERE / "figures"
VIDEOS = HERE / "video"
POSTERS = HERE / "_static" / "posters"
TABLES = HERE / "_generated"
EXPERIMENTS = HERE.parents[1] / "experiments"

BLUE, ORANGE, GREEN, GRAY, INK = "#2a6fdb", "#d9660a", "#1d8a5b", "#8a8f98", "#1f2328"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "legend.frameon": False,
        "figure.dpi": 160,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
    }
)

ROBOT_SCENARIO = {"quadrotor": "quadrotor.waypoints", "x2": "x2.waypoints"}


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)


def table(name: str, header: list[str], rows: list[list[str]]) -> None:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    (TABLES / f"{name}.md").write_text("\n".join(lines) + "\n")


def cascade_for(name: str, model: mujoco.MjModel) -> QuadrotorCascade:
    """The block as `tests/test_quadrotor.py` builds it for each robot."""
    body = model.body("x2")
    motors = []
    for i in range(model.nu):
        x, y, _ = model.site_pos[model.actuator_trnid[i, 0]]
        motors.append((float(x), float(y), float(model.actuator_gear[i, 5])))
    return QuadrotorCascade(
        float(body.subtreemass[0]),
        body_inertia(model, "x2"),
        motors,
        float(model.actuator_ctrlrange[0, 1]),
        rate_hz=1 / model.opt.timestep,
    )


def fly(name: str, seed: int = 0, **scenario_over: object):
    robot = ROBOTS[name]
    scenario = SCENARIOS[ROBOT_SCENARIO[name]]
    if scenario_over:
        scenario = Scenario.from_dict({**scenario.to_dict(), **scenario_over})
    episode: Episode = robot.episode(scenario, seed)
    model = episode.model()
    block = cascade_for(name, robot.model())
    traj = drive(
        model, episode, {"fly": block}, ("thrust",), scenario.duration, seed=seed
    )
    return model, episode, traj


# --- diagrams ---------------------------------------------------------------


def frames_figure() -> None:
    model = ROBOTS["quadrotor"].model()
    fig, ax = plt.subplots(figsize=(5.4, 5.4))
    ax.set_aspect("equal")
    ax.axis("off")
    for i in range(4):
        x, y, _ = model.site_pos[model.actuator_trnid[i, 0]]
        c = model.actuator_gear[i, 5]
        # Seen from above, body x points up the page and body y to the left.
        px, py = -y, x
        color = ORANGE if c < 0 else BLUE
        ax.plot([0, px], [0, py], color=GRAY, lw=5, solid_capstyle="round", zorder=1)
        ax.add_patch(Circle((px, py), 0.065, fc="white", ec=color, lw=2, zorder=2))
        # A positive reaction torque (c > 0) means the rotor turns clockwise.
        a, b = (140, 40) if c > 0 else (40, 140)
        ends = [
            (
                px + 0.045 * math.cos(math.radians(t)),
                py + 0.045 * math.sin(math.radians(t)),
            )
            for t in (a, b)
        ]
        ax.add_patch(
            FancyArrowPatch(
                ends[0],
                ends[1],
                connectionstyle=f"arc3,rad={-0.6 if c > 0 else 0.6}",
                arrowstyle="-|>",
                mutation_scale=11,
                color=color,
                zorder=3,
            )
        )
        spin = "clockwise" if c > 0 else "counterclockwise"
        ax.text(
            px * 1.15,
            py + (0.082 if py > 0 else -0.082),
            f"m{i}: ({x:+.1f}, {y:+.1f}) m\n{spin}, c = {c:+.3f} m",
            ha="center",
            va="bottom" if py > 0 else "top",
            fontsize=8.5,
            color=color,
        )
    ax.add_patch(Circle((0, 0), 0.025, fc=INK, zorder=4))
    for (dx, dy), label in (
        ((0, 0.2), "body x (forward)"),
        ((-0.2, 0), "body y (left)"),
    ):
        ax.add_patch(
            FancyArrowPatch(
                (0, 0),
                (dx, dy),
                arrowstyle="-|>",
                mutation_scale=13,
                color=INK,
                zorder=5,
            )
        )
        ax.text(dx * 1.12, dy * 1.12 + 0.012, label, ha="center", fontsize=9)
    ax.text(
        0.2, 0, "body z points\nout of the page", ha="center", va="center", fontsize=8.5
    )
    ax.set_xlim(-0.26, 0.26)
    ax.set_ylim(-0.25, 0.27)
    save(fig, "frames")


def cascade_figure() -> None:
    fig, ax = plt.subplots(figsize=(10, 3.0))
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3)
    boxes = [
        (1.0, "1. Position\n$v^*$, then $a$"),
        (3.4, "2. Tilt\n$T$, $R_d$"),
        (5.8, "3. Attitude\n$\\tau$"),
        (8.2, "4. Mixer\n$f_0 \\dots f_3$"),
    ]
    for x, text in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, 1.2), 1.4, 0.9, boxstyle="round,pad=0.05", fc="#eef3fc", ec=BLUE
            )
        )
        ax.text(x + 0.7, 1.65, text, ha="center", va="center")

    def arrow(p, q, label="", above=True):
        ax.add_patch(
            FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, color=INK)
        )
        ax.text(
            (p[0] + q[0]) / 2,
            p[1] + (0.12 if above else -0.12),
            label,
            ha="center",
            va="bottom" if above else "top",
            fontsize=9,
        )

    arrow((0.05, 1.65), (0.95, 1.65), "$p_{ref}$")
    arrow((2.45, 1.65), (3.35, 1.65), "$a$")
    arrow((4.85, 1.65), (5.75, 1.65), "$R_d$")
    arrow((7.25, 1.65), (8.15, 1.65), "$\\tau$")
    arrow((9.65, 1.65), (10.0, 1.65))
    ax.plot([4.1, 4.1, 8.9], [2.15, 2.55, 2.55], color=INK, lw=1)
    arrow((8.9, 2.55), (8.9, 2.15))
    ax.text(6.5, 2.62, "total thrust $T$", ha="center", va="bottom", fontsize=9)
    for x, text in ((1.7, "$p,\\ v$"), (4.1, "$R$"), (6.5, "$R,\\ \\omega$")):
        arrow((x, 0.55), (x, 1.12))
        ax.text(x, 0.35, text, ha="center", va="center")
    ax.text(5.0, 0.02, "state read from the simulator", ha="center", color=GRAY)
    save(fig, "cascade")


# --- dynamics checks --------------------------------------------------------


def simulate(model: mujoco.MjModel, ctrl: np.ndarray, seconds: float, z0: float = 10.0):
    d = mujoco.MjData(model)
    d.qpos[:] = (0, 0, z0, 1, 0, 0, 0)
    d.ctrl[:] = ctrl
    n = round(seconds / model.opt.timestep)
    qpos = np.empty((n + 1, 7))
    qpos[0] = d.qpos
    for k in range(n):
        mujoco.mj_step(model, d)
        qpos[k + 1] = d.qpos
    return np.arange(n + 1) * model.opt.timestep, qpos


def models_table() -> None:
    rows: dict[str, list[str]] = {}
    for name in ROBOT_SCENARIO:
        model = ROBOTS[name].model()
        body = model.body("x2")
        inertia = body_inertia(model, "x2")
        sites = [model.site_pos[model.actuator_trnid[i, 0]] for i in range(model.nu)]
        mass = float(body.subtreemass[0])
        top = float(model.actuator_ctrlrange[0, 1])
        for label, value in (
            ("Mass $m$ (kg)", f"{mass:g}"),
            ("Inertia $J_x, J_y, J_z$ (kg m²)", ", ".join(f"{j:.4f}" for j in inertia)),
            (
                "Rotor offset $\\lvert x_i \\rvert, \\lvert y_i \\rvert$ (m)",
                f"{abs(sites[0][0]):g}, {abs(sites[0][1]):g}",
            ),
            (
                "Yaw value $\\lvert c \\rvert$ (m)",
                f"{abs(model.actuator_gear[0, 5]):g}",
            ),
            ("Largest thrust for each rotor (N)", f"{top:g}"),
            ("Hover thrust for each rotor (N)", f"{mass * GRAVITY / 4:.2f}"),
            ("Largest total thrust over weight", f"{4 * top / (mass * GRAVITY):.1f}"),
        ):
            rows.setdefault(label, []).append(value)
    table("models", ["", "`quadrotor`", "`x2`"], [[k, *v] for k, v in rows.items()])


def dynamics() -> None:
    models_table()
    model = ROBOTS["quadrotor"].model()
    dt = model.opt.timestep
    hover = 1.0 * GRAVITY / 4
    spin = np.sign(model.actuator_gear[:, 5])
    c = abs(float(model.actuator_gear[0, 5]))
    jx, jz = float(model.body("x2").inertia[0]), float(model.body("x2").inertia[2])

    t, fall = simulate(model, np.zeros(4), 1.0)
    drop_sim = 10.0 - fall[-1, 2]
    drop_cont = GRAVITY / 2
    n = len(t) - 1
    drop_disc = GRAVITY * dt**2 * n * (n + 1) / 2

    _, held = simulate(model, np.full(4, hover), 5.0)
    drift = float(np.abs(held[:, 2] - 10.0).max())

    df = 0.5
    ty, yawed = simulate(model, hover + df * spin, 1.0)
    yaw = 2 * np.arctan2(yawed[:, 6], yawed[:, 3])
    yaw_model = 0.5 * (c * 4 * df / jz) * ty**2

    dr = 0.01
    arm = 0.1
    tr, rolled = simulate(model, hover + dr * np.array([1, -1, -1, 1]), 0.5)
    roll = 2 * np.arctan2(rolled[:, 4], rolled[:, 3])
    roll_model = 0.5 * (arm * 4 * dr / jx) * tr**2

    table(
        "dynamics_checks",
        ["Check", "Command", "Theory", "MuJoCo"],
        [
            [
                "Free fall for 1 s",
                "all rotors 0 N",
                f"{drop_cont:.4f} m (continuous), {drop_disc:.4f} m (stepped)",
                f"{drop_sim:.4f} m",
            ],
            [
                "Hover for 5 s",
                f"all rotors {hover:.4f} N",
                "0 m of drift",
                f"{drift:.1e} m",
            ],
            [
                "Yaw after 1 s",
                f"{df:g} N moved from one diagonal pair to the other",
                f"{yaw_model[-1]:.4f} rad",
                f"{yaw[-1]:.4f} rad",
            ],
            [
                "Roll after 0.5 s",
                f"{dr:g} N moved from right to left",
                f"{roll_model[-1]:.4f} rad",
                f"{roll[-1]:.4f} rad",
            ],
        ],
    )

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.0))
    for ax, x, sim, th, title, unit in (
        (axes[0], t, fall[:, 2], 10 - GRAVITY * t**2 / 2, "Free fall", "height (m)"),
        (axes[1], ty, yaw, yaw_model, "Yaw torque", "yaw (rad)"),
        (axes[2], tr, roll, roll_model, "Roll torque", "roll (rad)"),
    ):
        ax.plot(x, sim, color=BLUE, lw=2.5, label="MuJoCo")
        ax.plot(x, th, color=INK, lw=1.2, ls="--", label="equation")
        ax.set_title(title)
        ax.set_xlabel("time (s)")
        ax.set_ylabel(unit)
    axes[0].legend()
    fig.tight_layout()
    save(fig, "dynamics_checks")

    drag()


def inertia_box_drag(model: mujoco.MjModel, vel_world: np.ndarray) -> np.ndarray:
    """MuJoCo's inertia-box fluid force on the drone body held level."""
    body = model.body("x2")
    mass, inertia = float(body.mass[0]), body.inertia
    half = np.sqrt(1.5 / mass * (inertia.sum() - 2 * inertia))
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, body.iquat)
    rot = rot.reshape(3, 3)
    v = rot.T @ vel_world
    rho, beta = model.opt.density, model.opt.viscosity
    quad = -2 * rho * np.roll(half, -1) * np.roll(half, -2) * np.abs(v) * v
    visc = -6 * math.pi * beta * half.mean() * v
    return rot @ (quad + visc)


def drag() -> None:
    model = ROBOTS["x2"].model()
    d = mujoco.MjData(model)
    speeds = np.linspace(0, 4, 41)
    curves = {}
    for label, axis in (("forward (x)", 0), ("sideways (y)", 1), ("down (z)", 2)):
        sim, th = [], []
        for s in speeds:
            mujoco.mj_resetData(model, d)
            d.qvel[axis] = -s if axis == 2 else s
            mujoco.mj_forward(model, d)
            vel = d.qvel[:3].copy()
            sim.append(abs(d.qfrc_passive[axis]))
            th.append(abs(inertia_box_drag(model, vel)[axis]))
        curves[label] = (np.array(sim), np.array(th))

    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for (label, (sim, th)), color in zip(curves.items(), (BLUE, ORANGE, GREEN)):
        ax.plot(speeds, sim, color=color, lw=2.5, label=f"MuJoCo, {label}")
        ax.plot(speeds, th, color=INK, lw=1, ls="--")
    ax.plot([], [], color=INK, lw=1, ls="--", label="inertia-box equation")
    ax.set_xlabel("speed (m/s)")
    ax.set_ylabel("drag force on the X2 (N)")
    ax.legend(fontsize=8.5)
    save(fig, "drag")

    weight = float(model.body("x2").subtreemass[0]) * GRAVITY
    at = int(np.argmin(np.abs(speeds - 2.0)))
    table(
        "drag",
        [
            "Direction",
            "Drag at 2 m/s",
            "Share of the weight",
            "Largest gap to the equation",
        ],
        [
            [
                label,
                f"{sim[at]:.3f} N",
                f"{100 * sim[at] / weight:.1f} %",
                f"{np.abs(sim - th).max():.1e} N",
            ]
            for label, (sim, th) in curves.items()
        ],
    )


# --- control results --------------------------------------------------------

KP_POS, KD_VEL, KP_ATT, KD_RATE = 2.0, 4.0, 60.0, 12.0


def step_policy(model: mujoco.MjModel, target: np.ndarray):
    block = cascade_for("quadrotor", model)

    def policy(obs):
        return block.step({**obs, "ref_position": target})["thrust"]

    return policy


def linear_x(t: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """x for a position step: with the attitude loop taken as instant, and
    with it included."""
    r = np.full(len(t), step)
    k = KD_VEL * KP_POS
    ideal = StateSpace([[0, 1], [-k, -KD_VEL]], [[0], [k]], [[1, 0]], [[0]])
    # state: x, vx, pitch, pitch rate
    gain = KP_ATT / GRAVITY
    a = [
        [0, 1, 0, 0],
        [0, 0, GRAVITY, 0],
        [0, 0, 0, 1],
        [-gain * k, -gain * KD_VEL, -KP_ATT, -KD_RATE],
    ]
    b = [[0], [0], [0], [gain * k]]
    full = StateSpace(a, b, [[1, 0, 0, 0]], [[0]])
    return lsim(ideal, r, t)[1], lsim(full, r, t)[1]


def step_responses() -> None:
    model = ROBOTS["quadrotor"].model()
    step = 0.2
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3))
    for ax, axis, title in (
        (axes[0], 2, "Step up (z)"),
        (axes[1], 0, "Step forward (x)"),
    ):
        target = np.array([0.0, 0.0, 1.0])
        target[axis] += step
        run = lab.rollout(model, step_policy(model, target), 4.0)
        start = 1.0 if axis == 2 else 0.0
        moved = run.qpos[:, axis] - start
        ideal, full = linear_x(run.t, step)
        ax.plot(run.t, moved, color=BLUE, lw=3, label="MuJoCo")
        if axis == 0:
            ax.plot(run.t, full, color=INK, lw=1.2, ls="--", label="linear, two loops")
        ax.plot(
            run.t,
            ideal,
            color=ORANGE,
            lw=1.2,
            ls=":",
            label="linear, position loop only",
        )
        ax.axhline(step, color=GRAY, lw=0.8)
        ax.set_title(title)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("distance moved (m)")
        ax.legend(fontsize=8.5, loc="lower right")
        model_curve = full if axis == 0 else ideal
        rows.append(
            [
                title,
                f"{100 * (moved.max() / step - 1):.1f} %",
                f"{100 * (model_curve.max() / step - 1):.1f} %",
                f"{1000 * np.abs(moved - model_curve).max():.1f} mm",
            ]
        )
    fig.tight_layout()
    save(fig, "steps")
    table(
        "steps",
        [
            "0.2 m step",
            "Overshoot in MuJoCo",
            "Overshoot of the linear model",
            "Largest gap",
        ],
        rows,
    )


def disturbances() -> None:
    model = ROBOTS["quadrotor"].model()
    target = np.array([0.0, 0.0, 1.0])
    wind = 0.5
    run = lab.rollout(
        model,
        step_policy(model, target),
        8.0,
        pushes=(lab.Push("x2", 1.0, 7.0, (wind, 0.0, 0.0)),),
    )
    offset_x = float(run.qpos[-1, 0])
    predicted_x = wind / (1.0 * KP_POS * KD_VEL)

    extra = 0.2
    heavy = ROBOTS["quadrotor"].model()
    body = heavy.body("x2").id
    heavy.body_mass[body] += extra
    mujoco.mj_setConst(heavy, mujoco.MjData(heavy))
    sag_run = lab.rollout(heavy, step_policy(model, target), 8.0)
    sag = float(1.0 - sag_run.qpos[-1, 2])
    predicted_sag = extra * GRAVITY / (1.0 * KP_POS * KD_VEL)

    table(
        "disturbances",
        ["Disturbance", "Predicted offset", "Measured offset"],
        [
            [
                f"Steady {wind:g} N force along x",
                f"{predicted_x:.4f} m",
                f"{offset_x:.4f} m",
            ],
            [
                f"{extra:g} kg that the controller does not know",
                f"{predicted_sag:.4f} m low",
                f"{sag:.4f} m low",
            ],
        ],
    )
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.plot(run.t, run.qpos[:, 0], color=BLUE, lw=2, label="x, with 0.5 N from 1 s")
    ax.plot(
        sag_run.t,
        sag_run.qpos[:, 2] - 1.0,
        color=ORANGE,
        lw=2,
        label="z error, 0.2 kg extra",
    )
    for y in (predicted_x, -predicted_sag):
        ax.axhline(y, color=INK, lw=0.9, ls="--")
    ax.plot([], [], color=INK, lw=0.9, ls="--", label="predicted offset")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("error (m)")
    ax.legend(fontsize=8.5)
    save(fig, "disturbances")


def waypoints() -> None:
    rows = []
    fig, axes = plt.subplots(3, 2, figsize=(10, 6), sharex=True)
    for col, name in enumerate(("quadrotor", "x2")):
        errors = []
        for seed in range(5):
            model, episode, traj = fly(name, seed)
            ref = episode.reference
            assert isinstance(ref, Waypoints)
            dt = model.opt.timestep
            ends = ref.hold_ends(dt, len(traj))
            err = np.linalg.norm(
                traj.signals["base_pos"][ends] - ref.values(ends, dt), axis=1
            )
            errors.append(float(err.max()))
            if seed == 0:
                ticks = np.arange(len(traj))
                want = ref.values(ticks, dt)
                for row, label in enumerate("xyz"):
                    ax = axes[row, col]
                    ax.plot(
                        ticks * dt,
                        want[:, row],
                        color=GRAY,
                        lw=1.2,
                        ls="--",
                        label="waypoint",
                    )
                    ax.plot(
                        ticks * dt,
                        traj.signals["base_pos"][:, row],
                        color=BLUE,
                        lw=2,
                        label="drone",
                    )
                    ax.set_ylabel(f"{label} (m)")
                axes[0, col].set_title(name)
                axes[2, col].set_xlabel("time (s)")
        rows.append(
            [
                f"`{name}`",
                *[f"{100 * e:.2f}" for e in errors],
                f"{100 * np.median(errors):.2f}",
            ]
        )
    axes[0, 0].legend(fontsize=8.5)
    fig.tight_layout()
    save(fig, "waypoints")
    table(
        "waypoints",
        ["Robot", "seed 0", "seed 1", "seed 2", "seed 3", "seed 4", "median"],
        rows,
    )


def control() -> None:
    step_responses()
    disturbances()
    waypoints()


# --- tracking and SE(3): tables from the experiment results -------------------

LEVEL_NAMES = [
    "position only",
    "+ velocity",
    "+ acceleration",
    "+ jerk",
    "+ snap",
]


def tracking() -> None:
    data = json.loads((EXPERIMENTS / "quadrotor_tracking" / "result.json").read_text())
    measured = data["measured RMS error (m), median of 5 seeds"]
    linear = data["linear RMS error (m)"]
    table(
        "tracking_errors",
        ["Path and speed", *LEVEL_NAMES],
        [
            [
                key,
                *[
                    f"{m:.3f} ({p:.3f})"
                    for m, p in zip(measured[key], linear[key], strict=True)
                ],
            ]
            for key in measured
        ],
    )
    speeds = data["measured top speed at 0.1 m (m/s), per seed"]
    rows = [
        [f"MuJoCo, {tilt}", *[f"{np.median(seeds):.2f}" for seeds in by_level]]
        for tilt, by_level in speeds.items()
    ]
    rows.append(
        [
            "Linear model",
            *[
                "no limit" if math.isinf(v) else f"{v:.2f}"
                for v in data["linear top speed at 0.1 m (m/s)"]
            ],
        ]
    )
    table("tracking_speeds", ["Tilt limit", *LEVEL_NAMES], rows)
    ramps = data["circle 2 m/s, + acceleration, RMS error (m) by ramp (s), seed 0"]
    table(
        "tracking_ramps",
        ["Tilt limit", *[f"{r} s ramp" for r in next(iter(ramps.values()))]],
        [[tilt, *[f"{e:.3f}" for e in by.values()]] for tilt, by in ramps.items()],
    )

    data = json.loads((EXPERIMENTS / "quadrotor_se3" / "result.json").read_text())
    speeds = data["top speed at 0.1 m (m/s), per seed"]
    table(
        "se3_speeds",
        ["Path", *speeds],
        [
            [label, *[f"{np.median(v[key]):.2f}" for v in speeds.values()]]
            for label, key in (("Circle", "circle"), ("Figure-eight", "figure8"))
        ],
    )
    recovered = data["recoveries of 5 by start tilt (deg)"]
    lost = data["median height lost (m) by start tilt (deg)"]
    table(
        "se3_recovery",
        ["Start tilt", *recovered],
        [
            [
                f"{angle}°",
                *[
                    f"{recovered[n][angle]} of 5 ({lost[n][angle]:.2f} m)"
                    if recovered[n][angle]
                    else "0 of 5"
                    for n in recovered
                ],
            ]
            for angle in next(iter(recovered.values()))
        ],
    )


# --- videos -----------------------------------------------------------------


def video(name: str) -> None:
    import imageio.v2 as imageio

    model, episode, traj = fly(name)
    ref = episode.reference
    assert isinstance(ref, Waypoints)
    model.vis.global_.offwidth, model.vis.global_.offheight = 640, 368
    renderer = mujoco.Renderer(model, 368, 640)
    data = mujoco.MjData(model)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = (0.5, 0.5, 0.75)
    cam.distance, cam.azimuth, cam.elevation = 2.5, 40.0, -20.0
    fps = 25
    every = round(1 / fps / model.opt.timestep)
    pos = traj.signals["base_pos"]
    quat = traj.signals["base_quat"]
    targets = ref.values(np.arange(len(traj)), model.opt.timestep)
    with imageio.get_writer(
        VIDEOS / f"{name}_waypoints.mp4", fps=fps, codec="libx264", quality=6
    ) as out:
        for i, k in enumerate(range(0, len(traj), every)):
            data.qpos[:3], data.qpos[3:7] = pos[k], quat[k]
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=cam)
            scene = renderer.scene
            mujoco.mjv_initGeom(
                scene.geoms[scene.ngeom],
                mujoco.mjtGeom.mjGEOM_SPHERE,
                np.array([0.05, 0, 0]),
                targets[k],
                np.eye(3).ravel(),
                np.array([0.2, 0.9, 0.4, 0.7], dtype=np.float32),
            )
            scene.ngeom += 1
            frame = renderer.render()
            out.append_data(frame)
            if i == 4 * fps + fps // 2:
                plt.imsave(POSTERS / f"{name}_poster.png", frame)
    renderer.close()


def videos() -> None:
    for name in ROBOT_SCENARIO:
        video(name)


def diagrams() -> None:
    frames_figure()
    cascade_figure()


GROUPS = {
    "diagrams": diagrams,
    "dynamics": dynamics,
    "control": control,
    "tracking": tracking,
    "videos": videos,
}

if __name__ == "__main__":
    for folder in (FIGURES, VIDEOS, POSTERS, TABLES):
        folder.mkdir(parents=True, exist_ok=True)
    for group in sys.argv[1:] or list(GROUPS):
        GROUPS[group]()
        print(f"made {group}")
