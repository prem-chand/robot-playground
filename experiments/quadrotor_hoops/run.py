"""Random courses of hoops and pillars: plan at known positions, then fly.

uv run --extra dev --extra viz python experiments/quadrotor_hoops/run.py

`--predict` prints what the planned paths alone say, without a flight.
"""

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Circle

from robot_pg import lab
from robot_pg.controllers.quadrotor import GRAVITY, QuadrotorCascade
from robot_pg.controllers.quadrotor_se3 import GeometricSE3
from robot_pg.planning.course import (
    APPROACH,
    PILLAR_RADIUS,
    RING_RADIUS,
    TUBE_RADIUS,
    Course,
    add_to,
    plan,
    random_course,
)
from robot_pg.planning.minsnap import PolyPath, min_snap
from robot_pg.robots import ROBOTS

import mujoco  # isort: skip  (after robot_pg, which picks the GL backend)

OUT = Path(__file__).parent
COURSES = range(30)
WORKERS = 4
DT = 0.002
MASS, INERTIA, MAX_THRUST = 1.0, (0.01, 0.01, 0.02), 8.0
MOTORS = [(0.1, 0.1, -0.016), (0.1, -0.1, 0.016), (-0.1, -0.1, -0.016), (-0.1, 0.1, 0.016)]
MAX_TILT = 1.2
KI = 8.0
SPEEDS = (2.0, 3.0, 4.0, 5.0, 6.0)
# Speed and acceleration limits of the tuned timing, chosen on courses 100 to 129.
TUNED = (4.0, 8.0)
# The limit on the angular acceleration in rad/s^2 that the second fix adds.
TURN = 60.0
# Courses that neither the planner's development nor the first run used.
NEW_COURSES = range(30, 60)
# The assumed values of the limits experiment.
LAG_S, DELAY_S = 0.03, 0.01
NOISE = {"base_pos": 0.005, "base_linvel_body": 0.02, "base_quat": 0.0025, "base_angvel_body": 0.01}
KINDS = ("cascade", "SE(3)")
COLORS = {"cascade": "#eb6834", "SE(3)": "#2a78d6"}
# Seconds of hover at the goal after the path ends.
TAIL_S = 1.0


@dataclass(frozen=True)
class Case:
    kind: str
    course: int
    speed: float
    wind_n: float = 0.0
    ki: float = 0.0
    accel: float | None = None
    turn: float = math.inf


@cache
def planned(course: int) -> tuple[Course, PolyPath]:
    """The course and its path at 1 m/s. Other speeds only stretch the time."""
    c = random_course(course)
    return c, plan(c, 1.0)


@cache
def path_for(
    course: int, speed: float, accel: float | None = None, turn: float = math.inf
) -> PolyPath:
    """With `accel`, the planner sets each segment time. Else one stretch sets
    the speed."""
    if accel is None:
        return planned(course)[1].stretched(1.0 / speed)
    return plan(planned(course)[0], speed, accel, turn)


def flight_time(case: Case) -> float:
    return path_for(case.course, case.speed, case.accel, case.turn).total_s


@cache
def model(course: int):
    def edit(spec) -> None:
        lab.motor_lag(LAG_S)(spec)
        add_to(planned(course)[0])(spec)

    return lab.load("quadrotor", edit)


def block(kind: str, ki: float) -> QuadrotorCascade | GeometricSE3:
    if kind == "SE(3)":
        return GeometricSE3(MASS, INERTIA, MOTORS, MAX_THRUST, ki=ki, max_tilt_rad=MAX_TILT)
    return QuadrotorCascade(
        MASS, INERTIA, MOTORS, MAX_THRUST,
        feedforward=4, tilt_first=True, max_tilt_rad=MAX_TILT, ki=ki,
    )


def fly(case: Case) -> tuple[lab.Run, np.ndarray]:
    """The run and the reference positions of its rows. The course number also
    seeds the sensor noise."""
    path = path_for(case.course, case.speed, case.accel, case.turn)
    seconds = math.ceil((path.total_s + TAIL_S) / DT) * DT
    ref = path.values(np.arange(round(seconds / DT) + 1), DT)
    ctl = block(case.kind, case.ki)

    def policy(obs: lab.Obs) -> np.ndarray:
        q = obs["base_quat"]
        seen = dict(obs) | {"ref_flat": ref[round(obs["t"] / DT)], "base_quat": q / np.linalg.norm(q)}
        return ctl.step(seen)["thrust"]

    pushes = [lab.Push("x2", 0.0, seconds, (0.0, case.wind_n, 0.0))] if case.wind_n else []
    start = np.array([*planned(case.course)[0].start, 1.0, 0.0, 0.0, 0.0])
    run = lab.rollout(
        model(case.course), policy, seconds, seed=case.course, qpos0=start,
        latency_s=DELAY_S, obs_noise=NOISE, pushes=pushes,
        fail=lambda obs: "hit the floor" if obs["base_pos"][2] < 0.1 else None,
    )
    return run, ref[: len(run.t), 0]


def first_contact(case: Case, run: lab.Run) -> float:
    """The time of the first touch between the drone and the course, or inf.
    MuJoCo tests the real geoms, not the sphere that the plan uses."""
    m = model(case.course)
    data = mujoco.MjData(m)
    drone = m.body("x2").id
    for t, qpos in zip(run.t, run.qpos, strict=True):
        data.qpos[:] = qpos
        mujoco.mj_kinematics(m, data)
        mujoco.mj_collision(m, data)
        if any(drone in (m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]) for c in data.contact):
            return float(t)
    return math.inf


def hoops_passed(course: Course, run: lab.Run) -> int:
    """How many hoops the drone center crossed forward and inside, in order."""
    passed = 0
    for row, nxt in zip(run.qpos[:-1, :3], run.qpos[1:, :3], strict=True):
        if passed == len(course.hoops):
            break
        hoop = course.hoops[passed]
        a, b = (row - hoop.center) @ hoop.normal, (nxt - hoop.center) @ hoop.normal
        if a < 0 <= b:
            at = row + (nxt - row) * (a / (a - b)) - hoop.center
            passed += float(np.linalg.norm(at)) < RING_RADIUS - TUBE_RADIUS
    return passed


def score(case: Case) -> dict:
    course = planned(case.course)[0]
    run, want = fly(case)
    err = np.linalg.norm(run.qpos[:, :3] - want, axis=1)
    touch = first_contact(case, run)
    done = not run.failed and float(np.linalg.norm(run.qpos[-1, :3] - course.goal)) < 0.3
    clean = done and math.isinf(touch) and hoops_passed(course, run) == len(course.hoops)
    return {"clean": clean, "rms_cm": 100 * float(np.sqrt(np.mean(err**2))), "max_cm": 100 * float(err.max())}


def infeasible(course: int, speed: float) -> bool:
    """The path needs more tilt than the limit or more thrust than the motors have."""
    path = path_for(course, speed)
    acc = path.at(np.linspace(0, path.total_s, 3000))[:, 2] + (0.0, 0.0, GRAVITY)
    force = MASS * np.linalg.norm(acc, axis=1)
    tilt = np.arccos(acc[:, 2] * MASS / force)
    return bool(force.max() > 4 * MAX_THRUST or tilt.max() > MAX_TILT)


def hoops_only_gap(course: Course) -> float:
    """The smallest gap of a smooth path through the hoops that ignores pillars."""
    points = [np.array(course.start)]
    for h in course.hoops:
        c = np.array(h.center)
        points += [c - APPROACH * h.normal, c, c + APPROACH * h.normal]
    points.append(np.array(course.goal))
    legs = np.linalg.norm(np.diff(points, axis=0), axis=1)
    path = min_snap(np.array(points), np.maximum(legs, 0.2))
    return float(course.clearance(path.at(np.linspace(0, path.total_s, 2000))[:, 0]).min())


def predictions() -> dict:
    return {
        "courses that a path without search would hit": sum(
            hoops_only_gap(planned(c)[0]) < 0 for c in COURSES
        ),
        "courses whose path needs more tilt or thrust than allowed": {
            f"{v:g} m/s": sum(infeasible(c, v) for c in COURSES) for v in SPEEDS
        },
    }


def main() -> None:
    result: dict = {"prediction from the paths": predictions()}
    with ProcessPoolExecutor(WORKERS) as pool:

        def summary(cases: list[Case]) -> dict:
            rows = list(pool.map(score, cases))
            times = pool.map(flight_time, cases)
            return {
                "clean, of 30": sum(r["clean"] for r in rows),
                "median path time (s)": round(float(np.median(list(times))), 2),
                "median RMS error (cm)": round(float(np.median([r["rms_cm"] for r in rows])), 2),
                "median max error (cm)": round(float(np.median([r["max_cm"] for r in rows])), 2),
                "failed courses": [c.course for c, r in zip(cases, rows, strict=True) if not r["clean"]],
            }

        result["by speed"] = {
            f"{v:g} m/s": {k: summary([Case(k, c, v) for c in COURSES]) for k in KINDS}
            for v in SPEEDS
        }
        speed, accel = TUNED
        result["tuned timing"] = {
            "limits": {"speed (m/s)": speed, "acceleration (m/s^2)": accel},
            **{k: summary([Case(k, c, speed, accel=accel) for c in COURSES]) for k in KINDS},
        }
        result["new courses, 30 to 59"] = {
            name: {k: summary([Case(k, c, *args) for c in NEW_COURSES]) for k in KINDS}
            for name, args in (
                ("3 m/s, one stretch", (3.0,)),
                ("tuned timing", (speed, 0.0, 0.0, accel)),
                ("tuned timing with the turn limit", (speed, 0.0, 0.0, accel, TURN)),
            )
        }
        result["1 N side wind at 2 m/s"] = {
            f"ki {ki:g}": {k: summary([Case(k, c, 2.0, 1.0, ki) for c in COURSES]) for k in KINDS}
            for ki in (0.0, KI)
        }
    (OUT / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    plot_success(result)
    plot_course(0)
    video(Case("SE(3)", 0, TUNED[0], accel=TUNED[1], turn=TURN))


def plot_success(result: dict) -> None:
    fig = Figure(figsize=(11, 4.2), layout="constrained")
    ax, new = fig.subplots(1, 2, width_ratios=(3, 2))
    for kind, color in COLORS.items():
        rows = [result["by speed"][f"{v:g} m/s"][kind] for v in SPEEDS]
        ax.plot([r["median path time (s)"] for r in rows], [r["clean, of 30"] for r in rows],
                "o-", color=color, label=f"{kind}, one stretch for the whole path")
        tuned = result["tuned timing"][kind]
        ax.plot(tuned["median path time (s)"], tuned["clean, of 30"], "*", ms=14, color=color,
                label=f"{kind}, a time for each segment")
    for v in SPEEDS:
        row = result["by speed"][f"{v:g} m/s"]["SE(3)"]
        ax.annotate(f"{v:g} m/s", (row["median path time (s)"], 31.5), ha="center", fontsize=7)
    ax.axhline(27, color="0.5", ls=":", lw=1)
    ax.set(xlabel="median time of the path (s)", ylabel="clean flights, of 30", ylim=(-1, 34),
           title="Courses 0 to 29")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25, lw=0.5)
    rows = result["new courses, 30 to 59"]
    for i, (kind, color) in enumerate(COLORS.items()):
        at = np.arange(len(rows)) + 0.4 * i - 0.2
        counts = [row[kind]["clean, of 30"] for row in rows.values()]
        new.bar(at, counts, 0.38, color=color, label=kind)
        for x, count in zip(at, counts, strict=True):
            new.annotate(str(count), (x, count + 0.4), ha="center", fontsize=8)
    names = ["3 m/s,\none stretch", "a time for\neach segment", "and a limit\non rotation"]
    new.set_xticks(range(len(rows)), names, fontsize=8)
    new.axhline(27, color="0.5", ls=":", lw=1)
    new.set(ylim=(0, 34), title="New courses 30 to 59")
    fig.savefig(OUT / "success.png", dpi=130)


def plot_course(number: int, speed: float = 3.0) -> None:
    course, path = planned(number)
    fig = Figure(figsize=(10, 6), layout="constrained")
    top, side = fig.subplots(2, 1, sharex=True, height_ratios=(2, 1))
    for x, y in course.pillars:
        top.add_patch(Circle((x, y), PILLAR_RADIUS, color="0.6"))
    for h in course.hoops:
        cx, cy, cz = h.center
        dx, dy = -math.sin(h.yaw) * RING_RADIUS, math.cos(h.yaw) * RING_RADIUS
        top.plot([cx - dx, cx + dx], [cy - dy, cy + dy], color="#d98014", lw=4)
        side.plot([cx, cx], [cz - RING_RADIUS, cz + RING_RADIUS], color="#d98014", lw=4)
    want = path.at(np.linspace(0, path.total_s, 800))[:, 0]
    top.plot(want[:, 0], want[:, 1], "k--", lw=1, label="planned")
    side.plot(want[:, 0], want[:, 2], "k--", lw=1)
    for kind, color in COLORS.items():
        run, _ = fly(Case(kind, number, speed))
        top.plot(run.qpos[:, 0], run.qpos[:, 1], color=color, lw=1.2, label=f"{kind}, {speed:g} m/s")
        side.plot(run.qpos[:, 0], run.qpos[:, 2], color=color, lw=1.2)
    top.set(ylabel="y (m)", aspect="equal", title=f"Course {number}: from above")
    side.set(xlabel="x (m)", ylabel="height (m)", title="from the side")
    top.legend(fontsize=8)
    fig.savefig(OUT / "course.png", dpi=130)


def video(case: Case) -> None:
    course = planned(case.course)[0]

    def edit(spec) -> None:
        add_to(course)(spec)
        spec.visual.global_.offwidth, spec.visual.global_.offheight = 960, 540
        # `lab.video` films from the camera named `lab`. Fix it over the course.
        cam = spec.camera("lab")
        cam.mode = mujoco.mjtCamLight.mjCAMLIGHT_FIXED
        cam.pos = [1.5, -6.0, 5.5]
        cam.alt.type = mujoco.mjtOrientation.mjORIENTATION_XYAXES
        cam.alt.xyaxes = [0.87, -0.49, 0.0, 0.29, 0.52, 0.80]
        cam.fovy = 42

    run, _ = fly(case)
    shown = lab.load("quadrotor", edit)
    lab.video(shown, run, OUT / "course.mp4")


if __name__ == "__main__":
    ROBOTS["quadrotor"].model()
    if "--predict" in sys.argv:
        print(json.dumps(predictions(), indent=2))
    else:
        main()
