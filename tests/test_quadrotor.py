import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose

from robot_pg import lab
from robot_pg.controllers import drive
from robot_pg.controllers.quadrotor import (
    GRAVITY,
    QuadrotorCascade,
    allocate,
    body_inertia,
    mixer,
    rotation,
)
from robot_pg.controllers.quadrotor_se3 import GeometricSE3, heading_frame
from robot_pg.plant import parse_model
from robot_pg.robots import ROBOTS
from robot_pg.scenarios import SCENARIOS, Lissajous, Scenario, Waypoints

DT = 0.002
MOTORS = [
    (0.1, 0.1, -0.016),
    (0.1, -0.1, 0.016),
    (-0.1, -0.1, -0.016),
    (-0.1, 0.1, 0.016),
]


def cascade(**kw: Any) -> QuadrotorCascade:
    return QuadrotorCascade(1.0, (0.01, 0.01, 0.02), MOTORS, 8.0, **kw)


def hover_inputs(**over: np.ndarray) -> dict[str, np.ndarray]:
    inputs = {
        "ref_position": np.array([0.0, 0.0, 1.0]),
        "base_pos": np.array([0.0, 0.0, 1.0]),
        "base_quat": np.array([1.0, 0.0, 0.0, 0.0]),
        "base_linvel_body": np.zeros(3),
        "base_angvel_body": np.zeros(3),
    }
    return {**inputs, **over}


def test_site_motors_parse_as_newton_commands():
    spec = parse_model(ROBOTS["quadrotor"].model())
    assert [(a.kind, a.unit, a.scale) for a in spec.actuators] == [
        ("torque", "N", 1.0)
    ] * 4
    assert [a.command_range for a in spec.actuators] == [(0.0, 8.0)] * 4
    assert {s.name for s in spec.signals} >= {
        "base_pos",
        "base_quat",
        "base_angvel_body",
    }


def test_hover_thrust_is_weight_over_four():
    out = cascade().step(hover_inputs())["thrust"]
    assert_allclose(out, GRAVITY / 4, atol=1e-12)


def test_mixer_returns_the_asked_wrench():
    c = cascade()
    f = np.array([2.0, 3.0, 2.5, 1.5])
    x, y, k = np.asarray(MOTORS).T
    wrench = np.array([f.sum(), y @ f, -x @ f, k @ f])
    assert_allclose(np.linalg.inv(c._mix) @ f, wrench, atol=1e-12)
    assert_allclose(c._mix @ wrench, f, atol=1e-12)


def test_a_target_ahead_pitches_the_nose_down():
    out = cascade().step(hover_inputs(ref_position=np.array([1.0, 0.0, 1.0])))["thrust"]
    assert out[2] + out[3] > out[0] + out[1]


def test_block_rejects_bad_config():
    with pytest.raises(ValueError, match="4 motors"):
        QuadrotorCascade(1.0, (1, 1, 1), MOTORS[:3], 8.0)
    with pytest.raises(ValueError, match="tilt"):
        cascade(max_tilt_rad=2.0)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_cascade_holds_each_waypoint(seed: int):
    robot = ROBOTS["quadrotor"]
    episode = robot.episode(SCENARIOS["quadrotor.waypoints"], seed)
    traj = drive(episode.model(), episode, {"fly": cascade()}, ("thrust",), 20.0)
    assert traj.warnings == {}
    assert robot.fail_rule(traj, episode) is None
    ref = episode.reference
    assert isinstance(ref, Waypoints)
    ends = ref.hold_ends(DT, len(traj))
    err = np.linalg.norm(traj.signals["base_pos"][ends] - ref.values(ends, DT), axis=1)
    assert err.max() < 0.05
    w, x, y, z = traj.signals["base_quat"].T
    yaw = np.abs(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    assert yaw.max() < 0.2
    assert yaw[-1] < 0.01


def test_cascade_carries_a_payload():
    robot = ROBOTS["quadrotor"]
    base = SCENARIOS["quadrotor.waypoints"]
    scenario = Scenario.from_dict({**base.to_dict(), "payload_kg": 0.2})
    episode = robot.episode(scenario, 0)
    block = QuadrotorCascade(1.2, (0.01, 0.01, 0.02), MOTORS, 8.0)
    traj = drive(episode.model(), episode, {"fly": block}, ("thrust",), 20.0)
    assert robot.fail_rule(traj, episode) is None
    assert abs(traj.signals["base_pos"][-1, 2] - 1.0) < 0.02


def test_scenario_round_trips_through_dict():
    s = SCENARIOS["quadrotor.waypoints"]
    assert Scenario.from_dict(s.to_dict()) == s
    assert isinstance(s.reference, Waypoints)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_cascade_flies_the_menagerie_skydio_x2(seed: int):
    robot = ROBOTS["x2"]
    episode = robot.episode(SCENARIOS["x2.waypoints"], seed)
    model = episode.model()
    body = model.body("x2")
    motors = [
        (-0.14, -0.18, -0.0201),
        (-0.14, 0.18, 0.0201),
        (0.14, 0.18, -0.0201),
        (0.14, -0.18, 0.0201),
    ]
    block = QuadrotorCascade(
        float(body.subtreemass[0]),
        body_inertia(model, "x2"),
        motors,
        13.0,
        rate_hz=100.0,
    )
    traj = drive(model, episode, {"fly": block}, ("thrust",), 20.0)
    assert traj.warnings == {}
    assert robot.fail_rule(traj, episode) is None
    ref = episode.reference
    assert isinstance(ref, Waypoints)
    ends = ref.hold_ends(model.opt.timestep, len(traj))
    err = np.linalg.norm(
        traj.signals["base_pos"][ends] - ref.values(ends, model.opt.timestep), axis=1
    )
    assert err.max() < 0.03


def test_lissajous_derivatives_match_finite_differences():
    ref = SCENARIOS["quadrotor.figure8"].reference
    assert isinstance(ref, Lissajous)
    dt = 1e-4
    rows = ref.values(np.arange(30001), dt)
    assert_allclose(rows[0], [ref.center, *np.zeros((4, 3))], atol=1e-12)
    for n in range(4):
        slope = (rows[2:, n] - rows[:-2, n]) / (2 * dt)
        assert_allclose(slope, rows[1:-1, n + 1], atol=1e-4)


def test_lissajous_round_trips_through_dict():
    s = SCENARIOS["quadrotor.circle"]
    assert Scenario.from_dict(s.to_dict()) == s


def track_rms(feedforward: int, seconds: float = 14.0) -> float:
    """RMS error on the 1 m circle at 1 m/s, after 6 s."""
    robot = ROBOTS["quadrotor"]
    base = SCENARIOS["quadrotor.circle"]
    assert isinstance(base.reference, Lissajous)
    slow = replace(base.reference, period_s=2 * math.pi)
    episode = robot.episode(replace(base, duration=seconds, reference=slow), 0)
    block = cascade(feedforward=feedforward)
    traj = drive(episode.model(), episode, {"fly": block}, ("thrust",), seconds)
    ref = episode.reference
    assert isinstance(ref, Lissajous)
    want = ref.values(np.arange(len(traj)), traj.dt)[:, 0]
    err = np.linalg.norm(traj.signals["base_pos"] - want, axis=1)
    return float(np.sqrt(np.mean(err[int(6.0 / traj.dt) :] ** 2)))


def test_each_feedforward_term_cuts_the_tracking_error():
    none, accel, snap = (track_rms(n) for n in (0, 2, 4))
    assert none > 0.4
    assert accel < none / 4
    assert snap < accel / 4


def test_feedforward_rejects_an_unknown_level():
    with pytest.raises(ValueError, match="feedforward"):
        cascade(feedforward=5)


def test_body_inertia_is_in_the_body_frame():
    model = ROBOTS["x2"].model()
    assert_allclose(body_inertia(model, "x2"), [0.03665, 0.02541, 0.06053], atol=1e-5)


def test_se3_hover_thrust_is_weight_over_four():
    block = GeometricSE3(1.0, (0.01, 0.01, 0.02), MOTORS, 8.0)
    inputs = hover_inputs()
    ref = np.zeros((5, 3))
    ref[0] = inputs.pop("ref_position")
    out = block.step({**inputs, "ref_flat": ref})["thrust"]
    assert_allclose(out, GRAVITY / 4, atol=1e-12)


def test_heading_frame_rates_match_finite_differences():
    c = np.array([[1.0, -2.0, 9.0], [2.0, 1.0, -1.0], [-1.0, 3.0, 2.0]])

    def frame(t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return heading_frame(
            c[0] + c[1] * t + c[2] * t * t / 2, c[1] + c[2] * t, c[2]
        )

    h = 1e-5
    rot, d_rot, dd_rot = frame(0.3)
    assert_allclose(rot.T @ rot, np.eye(3), atol=1e-12)
    assert_allclose((frame(0.3 + h)[0] - frame(0.3 - h)[0]) / (2 * h), d_rot, atol=1e-8)
    assert_allclose((frame(0.3 + h)[1] - frame(0.3 - h)[1]) / (2 * h), dd_rot, atol=1e-8)


def test_se3_follows_a_fast_circle_in_full_attitude():
    robot = ROBOTS["quadrotor"]
    episode = robot.episode(SCENARIOS["quadrotor.circle"], 0)
    block = GeometricSE3(1.0, (0.01, 0.01, 0.02), MOTORS, 8.0)
    traj = drive(episode.model(), episode, {"fly": block}, ("thrust",), 12.0)
    ref = episode.reference
    assert isinstance(ref, Lissajous)
    path = ref.values(np.arange(len(traj)), traj.dt)
    tail = range(int(6.0 / traj.dt), len(traj), 25)
    for i in tail:
        force = path[i, 2] + GRAVITY * np.array([0.0, 0.0, 1.0])
        want = heading_frame(force, np.zeros(3), np.zeros(3))[0]
        got = rotation(traj.signals["base_quat"][i])
        assert np.abs(got - want).max() < 0.01
        assert np.linalg.norm(traj.signals["base_pos"][i] - path[i, 0]) < 0.01


def test_tilt_first_allocation_gives_up_yaw_before_roll_and_pitch():
    mix = mixer(MOTORS)
    wrench = np.array([20.0, 0.5, -0.4, 1.0])
    got = np.linalg.inv(mix) @ allocate(mix, wrench, 8.0, True)
    assert_allclose(got[:3], wrench[:3], atol=1e-12)
    assert 0 < got[3] < wrench[3]
    free = np.array([10.0, 0.05, -0.04, 0.02])
    assert_allclose(allocate(mix, free, 8.0, True), allocate(mix, free, 8.0, False))


def test_tilt_first_allocation_keeps_torque_with_no_thrust_asked():
    mix = mixer(MOTORS)
    got = np.linalg.inv(mix) @ allocate(mix, np.array([-5.0, 0.3, 0.0, 0.0]), 8.0, True)
    assert_allclose(got[1:], [0.3, 0.0, 0.0], atol=1e-12)


def test_se3_recovers_from_a_large_tilt():
    """At 150 degrees the wanted thrust is negative, which no motor can give."""
    robot = ROBOTS["quadrotor"]
    block = GeometricSE3(1.0, (0.01, 0.01, 0.02), MOTORS, 8.0)
    ref = np.zeros((5, 3))
    ref[0] = (0.0, 0.0, 5.0)
    half = math.radians(150) / 2
    start = np.array([0.0, 0.0, 5.0, math.cos(half), math.sin(half), 0.0, 0.0])
    run = lab.rollout(
        robot.model(),
        lambda obs: block.step({**obs, "ref_flat": ref})["thrust"],
        6.0,
        qpos0=start,
    )
    assert run.qpos[:, 2].min() > 2.0
    assert rotation(run.qpos[-1, 3:7])[2, 2] > 0.99


def test_motor_lag_delays_the_thrust():
    model = lab.load("quadrotor", lab.motor_lag(0.05))
    assert [a.unit for a in parse_model(model).actuators] == ["N"] * 4
    run = lab.rollout(model, lambda obs: np.full(4, 4.0), 0.052)
    z = run.qvel[:, 2]
    hover, tau, dt = GRAVITY / 4, 0.05, 0.002
    ticks = np.arange(len(z) - 1)
    thrust = 4.0 - (4.0 - hover) * np.exp(-ticks * dt / tau)
    assert_allclose(np.diff(z) / dt, 4 * thrust - GRAVITY, atol=1e-2)


@pytest.mark.parametrize("kind", ["cascade", "se3"])
def test_integral_gain_removes_the_offset_of_a_steady_wind(kind: str):
    wind = lab.Push("x2", 0.0, 100.0, (1.0, 0.0, 0.0))
    ref = np.zeros((5, 3))
    ref[0] = (0.0, 0.0, 1.0)
    offsets = []
    for ki in (0.0, 8.0):
        block = (
            cascade(feedforward=4, ki=ki)
            if kind == "cascade"
            else GeometricSE3(1.0, (0.01, 0.01, 0.02), MOTORS, 8.0, ki=ki)
        )
        run = lab.rollout(
            ROBOTS["quadrotor"].model(),
            lambda obs, b=block: b.step({**obs, "ref_flat": ref})["thrust"],
            12.0,
            pushes=[wind],
        )
        offsets.append(run.qpos[-1, 0])
    # SE(3) reads the wind as acceleration in its model, so its wanted rates
    # are wrong too. That adds (kd_vel kd_rate + kd_vel kp_pos) / kp_att.
    extra = (4 * 12 + 8) / 60 if kind == "se3" else 0.0
    assert offsets[0] == pytest.approx((1 + extra) / 8.0, abs=3e-3)
    assert abs(offsets[1]) < 5e-3


@pytest.mark.parametrize("min_lift", [None, 0.2])
def test_se3_min_lift_keeps_the_drone_upright(min_lift):
    """A push makes the paper's law want a force that points down."""
    ctl = GeometricSE3(1.0, (0.01, 0.01, 0.02), MOTORS, 8.0, min_lift=min_lift)
    ref = np.zeros((5, 3))
    ref[0] = (0.0, 0.0, 5.0)
    run = lab.rollout(
        ROBOTS["quadrotor"].model(),
        lambda obs: ctl.step({**obs, "ref_flat": ref})["thrust"],
        2.0,
        qpos0=np.array([0.0, 0.0, 5.0, 1.0, 0.0, 0.0, 0.0]),
        pushes=[lab.Push("x2", 0.0, 0.1, (100.0, 0.0, 50.0))],
    )
    lowest = min(rotation(q)[2, 2] for q in run.qpos[:, 3:7])
    assert (lowest > 0.0) == (min_lift is not None)


def test_se3_tilt_limit_bounds_the_wanted_force():
    """A large error asks for a level force. The limit keeps the drone near it."""
    ctl = GeometricSE3(1.0, (0.01, 0.01, 0.02), MOTORS, 8.0, max_tilt_rad=1.0)
    ref = np.zeros((5, 3))
    ref[0] = (3.0, 0.0, 5.0)
    run = lab.rollout(
        ROBOTS["quadrotor"].model(),
        lambda obs: ctl.step({**obs, "ref_flat": ref})["thrust"],
        4.0,
        qpos0=np.array([0.0, 0.0, 5.0, 1.0, 0.0, 0.0, 0.0]),
    )
    lowest = min(rotation(q)[2, 2] for q in run.qpos[:, 3:7])
    assert math.cos(1.2) < lowest
    assert_allclose(run.qpos[-1, :3], (3.0, 0.0, 5.0), atol=0.05)
