"""A cascaded controller for a quadrotor: position, then tilt, then rotor thrust."""

import math
from collections.abc import Mapping, Sequence

import mujoco
import numpy as np

from robot_pg.contract import Array, BlockSpec, SignalSpec
from robot_pg.scenarios import Lissajous, Waypoints

GRAVITY = 9.81
Z = np.array([0.0, 0.0, 1.0])


class QuadrotorCascade:
    """Takes a world-frame reference and returns one thrust per motor in N.

    With `feedforward` None the input is `ref_position`. With 0 to 4 the input is
    `ref_flat`, and the block adds that many time derivatives of the path as
    feedforward: velocity, acceleration, jerk (body rate) and snap (angular
    acceleration). Level 0 is the position loop alone.

    The position loop saturates the speed, then asks for an acceleration. The
    acceleration sets the thrust axis, and the tilt limit bounds it. The
    attitude loop is the geometric law on SO(3) with the yaw held at zero. The
    mixer inverts the allocation of the `motors` given as (x, y, yaw gain) in
    the body frame. The yaw gain is the reaction torque in N m per N of thrust.
    """

    def __init__(
        self,
        mass_kg: float,
        inertia: Sequence[float] | Array,
        motors: Sequence[tuple[float, float, float]],
        max_thrust_n: float,
        kp_pos: float = 2.0,
        kd_vel: float = 4.0,
        max_speed: float = 2.0,
        max_tilt_rad: float = 0.5,
        kp_att: float = 60.0,
        kd_rate: float = 12.0,
        rate_hz: float = 500.0,
        feedforward: int | None = None,
        tilt_first: bool = False,
        ki: float = 0.0,
    ) -> None:
        if len(motors) != 4:
            raise ValueError("the mixer needs 4 motors")
        if mass_kg <= 0 or max_thrust_n <= 0 or max_speed <= 0:
            raise ValueError("mass, thrust, and speed need positive values")
        if not 0 < max_tilt_rad < math.pi / 2:
            raise ValueError("the tilt limit must be between 0 and pi/2 rad")
        if feedforward not in (None, 0, 1, 2, 3, 4):
            raise ValueError("feedforward must be None or 0 to 4")
        self.feedforward, self.tilt_first = feedforward, tilt_first
        self.ki, self._integral = ki, PositionIntegral(ki, 1.0 / rate_hz)
        ref = Waypoints.signal if feedforward is None else Lissajous.signal
        self.spec = BlockSpec(
            rate_hz,
            inputs=(
                ref,
                SignalSpec("base_pos", (3,), "m"),
                SignalSpec("base_quat", (4,), "", (1.0, 0.0, 0.0, 0.0)),
                SignalSpec("base_linvel_body", (3,), "m/s"),
                SignalSpec("base_angvel_body", (3,), "rad/s"),
            ),
            outputs=(SignalSpec("thrust", (4,), "N"),),
        )
        self.mass, self.inertia = mass_kg, np.asarray(inertia, dtype=np.float64)
        self.max_thrust = max_thrust_n
        self.kp_pos, self.kd_vel, self.max_speed = kp_pos, kd_vel, max_speed
        self.max_tilt, self.kp_att, self.kd_rate = max_tilt_rad, kp_att, kd_rate
        self._mix = mixer(motors)
        self.digest = (
            f"mass {mass_kg:g} inertia {self.inertia.tolist()} "
            f"motors {np.asarray(motors).tolist()} max {max_thrust_n:g} "
            f"pos {kp_pos:g} vel {kd_vel:g} speed {max_speed:g} tilt {max_tilt_rad:g} "
            f"att {kp_att:g} rate {kd_rate:g} hz {rate_hz:g} ff {feedforward} tilt first {tilt_first} ki {ki:g}"
        )

    def reset(self, seed: int) -> None:
        self._integral.reset()

    def step(self, inputs: Mapping[str, Array]) -> dict[str, Array]:
        rot = rotation(inputs["base_quat"])
        vel = rot @ inputs["base_linvel_body"]
        level = self.feedforward
        if level is None:
            path = np.zeros((5, 3))
            path[0] = inputs["ref_position"]
        else:
            path = inputs["ref_flat"].copy()
            path[level + 1 :] = 0.0
        pos_ref, vel_ref, acc_ref, jerk_ref, snap_ref = path
        want = self.kp_pos * (pos_ref - inputs["base_pos"])
        if (speed := float(np.linalg.norm(want))) > self.max_speed:
            want *= self.max_speed / speed
        acc = self.kd_vel * (want + vel_ref - vel) + acc_ref
        acc -= self._integral.step(inputs["base_pos"] - pos_ref)
        acc[2] = max(acc[2], -0.8 * GRAVITY)
        acc[2] += GRAVITY
        flat = float(np.linalg.norm(acc[:2]))
        if flat > (cap := acc[2] * math.tan(self.max_tilt)):
            acc[:2] *= cap / flat
        thrust = self.mass * float(acc @ rot[:, 2])
        z_axis = acc / np.linalg.norm(acc)
        y_axis = np.cross(z_axis, [1.0, 0.0, 0.0])
        y_axis /= np.linalg.norm(y_axis)
        want_rot = np.stack([np.cross(y_axis, z_axis), y_axis, z_axis], axis=1)
        e = 0.5 * (want_rot.T @ rot - rot.T @ want_rot)
        err = np.array([e[2, 1], e[0, 2], e[1, 0]])
        rate = inputs["base_angvel_body"]
        spin, spin_rate = _axis_motion(acc_ref, jerk_ref, snap_ref)
        accel = -self.kp_att * err - self.kd_rate * (rate - rot.T @ spin)
        if level == 4:
            accel += rot.T @ spin_rate
        torque = self.inertia * accel + np.cross(rate, self.inertia * rate)
        wrench = np.array([thrust, *torque])
        thrusts = allocate(self._mix, wrench, self.max_thrust, self.tilt_first)
        return {"thrust": thrusts}


INTEGRAL_LIMIT = 3.0  # m/s^2


class PositionIntegral:
    """`ki` times the integral of the position error, in m/s^2. It holds a steady
    wind or an unknown payload. Its size stays under `INTEGRAL_LIMIT`, so a long
    fault cannot wind it up without end."""

    def __init__(self, ki: float, dt: float) -> None:
        if ki < 0:
            raise ValueError("ki needs a value of 0 or more")
        self.ki, self.dt = ki, dt
        self.value = np.zeros(3)

    def reset(self) -> None:
        self.value = np.zeros(3)

    def step(self, error: Array) -> Array:
        self.value = self.value + self.ki * self.dt * error
        if (size := float(np.linalg.norm(self.value))) > INTEGRAL_LIMIT:
            self.value *= INTEGRAL_LIMIT / size
        return self.value


def mixer(motors: Sequence[tuple[float, float, float]]) -> Array:
    """The inverse allocation: (thrust, torque) to the four motor thrusts."""
    x, y, c = np.asarray(motors, dtype=np.float64).T
    return np.linalg.inv(np.stack([np.ones(4), y, -x, c]))


def allocate(mix: Array, wrench: Array, max_thrust: float, tilt_first: bool) -> Array:
    """Motor thrusts in N for (thrust, roll, pitch, yaw), inside 0 to `max_thrust`.

    Without `tilt_first` each motor is clipped alone, which changes all four parts
    of the wrench. With it, the motors keep roll and pitch first. The total
    thrust moves to make room for them, and yaw gets only the room that is left.
    """
    if not tilt_first:
        return np.clip(mix @ wrench, 0.0, max_thrust)
    base = mix[:, :3] @ wrench[:3]
    base += max(-float(base.min()), 0.0)
    base -= max(float(base.max()) - max_thrust, 0.0)
    base = np.clip(base, 0.0, max_thrust)
    yaw = mix[:, 3] * wrench[3]
    room = np.where(yaw > 0, max_thrust - base, base)
    used = yaw != 0
    k = np.min(room[used] / np.abs(yaw[used]), initial=1.0)
    return np.clip(base + k * yaw, 0.0, max_thrust)


def body_inertia(model: mujoco.MjModel, body: str) -> Array:
    """The diagonal of the inertia in the body frame. `MjModel.body_inertia` is
    in the principal frame, which `body_iquat` turns away from the body frame."""
    b = model.body(body)
    rot = rotation(b.iquat)
    return np.einsum("ij,j,ij->i", rot, b.inertia, rot)


def _axis_motion(acc: Array, jerk: Array, snap: Array) -> tuple[Array, Array]:
    """World angular velocity and acceleration of the thrust axis that the path
    needs. Both leave the rotation about that axis out."""
    if not jerk.any() and not snap.any():
        return np.zeros(3), np.zeros(3)
    z, dz, ddz = unit_with_rates(acc + GRAVITY * Z, jerk, snap)
    return np.cross(z, dz), np.cross(z, ddz)


def unit_with_rates(y: Array, dy: Array, ddy: Array) -> tuple[Array, Array, Array]:
    """The unit vector along `y`, and its first two time derivatives."""
    n = np.linalg.norm(y)
    u = y / n
    du = (dy - (u @ dy) * u) / n
    ddu = (ddy - (u @ ddy + du @ dy) * u - 2 * (u @ dy) * du) / n
    return u, du, ddu


def rotation(q: Array) -> Array:
    """The body-to-world matrix of a unit quaternion (w, x, y, z)."""
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )
