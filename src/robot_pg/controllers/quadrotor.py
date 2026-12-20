"""A cascaded controller for a quadrotor: position, then tilt, then rotor thrust."""

import math
from collections.abc import Mapping, Sequence

import numpy as np

from robot_pg.contract import Array, BlockSpec, SignalSpec
from robot_pg.scenarios import Waypoints

GRAVITY = 9.81
Z = np.array([0.0, 0.0, 1.0])


class QuadrotorCascade:
    """Takes a world-frame `ref_position` and returns one thrust per motor in N.

    The position loop saturates the speed, then asks for an acceleration. The
    acceleration sets the thrust axis, and the tilt limit bounds it. The
    attitude loop is the geometric law on SO(3) with the yaw held at zero. The
    mixer inverts the allocation of the `motors` given as (x, y, yaw gain) in
    the body frame. The yaw gain is the reaction torque in N m per N of thrust.
    """

    def __init__(
        self,
        mass_kg: float,
        inertia: Sequence[float],
        motors: Sequence[tuple[float, float, float]],
        max_thrust_n: float,
        kp_pos: float = 2.0,
        kd_vel: float = 4.0,
        max_speed: float = 2.0,
        max_tilt_rad: float = 0.5,
        kp_att: float = 60.0,
        kd_rate: float = 12.0,
        rate_hz: float = 500.0,
    ) -> None:
        if len(motors) != 4:
            raise ValueError("the mixer needs 4 motors")
        if mass_kg <= 0 or max_thrust_n <= 0 or max_speed <= 0:
            raise ValueError("mass, thrust, and speed need positive values")
        if not 0 < max_tilt_rad < math.pi / 2:
            raise ValueError("the tilt limit must be between 0 and pi/2 rad")
        self.spec = BlockSpec(
            rate_hz,
            inputs=(
                Waypoints.signal,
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
        x, y, c = np.asarray(motors, dtype=np.float64).T
        self._mix = np.linalg.inv(np.stack([np.ones(4), y, -x, c]))
        self.digest = (
            f"mass {mass_kg:g} inertia {self.inertia.tolist()} "
            f"motors {np.asarray(motors).tolist()} max {max_thrust_n:g} "
            f"pos {kp_pos:g} vel {kd_vel:g} speed {max_speed:g} tilt {max_tilt_rad:g} "
            f"att {kp_att:g} rate {kd_rate:g} hz {rate_hz:g}"
        )

    def reset(self, seed: int) -> None: ...

    def step(self, inputs: Mapping[str, Array]) -> dict[str, Array]:
        rot = _rotation(inputs["base_quat"])
        vel = rot @ inputs["base_linvel_body"]
        want = self.kp_pos * (inputs["ref_position"] - inputs["base_pos"])
        if (speed := float(np.linalg.norm(want))) > self.max_speed:
            want *= self.max_speed / speed
        acc = self.kd_vel * (want - vel)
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
        accel = -self.kp_att * err - self.kd_rate * rate
        torque = self.inertia * accel + np.cross(rate, self.inertia * rate)
        wrench = np.array([thrust, *torque])
        return {"thrust": np.clip(self._mix @ wrench, 0.0, self.max_thrust)}


def _rotation(q: Array) -> Array:
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )
