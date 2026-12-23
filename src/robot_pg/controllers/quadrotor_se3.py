"""The tracking controller on SE(3) of Lee, Leok and McClamroch (CDC 2010).

The extended paper is arXiv 1003.2005. The paper has its z axis down. Here z is
up, so the signs of gravity and of the thrust axis differ.
"""

import math
from collections.abc import Mapping, Sequence

import numpy as np

from robot_pg.contract import Array, BlockSpec, SignalSpec
from robot_pg.controllers.quadrotor import (
    GRAVITY,
    PositionIntegral,
    Z,
    allocate,
    mixer,
    rotation,
    unit_with_rates,
)
from robot_pg.scenarios import Lissajous

HEADING = np.array([1.0, 0.0, 0.0])
LEVEL = np.array([1.0, 1.0, 0.0])


class GeometricSE3:
    """Takes `ref_flat` (position to snap) and returns one thrust per motor in N.

    The gains have the units of the paper: `kx` in N/m, `kv` in N s/m, `kr` and
    `kw` in N m. The defaults give the same small-signal roll, pitch and position
    response as `QuadrotorCascade`. The law has no limit on speed, and by default
    none on tilt. It is singular when the wanted force is zero or lies along the
    heading.

    `ki` in N/(m s) adds a plain position integral, which the paper does not have.
    `min_lift` keeps the upward part of the wanted force at or above that part of
    the weight, so the law never asks the drone to turn upside down. The paper
    does not have it either.
    `max_tilt_rad` bounds the angle of the wanted force from the vertical, as the
    cascade does, and sets `min_lift` to 0.2 if that is not given.

    The paper assumes that any thrust and torque are possible. Real motors have
    limits, so the block adds two things. The model behind the wanted rates uses
    a thrust inside the motor range. `tilt_first` sets what a motor limit costs,
    as in `allocate`.
    """

    def __init__(
        self,
        mass_kg: float,
        inertia: Sequence[float] | Array,
        motors: Sequence[tuple[float, float, float]],
        max_thrust_n: float,
        kx: float | None = None,
        kv: float | None = None,
        kr: float | None = None,
        kw: float | None = None,
        rate_hz: float = 500.0,
        tilt_first: bool = True,
        ki: float = 0.0,
        min_lift: float | None = None,
        max_tilt_rad: float | None = None,
    ) -> None:
        if len(motors) != 4:
            raise ValueError("the mixer needs 4 motors")
        if mass_kg <= 0 or max_thrust_n <= 0:
            raise ValueError("mass and thrust need positive values")
        self.mass, self.inertia = mass_kg, np.asarray(inertia, dtype=np.float64)
        self.max_thrust = max_thrust_n
        self.kx = 8.0 * mass_kg if kx is None else kx
        self.kv = 4.0 * mass_kg if kv is None else kv
        self.kr = 60.0 * float(self.inertia[0]) if kr is None else kr
        self.kw = 12.0 * float(self.inertia[0]) if kw is None else kw
        self._mix, self.tilt_first = mixer(motors), tilt_first
        if max_tilt_rad is not None:
            if not 0 < max_tilt_rad < math.pi / 2:
                raise ValueError("the tilt limit must be between 0 and pi/2 rad")
            min_lift = 0.2 if min_lift is None else min_lift
        self.min_lift, self.max_tilt = min_lift, max_tilt_rad
        self.ki, self._integral = ki, PositionIntegral(ki / mass_kg, 1.0 / rate_hz)
        self.spec = BlockSpec(
            rate_hz,
            inputs=(
                Lissajous.signal,
                SignalSpec("base_pos", (3,), "m"),
                SignalSpec("base_quat", (4,), "", (1.0, 0.0, 0.0, 0.0)),
                SignalSpec("base_linvel_body", (3,), "m/s"),
                SignalSpec("base_angvel_body", (3,), "rad/s"),
            ),
            outputs=(SignalSpec("thrust", (4,), "N"),),
        )
        self.digest = (
            f"mass {mass_kg:g} inertia {self.inertia.tolist()} "
            f"motors {np.asarray(motors).tolist()} max {max_thrust_n:g} "
            f"kx {self.kx:g} kv {self.kv:g} kr {self.kr:g} kw {self.kw:g} hz {rate_hz:g} tilt first {tilt_first} ki {ki:g} "
            f"min lift {min_lift} tilt {max_tilt_rad}"
        )

    def reset(self, seed: int) -> None:
        self._integral.reset()

    def step(self, inputs: Mapping[str, Array]) -> dict[str, Array]:
        m, kx, kv = self.mass, self.kx, self.kv
        pos_ref, vel_ref, acc_ref, jerk_ref, snap_ref = inputs["ref_flat"]
        rot = rotation(inputs["base_quat"])
        rate = inputs["base_angvel_body"]
        ex = inputs["base_pos"] - pos_ref
        ev = rot @ inputs["base_linvel_body"] - vel_ref

        # The wanted force, eq. of the thrust magnitude and of b3c.
        pull = m * self._integral.step(ex)
        force = -kx * ex - kv * ev - pull + m * (GRAVITY * Z + acc_ref)
        floor = -math.inf if self.min_lift is None else self.min_lift * m * GRAVITY
        low = force[2] < floor
        if low:
            force[2] = floor
        slope = 0.0 if self.max_tilt is None else math.tan(self.max_tilt)
        flat = force * LEVEL
        steep = self.max_tilt is not None and float(np.linalg.norm(flat)) > slope * force[2]
        if steep:
            force[:2] = slope * force[2] * flat[:2] / np.linalg.norm(flat)
        axis = rot[:, 2]
        thrust = float(force @ axis)

        # The wanted attitude turns with the force, so its rates need the
        # derivatives of the force. The model of the drone gives the
        # acceleration and jerk in them.
        d_axis = rot @ np.cross(rate, Z)
        # The model must use the thrust that the motors can give. A thrust below
        # 0 or above the limit would put a false acceleration into the rates.
        given = min(max(thrust, 0.0), 4 * self.max_thrust)
        ea = given / m * axis - GRAVITY * Z - acc_ref
        d_force = -kx * ev - kv * ea - self.ki * ex + m * jerk_ref
        if low:
            d_force[2] = 0.0
        d_flat = d_force * LEVEL
        if steep:
            u, du, _ = unit_with_rates(flat, d_flat, np.zeros(3))
            d_force[:2] = slope * (d_force[2] * u + force[2] * du)[:2]
        d_thrust = d_force @ axis + force @ d_axis
        ej = (d_thrust * (given == thrust) * axis + given * d_axis) / m - jerk_ref
        dd_force = -kx * ea - kv * ej - self.ki * ev + m * snap_ref
        if low:
            dd_force[2] = 0.0
        if steep:
            u, du, ddu = unit_with_rates(flat, d_flat, dd_force * LEVEL)
            dd_force[:2] = slope * (dd_force[2] * u + 2 * d_force[2] * du + force[2] * ddu)[:2]
        want, d_want, dd_want = heading_frame(force, d_force, dd_force)

        spin = _vee(want.T @ d_want)
        d_spin = _vee(want.T @ dd_want - _hat(spin) @ _hat(spin))
        relative = rot.T @ want
        err_rot = _vee(want.T @ rot)
        err_rate = rate - relative @ spin
        torque = (
            -self.kr * err_rot
            - self.kw * err_rate
            + np.cross(rate, self.inertia * rate)
            - self.inertia * (np.cross(rate, relative @ spin) - relative @ d_spin)
        )
        wrench = np.array([thrust, *torque])
        thrusts = allocate(self._mix, wrench, self.max_thrust, self.tilt_first)
        return {"thrust": thrusts}


def heading_frame(
    force: Array, d_force: Array, dd_force: Array
) -> tuple[Array, Array, Array]:
    """The attitude with z along `force` and x as near to the heading as it can
    be, and its first two time derivatives."""
    b3, d3, dd3 = unit_with_rates(force, d_force, dd_force)
    b2, d2, dd2 = unit_with_rates(
        np.cross(b3, HEADING), np.cross(d3, HEADING), np.cross(dd3, HEADING)
    )
    b1 = np.cross(b2, b3)
    d1 = np.cross(d2, b3) + np.cross(b2, d3)
    dd1 = np.cross(dd2, b3) + 2 * np.cross(d2, d3) + np.cross(b2, dd3)
    return (
        np.stack([b1, b2, b3], axis=1),
        np.stack([d1, d2, d3], axis=1),
        np.stack([dd1, dd2, dd3], axis=1),
    )


def _hat(v: Array) -> Array:
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def _vee(a: Array) -> Array:
    """The vector of the skew part of `a`."""
    return 0.5 * np.array([a[2, 1] - a[1, 2], a[0, 2] - a[2, 0], a[1, 0] - a[0, 1]])
