# Quadrotor: model and controller

**Document type:** Descriptive\
**Writing standard:** ASD-STE100 (Simplified Technical English)

## 1. What this adds

This page describes the quadrotor in the repository. It has two models, one controller block, and two reference types.

| Item | Where |
|---|---|
| Own model, 1 kg, robot `quadrotor` | `robots/quadrotor/quadrotor.xml` |
| Skydio X2 from MuJoCo Menagerie, robot `x2` | `robots/skydio_x2/` (vendored) |
| Controller block `QuadrotorCascade` | `controllers/quadrotor.py` |
| Waypoint reference `Waypoints` | `scenarios/__init__.py` |
| Path reference `Lissajous` (circle, figure-eight) | `scenarios/__init__.py` |
| Scenarios `quadrotor.waypoints`, `quadrotor.circle`, `quadrotor.figure8`, `x2.waypoints` | `scenarios/` |
| Site-motor support | `plant.py`, `_read_site_motor` |
| Tests | `tests/test_quadrotor.py` |

## 2. Dynamics model

MuJoCo simulates the drone as one rigid body with a free joint. The state is the position, the orientation quaternion, the world linear velocity and the body angular velocity. MuJoCo gives the full 6-DoF rigid-body equations, with gravity. The integrator is `implicitfast`.

The rotors are not simulated. Each rotor is a **motor on a site**. A motor applies a force along the site z axis and a reaction torque about the body z axis:

- The command is the thrust of the rotor in N. The XML limits it to 0 to 8 N (own model) or 0 to 13 N (X2).
- The yaw torque is `c` times the thrust. `c` is the last number of the `gear` attribute. Its sign is the spin direction of the rotor.
- The thrust follows the command in the same tick. There is no motor lag, no rotor speed, and no battery model.
- The own model has no drag. The X2 model sets air density and viscosity, so MuJoCo adds its body-level fluid drag.

The plant accepts a site motor only if its `gear` is `0 0 g 0 0 c`. The command unit is `N`. The actuator kind still comes from the MJCF.

## 3. Frames and signals

The world frame has z up. The body frame has x forward. MuJoCo gives the angular velocity in the body frame. The plant publishes `base_linvel_body`, so the controller rotates it to the world frame.

The block reads a reference, `base_pos`, `base_quat`, `base_linvel_body` and `base_angvel_body`. It writes `thrust`, four values in N, in actuator order.

The reference has two forms. With `feedforward=None` it is `ref_position`, one point. With `feedforward` 0 to 4 it is `ref_flat`, five rows: the position of a path and its velocity, acceleration, jerk and snap.

The inertia argument is the diagonal in the body frame. MuJoCo stores `body_inertia` in the principal frame, which can be turned. Use `body_inertia(model, name)`. On the X2 the two differ: the body-frame values are 0.037, 0.025 and 0.061, and MuJoCo stores 0.061, 0.036 and 0.025.

## 4. Control law

`QuadrotorCascade` has three layers. Let `p` be the position, `v` the world velocity, `R` the rotation matrix, `m` the mass, and `J` the diagonal inertia.

1. **Position.** The wanted velocity is `v* = kp_pos * (p_ref - p)`, limited to `max_speed`. The wanted acceleration is `a = kd_vel * (v* - v) + g * z`.
2. **Tilt.** The horizontal part of `a` is limited so the tilt stays under `max_tilt_rad`. The total thrust is `T = m * a . (R z)`. The wanted thrust axis is `a / |a|`. The yaw is held at zero, so the wanted attitude `R_d` is fully set.
3. **Attitude.** The error is `e_R = 1/2 vee(R_d^T R - R^T R_d)`. The wanted angular acceleration is `-kp_att * e_R - kd_rate * w`. The torque is `J * that + w x (J w)`. This is a geometric law on SO(3), after Lee, Leok and McClamroch (2010).
4. **Mixer.** The wrench `(T, tau_x, tau_y, tau_z)` is a linear map of the four thrusts. The block builds this map from the motor positions and the yaw gains. It inverts the map, then clips each thrust to 0 to `max_thrust_n`.

**Feedforward.** A moving path needs more than position feedback. The feedback acts only after an error exists. Thus the block can add the derivatives of the path:

| Level | Adds | Where |
|---|---|---|
| 1 | velocity `v_ref` | `v* = kp_pos * (p_ref - p) + v_ref`, with the limit on the first term only |
| 2 | acceleration `a_ref` | `a = kd_vel * (v* - v) + a_ref + g * z` |
| 3 | jerk | the angular velocity `w_d` that the thrust axis needs. The rate error is `w - R^T w_d` |
| 4 | snap | the angular acceleration `alpha_d`, added as `R^T alpha_d` |

A quadrotor is differentially flat (Mellinger and Kumar, 2011). The path and its derivatives set the attitude and its rates. Let `f = a_ref + g z` and `b = f / |f|`, the thrust axis that the path needs. Then `w_d = b x b'` and `alpha_d = b x b''`, where `b'` comes from the jerk and `b''` from the snap. Both leave out the rotation about the thrust axis.

The position and attitude gains are the same for both models. Only the mass, inertia, motor layout, thrust limit and block rate change.

## 5. Results

Each run flies a 20 s waypoint scenario. The error is the distance to the waypoint at the end of each 4 s hold.

| Robot | Seeds | Largest hold error | Check |
|---|---|---|---|
| `quadrotor` | 0, 1, 2 | below 5 cm (about 1.5 cm in seed 0) | `test_cascade_holds_each_waypoint` |
| `quadrotor` with 0.2 kg payload | 0 | altitude within 2 cm at the end | `test_cascade_carries_a_payload` |
| `x2` | 0, 1, 2 | below 3 cm (2.9 cm measured) | `test_cascade_flies_the_menagerie_skydio_x2` |

A nonzero seed draws a start offset of up to 5 cm and 5 degrees of yaw. It also permutes the waypoint order.

An earlier version of the X2 test passed the principal-frame inertia. That gave roll and pitch 1.4 to 1.7 times the set attitude gain, and the hold error was below 1 cm.

For paths, [the tracking experiment](../experiments/quadrotor_tracking/NOTES.md) measures the error for each feedforward level and the top speed on a circle.

## 6. Limits

- The thrust follows the command with no lag. A real rotor has a time constant, so the real bandwidth is lower.
- The controller has no integral term. A constant disturbance, such as wind, leaves an offset.
- The scenario runner `drive` does not apply scenario pushes. So no push test exists.
- The controller reads the exact state. There is no sensor noise and no estimator.
- The block has no tuning for other drones. The gains work for the two models above.
- The tilt limit can lock the drone into a large orbit on a fast path. See the tracking experiment.
- The yaw stays at zero, and the feedforward leaves out the rotation about the thrust axis.
