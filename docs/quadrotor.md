# Quadrotor: model and controller

**Document type:** Descriptive\
**Writing standard:** ASD-STE100 (Simplified Technical English)

## 1. What this adds

This page describes the quadrotor in the repository. It has two models, two controller blocks, and two reference types.

| Item | Where |
|---|---|
| Own model, 1 kg, robot `quadrotor` | `robots/quadrotor/quadrotor.xml` |
| Skydio X2 from MuJoCo Menagerie, robot `x2` | `robots/skydio_x2/` (vendored) |
| Controller block `QuadrotorCascade` | `controllers/quadrotor.py` |
| Controller block `GeometricSE3` | `controllers/quadrotor_se3.py` |
| Waypoint reference `Waypoints` | `scenarios/__init__.py` |
| Path reference `Lissajous` (circle, figure-eight) | `scenarios/__init__.py` |
| Courses of hoops and pillars, and the planner | `planning/course.py` |
| Minimum-snap paths | `planning/minsnap.py` |
| Scenarios `quadrotor.waypoints`, `quadrotor.circle`, `quadrotor.figure8`, `x2.waypoints` | `scenarios/` |
| Site-motor support | `plant.py`, `_read_site_motor` |
| Tests | `tests/test_quadrotor.py` |

## 2. Dynamics model

MuJoCo simulates the drone as one rigid body with a free joint. The state is the position, the orientation quaternion, the world linear velocity and the body angular velocity. MuJoCo gives the full 6-DoF rigid-body equations, with gravity. The integrator is `implicitfast`.

The rotors are not simulated. Each rotor is a **motor on a site**. A motor applies a force along the site z axis and a reaction torque about the body z axis:

- The command is the thrust of the rotor in N. The XML limits it to 0 to 8 N (own model) or 0 to 13 N (X2).
- The yaw torque is `c` times the thrust. `c` is the last number of the `gear` attribute. Its sign is the spin direction of the rotor.
- By default the thrust follows the command in the same tick. `lab.motor_lag(tau_s)` adds a first-order lag to each motor. There is no rotor speed and no battery model.
- The own model has no drag. The X2 model sets air density and viscosity, so MuJoCo adds its body-level fluid drag.

The plant accepts a site motor only if its `gear` is `0 0 g 0 0 c` and its dynamics are none or `filterexact`. The command unit is `N`. The actuator kind still comes from the MJCF.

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

**Motor limits.** A wanted wrench can need a thrust below 0 or above the limit. By default each motor is clipped alone, which changes all four parts of the wrench. With `tilt_first=True` the motors keep roll and pitch. The total thrust moves to make room for them, and yaw gets what is left (`allocate`). Yaw costs the most motor range, because the reaction torque per newton is small, and yaw does not move the drone.

**Integral.** Feedback without an integral term holds a steady force, such as wind, with a steady offset. `ki` adds the integral of the position error: `a = a - ki * integral(p - p_ref)`. The block limits this part to 3 m/s^2. `ki` is 0 by default.

## 5. The SE(3) controller

`GeometricSE3` is the tracking controller of Lee, Leok and McClamroch, "Geometric tracking control of a quadrotor UAV on SE(3)" (CDC 2010, arXiv 1003.2005). It reads `ref_flat`. The paper has the z axis down. The equations here have z up.

Let `x` be the position, `v` the world velocity, `R` the body-to-world matrix, `W` the body angular velocity, and `x_d` the path. The errors are `e_x = x - x_d` and `e_v = v - v_d`.

1. **Force.** `F = -k_x e_x - k_v e_v + m g z + m a_d`. The total thrust is `f = F . (R z)`. The option `ki` subtracts `ki * integral(e_x)` from `F`, with a limit of 3 m/s^2 on `ki * integral(e_x) / m`. The paper does not have this term.
2. **Wanted attitude.** `b3 = F / |F|`. With the heading `h`, `b2 = (b3 x h) / |b3 x h|` and `b1 = b2 x b3`. Then `R_c = [b1, b2, b3]`.
3. **Wanted rates.** `W_c = vee(R_c^T R_c')` and `W_c' = vee(R_c^T R_c'' - W_c^ W_c^)`, where `^` gives the skew matrix of a vector. `R_c'` and `R_c''` need `F'` and `F''`, which hold the acceleration and jerk of the drone. The block takes both from the model of the drone, not from a sensor. The model uses a thrust inside the motor range. With a negative thrust in the model, the SE(3) block did not recover from a tilt of 150 degrees.
4. **Errors.** `e_R = 1/2 vee(R_c^T R - R^T R_c)` and `e_W = W - R^T R_c W_c`.
5. **Moment.** `M = -k_R e_R - k_W e_W + W x J W - J (W^ R^T R_c W_c - R^T R_c W_c')`.

The default gains are `k_x = 8 m`, `k_v = 4 m`, `k_R = 60 J_x` and `k_W = 12 J_x`. They give the same small-signal roll, pitch and position response as the cascade. The paper uses one `k_R` for all axes, so the yaw gain per inertia is half that of the cascade.

How it differs from the cascade:

| | `QuadrotorCascade` | `GeometricSE3` |
|---|---|---|
| Speed and tilt limits | yes | none |
| Waypoints | yes | no, it needs a path with derivatives |
| Wanted rates | from the path only, thrust axis only | from the closed loop, all three axes |
| Motor limits | clip, by default | tilt first, by default |

The option `max_tilt_rad` bounds the angle of `F` from the vertical, as the cascade does. It also sets `min_lift` to 0.2 if that is not given. The time derivatives of the bounded force follow the bound, so the wanted rates stay correct. The default is off.

The paper assumes that any thrust and torque are possible. Motor limits are not in it.

The option `min_lift` keeps the upward part of `F` at or above `min_lift * m g`. Without it, a drone that climbs fast after a push gets a force that points down, and the law turns it upside down. The paper does not have this option, and the default is off.

The force must not be zero or lie along the heading, or `R_c` has no value. [The comparison](../experiments/quadrotor_se3/NOTES.md) flies both controllers on the same paths and from a large tilt.

## 6. Planning a path through a course

A course is hoops to fly through and pillars to avoid, at known positions. `plan(course, speed)` returns a path with the position and four derivatives, the input of both controllers.

1. **Gates.** Each hoop gives three points: 0.5 m before it, its center and 0.5 m after it, along its normal. Thus the drone crosses the ring square.
2. **A way around.** A* searches a grid of 0.2 m cells from one gate to the next. A cell is free if a sphere of 0.25 m around the drone keeps 0.1 m from each pillar and ring. Straight legs then replace chains of cells where the sight line is free.
3. **A smooth curve.** `min_snap` fits one polynomial of degree 7 to each leg. It keeps the integral of squared snap as low as possible, with the position fixed at each point, rest at both ends and continuous derivatives to the fourth. Snap sets how fast the motors must change, so a low snap is a calm command (Mellinger and Kumar, 2011).
4. **Repair.** A smooth curve can swing wide at a corner. If it comes within 0.05 m of an obstacle, the planner adds the middle of that leg as one more point and solves again (Richter, Bry and Roy, 2013).
5. **Time.** With only `speed`, one stretch of the whole time makes that the fastest point. With `accel`, `tune_times` also changes one leg time at a time while the flight gets shorter inside both limits and the path stays clear. `turn` limits the angular acceleration that the thrust axis needs, which follows from the acceleration, jerk and snap.

The planner knows the drone only as a sphere and two or three limits. It does not model the motor lag or the delay.

## 7. Results

Each run flies a 20 s waypoint scenario. The error is the distance to the waypoint at the end of each 4 s hold.

| Robot | Seeds | Largest hold error | Check |
|---|---|---|---|
| `quadrotor` | 0, 1, 2 | below 5 cm (about 1.5 cm in seed 0) | `test_cascade_holds_each_waypoint` |
| `quadrotor` with 0.2 kg payload | 0 | altitude within 2 cm at the end | `test_cascade_carries_a_payload` |
| `x2` | 0, 1, 2 | below 3 cm (2.9 cm measured) | `test_cascade_flies_the_menagerie_skydio_x2` |

A nonzero seed draws a start offset of up to 5 cm and 5 degrees of yaw. It also permutes the waypoint order.

An earlier version of the X2 test passed the principal-frame inertia. That gave roll and pitch 1.4 to 1.7 times the set attitude gain, and the hold error was below 1 cm.

For paths, [the tracking experiment](../experiments/quadrotor_tracking/NOTES.md) measures the error for each feedforward level and the top speed on a circle.

[The limits experiment](../experiments/quadrotor_limits/NOTES.md) adds motor lag, control delay, wind, payload, pushes and sensor noise. With 30 ms of lag, 10 ms of delay and noise, the top speed on the figure-eight at 10 cm RMS error is 4.28 m/s for the cascade and 5.27 m/s for SE(3).

[The course experiment](../experiments/quadrotor_hoops/NOTES.md) flies random courses of 3 hoops and 8 pillars with the same lag, delay and noise. At 2 m/s both controllers fly 30 of 30 without a touch. With a time for each segment and the limits 4 m/s, 8 m/s^2 and 60 rad/s^2, 30 new courses give 30 clean flights for the cascade and 27 for SE(3), at a median of 5.1 s.

## 8. Limits

- The scenarios have ideal motors. Only the limits experiment adds lag.
- With the default `ki = 0`, a constant disturbance, such as wind, leaves an offset.
- The scenario runner `drive` does not apply scenario pushes. The limits experiment uses `lab.rollout` for pushes.
- There is no estimator. The controller reads the exact state, or in the limits experiment the state with white noise.
- The block has no tuning for other drones. The gains work for the two models above.
- The tilt limit can lock the drone into a large orbit on a fast path. See the tracking experiment.
- The yaw stays at zero, and the feedforward leaves out the rotation about the thrust axis.
