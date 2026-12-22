# Control: choosing the four thrusts

**Question: the drone is at $p$ and should be at $p_{ref}$. Which thrusts get it there?**

## The idea in plain words

The drone can only push along its own z axis. So the controller thinks in this order.

1. **Position.** How fast should I move, and so which acceleration do I need?
2. **Tilt.** Which way must the thrust point to give that acceleration, and how strong must it be?
3. **Attitude.** Which torque turns the body to that direction?
4. **Mixer.** Which four thrusts give that total force and torque?

This is a **cascade**: each layer sets the target of the next one. The inner layers must react faster than the outer layers.

```{figure} figures/cascade.png
:alt: Block diagram with four layers, position, tilt, attitude and mixer.

The four layers. They all run once in each control step.
```

The code is one method, `QuadrotorCascade.step`. The sections below show it in order.

This chapter covers the waypoint case, where `feedforward` is `None`. The target is then a still point, so its velocity, acceleration, jerk and snap (`vel_ref`, `acc_ref`, `jerk_ref`, `snap_ref` in the code) are zero. {doc}`05-tracking` uses them.

## Position

The distance to the target sets a wanted velocity $v^*$. Its size is limited to $v_{max}$. The velocity error then sets a wanted acceleration $a$, and gravity is added so that the drone can hover.

$$
v^* = \mathrm{limit}\big(k_p (p_{ref} - p), \, v_{max}\big),
\qquad
a = k_v (v^* - v) + g \hat z
$$

The vertical part of $k_v (v^* - v)$ stays above $-0.8 g$. The thrust therefore never has to point down.

```{literalinclude} ../../src/robot_pg/controllers/quadrotor.py
:language: python
:start-at: rot = rotation
:end-before: flat =
:dedent:
```

## Tilt

The thrust should point along $a$. The horizontal part of $a$ is limited, so the drone never tilts more than $\theta_{max}$. The total thrust is the part of $a$ along the body z axis that the drone has now:

$$
T = m \, a \cdot (R \hat z), \qquad z_d = \frac{a}{\lVert a \rVert}
$$

The heading is held at zero. The wanted thrust axis $z_d$ and this heading fix the whole wanted attitude $R_d$.

```{literalinclude} ../../src/robot_pg/controllers/quadrotor.py
:language: python
:start-at: flat =
:end-before: e = 0.5
:dedent:
```

## Attitude

The attitude error is a vector. Its direction is the axis to turn about, and for small errors its length is the angle. The law is the geometric controller on rotations of [Lee, Leok and McClamroch (2010)](https://doi.org/10.1109/CDC.2010.5717652), in a reduced form.

$$
e_R = \tfrac12 \, \mathrm{vee}\big(R_d^\top R - R^\top R_d\big)
$$

$$
\tau = J \big(-k_R e_R - k_\omega \omega\big) + \omega \times J \omega
$$

The last term cancels the same term in {eq}`rotation`. For a waypoint, the wanted attitude has no rate, so `spin` and `spin_rate` in the code are zero.

```{literalinclude} ../../src/robot_pg/controllers/quadrotor.py
:language: python
:start-at: e = 0.5
:end-before: wrench =
:dedent:
```

## Mixer

The mixer solves {eq}`mixing` for the thrusts. The function `mixer` builds the matrix from the motor positions and inverts it once. The function `allocate` then keeps each thrust inside what the motor can give.

```{literalinclude} ../../src/robot_pg/controllers/quadrotor.py
:language: python
:start-at: wrench =
:end-before: def mixer
:dedent:
```

```{literalinclude} ../../src/robot_pg/controllers/quadrotor.py
:language: python
:pyobject: allocate
```

By default, `tilt_first` is off and each thrust is clipped alone. When one motor hits its limit, the four thrusts then no longer give the wanted force and torque. With `tilt_first` on, the block keeps roll and pitch first and gives yaw what is left. The results below use the default.

## The gains

| Gain | Symbol | Value |
|---|---|---|
| Position | $k_p$ | 2 1/s |
| Velocity | $k_v$ | 4 1/s |
| Largest speed | $v_{max}$ | 2 m/s |
| Largest tilt | $\theta_{max}$ | 0.5 rad |
| Attitude | $k_R$ | 60 1/s² |
| Body rate | $k_\omega$ | 12 1/s |

Both drones use these values. Only the mass, inertia, motor layout, thrust limit and control rate differ.

## What the gains mean

Close to the target, no limit is active. Each layer then acts like a damped spring. A spring has a natural frequency $\omega_n$, which says how fast it reacts, and a damping ratio $\zeta$, which says how much it swings.

| Loop | $\omega_n$ | $\zeta$ |
|---|---|---|
| Position, $\ddot p = k_v (k_p (p_{ref} - p) - \dot p)$ | $\sqrt{k_p k_v} = 2.8$ rad/s | $\tfrac12 \sqrt{k_v / k_p} = 0.71$ |
| Attitude, $\ddot \theta = k_R (\theta_d - \theta) - k_\omega \dot \theta$ | $\sqrt{k_R} = 7.7$ rad/s | $k_\omega / (2 \sqrt{k_R}) = 0.77$ |

To move up, the drone only changes its total thrust, so only the position loop acts. To move forward, it must tilt first, so both loops act in series. The attitude loop is only 2.7 times faster than the position loop. That is close enough for the delay to show.

## Result: a small step

The own model starts at rest. The target jumps 0.2 m. The plots compare MuJoCo with the linear equations above.

```{figure} figures/steps.png
:alt: Step responses up and forward. The forward step swings more, and the two-loop linear model matches it.

A step up matches the position loop alone. A step forward matches only when the attitude loop is included.
```

```{include} _generated/steps.md
```

The position loop alone overshoots by about 4 %. The attitude delay raises this to about 25 %.

## Result: the waypoint flights

Each number is the largest distance to a waypoint at the end of a 4 s hold, in centimetres.

```{include} _generated/waypoints.md
```

```{figure} figures/waypoints.png
:alt: Position in x, y and z against time for both drones, with the waypoints.

Seed 0. A waypoint 1 m away asks for more tilt than the limit allows, so the first part of each move is at a limit.
```

## Result: what it cannot reject

The controller has no integral term, which would add up a lasting error and push against it. A lasting disturbance therefore leaves a lasting offset. The size follows from the position layer, where $\hat m$ is the mass that the controller believes and $\Delta m$ is extra mass:

$$
e_{force} = \frac{F}{\hat m \, k_p k_v},
\qquad
e_{mass} = \frac{\Delta m \, g}{\hat m \, k_p k_v}
$$

```{include} _generated/disturbances.md
```

```{figure} figures/disturbances.png
:alt: A side force and an unknown payload each leave a constant offset at the predicted value.
:width: 80%

Both disturbances settle at the predicted offset.
```

## Limits of this controller

- With waypoints, it has no target velocity or acceleration, so it would lag behind a moving target.
- It reads the exact state, with no noise and no delay.
- It holds the heading at zero.
- It has no integral term.

Next, {doc}`05-tracking` moves the target.
