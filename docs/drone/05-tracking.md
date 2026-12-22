# Trajectory tracking: following a moving target

**Question: how closely can the drone follow a moving target, and what makes it fail?**

## The idea in plain words

A waypoint stands still. A moving target does not. A controller that sees only the position of the target acts after an error appears, so the drone always flies late.

The fix is to tell the controller what the path does next. This is called **feedforward**. There are four things to tell, and each one is the rate of change of the one before.

| The path gives | What the drone can do with it |
|---|---|
| Velocity | Keep moving, and not brake toward the current point |
| Acceleration | Tilt before an error appears |
| Jerk | Turn the body at the right rate |
| Snap | Apply the right torque to change that rate |

The controller takes a level from 0 to 4. The level says how many of these it reads. All tracking results use the own model.

## The moving target

Each axis of the path is a sine wave. A path of this shape is called a Lissajous curve.

$$
p_i(t) = c_i + A_i \sin\big(h_i \, u(t) + \varphi_i\big)
$$

The centre is $c$, the size is $A$, and $h$ is a whole number that sets how often each axis repeats. The angle $u$ starts at rest and speeds up smoothly over 2 s. The path is smooth up to the snap, so each derivative is exact.

There are two paths: a circle with a radius of 1 m, and a figure-eight of 3 m by 1.5 m.

```{video} ../../experiments/quadrotor_tracking/figure8.mp4
:width: 100%
:muted:
```

The figure-eight at 2 m/s with all four derivatives.

## What feedforward adds to the controller

The velocity and the acceleration of the path enter the position layer of {doc}`04-control`:

```{math}
:label: ff-acc

a = k_v (v^* + v_{ref} - v) + a_{ref} + g \hat z
```

The jerk says how fast the thrust axis must turn. Let $F = a_{ref} + g \hat z$, let $j$ be the jerk, and let $z = F / \lVert F \rVert$. Then the rate of the axis and the angular velocity are:

$$
\dot z = \frac{j - (z \cdot j) \, z}{\lVert F \rVert},
\qquad
\omega_d = z \times \dot z
$$

The snap gives $\dot \omega_d$ in the same way. The attitude layer then damps the error in the rate, not the rate itself:

$$
\tau = J \big(-k_R e_R - k_\omega (\omega - R^\top \omega_d) + R^\top \dot \omega_d\big) + \omega \times J \omega
$$

```{literalinclude} ../../src/robot_pg/controllers/quadrotor.py
:language: python
:pyobject: _axis_motion
```

## What theory predicts

Take one horizontal axis and small tilt angles. The drone is then $\ddot x = g \theta$. With the two loops of the controller around it, the position follows the target through this transfer function:

$$
\frac{X(s)}{X_{ref}(s)} =
\frac{k_R k_v k_p \; [\, + \, k_R k_v s \; + \, k_R s^2 \; + \, k_\omega s^3 \; + \, s^4 \,]}
{s^4 + k_\omega s^3 + k_R s^2 + k_R k_v s + k_R k_v k_p}
$$

Level 0 keeps only the first term of the top line. Each level adds the next term. At level 4 the top and the bottom are equal, so the model has no error at all.

A second limit comes from the circle itself. A circle of radius $r$ at speed $v$ needs an acceleration of $v^2 / r$ toward its centre. A tilt of $\theta$ gives at most $g \tan \theta$.

$$
v \le \sqrt{g \, r \tan \theta_{max}}
$$

For the 1 m circle this is 2.32 m/s at the default tilt limit of 0.5 rad. The largest thrust of the four motors allows 5.52 m/s.

## Result: each derivative cuts the error

The error is the distance to the target at the same instant. The table gives the root mean square (RMS) of the error in metres, as the median of 5 seeds. The value in brackets is the linear model.

```{include} _generated/tracking_errors.md
```

```{figure} ../../experiments/quadrotor_tracking/error_vs_speed.png
:alt: Error against speed for the five levels, with the linear model as lines.
:width: 90%

Error against speed on the circle. The dots are MuJoCo and the lines are the linear model.
```

```{figure} ../../experiments/quadrotor_tracking/figure8_paths.png
:alt: Three figure-eight flights. With more feedforward the drone stays closer to the target.

The figure-eight at 2 m/s with levels 0, 2 and 4. Each black line joins the target and the drone at the same instant.
```

## Result: the top speed

This table gives the fastest 1 m circle, in m/s, with an RMS error under 10 cm.

```{include} _generated/tracking_speeds.md
```

## Where it breaks

### More feedforward can make it worse

At 2 m/s on the circle, levels 1 and 2 have a larger error than level 0. The speed ramp makes the drone ask for more than the 0.5 rad tilt limit. The drone then falls into a large orbit and stays there.

A good orbit also exists at the same speed. A slower ramp, or a higher tilt limit, finds it. This table gives the RMS error in metres at level 2.

```{include} _generated/tracking_ramps.md
```

```{figure} ../../experiments/quadrotor_tracking/lock_up.png
:alt: Position error over time. With a 2 s ramp it stays large, and with a 6 s ramp it stays small.
:width: 90%

The same speed and controller with two ramps.
```

The result of a flight thus depends on how the drone reached that speed. A planner must keep the path inside the limits during the start too.

### The tilt limit bounds the command, not the drone

At level 3 the drone passes the 2.32 m/s bound. The limit caps the tilt that the controller asks for. The drone itself can tilt further for a moment.

### Level 4 stops short at a high tilt limit

With a limit of 1.2 rad, level 4 stops far below the motor bound. The feedforward gives the turn of the thrust axis only. It leaves out the turn about that axis, which also matters on a tilted circle. The next controller has all the terms.

## A second controller: the full law on rotations

`GeometricSE3` follows the equations of [Lee, Leok and McClamroch (2010)](https://arxiv.org/abs/1003.2005). It reads all four derivatives, and it has no limit on speed or tilt. It builds the wanted attitude and both of its rates from the wanted force:

```{literalinclude} ../../src/robot_pg/controllers/quadrotor_se3.py
:language: python
:start-at: spin = _vee
:end-before: thrusts =
:dedent:
```

The paper assumes that any torque is possible. Real motors have limits, so the order of priority matters. With `clip`, each motor is cut off alone. With `tilt first`, the motors give roll and pitch first, then thrust, and yaw last ({doc}`04-control`).

The comparison gives the cascade all four derivatives and a tilt limit of 1.4 rad on the paths.

### Speed

The table gives the fastest speed in m/s with an RMS error under 10 cm.

```{include} _generated/se3_speeds.md
```

As the paper has it, with `clip`, the full law is about as fast as the cascade. It holds the heading on a fast path, which needs yaw torque, and a rotor gives little of it. With `tilt first` it gives up the heading and keeps the path.

### Recovery from a large tilt

The drone starts 5 m up, at rest and tilted. It must be level and back within 20 cm after 8 s. The table gives the number of seeds that recover, and the median height lost. The cascade keeps its 0.5 rad limit here.

```{include} _generated/se3_recovery.md
```

```{figure} ../../experiments/quadrotor_se3/compare.png
:alt: Error against speed for the four variants, and height lost in the recoveries.

Left: error against speed on the circle. Right: height lost in each recovery.
```

The priority order decides the recovery more than the controller does. No variant recovers from 175°.

## Limits of these results

- The state is exact. There is no noise, delay, wind or push.
- The motors have no lag. A real rotor needs tens of milliseconds, which would lower the top speed and the recovery.
- A linear model checks the cascade. `GeometricSE3` has no such second check. Its tests compare its rates with finite differences and fly it on a circle.

## Make the results again

```sh
uv run --extra dev --extra viz python experiments/quadrotor_tracking/run.py
uv run --extra dev --extra viz python experiments/quadrotor_se3/run.py
uv run --extra viz python docs/drone/make_figures.py tracking
```

The notes next to each script record what was predicted before the runs, and where the prediction was wrong.
