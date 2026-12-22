# Frames, state and notation

**Question: which numbers describe the drone, and in which directions are they measured?**

## Two frames

The **world frame** is fixed to the ground. Its z axis points up.

The **body frame** is fixed to the drone and turns with it. Its x axis points forward, its y axis points left, and its z axis points up through the rotors.

```{figure} figures/frames.png
:alt: Top view of the own model with four rotors in an X, the body axes and the spin of each rotor.
:width: 70%

The own model seen from above. The motors are numbered `m0` to `m3`. The value `c` is explained in {doc}`03-dynamics`.
```

## The state

Four quantities describe a rigid drone at one instant.

| Quantity | Symbol | Signal in the code | Size | Unit | Measured in |
|---|---|---|---|---|---|
| Position of the body origin | $p$ | `base_pos` | 3 | m | world frame |
| Attitude, as a quaternion $(w, x, y, z)$ | $q$ | `base_quat` | 4 | none | body to world |
| Linear velocity | $v^b = R^\top v$ | `base_linvel_body` | 3 | m/s | body frame |
| Angular velocity | $\omega$ | `base_angvel_body` | 3 | rad/s | body frame |

The input to the drone is the thrust of each rotor, $f = (f_0, f_1, f_2, f_3)$, in newtons. The code calls it `thrust`.

The controller also reads one target, `ref_position`, in the world frame. The text writes it as $p_{ref}$.

## Attitude as a matrix

A quaternion stores the attitude in 4 numbers. The equations use the rotation matrix $R$, a 3 by 3 matrix that turns a body vector into a world vector:

$$
a^{world} = R \, a^{body}
$$

The columns of $R$ are the body x, y and z axes, seen in the world frame. The third column, $R \hat z$, is the direction of the thrust. This fact drives the whole controller.

The code converts $q$ to $R$ like this:

```{literalinclude} ../../src/robot_pg/controllers/quadrotor.py
:language: python
:pyobject: _rotation
```

## Where the numbers come from

The simulator adds these signals to every model that has a free joint, which is a joint that lets a body move in all six directions. The controller reads the exact values. There is no sensor noise and no estimator.

MuJoCo stores the linear velocity in the world frame and the angular velocity in the body frame. The plant turns the linear velocity into the body frame before it publishes it. The controller turns it back with $v = R v^b$.

Next, {doc}`03-dynamics` shows how the thrusts change this state.
