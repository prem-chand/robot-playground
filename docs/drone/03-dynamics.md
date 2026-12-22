# Dynamics: how thrust moves the drone

**Question: given the four rotor thrusts, how does the state change?**

## The idea in plain words

The simulator treats the drone as **one rigid body**. Three things act on it.

1. Gravity pulls it down.
2. Each rotor pushes along the body z axis, at the place where the rotor sits.
3. Each spinning rotor twists the body a little, against the direction of its spin.

The four pushes together can do only four things: lift, roll, pitch and yaw. The drone cannot push sideways. To move sideways it must first tilt, so that the lift points a little to the side.

The rotors themselves are not simulated. A rotor is a force at a point, and it changes the instant the command changes.

## Equations of motion

Let $m$ be the mass, $J$ the inertia matrix, $g$ the acceleration of gravity and $T = f_0 + f_1 + f_2 + f_3$ the total thrust. The translation of the centre of mass follows Newton:

```{math}
:label: translation

m \ddot p = -m g \hat z + T \, R \hat z + F_{drag}
```

The rotation follows Euler, in the body frame:

```{math}
:label: rotation

J \dot \omega + \omega \times J \omega = \tau + \tau_{drag}
```

The attitude changes with the angular velocity, where $\otimes$ is the quaternion product:

```{math}
:label: attitude

\dot q = \tfrac12 \, q \otimes (0, \omega)
```

MuJoCo solves these equations. The repository does not implement them again.

## From four thrusts to force and torque

Rotor $i$ sits at $(x_i, y_i)$ in the body frame. Its thrust makes a torque because it acts away from the centre. Its spin makes a second torque about the z axis, equal to $c_i f_i$. The sign of $c_i$ gives the spin direction.

```{math}
:label: mixing

\begin{bmatrix} T \\ \tau_x \\ \tau_y \\ \tau_z \end{bmatrix}
=
\begin{bmatrix}
1 & 1 & 1 & 1 \\
y_0 & y_1 & y_2 & y_3 \\
-x_0 & -x_1 & -x_2 & -x_3 \\
c_0 & c_1 & c_2 & c_3
\end{bmatrix}
\begin{bmatrix} f_0 \\ f_1 \\ f_2 \\ f_3 \end{bmatrix}
```

## The model file

The model file states all of this. Each rotor is a `motor` on a `site`, which is a named point on the body. The `gear` attribute is `0 0 1 0 0 c`: a force of 1 N along z and a torque of $c$ N m about z, for each newton of command.

```{literalinclude} ../../src/robot_pg/robots/quadrotor/quadrotor.xml
:language: xml
:start-at: <actuator>
:end-before: <keyframe>
```

## The two drones

```{include} _generated/models.md
```

The inertia values are about the body x, y and z axes.

The two models differ in two more ways.

- **Integrator.** The own model uses MuJoCo's `implicitfast` integrator with a 2 ms step. The X2 file names no integrator, so it uses the default `Euler` with a 10 ms step.
- **Centre of mass.** On the own model, the body origin is the centre of mass. On the X2, the centre of mass is 5.4 cm above the origin, and `base_pos` reports the origin.

## Drag

The own model has no drag, so $F_{drag} = 0$ and $\tau_{drag} = 0$.

The X2 file sets the density and viscosity of air. MuJoCo then applies its [inertia-box model](https://mujoco.readthedocs.io/en/stable/computation/fluid.html). It replaces the body with a box that has the same mass and inertia. For each axis $i$ of that box, with half sizes $r$, air density $\rho$ and viscosity $\beta$:

```{math}
:label: drag

F_i = -2 \rho \, r_j r_k \, |v_i| v_i \; - \; 6 \pi \beta \, \bar r \, v_i ,
\qquad \bar r = \tfrac13 (r_x + r_y + r_z)
```

This is a rough model of a real airframe. It has no rotor drag, which is the largest drag on a real quadrotor at speed.

## What the model leaves out

- **Motor lag.** A real rotor needs tens of milliseconds to change speed.
- **Rotor effects.** There is no rotor speed, rotor drag, gyroscopic torque or ground effect.
- **Battery.** The thrust limit does not fall during a flight.
- **Contact.** On the own model, only the landing plate touches the floor. The arms and rotors pass through things.

## Check: does the simulator obey the equations?

Each test below has an answer that you can work out by hand from {eq}`translation` to {eq}`mixing`. The thrusts are fixed, with no controller, and the own model starts level.

```{include} _generated/dynamics_checks.md
```

The free fall matches the stepped value, not the continuous one. The integrator moves in steps of 2 ms, and this shifts the result by 1 cm in 1 s.

```{figure} figures/dynamics_checks.png
:alt: Three plots where the MuJoCo curve and the hand equation lie on each other.

MuJoCo and the hand equations for free fall, yaw and roll.
```

The drag on the X2 matches {eq}`drag`:

```{include} _generated/drag.md
```

```{figure} figures/drag.png
:alt: Drag force against speed for three directions, with the equation on top of each curve.
:width: 75%

Drag on the X2 against speed. The drag is small at the speeds of the waypoint flights, which peak at about 2 m/s.
```

Next, {doc}`04-control` chooses the four thrusts that bring the drone to a target.
