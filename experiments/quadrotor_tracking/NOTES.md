# Quadrotor tracking: what each feedforward term buys, and the top speed

Run: `uv run --extra dev --extra viz python experiments/quadrotor_tracking/run.py`. Numbers: `result.json`.

## Question

The quadrotor follows a moving reference. How much tracking error does each derivative of the path remove when the controller gets it as feedforward? How fast can the drone fly a 1 m circle with an RMS error below 10 cm?

## Prediction (recorded 2026-12-22, before the speed sweep)

A linear model of one horizontal axis gives these numbers. `run.py --predict` prints them without a simulation.

- Speed bounds of the 1 m circle: 2.32 m/s at a tilt limit of 0.5 rad, 5.02 m/s at 1.2 rad, and 5.52 m/s from the four motors.
- RMS error below 10 cm, by level: position only up to 0.20 m/s, + velocity up to 0.89 m/s, + acceleration up to 1.57 m/s, + jerk up to 2.56 m/s. + snap has zero error in the model, so a bound stops it.
- Claude's guess for + snap: it reaches 90% of the bound that applies, 2.1 m/s at 0.5 rad and 4.5 m/s at 1.2 rad.
- Claude's guess for + jerk at 0.5 rad: the tilt limit stops it near 2.2 m/s, below the 2.56 m/s of the model.

These runs are not blind. Claude flew the circle at 0.5 to 2.2 m/s while it wrote the controller, and saw the errors there. No top-speed search and no figure-eight ran before this list.

## Setup

- Robot `quadrotor`: 1 kg, four motors of 0 to 8 N, 500 Hz, no drag, no motor lag, exact state.
- Controller: `QuadrotorCascade` with its default gains. The level sets how many derivatives of the path it reads: 0 (position only) to 4 (+ snap).
- Paths: `quadrotor.circle` (radius 1 m) and `quadrotor.figure8` (3 m by 1.5 m). The speed ramps up over 2 s.
- Error: the distance to the reference at the same instant, RMS over the last two periods.
- Seeds (5): each seed draws a start offset of up to 5 cm and 5 degrees of yaw. The error settles before the window, so the seeds agree closely.

## Result

![error against speed](error_vs_speed.png)

RMS error in m, median of 5 seeds. The number in brackets is the linear model. Tilt limit 0.5 rad.

| Path | position only | + velocity | + acceleration | + jerk | + snap |
|---|---|---|---|---|---|
| Circle 1 m/s | 0.492 (0.492) | 0.125 (0.126) | 0.025 (0.025) | 0.0026 (0.0021) | 0.0005 (0) |
| Circle 2 m/s | 0.967 (0.963) | **1.69** (0.528) | **1.38** (0.211) | 0.036 (0.035) | 0.0047 (0) |
| Figure-eight 1 m/s | 0.350 (0.350) | 0.066 (0.066) | 0.012 (0.012) | 0.0011 (0.0009) | 0.0003 (0) |
| Figure-eight 2 m/s | 0.689 (0.689) | 0.274 (0.273) | 0.096 (0.096) | 0.016 (0.015) | 0.0012 (0) |

Fastest 1 m circle in m/s with an RMS error below 10 cm:

| Tilt limit | position only | + velocity | + acceleration | + jerk | + snap |
|---|---|---|---|---|---|
| 0.5 rad (default) | 0.19 | 0.89 | 1.56 | 2.49 | 2.33 |
| 1.2 rad | 0.19 | 0.89 | 1.56 | 2.56 | 3.25 |
| Linear model | 0.20 | 0.89 | 1.57 | 2.56 | no limit |

![figure-eight paths](figure8_paths.png)

With position feedback only, the drone stays near the path but flies late. `figure8.mp4` shows the + snap flight.

## Outside proof

- **Linear model.** For one horizontal axis and small tilt, the drone is `x'' = g theta`. `run.py` puts the two control loops around it and reads the error from the transfer function. With all four derivatives the transfer function is 1, so the error is zero.
  - Where no limit acts, the simulation agrees within 1% at levels 0 to 2. At level 3 the errors are small (1 to 36 mm) and agree within 25%.
  - At level 4 the simulation keeps a small error. The model leaves out the 500 Hz hold, the large tilt, and the rotation about the thrust axis.
- **Speed bound.** A tilt of theta gives at most `g tan(theta)` of horizontal acceleration. A 1 m circle needs `v^2`, so v is at most 2.32 m/s at 0.5 rad and 5.02 m/s at 1.2 rad. The four motors allow 5.52 m/s.

## Surprise

1. **More feedforward made the 2 m/s circle worse.** With velocity or acceleration feedforward, the error is 1.4 to 1.7 m. With position only it is 0.97 m.
   - The cause is the 0.5 rad tilt limit. The speed ramp overshoots the limit, and the drone falls into a large orbit that it never leaves.
   - A second, good orbit exists at the same speed. With a ramp of 6 s or more the drone finds it: 0.216 m, the value of the linear model. A tilt limit of 0.8 rad also finds it, with a 2 s ramp.
   - Thus the flight depends on how the drone got to the speed. A planner for this controller must keep the path inside the limits on the way up too.
   - One fix did not work. It kept the acceleration of the path inside the tilt limit and scaled only the feedback. The orbit stayed (1.14 m), so the code does not have it.

![lock-up](lock_up.png)

2. **With + jerk, the drone beats the speed bound: 2.49 m/s against 2.32.** The tilt limit bounds the command, not the drone. At 2.49 m/s the drone tilts 0.56 rad (seed 0).
3. **With + snap, the drone stops far short of the bound at 1.2 rad: 3.25 m/s against 5.02.** At 3.2 m/s the motors are not saturated. The drone flies 7 cm low, and its attitude is up to 0.42 rad from the one the path needs, mostly about the thrust axis (seed 0).
   - The cause is in the feedforward. It gives the rate of the thrust axis only, and leaves out the turn about that axis. On a tilted circle that turn also moves the roll and pitch rates that the drone needs.
   - The SE(3) controller of Lee, Leok and McClamroch has the full terms. At 3.2 m/s its error is 4 mm, against 90 mm here. See [the comparison](../quadrotor_se3/NOTES.md).
4. **The predictions were low for + jerk and wrong for + snap.** The guess was 2.2 m/s for + jerk at 0.5 rad (measured 2.49). It was 2.1 and 4.5 m/s for + snap (measured 2.33 and 3.25).

## Next extension

- Add motor lag, sensor noise, wind and pushes, and find the top speed again.
