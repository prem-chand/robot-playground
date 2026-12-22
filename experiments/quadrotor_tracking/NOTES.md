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
