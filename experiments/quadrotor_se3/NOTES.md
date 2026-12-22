# Quadrotor: the SE(3) controller against the cascade

Run: `uv run --extra dev --extra viz python experiments/quadrotor_se3/run.py`. Numbers: `result.json`.

## Question

How does the tracking controller of Lee, Leok and McClamroch compare with `QuadrotorCascade` on fast paths, and from a large tilt? What does a motor limit cost each of them?

## Prediction (recorded 2026-12-22, before the run)

- Figure-eight, fastest speed with an RMS error below 10 cm: SE(3) with tilt first at least 4.5 m/s. SE(3) with clip about 3.5 m/s. The cascade about 3.5 m/s with either allocation.
- Recovery with clip: SE(3) recovers up to 90 degrees and fails from 150 degrees. Its thrust goes negative when the drone is upside down, and clipping then removes the torque.
- Recovery with tilt first: SE(3) recovers from all angles up to 175 degrees and loses less than 2 m.
- Recovery of the cascade (tilt limit 0.5 rad): up to 120 degrees.

The circle was not blind. Claude flew it at 1 to 5 m/s while it wrote the controller. With clip, SE(3) tracked to 3.2 m/s within 4 mm and failed at 3.6. With tilt first it tracked 5 m/s within 1 cm. The cascade reached 3.25 m/s. The figure-eight and the recovery had not run.
