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

## Setup

- Robot `quadrotor`: 1 kg, four motors of 0 to 8 N, 500 Hz, no drag, no motor lag, exact state.
- `cascade`: `QuadrotorCascade` with all four derivatives (`feedforward=4`). On the paths its tilt limit is 1.4 rad. In the recovery it keeps the default 0.5 rad.
- `SE(3)`: `GeometricSE3` with its default gains.
- `clip` clips each motor alone. `tilt first` keeps roll and pitch, then thrust, then yaw.
- Paths: the circle of radius 1 m and the figure-eight of 3 m by 1.5 m. The speed is the fastest speed on the path. Error: RMS over the last two periods.
- Recovery: start 5 m up, at rest, tilted. The reference is a hover at that point. Recovered means level, within 20 cm, at 8 s, with no floor contact.
- Seeds (5): on the paths, the start offset and yaw. In the recovery, the direction of the tilt.

## Result

![comparison](compare.png)

RMS error in mm, median of 5 seeds:

| Path | cascade | SE(3) |
|---|---|---|
| Circle 2 m/s | 4.7 | 2.4 |
| Circle 3 m/s | 58 | 3.8 |
| Figure-eight 2 m/s | 1.2 | 1.3 |
| Figure-eight 3 m/s | 7.8 | 2.4 |

The allocation does not change these rows.

Fastest speed in m/s with an RMS error below 10 cm (median of 5 seeds):

| Path | cascade, clip | cascade, tilt first | SE(3), clip | SE(3), tilt first |
|---|---|---|---|---|
| Circle | 3.25 | 3.25 | 3.34 | **5.22** |
| Figure-eight | 4.52 | 4.98 | 4.07 | **5.81** |

The motors allow 5.52 m/s on the circle.

Recoveries out of 5, and the median height lost in m:

| Start tilt (deg) | cascade, clip | cascade, tilt first | SE(3), clip | SE(3), tilt first |
|---|---|---|---|---|
| 30 | 5 (0.07) | 5 (0.07) | 5 (0.05) | 5 (0.05) |
| 60 | 5 (0.30) | 5 (0.30) | 5 (0.23) | 5 (0.22) |
| 90 | 5 (0.80) | 5 (0.65) | 5 (0.66) | 5 (0.53) |
| 120 | 0 | 5 (1.25) | 0 | 5 (1.08) |
| 150 | 0 | 5 (2.55) | 0 | 5 (2.18) |
| 175 | 0 | 0 | 0 | 0 |

## Outside proof

- **The paper.** `GeometricSE3` follows its equations. Two tests check them: the wanted attitude and its two derivatives match finite differences, and the drone takes the attitude that the path needs on a 2 m/s circle.
- **Speed bound.** The 5.22 m/s on the circle is 95% of the 5.52 m/s that the thrust of four motors allows.
- This experiment has no linear model or second implementation of the SE(3) law. That is weaker proof than in the tracking experiment.

## Surprise

1. **As the paper has it, with each motor clipped, SE(3) is no better than the cascade at its limit.** It reaches 3.34 m/s on the circle against 3.25, and 4.07 on the figure-eight against 4.52.
   - SE(3) holds the wanted attitude about all three axes. On a fast path that needs yaw torque, and a rotor gives little of it (0.016 N m per N).
   - When a motor reaches its limit, the clip changes roll and pitch too, and the drone falls.
   - With tilt first, it reaches 5.22 and 5.81 m/s. The price is the heading: it is off by up to 0.66 rad at 4.5 m/s (seed 0). A forward camera would look away.
2. **A negative thrust in the model stopped the recovery.** The first version used the wanted thrust in the model behind the wanted rates. That thrust is negative when the drone is upside down. SE(3) then did not recover from 150 degrees. With a thrust inside the motor range it does.
3. **The allocation decides the recovery, not the controller.** With clip, both fail from 120 degrees. With tilt first, both recover from 150.
4. **Nothing recovers from 175 degrees.** A likely cause (inferred, not tested): the attitude error `e_R` has the size of the sine of the angle. Near upside down it is small, so the torque is small, and the drone falls 5 m before it turns.
5. **Several predictions were wrong.** SE(3) with tilt first did not recover from 175 degrees. The cascade with clip stopped at 90 degrees, not 120. The cascade on the figure-eight reached 4.5 m/s, not 3.5.

## Next extension

- Add motor lag. A real rotor needs tens of milliseconds, and the recovery and the top speed both depend on fast thrust changes.
- Add sensor noise, wind and pushes.
- Test a log or half-angle attitude error for the 175 degree case.
