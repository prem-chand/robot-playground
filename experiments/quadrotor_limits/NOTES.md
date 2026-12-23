# Quadrotor limits: motor lag, delay, wind, payload, pushes and noise

Run: `uv run --extra dev --extra viz python experiments/quadrotor_limits/run.py`. Numbers: `result.json`.

## Question

The earlier drone experiments had ideal motors, exact state and still air. How much motor lag and control delay can each controller take? What do wind, an unknown payload, a push and sensor noise cost? Which of these needs a fix?

## Prediction (recorded 2026-12-22, before the run)

A linear model of one horizontal axis gives these numbers. `run.py --predict` prints them without a simulation.

| | cascade | SE(3) |
|---|---|---|
| Largest motor lag that still settles (ms) | 143.5 | 116.3 |
| Largest control delay (ms) | 98.7 | 69.1 |
| Largest delay with 30 ms of lag (ms) | 72.7 | 44.5 |
| Offset in a steady 1 N wind (cm) | 12.5 | 24.2 |
| Drop with an unknown 0.2 kg payload (cm) | 24.5 | 24.5 |
| Peak distance after a 1 N s push (cm) | 28.6 | 29.7 |
| Figure-eight at 2 m/s, 30 ms lag, 10 ms delay, RMS (cm) | 0.11 | 0.10 |

- SE(3) takes less lag and delay than the cascade. Its wanted rates feed the state back a second time, which raises the loop gain at high frequency.
- Claude's guess for the figure-eight with lag, delay and noise: under 3 cm for both, so inside the stage target of 10 cm.
- Claude's guess for the largest push that the drone recovers from, clean: about 8 N s for the cascade and 6 N s for SE(3).

The wind rows were not blind. A test of the new integral gain ran first and showed 12.5 cm and 24 cm. Claude derived the SE(3) value after it saw that number. Nothing else in the table had run.

The lag of 30 ms, the delay of 10 ms and the noise levels are assumed values. They are not from a real drone. Noise (standard deviation, new every tick): position 5 mm, velocity 0.02 m/s, attitude 0.005 rad, gyro 0.01 rad/s.

## Second prediction (recorded 2026-12-22, after the first run)

The first run showed that the figure-eight target of 10 cm at 2 m/s is easy: the error is under 0.4 cm with lag, delay and noise together. So the next measurement is the top speed at 10 cm RMS. The cascade gets its best settings (tilt limit 1.2 rad, roll and pitch first). `run.py --predict` gives the linear model, which ignores the motor limits: cascade 4.59 m/s, SE(3) 7.49 m/s. Claude's guess with the limits: 4 m/s for the cascade and 4.5 m/s for SE(3).

The first push test asked for the largest push after which the drone is back within 10 cm in 8 s. The cascade did not crash at any push that was tried. It only took longer to come back, so that number measured the time window. The new test gives the peak distance and the return time for 5 to 30 N s. It also adds the cascade with a tilt limit of 1.2 rad. This part is not blind: Claude flew one seed of each before this note, and it showed that the 0.5 rad limit causes most of the slow return. Claude's earlier guesses (8 N s for the cascade, 6 N s for SE(3)) were wrong: SE(3) is the better of the two after a push.

## Third prediction (recorded 2026-12-22, before the fix ran)

The push test showed SE(3) on the floor. After a large push the drone climbs, and the law then wants a force that points down. It turns the drone over, 1 m above the floor. The new option `min_lift = 0.2` keeps the upward part of the force at 20% of the weight or more, as the cascade does. Claude expects no crash at 5 to 20 N s, with or without lag, delay and noise. Claude does not know what happens at 30 N s with them.

## Fourth prediction (recorded 2026-12-23, before the tilt limit flew a push)

SE(3) now takes `max_tilt_rad`, which bounds the angle of the wanted force as the cascade does. Claude expects no crash with a limit of 1.2 rad at any push from 5 to 30 N s, with or without lag, delay and noise.

## Result

All numbers are medians of 5 seeds. `result.json` has them.

**The linear model holds.** Each measured limit is within 6% of the prediction.

| | cascade: predicted | cascade: measured | SE(3): predicted | SE(3): measured |
|---|---|---|---|---|
| Largest motor lag (ms) | 143.5 | 140.6 | 116.3 | 114.1 |
| Largest delay (ms) | 98.7 | 96 | 69.1 | 68 |
| Largest delay with 30 ms of lag (ms) | 72.7 | 70 | 44.5 | 42 |
| Offset in a 1 N wind (cm) | 12.5 | 12.5 | 24.2 | 24.1 |
| Drop with a 0.2 kg payload (cm) | 24.5 | 24.5 | 24.5 | 24.5 |
| Peak after a 1 N s push (cm) | 28.6 | 29.2 | 29.7 | 29.8 |

**The integral gain removes the steady offsets.** With `ki = 8` the offset in wind and the drop with a payload are 0.0 cm. The peak after a push stays the same. The figure-eight error rises from 0.26 to 0.33 cm.

**The figure-eight at 2 m/s is easy.** The stage target was 10 cm RMS.

| RMS error (cm) | clean | lag 30 ms | delay 10 ms | noise | all three |
|---|---|---|---|---|---|
| cascade | 0.12 | 0.18 | 0.13 | 0.19 | 0.26 |
| SE(3) | 0.13 | 0.18 | 0.14 | 0.19 | 0.25 |

**Top speed at 10 cm RMS on the figure-eight (m/s).** The cascade has a tilt limit of 1.2 rad and keeps roll and pitch first.

| | cascade | SE(3) |
|---|---|---|
| Clean | 4.98 | 5.80 |
| Lag, delay and noise | 4.28 | 5.27 |
| Linear model with lag and delay | 4.59 | 7.49 |
| Claude's guess | 4.0 | 4.5 |

**Large pushes, with lag, delay and noise.** Each cell is the peak distance and the time until the drone stays within 10 cm.

| Push | cascade | cascade, tilt 1.2 | SE(3) | SE(3), min lift |
|---|---|---|---|---|
| 5 N s | 3.2 m, 3.3 s | 1.7 m, 2.5 s | 1.5 m, 1.5 s | 1.5 m, 1.5 s |
| 10 N s | 11.0 m, 8.2 s | 4.6 m, 3.5 s | 3.4 m, 2.5 s | 3.4 m, 2.5 s |
| 20 N s | 40.7 m, 24.9 s | 13.5 m, 8.4 s | 10.1 m, 3.3 s | 9.8 m, 3.3 s |
| 30 N s | 89.0 m, 50.9 s | 26.5 m, 15.2 s | hit the floor, 5 of 5 | hit the floor, 5 of 5 |

**`min_lift` is only a partial fix.** Without lag, delay and noise:

| Crashes of 5 | cascade (both) | SE(3) | SE(3), min lift |
|---|---|---|---|
| 5 and 20 N s | 0 | 0 | 0 |
| 10 N s | 0 | 1 | 0 |
| 30 N s | 0 | 1 | 5 |

**A tilt limit is the full fix.** With `max_tilt_rad = 1.2`, SE(3) did not crash at any push from 5 to 30 N s, with or without lag, delay and noise (40 flights). It drifts farther than without a limit: at 30 N s with lag, delay and noise, 26.8 m at the peak and 6.5 s to come back. The fourth prediction held.

At 10 N s the SE(3) drone turned over, and `min_lift` stops that. A trace shows the upward part of the wanted force below zero just before the turn. At 30 N s `min_lift` makes SE(3) worse. The drone then tilts to 90 degrees with all motors at the limit, loses height and hits the floor. SE(3) needs a limit on tilt, as the cascade has, and not only a lift floor. Both options stay off by default.

The third prediction held: no crash at 5 to 20 N s.

The cascade is slow to return for two reasons. The tilt limit of 0.5 rad limits the braking to 5.4 m/s^2. The position layer limits the wanted speed to 2 m/s. A check outside `run.py` (clean, one seed, tilt 1.2, 30 N s) raised that limit to 10 m/s. The return time fell from 16.2 to 7.5 s.

A 30 N s push changes the speed of this 1 kg drone by 30 m/s. It is a stress test, not an expected event.

## Outside proof

The linear model uses only the gains. It finds the lag limit from the roots of a polynomial and the delay limit from the phase margin. The MuJoCo runs agree with it within 6%. The bisection step is 1.6 ms for lag and 2 ms for delay.

## Surprises

- The stage target was too easy. At 2 m/s the path is slow compared with the control loops, so 30 ms of lag adds less than 0.1 cm.
- SE(3) takes less delay than the cascade, but it flies faster with lag, delay and noise, and it returns sooner after a push. It can also turn over and crash, which the cascade never did.
- The linear model puts the top speed of SE(3) at 7.49 m/s. MuJoCo gives 5.27 m/s. The model has no motor limits. Claude infers that those limits set the top speed.
- MuJoCo has an error of 0.12 cm with no lag, delay or noise. The linear model has zero. Claude did not find the cause.

## Limits

- The lag, delay and noise values are assumed. The noise is white, and there is no estimator.
- The controller knows the mass and inertia exactly, except in the payload test.
- The wind is a constant force along x. It has no gusts.
- The defaults of the two controllers did not change.

## Next extension

Stage 2: plan paths through hoops and around obstacles at known positions.
