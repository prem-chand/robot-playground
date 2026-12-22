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
