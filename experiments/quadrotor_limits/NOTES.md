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
