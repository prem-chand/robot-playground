# Quadrotor courses: hoops and pillars at known positions

Run: `uv run --extra dev --extra viz python experiments/quadrotor_hoops/run.py`. Numbers: `result.json`.

## Question

Can the drone fly through 3 hoops in order, between 8 pillars, without a touch? How fast can it do so? The positions of all objects are known. The drone has no camera yet.

## Method

A course is 3 hoops of 0.5 m radius and 8 pillars, drawn from a course number. `planning/course.py` finds a way with A* on a grid and makes it smooth with a minimum-snap curve. The whole path is then stretched or squeezed in time to set its fastest speed. Both controllers follow it with a tilt limit of 1.2 rad. The motors lag by 30 ms, the control is 10 ms late and the sensors are noisy, as in [the limits experiment](../quadrotor_limits/NOTES.md). A flight is clean if MuJoCo finds no contact between the drone and the course or floor, the drone passes each hoop in order and it ends at the goal. The pass mark of this stage is 9 clean flights of 10.

Courses 100 to 129 were used to develop the planner. The results use courses 0 to 29.

## Prediction (recorded 2026-12-23, before the run)

`run.py --predict` reads only the planned paths.

- A smooth path through the hoops that ignores the pillars hits one on 12 of 30 courses.
- The number of courses whose path needs more than 1.2 rad of tilt or more than 32 N of thrust:

| Fastest speed | 2 m/s | 3 m/s | 4 m/s | 5 m/s | 6 m/s |
|---|---|---|---|---|---|
| Paths outside the limits, of 30 | 0 | 3 | 12 | 27 | 30 |

Claude's prediction is that both controllers fly the other courses clean: 30, 27, 18, 3 and 0 of 30. Some paths outside the limits may still fly clean, because a short saturation need not push the drone into anything.

Claude's guess for a 1 N side wind at 2 m/s: without the integral gain, 24 of 30 for the cascade and 18 for SE(3), which has the larger wind offset. With `ki = 8`, 30 of 30 for both.

Before this note, Claude flew course 0 at 3 m/s once with each controller. Both flights were clean.

## Second prediction (recorded 2026-12-23, before the tuned timing flew courses 0 to 29)

One stretch for the whole path makes every part slow because of its hardest corner. `plan(course, speed, accel)` now also searches the time of each segment. It keeps the path clear and inside both limits, and the flight as short as it can find.

On the development courses 100 to 129, four pairs of limits gave these clean flights and median path times:

| Speed and acceleration limits | 4 m/s, 8 m/s^2 | 4, 10 | 5, 10 | 5, 14 |
|---|---|---|---|---|
| cascade, SE(3), of 30 | 29, 27 | 20, 22 | 15, 18 | 3, 6 |
| Median path time (s) | 5.08 | 4.61 | 4.53 | 3.85 |

Claude picked 4 m/s and 8 m/s^2. Claude predicts at least 27 of 30 clean for both controllers on courses 0 to 29, with a median path time near 5.1 s.

## Third prediction (recorded 2026-12-23, before courses 30 to 59 flew)

On courses 0 to 29 the tuned timing flew 28 (cascade) and 26 (SE(3)) clean. SE(3) missed the second prediction by one. Some tuned paths ask the thrust axis for up to 327 rad/s^2 of angular acceleration. The motors can give about 160. The demand comes from places where the path asks for little thrust, so the axis must swing fast. `plan(..., turn=...)` now limits it. On the development courses a limit of 60 rad/s^2 gave 30 of 30 for both controllers at a median of 5.08 s, and 30 rad/s^2 gave 30 of 30 at 5.36 s. Claude picked 60.

This fix came from looking at courses 0 to 29, so they cannot test it. Courses 30 to 59 have not flown. Claude predicts at least 29 of 30 clean for both controllers there with the turn limit, and fewer without it.

## Result

`result.json` has all numbers. A flight is one course. The course number also seeds the sensor noise.

**The pass mark is met.** At 2 m/s both controllers fly 30 of 30 courses clean. The median path takes 8.55 s.

**One stretch for the whole path fails as the speed rises.** Courses 0 to 29, clean flights of 30:

| Fastest speed | 2 m/s | 3 m/s | 4 m/s | 5 m/s | 6 m/s |
|---|---|---|---|---|---|
| Median path time (s) | 8.55 | 5.70 | 4.28 | 3.42 | 2.85 |
| Predicted | 30 | 27 | 18 | 3 | 0 |
| cascade | 30 | 24 | 8 | 0 | 0 |
| SE(3) | 30 | 26 | 16 | 2 | 0 |

The prediction was close for SE(3). The cascade did worse than predicted at 4 m/s.

**A time for each segment is faster.** New courses 30 to 59, with limits of 4 m/s and 8 m/s^2:

| Path | Median time (s) | cascade | SE(3) |
|---|---|---|---|
| 3 m/s, one stretch | 5.75 | 23 | 28 |
| A time for each segment | 5.11 | 27 | 23 |
| And a limit of 60 rad/s^2 on rotation | 5.11 | 30 | 27 |

The third prediction was at least 29 for both. SE(3) got 27.

On courses 0 to 29, the timing without the rotation limit gave 28 (cascade) and 26 (SE(3)) at 5.03 s. The second prediction was at least 27 for both.

**A side wind of 1 N at 2 m/s** (courses 0 to 29):

| | cascade | SE(3) |
|---|---|---|
| No integral gain | 30 | 27 |
| `ki = 8` | 30 | 30 |

Claude guessed 24 and 18 without the gain. The courses have more room than Claude assumed.

## Outside proof

MuJoCo finds the contacts from the real geoms of the drone. The planner uses a different test, a sphere around the drone. The two share no code.

## Surprises

- The paths that the timing search finds need more care than their speed suggests. With no limit on rotation, one path asked the thrust axis for 327 rad/s^2.
- SE(3) tracks more closely than the cascade on the new courses (RMS 7 cm and 10 cm), but it touches more often. On courses 34, 44 and 47 it was 35 to 43 cm off the path at the touch, where the plan left 22 to 30 cm. A tilt limit does not change these. Claude infers that the phases of low thrust cause them, because the motors then have little room to turn the drone. Claude did not test this.

## Limits

- All positions are known. Stage 3 must take them from a camera.
- The path is planned once, before the flight. The drone does not plan again.
- A* on a grid and a coordinate search find a good path and good times, not the best ones.
- The course has one kind of hoop and one kind of pillar. Hoops stand upright.
- The lag, delay and noise values are assumed.

## Next extension

Add a lowest thrust to the limits of the planner. Then start stage 3: find the hoops and pillars with an onboard camera.
