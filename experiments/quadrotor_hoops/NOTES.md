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
