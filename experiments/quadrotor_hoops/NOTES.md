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
