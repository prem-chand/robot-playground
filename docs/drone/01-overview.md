# What the drone does

**Question: what can the drone do today, and how do you run it?**

## The short answer

The repository simulates two quadrotors in [MuJoCo](https://mujoco.org). Each one flies to a list of points in the air and holds at each point for 4 seconds. One controller flies both. The own model can also follow a moving target, which {doc}`05-tracking` covers.

| Robot name | What it is | Mass | Control rate |
|---|---|---|---|
| `quadrotor` | A simple model made for this repository | 1 kg | 500 Hz |
| `x2` | The Skydio X2 model from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) | 1.325 kg | 100 Hz |

The drone does not yet plan a path, avoid obstacles or use a camera. It reads its own state from the simulator.

## See it fly

The green ball marks the current waypoint.

**Own model**

```{video} video/quadrotor_waypoints.mp4
:width: 100%
:poster: _static/posters/quadrotor_poster.png
:muted:
```

**Skydio X2**

```{video} video/x2_waypoints.mp4
:width: 100%
:poster: _static/posters/x2_poster.png
:muted:
```

## Run it

Install [uv](https://docs.astral.sh/uv/) first. Then clone the repository.

```sh
git clone https://github.com/prem-chand/robot-playground.git
cd robot-playground
```

Look at the robot and at its flight task:

```sh
uv run robot-pg inspect quadrotor
uv run robot-pg inspect --scenario quadrotor.waypoints
```

Fly the tests. They check that both drones reach each waypoint.

```sh
uv run --extra dev pytest -q tests/test_quadrotor.py
```

Make the figures, videos and tables of this site again. The videos need OpenGL.

```sh
uv run --extra viz python docs/drone/make_figures.py
```

## The flight task

A scenario names a robot, a duration and a reference. The reference here is a list of waypoints. This is the whole task for the own model:

```{literalinclude} ../../src/robot_pg/scenarios/quadrotor_waypoints.py
:language: python
```

Each point is (x, y, z) in metres. A nonzero seed changes the start position and heading a little. It also changes the order of the points.

The repository also has two moving targets, `quadrotor.circle` and `quadrotor.figure8`. {doc}`05-tracking` covers them.

## Where the parts are

| Part | File under `src/robot_pg/` | Explained in |
|---|---|---|
| Own model | `robots/quadrotor/quadrotor.xml` | {doc}`03-dynamics` |
| Skydio X2 model | `robots/skydio_x2/` | {doc}`03-dynamics` |
| State that the simulator publishes | `plant.py` | {doc}`02-frames` |
| Controller | `controllers/quadrotor.py` | {doc}`04-control` |
| Second controller | `controllers/quadrotor_se3.py` | {doc}`05-tracking` |
| Flight tasks | `scenarios/quadrotor_waypoints.py`, `scenarios/x2_waypoints.py` | this chapter |

Next, {doc}`02-frames` names the directions and the numbers that describe the drone.
