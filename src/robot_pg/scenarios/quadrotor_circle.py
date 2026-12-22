import math

from robot_pg.scenarios import Lissajous, Scenario

# Radius 1 m at 2 m/s. The path starts at the home position.
SCENARIO = Scenario(
    "quadrotor.circle",
    12.0,
    Lissajous((-1.0, 0.0, 1.0), (1.0, 1.0, 0.0), (1, 1, 1), (math.pi / 2, 0.0, 0.0), math.pi),
)
