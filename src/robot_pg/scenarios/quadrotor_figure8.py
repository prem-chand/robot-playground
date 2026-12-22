from robot_pg.scenarios import Lissajous, Scenario

# 3 m by 1.5 m. The peak speed is 2 m/s.
SCENARIO = Scenario(
    "quadrotor.figure8",
    16.0,
    Lissajous((0.0, 0.0, 1.0), (1.5, 0.75, 0.0), (1, 2, 1), (0.0, 0.0, 0.0), 6.664),
)
