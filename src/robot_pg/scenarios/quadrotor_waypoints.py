from robot_pg.scenarios import Scenario, Waypoints

SCENARIO = Scenario(
    "quadrotor.waypoints",
    20.0,
    Waypoints(
        (
            (1.0, 0.0, 1.5),
            (1.0, 1.0, 1.5),
            (0.0, 1.0, 1.0),
            (0.0, 0.0, 1.0),
            (0.0, 0.0, 1.0),
        ),
        hold_s=4.0,
    ),
)
