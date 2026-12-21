from robot_pg.scenarios import Scenario, Waypoints

SCENARIO = Scenario(
    "x2.waypoints",
    20.0,
    Waypoints(
        (
            (1.0, 0.0, 0.8),
            (1.0, 1.0, 0.8),
            (0.0, 1.0, 0.5),
            (0.0, 0.0, 0.3),
            (0.0, 0.0, 0.3),
        ),
        hold_s=4.0,
    ),
)
