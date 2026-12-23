import math

import numpy as np
import pytest
from numpy.testing import assert_allclose

from robot_pg import lab
from robot_pg.planning.course import (
    DRONE_RADIUS,
    PILLAR_RADIUS,
    Course,
    Hoop,
    add_to,
    plan,
    random_course,
)
from robot_pg.planning.minsnap import min_snap

POINTS = np.array([[0.0, 0.0, 1.0], [1.0, 0.5, 1.2], [3.0, -0.5, 1.0], [4.0, 0.0, 1.0]])


def test_min_snap_passes_the_points_and_is_smooth_between_them():
    path = min_snap(POINTS, np.array([1.0, 2.0, 1.0]))
    joints = np.array([0.0, 1.0, 3.0, 4.0])
    assert_allclose(path.at(joints)[:, 0], POINTS, atol=1e-9)
    assert_allclose(path.at(np.array([0.0, 4.0]))[:, 1:4], 0.0, atol=1e-6)
    before, after = path.at(joints[1:-1] - 1e-9), path.at(joints[1:-1] + 1e-9)
    assert_allclose(before, after, rtol=1e-5, atol=1e-5)


def test_min_snap_rows_are_the_derivatives_of_the_position():
    path = min_snap(POINTS, np.array([1.0, 2.0, 1.0])).stretched(1.5)
    t, h = np.linspace(0.2, 5.8, 9), 1e-5
    step = (path.at(t + h) - path.at(t - h)) / (2 * h)
    assert_allclose(path.at(t)[:, 1:], step[:, :4], rtol=1e-4, atol=1e-4)


def test_the_path_rests_after_its_end():
    path = min_snap(POINTS, np.array([1.0, 2.0, 1.0]))
    after = path.at(np.array([9.0]))[0]
    assert_allclose(after[0], POINTS[-1], atol=1e-9)
    assert_allclose(after[1:], 0.0)


@pytest.mark.parametrize("seed", range(5))
def test_the_plan_keeps_clear_and_goes_through_each_hoop(seed):
    course = random_course(seed)
    path = plan(course, 2.0)
    samples = path.at(np.linspace(0, path.total_s, 4000))
    assert course.clearance(samples[:, 0]).min() > 0.0
    assert np.linalg.norm(samples[:, 1], axis=1).max() == pytest.approx(2.0, rel=0.01)
    for hoop in course.hoops:
        assert np.linalg.norm(samples[:, 0] - hoop.center, axis=1).min() < 0.01


def test_clearance_is_the_gap_to_the_drone_sphere():
    course = Course((0, 0, 1), (4, 0, 1), (Hoop((2.0, 0.0, 1.0), 0.0),), ((1.0, 1.0),))
    at_pillar = np.array([1.0, 1.0 - 1.0, 1.0])
    assert course.clearance(at_pillar)[0] == pytest.approx(1.0 - PILLAR_RADIUS - DRONE_RADIUS)


def test_the_course_geoms_are_solid():
    course = Course((0, 0, 1), (4, 0, 1), (Hoop((2.0, 0.0, 1.0), math.pi / 2),), ((1.0, 1.0),))
    model = lab.load("quadrotor", add_to(course))
    solid = [model.geom(i).name for i in range(model.ngeom) if model.geom_contype[i]]
    assert "pillar0" in solid and "hoop0_0" in solid and "rotor0" in solid


def test_the_turn_limit_bounds_how_fast_the_thrust_axis_swings():
    path = plan(random_course(25), 4.0, 8.0, 30.0)
    rows = path.at(np.linspace(0, path.total_s, 4000))
    force = rows[:, 2] + (0.0, 0.0, 9.81)
    axis = force / np.linalg.norm(force, axis=1, keepdims=True)
    step = path.total_s / 3999
    swing = np.linalg.norm(np.gradient(np.gradient(axis, step, axis=0), step, axis=0), axis=1)
    assert swing[5:-5].max() < 32.0
    assert np.linalg.norm(rows[:, 2], axis=1).max() < 8.1
