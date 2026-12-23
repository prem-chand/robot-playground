"""A course of hoops and pillars at known positions, and a path through it.

The plan has two stages. A* on a grid finds a way around the pillars and rings
from each hoop to the next. `min_snap` then turns its corners into a smooth
path. If the smooth path comes too near an obstacle, the plan adds the middle of
that segment as one more point and solves again (Richter, Bry and Roy, 2013).
"""

import heapq
import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass

import mujoco
import numpy as np

from robot_pg.contract import Array
from robot_pg.controllers.quadrotor import GRAVITY
from robot_pg.planning.minsnap import PolyPath, min_snap

# The sphere that holds the drone and its rotors, in m.
DRONE_RADIUS = 0.25
RING_RADIUS, TUBE_RADIUS = 0.5, 0.03
PILLAR_RADIUS, PILLAR_HEIGHT = 0.15, 3.0
LOW, HIGH = np.array([-0.5, -2.5, 0.4]), np.array([10.5, 2.5, 2.2])
CELL = 0.2
APPROACH = 0.5
RING_PARTS = 24


class NoPath(ValueError):
    pass


@dataclass(frozen=True)
class Hoop:
    """A ring in a vertical plane. The drone must fly through it along `yaw`."""

    center: tuple[float, float, float]
    yaw: float

    @property
    def normal(self) -> Array:
        return np.array([math.cos(self.yaw), math.sin(self.yaw), 0.0])


@dataclass(frozen=True)
class Course:
    """Hoops in the order to fly them. Pillars stand on the floor at (x, y)."""

    start: tuple[float, float, float]
    goal: tuple[float, float, float]
    hoops: tuple[Hoop, ...]
    pillars: tuple[tuple[float, float], ...]

    def clearance(self, points: Array) -> Array:
        """For each point, the gap in m between the drone sphere and the nearest
        pillar or ring. Negative means they overlap."""
        p = np.atleast_2d(points)
        gap = np.full(len(p), np.inf)
        for x, y in self.pillars:
            side = np.hypot(p[:, 0] - x, p[:, 1] - y) - PILLAR_RADIUS
            gap = np.minimum(gap, np.hypot(np.maximum(side, 0.0), np.maximum(p[:, 2] - PILLAR_HEIGHT, 0.0)))
        for hoop in self.hoops:
            rel = p - np.array(hoop.center)
            along = rel @ hoop.normal
            radial = np.linalg.norm(rel - along[:, None] * hoop.normal, axis=1)
            gap = np.minimum(gap, np.hypot(radial - RING_RADIUS, along) - TUBE_RADIUS)
        return gap - DRONE_RADIUS


def random_course(seed: int, hoops: int = 3, pillars: int = 8) -> Course:
    """Hoops spread along x with random y, height and yaw. Pillars keep 1.0 m from
    each hoop center and from both ends, and 0.9 m from each other."""
    rng = np.random.default_rng(seed)
    start, goal = (0.0, 0.0, 1.0), (10.0, 0.0, 1.0)
    rings = tuple(
        Hoop(
            (
                float(10.0 * (i + 1) / (hoops + 1) + rng.uniform(-0.4, 0.4)),
                float(rng.uniform(-1.2, 1.2)),
                float(rng.uniform(0.9, 1.7)),
            ),
            float(rng.uniform(-math.radians(35), math.radians(35))),
        )
        for i in range(hoops)
    )
    keep = [np.array(h.center[:2]) for h in rings] + [np.array(start[:2]), np.array(goal[:2])]
    placed: list[tuple[float, float]] = []
    while len(placed) < pillars:
        at = rng.uniform((1.0, -2.2), (9.0, 2.2))
        if all(np.linalg.norm(at - k) > 1.0 for k in keep) and all(
            math.dist(at, q) > 0.9 for q in placed
        ):
            placed.append((float(at[0]), float(at[1])))
    return Course(start, goal, rings, tuple(placed))


def add_to(course: Course) -> Callable[[mujoco.MjSpec], None]:
    """A `lab.load` edit. It draws the course and makes it solid, and it makes
    each drone geom solid too."""

    def edit(spec: mujoco.MjSpec) -> None:
        for geom in spec.body("x2").geoms:
            geom.contype, geom.conaffinity = 1, 1
        world = spec.worldbody
        for i, (x, y) in enumerate(course.pillars):
            world.add_geom(
                name=f"pillar{i}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[x, y, PILLAR_HEIGHT / 2], size=[PILLAR_RADIUS, PILLAR_HEIGHT / 2, 0],
                rgba=[0.6, 0.6, 0.65, 1], contype=1, conaffinity=1,
            )
        angles = np.linspace(0.0, 2 * math.pi, RING_PARTS + 1)
        for i, hoop in enumerate(course.hoops):
            side = np.array([-math.sin(hoop.yaw), math.cos(hoop.yaw), 0.0])
            ring = [
                np.array(hoop.center) + RING_RADIUS * (math.cos(a) * side + math.sin(a) * np.array([0, 0, 1]))
                for a in angles
            ]
            for j, (p, q) in enumerate(itertools.pairwise(ring)):
                world.add_geom(
                    name=f"hoop{i}_{j}", type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                    fromto=[*p, *q], size=[TUBE_RADIUS, 0, 0],
                    rgba=[0.95, 0.55, 0.1, 1], contype=1, conaffinity=1,
                )

    return edit


def grid_path(course: Course, a: Array, b: Array, gap: float) -> list[Array]:
    """Corner points from `a` to `b` whose straight legs keep a clearance of
    `gap`. A* on a grid of `CELL` m, then the shortest sight-line cuts."""
    shape = tuple(int(n) for n in np.floor((HIGH - LOW) / CELL) + 1)
    axes = [LOW[k] + CELL * np.arange(shape[k]) for k in range(3)]
    cells = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    free = (course.clearance(cells) >= gap).reshape(shape)

    def nearest_free(p: Array) -> tuple[int, ...]:
        order = np.argsort(np.linalg.norm(cells - p, axis=1))
        return next(tuple(int(v) for v in np.unravel_index(i, shape)) for i in order if free.flat[i])

    start, end = nearest_free(a), nearest_free(b)
    moves = [m for m in itertools.product((-1, 0, 1), repeat=3) if any(m)]
    best = {start: 0.0}
    back: dict[tuple[int, ...], tuple[int, ...]] = {}
    queue = [(math.dist(start, end), start)]
    while queue:
        _, node = heapq.heappop(queue)
        if node == end:
            break
        for move in moves:
            nxt = tuple(n + m for n, m in zip(node, move, strict=True))
            if not all(0 <= v < s for v, s in zip(nxt, shape, strict=True)) or not free[nxt]:
                continue
            length = best[node] + math.hypot(*move)
            if length < best.get(nxt, math.inf):
                best[nxt], back[nxt] = length, node
                heapq.heappush(queue, (length + math.dist(nxt, end), nxt))
    if end not in best:
        raise NoPath("no way through the course")
    chain = [end]
    while chain[-1] != start:
        chain.append(back[chain[-1]])
    points = [a, *(LOW + CELL * np.array(c) for c in chain[::-1]), b]

    def clear(p: Array, q: Array) -> bool:
        steps = max(2, int(np.linalg.norm(q - p) / 0.05) + 1)
        return bool(course.clearance(p + np.linspace(0, 1, steps)[:, None] * (q - p)).min() >= gap)

    corners, i = [a], 0
    while i < len(points) - 1:
        j = next((j for j in range(len(points) - 1, i + 1, -1) if clear(points[i], points[j])), i + 1)
        corners.append(points[j])
        i = j
    return corners


def _sampled(path: PolyPath) -> Array:
    """`path.at` for 40 times in each segment."""
    starts = np.concatenate([[0.0], np.cumsum(path.durations)[:-1]])
    return path.at((starts[:, None] + path.durations[:, None] * np.linspace(0, 1, 40)).ravel())


def _turning(rows: Array) -> Array:
    """The angular acceleration in rad/s^2 that the thrust axis needs at each
    sample of `PolyPath.at`, from the acceleration, jerk and snap (flatness)."""
    force = rows[:, 2] + (0.0, 0.0, GRAVITY)
    n = np.maximum(np.linalg.norm(force, axis=1, keepdims=True), 1e-6)
    u = force / n
    jerk, snap = rows[:, 3], rows[:, 4]
    along = (u * jerk).sum(axis=1, keepdims=True)
    du = (jerk - along * u) / n
    bend = (u * snap + du * jerk).sum(axis=1, keepdims=True)
    return np.linalg.norm((snap - bend * u - 2 * along * du) / n, axis=1)


def _stretch(rows: Array, speed: float, accel: float, turn: float) -> float:
    """The smallest time stretch that brings a sampled path inside the limits.
    Speed and acceleration scale exactly. The turn demand does not, because
    gravity does not stretch with time, so bisection finds its stretch."""
    fast = np.linalg.norm(rows[:, 1], axis=1).max() / speed
    hard = math.sqrt(np.linalg.norm(rows[:, 2], axis=1).max() / accel)
    low = float(max(fast, hard))

    def turns_too_fast(k: float) -> bool:
        power = k ** np.arange(5.0)[None, :, None]
        return bool(_turning(rows / power).max() > turn)

    if not turns_too_fast(low):
        return low
    high = 2 * low
    while turns_too_fast(high):
        high *= 2
    for _ in range(12):
        mid = (low + high) / 2
        low, high = (mid, high) if turns_too_fast(mid) else (low, mid)
    return high


def tune_times(
    course: Course,
    points: Array,
    durations: Array,
    speed: float,
    accel: float,
    turn: float,
    keep: float,
) -> Array:
    """Change one segment time at a time while that shortens the flight inside both
    limits and the path stays clear. Only the ratios of the times shape the path,
    so the cost is the total time after the stretch to the limits."""

    def cost(times: Array) -> float:
        rows = _sampled(min_snap(points, times))
        if course.clearance(rows[:, 0]).min() < keep or (rows[:, 0, 2] < 0.3).any():
            return math.inf
        return _stretch(rows, speed, accel, turn) * float(times.sum())

    best = cost(durations)
    for step in (0.4, 0.2, 0.1):
        for _ in range(3):
            for i in range(len(durations)):
                for factor in (1 + step, 1 / (1 + step)):
                    trial = durations.copy()
                    trial[i] *= factor
                    if (found := cost(trial)) < best:
                        durations, best = trial, found
                        break
    return durations


def plan(
    course: Course,
    speed: float,
    accel: float | None = None,
    turn: float = math.inf,
    gap: float = 0.1,
    keep: float = 0.05,
) -> PolyPath:
    """A path from start to goal through each hoop. The grid search keeps `gap` m
    clear and the smooth path `keep` m.

    With no `accel`, one time stretch makes `speed` m/s the fastest point. With
    `accel` in m/s^2, `tune_times` also sets each segment, and the path stays
    inside both limits. `turn` in rad/s^2 also limits how fast the thrust axis
    may gain rotation."""
    points: list[Array] = [np.array(course.start)]
    for hoop in course.hoops:
        c = np.array(hoop.center)
        before, after = c - APPROACH * hoop.normal, c + APPROACH * hoop.normal
        points += grid_path(course, points[-1], before, gap)[1:]
        points += [c, after]
    points += grid_path(course, points[-1], np.array(course.goal), gap)[1:]
    for _ in range(12):
        legs = np.linalg.norm(np.diff(points, axis=0), axis=1)
        durations = np.maximum(legs, 0.2)
        durations[[0, -1]] += 0.5
        path = min_snap(np.array(points), durations)
        near = []
        start = 0.0
        for i, span in enumerate(durations):
            samples = path.at(start + np.linspace(0, span, 60))[:, 0]
            if course.clearance(samples).min() < keep or (samples[:, 2] < 0.3).any():
                near.append(i)
            start += span
        if not near:
            if accel is not None:
                tuned = tune_times(course, np.array(points), durations, speed, accel, turn, keep)
                path = min_snap(np.array(points), tuned)
                return path.stretched(_stretch(_sampled(path), speed, accel, turn))
            fastest = np.linalg.norm(path.at(np.linspace(0, path.total_s, 2000))[:, 1], axis=1).max()
            return path.stretched(float(fastest) / speed)
        for i in reversed(near):
            points.insert(i + 1, (points[i] + points[i + 1]) / 2)
    raise NoPath("the smooth path stays too near an obstacle")
