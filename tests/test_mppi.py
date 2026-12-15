import mujoco
import numpy as np
import pytest
from scipy.linalg import solve_discrete_are

from robot_pg import lab
from robot_pg.contract import Array
from robot_pg.planning import Mppi, MppiConfig, Oracle

SUBSTEPS = 10
Q, R = np.diag([1.0, 10.0, 0.1, 0.1]), np.array([[0.01]])


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return lab.load("cartpole")


@pytest.fixture(scope="module")
def lqr(model: mujoco.MjModel) -> tuple[Array, Array, Array, Array]:
    """A, B, P and K of the cart-pole over one 20 ms control period."""
    a, b = lab.linearize(model)
    a_c = np.linalg.matrix_power(a, SUBSTEPS)
    b_c = sum(
        (np.linalg.matrix_power(a, i) @ b for i in range(SUBSTEPS)), np.zeros_like(b)
    )
    p = solve_discrete_are(a_c, b_c, Q, R)
    k = np.linalg.solve(R + b_c.T @ p @ b_c, b_c.T @ p @ a_c)
    return a_c, b_c, p, k


def linear_problem(a: Array, b: Array, p: Array):
    def dynamics(z0: Array, u: Array) -> Array:
        z = np.broadcast_to(z0, (len(u), len(z0)))
        out = np.empty((*u.shape[:2], len(z0)))
        for h in range(u.shape[1]):
            z = z @ a.T + u[:, h] @ b.T
            out[:, h] = z
        return out

    def cost(z: Array, u: Array) -> Array:
        stage = np.einsum("khi,ij,khj->k", z[:, :-1], Q, z[:, :-1])
        end = np.einsum("ki,ij,kj->k", z[:, -1], p, z[:, -1])
        return stage + end + R[0, 0] * (u**2).sum(axis=(1, 2))

    return dynamics, cost


@pytest.mark.parametrize("horizon", [3, 10])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_iterated_update_reaches_the_lqr_action(lqr, horizon: int, seed: int):
    """With P as the terminal cost, the optimum of the linear problem is -K z0 for
    any horizon. Tolerance 3%. The measured worst gap over 10 seeds is below 1%,
    and the sampling noise sets the gap. No sample reaches the 20 N clip."""
    a, b, p, k = lqr
    z0 = np.array([0.05, 0.03, 0.0, 0.0])
    config = MppiConfig(
        1024, horizon, lam=0.009, sigma=0.3, u_min=-20.0, u_max=20.0, iters=60
    )
    action = Mppi(*linear_problem(a, b, p), config, nu=1, seed=seed).plan(z0)
    expected = -k @ z0
    assert action[0] == pytest.approx(expected[0], rel=0.03)


def test_one_update_moves_part_way_to_the_optimum(lqr):
    a, b, p, k = lqr
    z0 = np.array([0.05, 0.03, 0.0, 0.0])
    config = MppiConfig(
        1024, 10, lam=0.009, sigma=0.3, u_min=-20.0, u_max=20.0, iters=1
    )
    action = Mppi(*linear_problem(a, b, p), config, nu=1, seed=0).plan(z0)
    expected = (-k @ z0)[0]
    assert 0.0 < action[0] < expected


def test_same_seed_gives_the_same_actions_bitwise(lqr):
    a, b, p, _ = lqr
    config = MppiConfig(64, 10, lam=0.05, sigma=1.0, u_min=-20.0, u_max=20.0, iters=3)
    states = [
        np.array([0.05, 0.03, 0.0, 0.0]),
        np.array([0.04, 0.02, 0.1, 0.0]),
        np.array([0.03, 0.0, 0.1, -0.1]),
        np.array([0.0, -0.02, 0.0, 0.1]),
    ]

    def run(seed: int) -> list[Array]:
        mppi = Mppi(*linear_problem(a, b, p), config, nu=1, seed=seed)
        return [mppi.plan(z) for z in states]

    first, second, other = run(7), run(7), run(8)
    assert all(np.array_equal(x, y) for x, y in zip(first, second, strict=True))
    assert not all(np.array_equal(x, y) for x, y in zip(first, other, strict=True))


def test_double_integrator_moves_toward_the_origin_and_respects_the_bound():
    def dynamics(z0: Array, u: Array) -> Array:
        dt = 0.1
        out = np.empty((*u.shape[:2], 2))
        p, v = np.full(len(u), z0[0]), np.full(len(u), z0[1])
        for h in range(u.shape[1]):
            v = v + dt * u[:, h, 0]
            p = p + dt * v
            out[:, h] = np.c_[p, v]
        return out

    def cost(z: Array, u: Array) -> Array:
        return (z[..., 0] ** 2 + 0.1 * z[..., 1] ** 2).sum(axis=1) + 0.01 * (u**2).sum(
            axis=(1, 2)
        )

    free = MppiConfig(256, 20, lam=0.5, sigma=1.0, u_min=-5.0, u_max=5.0, iters=10)
    tight = MppiConfig(256, 20, lam=0.5, sigma=1.0, u_min=-0.5, u_max=0.5, iters=10)
    toward = Mppi(dynamics, cost, free, nu=1, seed=0).plan(np.array([1.0, 0.0]))
    capped = Mppi(dynamics, cost, tight, nu=1, seed=0).plan(np.array([1.0, 0.0]))
    assert toward[0] < -0.1
    assert -0.5 <= capped[0] < 0.0


def manual_hold(model: mujoco.MjModel, z0: Array, u: Array) -> Array:
    """One sample, stepped with `mj_step`. Each control holds for SUBSTEPS steps."""
    data = mujoco.MjData(model)
    data.qpos[:], data.qvel[:] = z0[: model.nq], z0[model.nq :]
    out = np.empty((len(u), model.nq + model.nv))
    for h, command in enumerate(u):
        data.ctrl[:] = command
        for _ in range(SUBSTEPS):
            mujoco.mj_step(model, data)
        out[h] = np.r_[data.qpos, data.qvel]
    return out


def controls(samples: int, horizon: int) -> Array:
    return np.random.default_rng(3).uniform(-20.0, 20.0, (samples, horizon, 1))


def test_oracle_equals_a_manual_step_loop_bitwise(model: mujoco.MjModel):
    z0, u = np.array([0.2, 0.5, -0.3, 1.0]), controls(3, 8)
    with Oracle(model, SUBSTEPS) as oracle:
        z = oracle(z0, u)
    assert z.shape == (3, 8, 4)
    for k in range(3):
        assert np.array_equal(z[k], manual_hold(model, z0, u[k]))


def test_oracle_ignores_the_thread_count(model: mujoco.MjModel):
    z0, u = np.array([0.0, 3.0, 0.0, 0.5]), controls(12, 20)
    with (
        Oracle(model, SUBSTEPS, nthread=1) as one,
        Oracle(model, SUBSTEPS, nthread=3) as three,
    ):
        assert np.array_equal(one(z0, u), three(z0, u))
