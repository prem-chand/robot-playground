"""Reward-free cart-pole dataset for the world-model track (WM-2).

uv run --extra dev --extra viz python experiments/cartpole_wm_data/run.py            # collect, verify, plot
uv run --extra dev --extra viz python experiments/cartpole_wm_data/run.py --measure  # timing.json
uv run --extra dev --extra viz python experiments/cartpole_wm_data/run.py --quick    # smoke test
"""

# ruff: noqa: I001
import argparse
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import ModuleType
from typing import Any

from robot_pg import lab  # first, so MUJOCO_GL is set before mujoco loads

import mujoco
import numpy as np

ROOT = Path(__file__).parents[2]
OUT = Path(__file__).parent
WORK = ROOT / "runs" / "cartpole_wm_data"
QUICK_OUT = ROOT / "runs" / "cartpole_wm_data_quick"

CONTROL_DT = 0.02
SUBSTEPS = 10
U_MAX = 20.0
PIX = 64
KINDS = ("random", "lqr", "mppi")
PLAN_SEED = 1000
NOISE = {"qpos": 1e-3, "qvel": 1e-2}
INK, MUTED = "#0b0b0b", "#52514e"
KIND_COLOR = {"random": "#2a78d6", "lqr": "#eb6834", "mppi": "#2c8a5b"}


def load_oracle() -> ModuleType:
    """The WM-1 script. It holds the cost, the LQR gain and the episode code of the oracle."""
    path = ROOT / "experiments" / "cartpole_mppi" / "run.py"
    spec = importlib.util.spec_from_file_location("cartpole_mppi_run", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


WM1 = load_oracle()
MODEL = lab.load("cartpole")


@dataclass(frozen=True)
class Spec:
    """Everything that decides the bits of an episode, besides its seed."""

    steps: int = 200
    x_max: float = 1.5
    random_sigma: float = 4.0
    random_tau_s: float = 0.2
    random_kp: float = 3.0
    random_kd: float = 2.0
    random_x0: float = 1.0
    lqr_sigma: float = 6.0
    lqr_tau_s: float = 0.1
    lqr_tilt: float = 0.8
    lqr_x0: float = 0.5
    mppi_noise: float = 3.0
    mppi_x0: float = 0.5
    samples: int = 256
    horizon_s: float = 0.2
    lam: float = 10.0
    sigma: float = 6.0
    view_m: float = 3.6


QUICK_SPEC = replace(Spec(), steps=20, samples=16)


class Ou:
    """Smoothed Gaussian noise with a stationary start. One value for each control step."""

    def __init__(self, rng: np.random.Generator, sigma: float, tau_s: float) -> None:
        self._rng, self._a = rng, math.exp(-CONTROL_DT / tau_s)
        self._b = sigma * math.sqrt(1.0 - self._a**2)
        self._s = float(rng.normal(0.0, sigma))

    def __call__(self) -> float:
        self._s = self._a * self._s + self._b * float(self._rng.normal())
        return self._s


def start(kind: str, seed: int, s: Spec) -> np.ndarray:
    """Initial qpos. The pole angle is not wrapped, so a random start covers the full circle."""
    rng = np.random.default_rng([seed, 1])
    if kind == "lqr":
        return np.array([rng.uniform(-s.lqr_x0, s.lqr_x0), rng.uniform(-s.lqr_tilt, s.lqr_tilt)])
    x0 = s.random_x0 if kind == "random" else s.mppi_x0
    return np.array([rng.uniform(-x0, x0), rng.uniform(-math.pi, math.pi)])


def clip(u: float | np.ndarray) -> np.ndarray:
    return np.clip(np.atleast_1d(np.asarray(u, dtype=np.float64)), -U_MAX, U_MAX)


def rollout(kind: str, seed: int, s: Spec) -> lab.Run:
    ticks = s.steps * SUBSTEPS + 1
    seconds = ticks * MODEL.opt.timestep
    noise_rng = np.random.default_rng([seed, 2])
    kw: dict[str, Any] = {
        "seed": seed,
        "qpos0": start(kind, seed, s),
        "control_dt": CONTROL_DT,
        "obs_noise": NOISE,
    }
    if kind == "random":
        ou = Ou(noise_rng, s.random_sigma, s.random_tau_s)

        def random_force(obs: lab.Obs) -> np.ndarray:
            x, v = obs["qpos"][0], obs["qvel"][0]
            return clip(ou() - s.random_kp * x - s.random_kd * v)

        return lab.rollout(MODEL, random_force, seconds, **kw)
    if kind == "lqr":
        ou = Ou(noise_rng, s.lqr_sigma, s.lqr_tau_s)

        def lqr(obs: lab.Obs) -> np.ndarray:
            z = np.r_[obs["qpos"], obs["qvel"]]
            z[1] = WM1.wrap(z[1])
            return clip(-WM1.K_C @ z + ou())

        return lab.rollout(MODEL, lqr, seconds, **kw)
    cfg = WM1.Config(s.samples, s.horizon_s, s.lam, s.sigma)
    with WM1.Oracle(MODEL, SUBSTEPS) as oracle:
        mppi = WM1.Mppi(oracle, WM1.cost, cfg.mppi, nu=1, seed=PLAN_SEED + seed)

        def oracle_policy(obs: lab.Obs) -> np.ndarray:
            plan = mppi.plan(np.r_[obs["qpos"], obs["qvel"]])
            return clip(plan + noise_rng.normal(0.0, s.mppi_noise, plan.shape))

        return lab.rollout(MODEL, oracle_policy, seconds, **kw)


def render_model() -> mujoco.MjModel:
    """A copy for pixels only. It has a headlight and a thicker pole, so 64 px stay legible."""
    model = lab.load("cartpole")
    model.vis.headlight.ambient[:] = 0.5
    model.vis.headlight.diffuse[:] = 0.8
    model.geom_rgba[model.geom("floor").id, 3] = 0.0
    pole = model.body("pole").id
    model.geom_size[model.geom_bodyid == pole, 0] = 0.035
    return model


def frames(qpos: np.ndarray, s: Spec) -> np.ndarray:
    """One 64 x 64 uint8 frame for each row of `qpos`, from one fixed camera. The view is
    `view_m` wide, centered on the origin, so the cart position shows in the image."""
    model = render_model()
    data = mujoco.MjData(model)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = (0.0, 0.0, 0.0)
    cam.azimuth, cam.elevation = 90.0, 0.0
    cam.distance = s.view_m / 2 / math.tan(math.radians(model.vis.global_.fovy) / 2)
    out = np.zeros((len(qpos), PIX, PIX, 3), dtype=np.uint8)
    with mujoco.Renderer(model, PIX, PIX) as renderer:
        for i, row in enumerate(qpos):
            data.qpos[:] = row
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=cam)
            renderer.render(out=out[i])
    return out


def episode(seed: int, pixels: bool, s: Spec) -> dict[str, Any]:
    """A pure function of the seed. `reject` names why an episode is left out."""
    kind = KINDS[seed % 3]
    run = rollout(kind, seed, s)
    if run.failed:
        return {"seed": seed, "reject": "unstable"}
    obs = np.concatenate([run.qpos, run.qvel], axis=1)[::SUBSTEPS]
    act = run.ctrl[::SUBSTEPS][: s.steps]
    if np.abs(obs[:, 0]).max() > s.x_max:
        return {"seed": seed, "reject": "cart left the view"}
    out: dict[str, Any] = {"seed": seed, "obs": obs, "act": act}
    if pixels:
        out["pix"] = frames(run.qpos[::SUBSTEPS], s)
    return out


def _episode(args: tuple[int, bool, Spec]) -> dict[str, Any]:
    return episode(*args)


def array_hash(arrays: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for name in sorted(arrays):
        a = np.ascontiguousarray(arrays[name])
        h.update(f"{name}|{a.dtype}|{a.shape}".encode())
        h.update(a.data)
    return h.hexdigest()


def code_hash() -> str:
    """The sources that decide the bits of an episode, and the MuJoCo version."""
    files = [
        Path(__file__),
        ROOT / "experiments/cartpole_mppi/run.py",
        ROOT / "src/robot_pg/planning/mppi.py",
        ROOT / "src/robot_pg/planning/oracle.py",
        ROOT / "src/robot_pg/lab.py",
        ROOT / "src/robot_pg/robots/cartpole/cartpole.xml",
    ]
    h = hashlib.sha256(mujoco.__version__.encode())
    for f in files:
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def collect(
    episodes: int, s: Spec, pixels: bool, workers: int
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """The first `episodes / 3` accepted seeds of each kind, in seed order. Kind k owns
    the seeds `3 j + k`, so the accepted set is a function of the arguments alone."""
    per_kind = episodes // 3
    n = per_kind * 3
    accepted: dict[int, dict[str, Any]] = {}
    rejects = {k: {"unstable": 0, "cart left the view": 0} for k in KINDS}
    next_j = {k: 0 for k in range(3)}
    start_t = time.time()
    with ProcessPoolExecutor(workers) if workers > 1 else nullcontext() as pool:
        while True:
            need = {k: per_kind - sum(1 for sd in accepted if sd % 3 == k) for k in range(3)}
            seeds = [3 * (next_j[k] + j) + k for k in range(3) for j in range(need[k])]
            if not seeds:
                break
            for k in range(3):
                next_j[k] += need[k]
            jobs = [(sd, pixels, s) for sd in seeds]
            results = map(_episode, jobs) if pool is None else pool.map(_episode, jobs, chunksize=1)
            for res in results:
                if "reject" in res:
                    rejects[KINDS[res["seed"] % 3]][res["reject"]] += 1
                else:
                    accepted[res["seed"]] = res
            print(f"  {len(accepted)}/{n} accepted, {time.time() - start_t:.0f} s", flush=True)
    order = sorted(accepted)
    arrays: dict[str, np.ndarray] = {
        "obs": np.stack([accepted[sd]["obs"] for sd in order]),
        "act": np.stack([accepted[sd]["act"] for sd in order]),
        "seed": np.array(order, dtype=np.int64),
        "policy": np.array([sd % 3 for sd in order], dtype=np.int8),
    }
    if pixels:
        pix = np.zeros((n, s.steps + 1, PIX, PIX, 3), dtype=np.uint8)
        for i, sd in enumerate(order):
            pix[i] = accepted[sd].pop("pix")
        arrays["pix"] = pix
    return arrays, {"rejects": rejects, "wall_s": time.time() - start_t}


def write_dataset(
    out: Path, arrays: dict[str, np.ndarray], s: Spec, stats: dict[str, Any], workers: int
) -> dict[str, Any]:
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "dataset.tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, out / "dataset.npz")
    policy = arrays["policy"]
    info = {
        "content_hash": array_hash(arrays),
        "code_hash": code_hash(),
        "arrays": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in arrays.items()},
        "episodes": len(policy),
        "steps_per_episode": s.steps,
        "transitions": len(policy) * s.steps,
        "policy_mix": {k: int((policy == i).sum()) for i, k in enumerate(KINDS)},
        "spec": asdict(s),
        "control_dt_s": CONTROL_DT,
        "pixels": "pix" in arrays,
        "bytes_on_disk": (out / "dataset.npz").stat().st_size,
        "bytes_in_memory": int(sum(v.nbytes for v in arrays.values())),
        "workers": workers,
        "mujoco": mujoco.__version__,
        **stats,
    }
    (out / "dataset.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


def verify(out: Path, s: Spec, count: int = 10) -> dict[str, Any]:
    """Replay random episodes from their seeds. Every array must match bitwise, and the
    hash of the stored arrays must match the JSON."""
    info = json.loads((out / "dataset.json").read_text())
    with np.load(out / "dataset.npz") as f:
        arrays = {k: f[k] for k in f.files}
    hash_ok = array_hash(arrays) == info["content_hash"]
    rng = np.random.default_rng(0)
    rows = sorted(rng.choice(len(arrays["seed"]), size=min(count, len(arrays["seed"])), replace=False))
    same = []
    for i in rows:
        res = episode(int(arrays["seed"][i]), "pix" in arrays, s)
        keys = [k for k in ("obs", "act", "pix") if k in arrays]
        same.append(all(np.array_equal(res[k], arrays[k][i]) for k in keys))
    return {
        "stored_hash_matches": hash_ok,
        "replayed_rows": [int(i) for i in rows],
        "replayed_seeds": [int(arrays["seed"][i]) for i in rows],
        "replay_bitwise_equal": same,
    }


def coverage(arrays: dict[str, np.ndarray], s: Spec) -> dict[str, Any]:
    obs, policy = arrays["obs"], arrays["policy"]
    theta = np.asarray(WM1.wrap(obs[..., 1]))
    x = obs[..., 0]
    bins = np.linspace(-math.pi, math.pi, 37)
    count = np.histogram(theta, bins)[0]
    out: dict[str, Any] = {
        "theta_bins_of_36_with_100_samples": int((count >= 100).sum()),
        "theta_bin_min_count": int(count.min()),
        "x_range_m": [float(x.min()), float(x.max())],
        "x_std_m": float(x.std()),
        "speed_theta_dot_rad_s": [float(obs[..., 3].min()), float(obs[..., 3].max())],
        "by_policy": {},
    }
    for i, k in enumerate(KINDS):
        t, xs = theta[policy == i], x[policy == i]
        out["by_policy"][k] = {
            "share_within_0.3_rad_of_upright": float((np.abs(t) < 0.3).mean()),
            "share_beyond_pi_over_2": float((np.abs(t) > math.pi / 2).mean()),
            "x_std_m": float(xs.std()),
        }
    return out


def plot(arrays: dict[str, np.ndarray], out: Path) -> None:
    from matplotlib.figure import Figure

    obs, policy = arrays["obs"], arrays["policy"]
    theta = np.asarray(WM1.wrap(obs[..., 1]))
    fig = Figure(figsize=(11, 3.4), constrained_layout=True)
    a1, a2, a3 = fig.subplots(1, 3)
    bins = np.linspace(-math.pi, math.pi, 37)
    for i, k in enumerate(KINDS):
        c = KIND_COLOR[k]
        a1.hist(theta[policy == i].ravel(), bins, histtype="step", color=c, label=k)
        a2.hist(obs[policy == i][..., 0].ravel(), 40, histtype="step", color=c)
        a3.plot(theta[policy == i][:, ::4].ravel(), obs[policy == i][:, ::4, 3].ravel(), ".", ms=1, color=c, alpha=0.3)
    a1.set(xlabel="pole angle, wrapped (rad), 0 is upright", ylabel="samples", yscale="log")
    a2.set(xlabel="cart position (m)", yscale="log")
    a3.set(xlabel="pole angle, wrapped (rad)", ylabel="pole speed (rad/s)")
    a1.legend(frameon=False)
    for a in (a1, a2, a3):
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(out, dpi=140)


def sample_frames(arrays: dict[str, np.ndarray], out: Path) -> None:
    """The first episode of each policy, every 25th frame, enlarged 3 times."""
    from robot_pg.rendering import write_png

    rows = []
    for i in range(3):
        idx = int(np.flatnonzero(arrays["policy"] == i)[0])
        rows.append(np.concatenate(list(arrays["pix"][idx][::25]), axis=1))
    width = min(r.shape[1] for r in rows)
    pic = np.concatenate([r[:, :width] for r in rows], axis=0)
    write_png(out, np.kron(pic, np.ones((3, 3, 1), dtype=np.uint8)))


def measure(s: Spec, count: int) -> dict[str, Any]:
    """One process, `count` episodes of each kind, with and without pixels."""
    result: dict[str, Any] = {"episodes_per_kind": count, "steps": s.steps}
    for pixels in (False, True):
        for kind_index, kind in enumerate(KINDS):
            t0 = time.time()
            for j in range(count):
                episode(3 * j + kind_index, pixels, s)
            dt = (time.time() - t0) / count
            result[f"{kind}, {'with' if pixels else 'no'} pixels, s per episode"] = dt
    return result


def git_head() -> str:
    return subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT, check=False
    ).stdout.strip()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--measure", action="store_true")
    p.add_argument("--episodes", type=int, default=600)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p.add_argument("--no-pixels", action="store_true")
    args = p.parse_args()
    s = QUICK_SPEC if args.quick else Spec()
    out = QUICK_OUT if args.quick else WORK
    if args.measure:
        result = measure(s, 4)
        result.update({"cpu_count": os.cpu_count(), "rendering": os.environ.get("MUJOCO_GL", "default")})
        (OUT / "timing.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))
        return
    episodes = 6 if args.quick else args.episodes
    arrays, stats = collect(episodes, s, not args.no_pixels, args.workers)
    info = write_dataset(out, arrays, s, stats, args.workers)
    check = verify(out, s)
    print(json.dumps({"hash": info["content_hash"], **check}, indent=2))
    cover = coverage(arrays, s)
    plot(arrays, out / "coverage.png")
    if "pix" in arrays:
        sample_frames(arrays, out / "frames.png")
    result = {
        "git_head_at_run": git_head(),
        **{k: info[k] for k in ("episodes", "steps_per_episode", "transitions", "policy_mix", "content_hash",
                                "code_hash", "bytes_on_disk", "bytes_in_memory", "rejects", "wall_s", "workers")},
        "verify": check,
        "coverage": cover,
    }
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
