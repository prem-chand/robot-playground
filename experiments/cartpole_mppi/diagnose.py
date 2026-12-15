"""Checks on the full run: how each weak row fails. Run it from the repo root after `run.py`.

It reads `result.json` and the job cache of `run.py`, and calls only the episode code of `run.py`.
It writes `diagnose.json`. About 3 CPU-hours, about 25 min on 12 workers.
"""

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import run as R

PUSH = R.Config(samples=256, horizon_s=0.2, lam=10.0, sigma=6.0)
SECONDS = 6.0
LAST = round(1.0 / R.MODEL.opt.timestep)


def describe(r) -> dict:
    th = r.qpos[:, 1]
    w = R.wrap(th)
    up = np.nonzero(np.abs(w) < 0.1)[0]
    ts = R.MODEL.opt.timestep
    return {
        "failure": r.reason or None,
        "end_s": round(len(th) * ts, 2),
        "final_theta": round(float(w[-1]), 4),
        "last_1s_max_abs_theta": round(float(np.abs(w[-LAST:]).max()), 4),
        "last_1s_max_abs_theta_dot": round(float(np.abs(r.qvel[-LAST:, 1]).max()), 3),
        "turns": round(float((th.max() - th.min()) / (2 * math.pi)), 2),
        "first_upright_s": None if len(up) == 0 else round(float(up[0] * ts), 2),
        "max_abs_x": round(float(np.abs(r.qpos[:, 0]).max()), 2),
        "recovered": R.recovered(r),
        "swung_up": R.swung_up(r),
    }


def push_job(tag: str, cfg: R.Config, impulse: float, seed: int, rule: str) -> tuple[str, dict]:
    return tag, describe(R.push_run(cfg, impulse, seed, SECONDS, rule))


def swing_job(tag: str, cfg: R.Config, seed: int) -> tuple[str, dict]:
    return tag, describe(R.swing_run(cfg, seed, SECONDS))


def jobs() -> list:
    result = json.loads((HERE / "result.json").read_text())
    measured = json.loads((HERE / "timing.json").read_text())["latency_s"]
    out: list = []
    for seed in (0, 1, 2):
        for impulse in (1.0, 1.5, 2.0, 4.0):
            out.append((push_job, f"rail only, push default, {impulse} N s, seed {seed}", PUSH, impulse, seed, "rail"))
        out.append((swing_job, f"swing-up with the push default, seed {seed}", PUSH, seed))
    rows = {
        "push default": PUSH,
        "horizon 0.1 s": replace(PUSH, horizon_s=0.1),
        "horizon 0.5 s": replace(PUSH, horizon_s=0.5),
        "horizon 1 s": replace(PUSH, horizon_s=1.0),
        "lam 30": replace(PUSH, lam=30.0),
        "latency 20 ms": replace(PUSH, latency_s=0.02),
        "latency 60 ms": replace(PUSH, latency_s=0.06),
        "latency measured": replace(PUSH, latency_s=measured),
    }
    pushes = result["MPPI push rows"]
    for name, cfg in rows.items():
        row = pushes[R.row_label("push", cfg, measured)]
        key = next(k for k in row if "LQR rule" in k and k.endswith("per seed") and "bracket" not in k)
        for seed, limit in enumerate(row[key]):
            above = limit + R.PUSH_HI / 2**10
            out.append((push_job, f"{name}, seed {seed}, no push", cfg, 0.0, seed, "lqr"))
            out.append((push_job, f"{name}, seed {seed}, {above:.4f} N s (one step above the limit)", cfg, above, seed, "lqr"))
    cache = HERE.parent.parent / "runs/cartpole_mppi" / f"jobs-{R.code_hash()}.jsonl"
    fails: dict[R.Config, list[int]] = {}
    for line in cache.read_text().splitlines():
        key, value = json.loads(line)
        if key.startswith("SwingUp") and value is False:
            job = json.loads(key[len("SwingUp"):])
            fails.setdefault(R.Config(**job["cfg"]), []).append(job["seed"])
    for cfg, seeds in fails.items():
        for seed in sorted(seeds)[:3]:
            out.append((swing_job, f"failed swing-up, {R.config_label(cfg, measured)}, seed {seed}", cfg, seed))
    return out


def main() -> None:
    todo = jobs()
    print(f"{len(todo)} jobs", flush=True)
    with ProcessPoolExecutor(12) as pool:
        futures = [pool.submit(fn, *args) for fn, *args in todo]
        found = dict(f.result() for f in futures)
    (HERE / "diagnose.json").write_text(json.dumps(dict(sorted(found.items())), indent=2) + "\n")
    print(f"wrote {HERE / 'diagnose.json'}")


if __name__ == "__main__":
    main()
