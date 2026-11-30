"""Run lerobot-eval and also log steps to finish and time per policy call.

lerobot-eval 0.7.0 writes success and reward per episode to eval_info.json, but
no episode length and no policy timing. This wrapper takes the same arguments as
lerobot-eval. It wraps `rollout` and `policy.select_action`, then writes
timing.json next to eval_info.json.

timing.json holds:
  episodes: one row per episode in eval order: success, steps (first done step + 1)
  call_ms: wall time of each select_action call, for the whole batch of envs
  call_net: per call, true if the call ran the network, false if it served an
            action from the queue of the current chunk, null if unknown
  batch_size: the number of envs that one call serves
  gpu_others: GPU use by processes outside this eval, sampled every 2 s
              (max and mean MiB, max per process). A shared GPU slows the calls.

A chunking policy (ACT, Diffusion Policy) runs its network on one call in
n_action_steps and serves the other calls from a queue. The mean of call_ms is
the time per action. The mean over the calls with call_net true is the time per
network call.

first_obs.npz holds the observation of env 0 at the first step, after the env
processor (for LIBERO: the image flip) and before normalization. Compare it with
the dataset frames to check image orientation, camera keys and state layout.

--settle_steps=N (this script only) sets the no-op steps that the LIBERO env runs
after each reset (LeRobot 0.7.0: 10). On some scenes objects still fall after 10.

--render_episodes=N (this script only) saves videos of the first N episodes
(LeRobot 0.7.0 saves 10). Rendering slows each step, so do not use the timing
of such an eval.

Usage (the same flags as lerobot-eval, --output_dir is required):
    python imitation/eval_timed.py --policy.path=... --env.type=libero ... --output_dir=DIR
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any


def _arg(name: str) -> str | None:
    for i, a in enumerate(sys.argv):
        if a.startswith(f"--{name}="):
            return a.split("=", 1)[1]
        if a == f"--{name}" and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return None


def _runs_network(policy: Any) -> bool | None:
    """True if the next select_action call runs the network (ACT and Diffusion Policy)."""
    if getattr(policy.config, "temporal_ensemble_coeff", None) is not None:
        return True
    queue = getattr(policy, "_action_queue", None)
    if queue is None:
        queue = (getattr(policy, "_queues", None) or {}).get("action")
    return None if queue is None else len(queue) == 0


def _own_pids() -> set[int]:
    """This process and all its descendants, from /proc."""
    parent: dict[int, int] = {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                with open(f"/proc/{d}/stat") as f:
                    parent[int(d)] = int(f.read().rsplit(")", 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                pass
    own = {os.getpid()}
    grew = True
    while grew:
        new = {p for p, pp in parent.items() if pp in own} - own
        own |= new
        grew = bool(new)
    return own


class _GpuSampler(threading.Thread):
    """Samples the GPU memory of processes outside this eval."""

    def __init__(self, period_s: float = 2.0) -> None:
        super().__init__(daemon=True)
        self.period_s = period_s
        self.totals: list[int] = []
        self.per_process: dict[str, int] = {}
        self.stop = threading.Event()

    def run(self) -> None:
        while not self.stop.wait(self.period_s):
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=10, check=True,
                ).stdout
            except (OSError, subprocess.SubprocessError):
                continue
            own = _own_pids()
            total = 0
            for line in out.strip().splitlines():
                parts = [x.strip() for x in line.split(",")]
                pid, name, mib = parts[0], ",".join(parts[1:-1]), parts[-1]
                if not pid.isdigit() or int(pid) in own or not mib.isdigit():
                    continue
                total += int(mib)
                key = f"{os.path.basename(name)} ({pid})"
                self.per_process[key] = max(self.per_process.get(key, 0), int(mib))
            self.totals.append(total)

    def summary(self) -> dict[str, Any]:
        t = self.totals
        return {
            "samples": len(t),
            "max_mib": max(t) if t else None,
            "mean_mib": sum(t) / len(t) if t else None,
            "per_process_max_mib": self.per_process,
        }


class _FirstObs:
    """Wraps the env processor and saves the first output of env 0."""

    def __init__(self, inner: Any, path: Path) -> None:
        self._inner = inner
        self._path = path

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def __call__(self, observation: Any) -> Any:
        result = self._inner(observation)
        if not self._path.exists():
            import numpy as np

            arrays = {
                k: v[0].detach().float().cpu().numpy()
                for k, v in result.items()
                if k.startswith("observation") and hasattr(v, "detach")
            }
            self._path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(self._path, **arrays)  # type: ignore[arg-type]
        return result


def main() -> None:
    out = _arg("output_dir")
    if out is None:
        sys.exit("eval_timed.py needs --output_dir.")
    settle = _arg("settle_steps")
    render = _arg("render_episodes")
    sys.argv = [a for a in sys.argv if not a.startswith(("--settle_steps", "--render_episodes"))]
    if settle is not None:
        import lerobot.envs.configs as envcfg  # type: ignore[import-not-found]

        LiberoEnvConfig = envcfg.LiberoEnvConfig
        base = LiberoEnvConfig.gym_kwargs.fget  # type: ignore[attr-defined]
        LiberoEnvConfig.gym_kwargs = property(lambda self: {**base(self), "num_steps_wait": int(settle)})  # type: ignore[method-assign]
        print(f"LIBERO env: {settle} no-op steps after each reset")

    import torch
    from lerobot.scripts import lerobot_eval as le  # type: ignore[import-not-found]

    episodes: list[dict[str, Any]] = []
    call_ms: list[float] = []
    call_net: list[bool | None] = []
    batch_sizes: set[int] = set()
    orig_rollout = le.rollout
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)

    def rollout(*args: Any, **kwargs: Any) -> dict:
        env = kwargs["env"] if "env" in kwargs else args[0]
        policy = kwargs["policy"] if "policy" in kwargs else args[1]
        batch_sizes.add(int(env.num_envs))
        orig_select = policy.select_action
        if "env_preprocessor" in kwargs:
            kwargs["env_preprocessor"] = _FirstObs(kwargs["env_preprocessor"], Path(out) / "first_obs.npz")
        else:
            args = (*args[:2], _FirstObs(args[2], Path(out) / "first_obs.npz"), *args[3:])

        def timed(*a: Any, **k: Any) -> Any:
            call_net.append(_runs_network(policy))
            sync()
            t0 = time.perf_counter()
            result = orig_select(*a, **k)
            sync()
            call_ms.append((time.perf_counter() - t0) * 1e3)
            return result

        policy.__dict__["select_action"] = timed
        try:
            data = orig_rollout(*args, **kwargs)
        finally:
            policy.__dict__.pop("select_action", None)
        done = data["done"].to(int)
        first_done = torch.argmax(done, dim=1)
        success = data["success"].any(dim=1)
        for i in range(done.shape[0]):
            episodes.append({"success": bool(success[i]), "steps": int(first_done[i]) + 1})
        return data

    le.rollout = rollout
    if render is not None:
        orig_all = le.eval_policy_all

        def eval_all(*args: Any, **kwargs: Any) -> Any:
            kwargs["max_episodes_rendered"] = int(render)
            return orig_all(*args, **kwargs)

        le.eval_policy_all = eval_all
    sampler = _GpuSampler()
    sampler.start()
    try:
        le.main()
    finally:
        sampler.stop.set()

    n_episodes = _arg("eval.n_episodes")
    if n_episodes is not None:
        episodes = episodes[: int(n_episodes)]
    timing = {
        "batch_size": sorted(batch_sizes),
        "episodes": episodes,
        "call_ms": call_ms,
        "call_net": call_net,
        "gpu_others": sampler.summary(),
        "settle_steps": int(settle) if settle is not None else None,
    }
    path = Path(out) / "timing.json"
    path.write_text(json.dumps(timing) + "\n")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
