"""Run lerobot-eval and also log steps to finish and time per policy call.

lerobot-eval 0.7.0 writes success and reward per episode to eval_info.json, but
no episode length and no policy timing. This wrapper takes the same arguments as
lerobot-eval. It wraps `rollout` and `policy.select_action`, then writes
timing.json next to eval_info.json.

timing.json holds:
  episodes: one row per episode in eval order: success, steps (first done step + 1)
  call_ms: wall time of each select_action call, for the whole batch of envs
  batch_size: the number of envs that one call serves

A chunking policy (ACT, Diffusion Policy) runs its network on one call in
n_action_steps and serves the other calls from a queue. The mean of call_ms is
therefore the time per action, and the high percentiles are the time per chunk.

Usage (the same flags as lerobot-eval, --output_dir is required):
    python imitation/eval_timed.py --policy.path=... --env.type=libero ... --output_dir=DIR
"""

from __future__ import annotations

import json
import sys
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


def main() -> None:
    out = _arg("output_dir")
    if out is None:
        sys.exit("eval_timed.py needs --output_dir.")

    import torch
    from lerobot.scripts import lerobot_eval as le  # type: ignore[import-not-found]

    episodes: list[dict[str, Any]] = []
    call_ms: list[float] = []
    batch_sizes: set[int] = set()
    orig_rollout = le.rollout
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)

    def rollout(*args: Any, **kwargs: Any) -> dict:
        env = kwargs["env"] if "env" in kwargs else args[0]
        policy = kwargs["policy"] if "policy" in kwargs else args[1]
        batch_sizes.add(int(env.num_envs))
        orig_select = policy.select_action

        def timed(*a: Any, **k: Any) -> Any:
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
    le.main()

    n_episodes = _arg("eval.n_episodes")
    if n_episodes is not None:
        episodes = episodes[: int(n_episodes)]
    timing = {
        "batch_size": sorted(batch_sizes),
        "episodes": episodes,
        "call_ms": call_ms,
    }
    path = Path(out) / "timing.json"
    path.write_text(json.dumps(timing) + "\n")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
