"""Find the episode ids of one LIBERO task in the lerobot/libero dataset.

The script gets the task text from LIBERO, then finds the episodes with the same
text in the dataset. It prints the metadata columns first, because the layout
can change between dataset versions.

The episode metadata of lerobot/libero (codebase v3.0) has no task column. In
that case the script maps the task text to its `task_index` with
meta/tasks.parquet, and reads the `episode_index` and `task_index` columns of
data/*.parquet (about 20 MB, no video).

Usage:
    python imitation/find_episodes.py --suite libero_object --task-id 0 \
        --out runs/imitation/obj0_episodes.json
"""

from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import random
import sys
from pathlib import Path


def ensure_libero_config() -> None:
    """Write LIBERO's config.yaml if it is missing.

    `import libero.libero` asks a question on stdin when the file is missing. In a
    notebook or under nohup that blocks or fails, so the script writes the
    default config first.
    """
    cfg_dir = Path(os.environ.get("LIBERO_CONFIG_PATH", Path.home() / ".libero"))
    cfg_file = cfg_dir / "config.yaml"
    if cfg_file.exists():
        return
    spec = importlib.util.find_spec("libero")
    if spec is None or not spec.submodule_search_locations:
        sys.exit("LIBERO is not installed. Install lerobot[libero], or pass --task-text.")
    root = Path(next(iter(spec.submodule_search_locations))) / "libero"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "benchmark_root": root,
        "bddl_files": root / "bddl_files",
        "init_states": root / "init_files",
        "datasets": root.parent / "datasets",
        "assets": root / "assets",
    }
    cfg_file.write_text("".join(f"{k}: {v}\n" for k, v in paths.items()))
    print(f"Wrote {cfg_file}")


def libero_task_text(suite: str, task_id: int) -> str:
    ensure_libero_config()
    from libero.libero import benchmark  # type: ignore[import-not-found]

    task = benchmark.get_benchmark_dict()[suite]().get_task(task_id)
    return task.language


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo-id", default="lerobot/libero")
    ap.add_argument("--suite", default="libero_object")
    ap.add_argument("--task-id", type=int, default=0)
    ap.add_argument("--task-text", help="Skip LIBERO and use this task text.")
    ap.add_argument("--split-name", default="obj0")
    ap.add_argument("--n-demos", type=int, help="Keep a fixed random subset of this many episodes.")
    ap.add_argument("--out", type=Path, help="Write the result as JSON to this file.")
    args = ap.parse_args()

    import pandas as pd
    from huggingface_hub import snapshot_download

    task_text = args.task_text or libero_task_text(args.suite, args.task_id)
    print(f"Task ({args.suite} {args.task_id}): {task_text}")

    root = snapshot_download(args.repo_id, repo_type="dataset", allow_patterns=["meta/*", "meta/**"])
    ep_files = sorted(glob.glob(f"{root}/meta/episodes/**/*.parquet", recursive=True))
    eps = pd.concat([pd.read_parquet(f) for f in ep_files], ignore_index=True)
    print(f"meta/episodes columns: {list(eps.columns)}")

    task_index = None
    if "tasks" in eps.columns:
        ids = [int(r.episode_index) for r in eps.itertuples() if task_text in list(r.tasks)]
        source = "meta/episodes 'tasks' column"
    else:
        tasks = pd.read_parquet(f"{root}/meta/tasks.parquet")
        print(f"meta/tasks columns: {list(tasks.columns)}, index: {tasks.index.name}")
        texts = tasks.index if "task" not in tasks.columns else tasks["task"]
        hits = [int(ti) for text, ti in zip(texts, tasks["task_index"], strict=True) if text == task_text]
        if len(hits) != 1:
            sys.exit(f"Expected one task_index for the task text, found {hits}.")
        task_index = hits[0]
        data_root = snapshot_download(args.repo_id, repo_type="dataset", allow_patterns=["data/**/*.parquet"])
        data_files = sorted(glob.glob(f"{data_root}/data/**/*.parquet", recursive=True))
        cols = ["episode_index", "task_index"]
        frames = pd.concat([pd.read_parquet(f, columns=cols) for f in data_files], ignore_index=True)
        per_ep = frames.groupby("episode_index")["task_index"].agg(["min", "max"])
        mixed = per_ep[per_ep["min"] != per_ep["max"]]
        if len(mixed):
            sys.exit(f"Episodes with more than one task_index: {list(mixed.index)}")
        ids = sorted(int(e) for e in per_ep.index[per_ep["min"] == task_index])
        source = f"data/*.parquet task_index == {task_index}"

    if not ids:
        sys.exit("No episodes match the task text. Check the suite and the task id.")
    n_task = len(ids)
    if args.n_demos is not None:
        if not 0 < args.n_demos <= n_task:
            sys.exit(f"--n-demos must be 1 to {n_task}, got {args.n_demos}.")
        # One fixed order of all task episodes: a smaller subset is always inside a larger one.
        ids = sorted(random.Random(0).sample(sorted(ids), n_task)[: args.n_demos])
        print(f"Subset: {args.n_demos} of {n_task} episodes")
    lengths = eps.set_index("episode_index").loc[ids, "length"]
    print(f"Source: {source}")
    print(f"{len(ids)} episodes, {int(lengths.sum())} frames, length {int(lengths.min())} to {int(lengths.max())}")
    print(f"Episode ids: {ids}")
    splits = json.dumps({args.split_name: ids}, separators=(",", ":"))
    print(f"--operation.splits='{splits}'")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        result = {
            "repo_id": args.repo_id,
            "suite": args.suite,
            "task_id": args.task_id,
            "task_text": task_text,
            "task_index": task_index,
            "episode_ids": ids,
            "task_episodes": n_task,
            "frames": int(lengths.sum()),
            "splits_arg": splits,
        }
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
