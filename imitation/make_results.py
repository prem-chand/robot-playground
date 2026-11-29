"""Make the results table (markdown) and one bar chart (PNG) from lerobot-eval outputs.

The config file (default imitation/results_config.json) lists one entry per run:
  label        name in the table and the chart
  eval_dir     folder with eval_info.json (and timing.json from eval_timed.py)
  train_dir    optional: training folder. gpu_hours.txt in it adds up the
               wall-clock hours of each training segment (run_local.sh writes it)
  gpu_hours    optional: number that replaces the value from train_dir
  train_steps  optional: training steps of the checkpoint
  note         optional: short text for the table

`compare` names the two labels for the verdict. If their 95% intervals overlap,
the verdict is "no clear winner". With several tasks, the config has a `tasks`
list. Each task has `title`, `short` (chart panel title), optional
`description`, `compare` and `runs`, and gets its own table and verdict.

Usage:
    python imitation/make_results.py [--config FILE] [--out-dir DIR]
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

Z95 = 1.959963984540054
# Desktop apps hold about 1 GiB on the test machine. More than this means another job shared the GPU.
SHARED_MIB = 2048


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for k successes in n trials, as fractions."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))


@dataclass
class Row:
    label: str
    n: int
    k: int
    lo: float
    hi: float
    steps_mean: float | None
    steps_sd: float | None
    call_ms_mean: float | None
    net_ms_mean: float | None
    others_max_mib: int | None
    batch_size: str | None
    gpu_hours: float | None
    train_steps: int | None
    note: str

    @property
    def rate(self) -> float:
        return self.k / self.n if self.n else math.nan


def successes_from_eval_info(info: dict) -> list[bool]:
    """Per-episode success flags from a lerobot-eval 0.7.0 eval_info.json."""
    if "per_task" in info:
        flags: list[bool] = []
        for task in info["per_task"]:
            flags.extend(bool(s) for s in task["metrics"]["successes"])
        return flags
    if "per_episode" in info:
        return [bool(e["success"]) for e in info["per_episode"]]
    raise ValueError("eval_info.json has neither per_task nor per_episode")


def load_row(entry: dict, base: Path) -> Row:
    eval_dir = base / entry["eval_dir"]
    info = json.loads((eval_dir / "eval_info.json").read_text())
    flags = successes_from_eval_info(info)
    n, k = len(flags), sum(flags)
    lo, hi = wilson(k, n)

    steps_mean = steps_sd = call_mean = net_mean = None
    batch = None
    others = None
    timing_path = eval_dir / "timing.json"
    if timing_path.exists():
        timing = json.loads(timing_path.read_text())
        eps = timing["episodes"][:n]
        if [e["success"] for e in eps] != flags:
            raise ValueError(f"{timing_path}: success flags differ from eval_info.json")
        steps = [e["steps"] for e in eps if e["success"]]
        if steps:
            steps_mean = sum(steps) / len(steps)
            var = sum((s - steps_mean) ** 2 for s in steps) / max(1, len(steps) - 1)
            steps_sd = math.sqrt(var)
        # The first call carries the CUDA warm-up, so it is left out.
        calls = timing["call_ms"][1:]
        net = timing.get("call_net", [None] * len(timing["call_ms"]))[1:]
        if calls:
            call_mean = sum(calls) / len(calls)
        net_calls = [ms for ms, flag in zip(calls, net, strict=True) if flag]
        if net_calls:
            net_mean = sum(net_calls) / len(net_calls)
        batch = ",".join(str(b) for b in timing["batch_size"])
        others = (timing.get("gpu_others") or {}).get("max_mib")

    gpu_hours = entry.get("gpu_hours")
    if gpu_hours is None and entry.get("train_dir"):
        f = base / entry["train_dir"] / "gpu_hours.txt"
        if f.exists():
            gpu_hours = sum(float(x) for x in f.read_text().split())

    return Row(
        label=entry["label"],
        n=n,
        k=k,
        lo=lo,
        hi=hi,
        steps_mean=steps_mean,
        steps_sd=steps_sd,
        call_ms_mean=call_mean,
        net_ms_mean=net_mean,
        others_max_mib=others,
        batch_size=batch,
        gpu_hours=gpu_hours,
        train_steps=entry.get("train_steps"),
        note=entry.get("note", ""),
    )


def verdict(a: Row, b: Row) -> str:
    if a.n == 0 or b.n == 0:
        return "No verdict: a run has no episodes."
    overlap = a.lo <= b.hi and b.lo <= a.hi
    if overlap:
        return (
            f"No clear winner: the 95% intervals of {a.label} ({a.lo:.0%} to {a.hi:.0%}) "
            f"and {b.label} ({b.lo:.0%} to {b.hi:.0%}) overlap."
        )
    win, lose = (a, b) if a.rate > b.rate else (b, a)
    return (
        f"{win.label} has the higher success rate ({win.rate:.0%} against {lose.rate:.0%}), "
        f"and the 95% intervals do not overlap."
    )


def _fmt(x: float | None, spec: str, dash: str = "not logged") -> str:
    return dash if x is None else format(x, spec)


def table(rows: list[Row]) -> str:
    head = (
        "| Policy | Success (95% interval) | Steps to finish, successes (mean ± sd) "
        "| Time per action, ms (per network call) | Train GPU hours | Train steps | Note |\n"
        "|---|---|---|---|---|---|---|\n"
    )
    lines = []
    for r in rows:
        succ = f"{r.k}/{r.n} = {r.rate:.0%} ({r.lo:.0%} to {r.hi:.0%})"
        if r.steps_mean is not None:
            steps = f"{r.steps_mean:.0f} ± {r.steps_sd:.0f}"
        else:
            steps = "no successes" if r.batch_size is not None else "not logged"
        if r.call_ms_mean is None:
            per_action = "not logged"
        else:
            per_net = _fmt(r.net_ms_mean, ".1f")
            per_action = f"{r.call_ms_mean:.1f} ({per_net}), batch {r.batch_size}"
            if r.others_max_mib is not None and r.others_max_mib > SHARED_MIB:
                per_action += " †"
        gpu = _fmt(r.gpu_hours, ".1f", "not recorded" if r.train_steps is not None else "")
        steps_trained = "" if r.train_steps is None else f"{r.train_steps:,}"
        lines.append(f"| {r.label} | {succ} | {steps} | {per_action} | {gpu} | {steps_trained} | {r.note} |")
    text = head + "\n".join(lines) + "\n"
    shared = [r for r in rows if r.others_max_mib is not None and r.others_max_mib > SHARED_MIB]
    if shared:
        names = ", ".join(f"{r.label} ({r.others_max_mib / 1024:.1f} GiB)" for r in shared)
        text += f"\n† Other jobs used GPU memory during these evals: {names}. Their timing is not from an idle GPU.\n"
    return text


def chart(groups: list[tuple[str, list[Row]]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    widths = [max(2, len(rows)) for _, rows in groups]
    fig, axes = plt.subplots(
        1, len(groups), figsize=(1.7 * sum(widths) + 1, 3.8), dpi=150, squeeze=False,
        gridspec_kw={"width_ratios": widths}, sharey=True,
    )
    for ax, (title, rows) in zip(axes[0], groups, strict=True):
        x = list(range(len(rows)))
        rates = [100 * r.rate for r in rows]
        err = [[100 * (r.rate - r.lo) for r in rows], [100 * (r.hi - r.rate) for r in rows]]
        ax.bar(x, rates, width=0.6, color="#3b6ea5", yerr=err, capsize=6, ecolor="#222222")
        for xi, r in zip(x, rows, strict=True):
            ax.text(xi, 100 * r.hi + 2, f"{r.rate:.0%}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x, [r.label.replace(", ", ",\n").replace(" + ", "\n+ ") for r in rows], fontsize=8)
        ax.set_ylim(0, 112)
        ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Success rate (%)")
    n = sorted({r.n for _, rows in groups for r in rows})
    fig.suptitle(f"Success on the same {'/'.join(map(str, n))} start states per task, 95% Wilson interval", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=here / "results_config.json")
    ap.add_argument("--out-dir", type=Path, default=here / "results")
    ap.add_argument("--base", type=Path, default=here.parent, help="Base for relative paths in the config.")
    ap.add_argument("--no-chart", action="store_true")
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text())
    tasks = cfg.get("tasks", [cfg])
    text = ""
    groups: list[tuple[str, list[Row]]] = []
    for task in tasks:
        rows = []
        for entry in task["runs"]:
            if not (args.base / entry["eval_dir"] / "eval_info.json").exists():
                print(f"Skip {entry['label']}: no eval_info.json in {entry['eval_dir']}")
                continue
            rows.append(load_row(entry, args.base))
        if not rows:
            continue
        title = task.get("title", "")
        if title:
            text += f"### {title}\n\n"
        if task.get("description"):
            text += f"{task['description']}\n\n"
        text += table(rows)
        by_label = {r.label: r for r in rows}
        a, b = task.get("compare", [rows[0].label, rows[-1].label])
        if a in by_label and b in by_label:
            text += f"\n**Verdict:** {verdict(by_label[a], by_label[b])}\n"
        text += "\n"
        groups.append((task.get("short", title), rows))
    if not groups:
        raise SystemExit("No eval results found.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "results.md").write_text(text)
    print(text)
    if not args.no_chart:
        chart(groups, args.out_dir / "success_rate.png")
        print(f"Wrote {args.out_dir / 'results.md'} and {args.out_dir / 'success_rate.png'}")


if __name__ == "__main__":
    main()
