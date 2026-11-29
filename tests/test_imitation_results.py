import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parent.parent / "imitation" / "make_results.py"
_spec = importlib.util.spec_from_file_location("make_results", _PATH)
assert _spec is not None and _spec.loader is not None
mr = importlib.util.module_from_spec(_spec)
sys.modules["make_results"] = mr
_spec.loader.exec_module(mr)


def _eval_dir(
    root: Path, name: str, flags: list[bool], steps: list[int] | None = None, others_mib: int | None = None
) -> str:
    d = root / name
    d.mkdir(parents=True)
    info = {
        "per_task": [{"task_group": "libero_object", "task_id": 0, "metrics": {"successes": flags}}],
        "overall": {"n_episodes": len(flags), "n_success": sum(flags)},
    }
    (d / "eval_info.json").write_text(json.dumps(info))
    if steps is not None:
        eps = [{"success": f, "steps": s} for f, s in zip(flags, steps, strict=True)]
        timing = {
            "batch_size": [10],
            "episodes": eps,
            "call_ms": [50.0, 9.0, 1.0, 2.0, 8.0],
            "call_net": [True, True, False, False, True],
            "gpu_others": {"max_mib": others_mib},
        }
        (d / "timing.json").write_text(json.dumps(timing))
    return name


def test_wilson_matches_known_values():
    lo, hi = mr.wilson(40, 50)
    assert lo == pytest.approx(0.6696, abs=1e-4)
    assert hi == pytest.approx(0.8876, abs=1e-4)
    assert mr.wilson(0, 50)[0] == pytest.approx(0.0, abs=1e-12)
    assert mr.wilson(50, 50)[1] == pytest.approx(1.0, abs=1e-12)
    assert all(math.isnan(x) for x in mr.wilson(0, 0))


def test_overlapping_intervals_give_no_clear_winner(tmp_path: Path):
    a = mr.load_row({"label": "ACT", "eval_dir": _eval_dir(tmp_path, "a", [True] * 35 + [False] * 15)}, tmp_path)
    b = mr.load_row({"label": "DP", "eval_dir": _eval_dir(tmp_path, "b", [True] * 30 + [False] * 20)}, tmp_path)
    assert mr.verdict(a, b).startswith("No clear winner")


def test_separate_intervals_name_the_winner(tmp_path: Path):
    a = mr.load_row({"label": "ACT", "eval_dir": _eval_dir(tmp_path, "a", [True] * 45 + [False] * 5)}, tmp_path)
    b = mr.load_row({"label": "DP", "eval_dir": _eval_dir(tmp_path, "b", [True] * 15 + [False] * 35)}, tmp_path)
    assert mr.verdict(a, b).startswith("ACT has the higher success rate")


def test_steps_use_successes_only(tmp_path: Path):
    name = _eval_dir(tmp_path, "a", [True, False, True], steps=[100, 280, 120])
    row = mr.load_row({"label": "ACT", "eval_dir": name}, tmp_path)
    assert row.steps_mean == 110
    assert row.call_ms_mean == 5.0
    assert row.net_ms_mean == 8.5
    line = mr.table([row]).splitlines()[-1]
    assert "110 ± 14" in line
    assert "5.0 (8.5), batch 10" in line


def test_missing_timing_says_not_logged(tmp_path: Path):
    row = mr.load_row({"label": "DP", "eval_dir": _eval_dir(tmp_path, "b", [False, True])}, tmp_path)
    line = mr.table([row]).splitlines()[-1]
    assert line.count("not logged") == 2


def test_shared_gpu_marks_the_timing(tmp_path: Path):
    quiet = mr.load_row({"label": "ACT", "eval_dir": _eval_dir(tmp_path, "a", [True], [100], others_mib=1035)}, tmp_path)
    busy = mr.load_row({"label": "DP", "eval_dir": _eval_dir(tmp_path, "b", [True], [100], others_mib=6144)}, tmp_path)
    text = mr.table([quiet, busy])
    assert "†" not in text.splitlines()[2]
    assert text.splitlines()[3].count("†") == 1
    assert "DP (6.0 GiB)" in text


def test_two_tasks_get_their_own_tables(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    t = {
        "tasks": [
            {
                "title": "Easy",
                "short": "Easy",
                "compare": ["ACT", "DP"],
                "runs": [
                    {"label": "ACT", "eval_dir": _eval_dir(tmp_path, "a1", [True] * 50)},
                    {"label": "DP", "eval_dir": _eval_dir(tmp_path, "d1", [True] * 49 + [False])},
                ],
            },
            {
                "title": "Long",
                "short": "Long",
                "compare": ["ACT", "DP"],
                "runs": [
                    {"label": "ACT", "eval_dir": _eval_dir(tmp_path, "a2", [True] * 10 + [False] * 40)},
                    {"label": "DP", "eval_dir": _eval_dir(tmp_path, "d2", [True] * 40 + [False] * 10)},
                ],
            },
        ]
    }
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps(t))
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["x", "--config", str(cfg), "--out-dir", str(out), "--base", str(tmp_path), "--no-chart"])
    mr.main()
    text = (out / "results.md").read_text()
    assert text.index("### Easy") < text.index("No clear winner") < text.index("### Long")
    assert "DP has the higher success rate (80% against 20%)" in text
