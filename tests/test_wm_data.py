import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

PATH = Path(__file__).parents[1] / "experiments" / "cartpole_wm_data" / "run.py"


@pytest.fixture(scope="module")
def wm() -> ModuleType:
    spec = importlib.util.spec_from_file_location("cartpole_wm_data_run", PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def small(wm: ModuleType):
    return replace(wm.Spec(), steps=10, samples=8)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_episode_is_a_pure_function_of_its_seed(wm, small, seed):
    a, b = wm.episode(seed, True, small), wm.episode(seed, True, small)
    for key in ("obs", "act", "pix"):
        assert np.array_equal(a[key], b[key])
    other = wm.episode(seed + 3, False, small)
    assert not np.array_equal(a["obs"], other["obs"])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_episode_shapes_and_start_state(wm, small, seed):
    res = wm.episode(seed, True, small)
    kind = wm.KINDS[seed % 3]
    assert res["obs"].shape == (small.steps + 1, 4)
    assert res["act"].shape == (small.steps, 1)
    assert res["pix"].shape == (small.steps + 1, 64, 64, 3)
    assert res["pix"].dtype == np.uint8
    assert np.abs(res["act"]).max() <= wm.U_MAX
    assert np.array_equal(res["obs"][0, :2], wm.start(kind, seed, small))
    assert np.array_equal(res["obs"][0, 2:], np.zeros(2))
    assert res["pix"].std() > 5


def test_random_and_mppi_starts_cover_the_full_circle(wm, small):
    angles = [wm.start("random", seed, small)[1] for seed in range(300)]
    assert min(angles) < -3.0 and max(angles) > 3.0
    tilts = [wm.start("lqr", seed, small)[1] for seed in range(300)]
    assert max(abs(t) for t in tilts) <= small.lqr_tilt


def test_pixels_show_the_cart_position(wm, small):
    qpos = np.array([[-1.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
    pix = wm.frames(qpos, small)
    cols = []
    for frame in pix:
        bright = frame.max(axis=2) > 100
        cols.append(np.flatnonzero(bright.any(axis=0)).mean())
    assert cols[0] < cols[1] < cols[2]
    assert cols[1] == pytest.approx(31.5, abs=2.0)


def test_an_episode_whose_cart_leaves_the_view_is_rejected(wm, small):
    res = wm.episode(0, True, replace(small, x_max=0.0))
    assert res["reject"] == "cart left the view"
    assert "pix" not in res


def test_content_hash_covers_every_array_and_byte(wm):
    arrays = {"a": np.zeros((2, 3)), "b": np.zeros(4, dtype=np.uint8)}
    base = wm.array_hash(arrays)
    assert wm.array_hash({**arrays, "b": np.ones(4, dtype=np.uint8)}) != base
    assert wm.array_hash({**arrays, "a": np.zeros((3, 2))}) != base
    assert wm.array_hash({**arrays, "a": np.zeros((2, 3), dtype=np.float32)}) != base
    assert wm.array_hash({**arrays, "c": np.zeros(1)}) != base


def test_collect_writes_a_dataset_that_replays_bitwise(wm, small, tmp_path):
    arrays, stats = wm.collect(6, small, True, workers=1)
    assert not any(k in arrays for k in ("reward", "rew", "done"))
    assert arrays["seed"].tolist() == sorted(arrays["seed"].tolist())
    assert np.array_equal(arrays["policy"], arrays["seed"] % 3)
    assert np.bincount(arrays["policy"]).tolist() == [2, 2, 2]
    again, _ = wm.collect(6, small, True, workers=1)
    assert wm.array_hash(again) == wm.array_hash(arrays)
    info = wm.write_dataset(tmp_path, arrays, small, stats, workers=1)
    assert info["policy_mix"] == {"random": 2, "lqr": 2, "mppi": 2}
    assert json.loads((tmp_path / "dataset.json").read_text())["content_hash"] == info["content_hash"]
    check = wm.verify(tmp_path, small, count=4)
    assert check["stored_hash_matches"]
    assert all(check["replay_bitwise_equal"]) and len(check["replay_bitwise_equal"]) == 4


def test_verify_catches_a_changed_pixel(wm, small, tmp_path):
    arrays, stats = wm.collect(3, small, True, workers=1)
    arrays["pix"][1, 3, 10, 10, 0] ^= 255
    wm.write_dataset(tmp_path, arrays, small, stats, workers=1)
    check = wm.verify(tmp_path, small, count=3)
    assert not all(check["replay_bitwise_equal"])


def test_coverage_counts_wrapped_angles(wm):
    obs = np.zeros((3, 4, 4))
    obs[0, :, 1] = 2 * np.pi
    obs[1, :, 1] = np.pi - 0.01
    arrays = {"obs": obs, "policy": np.array([0, 1, 2])}
    cover = wm.coverage(arrays, wm.Spec())
    assert cover["by_policy"]["random"]["share_within_0.3_rad_of_upright"] == 1.0
    assert cover["by_policy"]["lqr"]["share_beyond_pi_over_2"] == 1.0
