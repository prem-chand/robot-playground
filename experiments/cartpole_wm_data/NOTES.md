# Reward-free cart-pole dataset

Plan: [WM-2](../../docs/world-model-plan.md). Run: `uv run --extra dev --extra viz python experiments/cartpole_wm_data/run.py`. `--quick` proves the script in under 20 s and writes to `runs/cartpole_wm_data_quick/`. `--measure` writes `timing.json`. The data goes to `runs/cartpole_wm_data/dataset.npz`, with `dataset.json` beside it. `runs/` is ignored by git.

WM-3 trains on this file. The file holds no reward and no goal. Three policies make the episodes. The oracle is the WM-1 MPPI.

## Setup

- Plant: `robots/cartpole/cartpole.xml`. Control period 20 ms, so 10 physics steps. Each episode has `T = 200` control steps (4 s) and `T + 1` observations.
- Episode: a pure function of its seed. Kind `k` owns the seeds `3 j + k`, so `seed % 3` names the policy. The first accepted episodes of each kind, in seed order, make the file. A different seed set cannot enter by accident.
- Policies. All three see the WM-1 sensor noise (1 mrad on qpos, 10 mrad/s on qvel). The file stores the true state, not the noisy one.
  - `random`: smoothed random force. Ornstein-Uhlenbeck noise, std 4 N, time constant 0.2 s, plus a weak cart spring and damper (3 N/m, 2 N·s/m). Without the spring the cart left the view in 60% to 90% of episodes at std 1.5 to 8 N. Start: cart in ±1 m, pole angle uniform over the full circle.
  - `lqr`: the WM-1 LQR at the control period, plus Ornstein-Uhlenbeck action noise, std 6 N, time constant 0.1 s. Start: cart in ±0.5 m, pole in ±0.8 rad.
  - `mppi`: the WM-1 oracle at its push default (K = 256, 0.2 s horizon, σ = 6 N, λ = 10), plus white action noise of std 3 N. The noise is added after the plan, so the warm start stays clean. Start: cart in ±0.5 m, pole uniform over the full circle.
- Actions are clipped to ±20 N before they reach the plant. `act` holds what the plant applied.
- Rejection: an episode where the cart leaves ±1.5 m, or where MuJoCo raises an unstable-state error, is left out. The camera view is 3.6 m wide, so a cart at 1.5 m stays in the picture. The rejects are counted in `dataset.json`.
- Velocity: `lab.rollout` starts every episode at rest. So the first observation has zero velocity.
- Pixels: 64 × 64 RGB uint8, one frame for each observation, from one fixed camera. The camera looks along +y with no tilt, centered on the origin, 3.6 m wide. The frames come from a render-only copy of the model. It adds a headlight, hides the floor and makes the pole 0.035 m in radius instead of 0.02 m. At 64 px the true pole is less than 2 px wide. The physics model is not changed. The frames are rendered in the same worker call as the episode.
- `theta` in `obs` is not wrapped, so a pole that turns twice shows 4π. Wrap it before you plot or probe it.

## Arrays

| Name | Shape and type | Notes |
|---|---|---|
| `obs` | `(N, T+1, 4)` float64 | `qpos[0]` cart (m), `qpos[1]` pole angle (rad, 0 is upright), `qvel[0]`, `qvel[1]` |
| `act` | `(N, T, 1)` float64 | Force in N. `act[:, t]` acts between `obs[:, t]` and `obs[:, t+1]`. |
| `seed` | `(N,)` int64 | Ascending. |
| `policy` | `(N,)` int8 | 0 `random`, 1 `lqr`, 2 `mppi` |
| `pix` | `(N, T+1, 64, 64, 3)` uint8 | Absent with `--no-pixels`. |

`content_hash` in `dataset.json` is the SHA-256 over the name, type, shape and bytes of each array. It does not hash the `.npz` file, because a zip file holds a time stamp. `code_hash` covers this script, the WM-1 script, the planner, the oracle, `lab.py`, the model file and the MuJoCo version. A change in any of them changes the episodes, so the two hashes must move together.

## Timing probes before the prediction

These ran before the prediction below. They are the only runs. They used the final settings of the script, except that I changed the `random` policy first. The first version had no spring and std 6 N. It rejected 12 of 12 episodes. I tried std 1.5, 2.5 and 4 N with no spring, and std 4, 6 and 8 N with the spring. The spring and std 4 N were the first setting with no reject in 30 seeds. I chose it for that reason. It was not chosen for coverage.

One process, 4 episodes of each kind, 4 CPU cores, EGL on Mesa software rendering (`timing.json`):

| Policy | No pixels | With pixels |
|---|---|---|
| random | 0.024 s | 3.96 s |
| lqr | 0.025 s | 4.03 s |
| mppi | 12.3 s | 14.8 s |

A frame costs about 20 ms, so the pixel pass is 4 s of each 200-step episode. The probes saw 1 reject in 12 `lqr` episodes and 1 in 3 `mppi` episodes. Those counts are small.

## Prediction (recorded before the full run)

For 600 episodes, 200 for each policy, T = 200, on 4 workers:

- Accepted: all 600, after at most 100 extra seeds. About 95% of the `lqr` seeds and 70% of the `mppi` seeds pass the rejection rule.
- Wall time: 20 to 30 min with pixels. The sum of the probe times is about 76 core-minutes, so 19 min on 4 cores plus the rejects. Without pixels it would be about 11 min, all of it from the oracle.
- Size: about 1.5 GB in memory (`pix` is 99% of it) and 30 to 150 MB on disk after compression, because the frames are mostly black.
- Coverage: each of the 36 bins of the wrapped pole angle holds at least 100 samples, which is 0.1% of the 120,000 frames. The two random starts cover the circle at the start of each episode, and the pole falls through the rest.
- Replay: 10 of 10 episodes equal bitwise, pixels too. The stored hash matches.
- What I expect to be weak: the `lqr` and `mppi` episodes spend most of their time near upright, so the angle histogram will peak at 0 by one to two orders of magnitude. The speed range of the pole will be wider on `random` than on the other two.
