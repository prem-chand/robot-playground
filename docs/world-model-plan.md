# Plan: JEPA world models and MPPI planning

This plan replaces the imitation track as the next work in this repo. The imitation track trained ACT and Diffusion Policy on LIBERO demonstrations. That work is closed. Its results stay in [imitation/README.md](../imitation/README.md).

## Goal

Learn a world model that predicts in a latent space, with no pixel or state decoder. Plan through that model with MPPI. Measure the planner against two outside references on the same sweeps:

- MPPI on the true MuJoCo dynamics, called the oracle below. It gives the ceiling for the planner and the cost.
- The fixed LQR of [experiments/cartpole_lqr](../experiments/cartpole_lqr/NOTES.md). Its push limit of 0.883 N·s is already measured.

The question for the whole track: how much of the oracle limit does a latent model keep, and where does the model error break the plan?

## What changes

- The imitation track gets no more runs. The README `Next` section points here.
- New planning code goes in `src/robot_pg/planning/`. It uses NumPy only.
- New training code goes in `src/robot_pg/wm/`. It uses torch from the `rl` extra and loads lazily, as `robot_pg.rl` does.
- Each step is an experiment folder under `experiments/`, with a `NOTES.md`, a prediction written before the run, and an outside proof.

## Prior work

Each row was checked against the arXiv listing or the venue page. The right column says only what those pages state.

| Paper | What this plan takes from it |
|---|---|
| Williams et al., [Information theoretic MPC for model-based reinforcement learning](https://homes.cs.washington.edu/~bboots/files/InformationTheoreticMPC.pdf), ICRA 2017 | The MPPI update. The paper also tests a cart-pole swing-up. |
| Sobal et al., [Learning from reward-free offline data: a case for planning with latent dynamics models](https://arxiv.org/abs/2502.14819), NeurIPS 2025 | PLDM. A latent model with a JEPA-style objective, trained on reward-free data, plans toward a goal state with MPPI. |
| Maes et al., [LeWorldModel](https://arxiv.org/abs/2603.19312), 2026 | An action-conditioned JEPA trained end to end from pixels. SIGReg stops collapse with no EMA target and no pretrained encoder. This is the nearest design to WM-3 and WM-5. |
| Balestriero and LeCun, [LeJEPA](https://arxiv.org/abs/2511.08544), 2025 | The SIGReg regularizer. |
| Zhou et al., [DINO-WM](https://arxiv.org/abs/2411.04983), ICML 2025 | A frozen DINOv2 encoder and a goal image. The planning cost is the squared distance between the predicted latent and the goal latent, minimized by CEM inside MPC. |
| Assran et al., [V-JEPA 2](https://arxiv.org/abs/2506.09985), 2025 | V-JEPA 2-AC trains an action-conditioned predictor on a frozen video encoder and runs MPC toward image goals on Franka arms. |
| Hansen et al., [TD-MPC2](https://arxiv.org/abs/2310.16828), ICLR 2024 | Trajectory optimization in the latent space of a decoder-free world model. |

## Data shapes

Name these shapes before any code. `K` is the number of MPPI samples, `H` the number of control steps in the horizon, `N` the number of episodes, and `T` the steps in an episode.

| Name | Shape and type | Notes |
|---|---|---|
| `Dynamics(z0, U)` | `(nz,) float64, (K, H, nu) float64 -> (K, H, nz) float64` | One rollout of the whole horizon. `Z[:, h]` is the state after control step h. The oracle uses `r_[qpos, qvel]` as `z`. The latent model uses its embedding. A call for each control step costs more than one call for the horizon. |
| `Cost(z, u)` | `(K, H, nz), (K, H, nu) -> (K,) float64` | A sum over the horizon, plus an optional terminal term. |
| `Mppi.plan(z0)` | `(nz,) -> (nu,)` | Keeps a warm-start sequence of shape `(H, nu)` and a seeded `numpy.random.Generator`. |
| Episode file | `obs (N, T+1, n_obs)`, `act (N, T, nu)`, `seed (N,)`, and `pix (N, T+1, 64, 64, 3) uint8` when pixels are on | One `.npz` for each dataset, plus a JSON with the content hash and the policy mix. It goes in `runs/`, which git ignores. |
| Model weights | `.npz` of float32 arrays, plus a SHA-256 | Torch trains the model. NumPy runs it, as [cartpole_ppo/export_policy.py](../experiments/cartpole_ppo/export_policy.py) did for PPO. |

The MPPI policy is a `lab.Policy`, so `lab.rollout` gives it latency, pushes and sensor noise with no new code. If the planner later goes into the block graph, its `digest` must cover the MPPI settings, the seed and the weight hash. Replay is bitwise, and the run hash trusts the `digest`.

## Pull requests in landing order

| Id | Change | Depends on |
|---|---|---|
| WM-0 | This plan and the README pointer | none |
| WM-1 | MPPI on the true dynamics, cart-pole | WM-0 |
| WM-2 | Reward-free cart-pole dataset | WM-1 |
| WM-3 | JEPA world model on cart-pole state | WM-2 |
| WM-4 | MPPI in the latent space, cart-pole state | WM-1, WM-3 |
| WM-5 | The same model and planner from cart-pole pixels | WM-4 |
| WM-6 | Panda reach to a goal image | WM-5 |

WM-2 uses the oracle MPPI as one data source, so it waits for WM-1. All later PRs are in sequence. Each PR ends in a check, so a failure stops the track at the PR that caused it.

## WM-0: this plan

- [ ] Files: `docs/world-model-plan.md`, `README.md` (`Next` section), `ROADMAP.md` (a rewrite of the concept around JEPA and MPPI).
- [ ] Result: the README and the roadmap point to this plan. The imitation results stay unchanged.
- [ ] Check: the links in this file open. `pytest`, `ruff` and `pyright` pass, with no code change.

## WM-1: MPPI on the true dynamics

- [ ] Depends on: WM-0.
- [ ] Files: `src/robot_pg/planning/mppi.py`, `src/robot_pg/planning/oracle.py`, `tests/test_mppi.py`, `experiments/cartpole_mppi/`.
- [ ] Change: a NumPy MPPI with a seeded generator, a warm start and a stated temperature `λ`. The oracle `Dynamics` steps `K` copies of the cart-pole with `mujoco.rollout`.
- [ ] Timing: the physics step stays 2 ms. Set `control_dt = 20 ms`, so one control step is 10 physics steps. State the horizon in seconds. Start at 1.5 s, which is `H = 75`, and sweep 0.5 s to 3 s. The push task got its own default of 0.2 s, and its sweep runs 0.1 s to 1.0 s.
- [ ] Cost: the angle term is `1 - cos θ`, so the cost is correct over the full circle. The other terms are the cart position, the two velocities and the force. The force limit stays ±20 N.
- [ ] Prediction: write it in `NOTES.md` before the first sweep. Give the push limit against the LQR value of 0.883 N·s, and the swing-up success from 50 start states.
- [ ] Result: the push limit and the swing-up success, 5 seeds, against `K`, the horizon, `λ` and the latency.
- [ ] Unit check: with the same seed, two plans from the same state give the same action bitwise. A plan on a 1-D double integrator moves toward the origin.
- [ ] Outside proof: near the upright, use the quadratic LQR cost with the terminal cost `xᵀPx`, where `P` solves the discrete Riccati equation at `control_dt`. With that terminal cost, the finite-horizon optimum equals the infinite-horizon LQR action `-K_lqr x`. Report the gap between the MPPI action and `-K_lqr x` against `K` and `λ`.
- [ ] Fair baseline: also run the LQR at `control_dt = 20 ms` on the same push seeds. The 0.883 N·s value is for an LQR that acts every 2 ms.
- [ ] Perf check: measure the wall time of one `plan` call at `K = 256` on the laptop CPU, at `H = 75` and at the push default of `H = 10`, and write it to `timing.json`. The latency constant is the time at the push default. The main rows use latency 0 and say "compute not charged". One latency sweep runs at 0, 20 and 60 ms and at the measured time. The measured time is a constant read from `timing.json`, never live wall time, because replay is bitwise. MPPI does not fit the 30 µs tick budget, so it runs at its own rate.

## WM-2: reward-free dataset

- [ ] Depends on: WM-1.
- [ ] Files: `experiments/cartpole_wm_data/run.py`, `experiments/cartpole_wm_data/NOTES.md`.
- [ ] Change: collect episodes from a mix of policies. Use smoothed random force, the LQR with action noise, and the oracle MPPI with action noise. Store no reward. Render 64×64 pixels from one fixed camera in the same pass, for WM-5.
- [ ] Result: one `.npz` and its JSON in `runs/`. Give the episode count, the steps and the size on disk.
- [ ] Check: replay 10 random episodes from their seeds and get the same arrays bitwise. Plot the coverage of the pole angle over the full circle and of the cart position. The swing-up needs states far from the upright.
- [ ] Perf check: measure the episodes per minute with and without pixels. If the pixel pass takes more than about one hour, collect the pixels on the 5090.

## WM-3: JEPA world model on cart-pole state

- [ ] Depends on: WM-2.
- [ ] Files: `src/robot_pg/wm/` for the model, the train loop and the export, `tests/test_wm_import.py`, `experiments/cartpole_wm/`.
- [ ] Change: an encoder `f(obs) -> z` and a predictor `g(z, u) -> z_next`. Train on a multi-step latent prediction loss with SIGReg against collapse. Export the weights to `.npz` and run the forward pass in NumPy.
- [ ] Prediction: write it before training. Give the linear-probe R² at horizons of 1, 10 and 50 control steps.
- [ ] Result: the latent prediction error against the horizon, and the probe R² from `z` to the true state against the horizon.
- [ ] Collapse check: report the standard deviation of each dimension of `z` and the effective rank of its covariance. A collapsed model fails this PR, whatever its loss.
- [ ] Outside proof: a linear probe from the predicted `z` to the true MuJoCo state, on held-out episodes. Compare against a baseline MLP of the same size that predicts the raw state.
- [ ] Import check: `import robot_pg` still does not load torch, per `tests/test_import_isolation.py`. Add `src/robot_pg/wm` to the pyright environments, as for `robot_pg/rl`.
- [ ] Perf check: the NumPy forward pass of `g` for `K = 256` samples must fit inside the WM-1 plan time budget divided by `H`. Measure the training time on the laptop CPU in the first run. Use the 5090 only if that time exceeds about one hour.

## WM-4: MPPI in the latent space

- [ ] Depends on: WM-1, WM-3.
- [ ] Files: `src/robot_pg/planning/latent.py`, `experiments/cartpole_latent_mppi/`.
- [ ] Change: a latent `Dynamics` from the exported weights. The cost is `‖z - f(obs_goal)‖²` plus the action cost, with `obs_goal` the upright at rest. The planner does not see the true state.
- [ ] Prediction: before the run, write the push limit and the swing-up success of each row below as fractions of row A.
- [ ] Result: one table with these rows on the same seeds. Give the push limit, the swing-up success from 50 start states, and the wall time of one plan call for each row.

  | Row | Dynamics | Cost |
  |---|---|---|
  | A | MuJoCo, the oracle | The WM-1 state cost |
  | B | MuJoCo, the oracle | `‖f(x) - f(x_goal)‖²`, with `f` applied to each predicted MuJoCo state |
  | C | The latent model | `‖z - f(obs_goal)‖²` |
  | LQR | none | The fixed LQR at `control_dt` |

- [ ] Outside proof: the gap from A to B is the cost of the latent goal distance. The gap from B to C is the cost of the model error. For each failure in row C, plot the latent prediction error along the failed episode.
- [ ] Known risk: [Latent Projection for Latent Planning](https://arxiv.org/abs/2610.26979) reports that a plain latent distance is a weak proxy for reachability. If row B is far below row A, the cost is the problem, not the model.
- [ ] Perf check: the wall time of one plan call in row C against row A. Row C must not be slower than row A.

## WM-5: cart-pole from pixels

- [ ] Depends on: WM-4.
- [ ] Files: a CNN encoder in `src/robot_pg/wm/`, `experiments/cartpole_wm_pixels/`.
- [ ] Change: the WM-3 model with a small CNN on 64×64 frames, trained on the 5090. Keep the planner and the cost from WM-4.
- [ ] Result: the WM-4 table with rows B and C for the pixel model.
- [ ] Collapse check and outside proof: the same as WM-3, with the probe from the pixel latent to the true MuJoCo state.
- [ ] Perf check: measure the encoder and predictor time for one plan call before training at full size. If NumPy inference is too slow for the plan rate, decide between ONNX Runtime and torch on CPU. Bitwise replay stays the rule.

## WM-6: Panda reach to a goal image

- [ ] Depends on: WM-5.
- [ ] Change: plan from the image of one fixed camera on the Panda scene to a goal image. Compare an encoder trained from scratch against a frozen pretrained encoder.
- [ ] Outside proof: the damped least-squares reach of [experiments/panda_reach](../experiments/panda_reach/NOTES.md) on the same targets.
- [ ] Scope: write the files, the checks and the perf box of this PR after WM-5. The results of WM-3 to WM-5 decide the encoder and the data size.

## Open decisions

Each decision has a default. The work follows the default until the owner changes it.

1. **The `imitation/` folder.** Default: keep the folder and its results as closed work. The other choice is to delete it from the repo.
2. **The roadmap concept.** Decided: `ROADMAP.md` is rewritten around JEPA world models and MPPI. This plan holds the PR detail for its phases.
3. **The anti-collapse term.** Default: SIGReg. WM-3 runs VICReg as one ablation only if SIGReg fails the collapse check.
4. **The sampling planner.** Default: MPPI. CEM is a one-flag ablation in WM-4.
5. **The two older next steps.** They are the PPO retrain with pushes, on branch `wip/ppo-v1`, and the G1 capture step. Neither is imitation work. Default: park both under this plan. The other choice is to drop them.

## What stays unproven

- No run in this plan has happened. Each number above is a target or a prediction slot, not a result.
- The training times and the dataset sizes are estimates until WM-2 and WM-3 measure them.
