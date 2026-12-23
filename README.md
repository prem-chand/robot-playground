# robot-playground

[![CI](https://github.com/prem-chand/robot-playground/actions/workflows/ci.yml/badge.svg)](https://github.com/prem-chand/robot-playground/actions/workflows/ci.yml)

Controller experiments on simulated robots in MuJoCo. Each experiment asks one question about a controller's limit, such as "how hard a push can it take?". It sweeps the disturbance to the failure point over 5 seeds, and checks the result against an outside proof: an analytic bound, a second implementation, or a linear model.

What the repo shows:

- **Classical control with checks.** Damped least-squares reach on a Franka Panda, LQR on a cart-pole, and capture-point balance on a Unitree G1 humanoid. Each limit has an independent check.
- **Learned against classical control.** A PPO policy against an LQR on the same plant, with a replay of the original torch run to 5e-8.
- **Imitation learning.** ACT against Diffusion Policy on two LIBERO manipulation tasks, tested on the same 50 start states with 95% intervals.
- **Quadrotor.** A cascaded position and attitude controller flies two quadrotors, including the Skydio X2. [The drone, step by step](docs/drone/index.md) explains the model and the control law in order.
- **Reproducible runs.** Each run has a content hash over the MuJoCo version, the compiled model, the controller graph and the seed.

| Panda, damped least-squares reach | Cart-pole, LQR: recovers from a push |
|---|---|
| ![Panda arm reaches a grid of hand targets](docs/media/panda_reach.gif) | ![Cart-pole LQR recovers from a push on the pole](docs/media/cartpole_push_recover.gif) |

## Quick start

Install [uv](https://docs.astral.sh/uv/). Then run one command. `uv run` makes the environment, installs the packages, and runs the tool:

```sh
git clone https://github.com/prem-chand/robot-playground.git && cd robot-playground
uv run robot-pg doctor
```

The Python package and the CLI use the short name `robot-pg`. `robot-pg doctor` prints the Python, MuJoCo and NumPy versions and the CPU. The last line is `ok`. The project uses Python 3.12.

To run the cart-pole experiment again (about 3 minutes on a 6-core laptop CPU):

```sh
uv run --extra dev --extra viz python experiments/cartpole_lqr/run.py
```

To train the cart-pole PPO policy (200k steps, seed 0), use the optional `rl` extra. It adds torch and gymnasium:

```sh
uv run --extra rl python -m robot_pg.rl --output cart_pole_ppo.pt --seed 0
```

## Results

All values are the median of 5 seeds, unless the row says otherwise. Each experiment folder holds the script, `NOTES.md`, the result JSON, the plots and the videos.

| Experiment | Question | Result | Outside proof |
|---|---|---|---|
| [Panda: reach limits](experiments/panda_reach/NOTES.md) | At what torque limit and latency does a 1 cm reach fail? | Torque: 0.51 of nominal, or 0.96 if the arm must stay off its joint stops (4 of 5 seeds). Latency: 111 ms. | Static gravity bound (0.59), joint-limit constraint forces |
| [Cart-pole: LQR limits](experiments/cartpole_lqr/NOTES.md) | How large a push, and how much pole-mass error, can a fixed LQR take? | Push: 0.883 N·s (5 seeds within 0.06%). Stays up from 0.05 to 12 times the nominal pole mass. | `python-control` gives the same gain to 1.4e-14 |
| [Cart-pole: MPPI on the true dynamics](experiments/cartpole_mppi/NOTES.md) | Planning on the exact MuJoCo model, does MPPI give the LQR action, hold a push and swing the pole up? | Push with the plan time not charged: 0.863 N·s, about equal to 0.840 for an LQR at the same 20 ms period. With the measured 12-thread plan time (16.7 ms) charged as latency: 0.723 N·s. With a median plan time under the period, that is the only real-time MPPI number. Swing-up with the plan time not charged: 49 of 50 start states. A swing-up plan takes 118 ms against a 20 ms period, so the swing-up is not real time. | `python-control` gives the same gain to 1.8e-15. At a frozen state (K = 4096, σ = 0.3 N, 60 updates), MPPI lands within 0.6% of the LQR action at a 10-step horizon. At the 75-step horizon of the swing-up it misses by 26% to 54% |
| [Cart-pole: own PPO policy against LQR](experiments/cartpole_ppo/NOTES.md) | How large a push and tilt can a PPO policy trained in an earlier private prototype of this project take, against an LQR on the same plant? | Push: PPO 0.0024 N·s, LQR 0.190 N·s. Release tilt: PPO 0.014 rad, LQR 0.640 rad. The PPO falls with no push in 2 of 5 seeds, and holds 0.12 rad only on the side it trained on. | Replay of the prototype torch run to 5e-8, static capture bound 0.747 rad |
| [Quadrotor: trajectory tracking](experiments/quadrotor_tracking/NOTES.md) | What does each derivative of the path buy as feedforward, and how fast can the drone fly a 1 m circle? | Top speed at 10 cm RMS error: 0.19 m/s with position feedback only, 2.49 m/s with up to jerk. | A linear model matches the errors within 1% at levels 0 to 2, and the tilt limit gives a speed bound |
| [Quadrotor: hoops and pillars at known positions](experiments/quadrotor_hoops/NOTES.md) | Can the drone plan and fly through a course without a touch, and how fast? | 30 of 30 courses clean at 2 m/s. With a planned time for each segment, 30 new courses: cascade 30, SE(3) 27, at a median of 5.1 s. | MuJoCo contacts on the real geoms, which the planner does not use |
| [Quadrotor: limits with motor lag, delay, noise, wind and pushes](experiments/quadrotor_limits/NOTES.md) | How much lag and delay can each controller take, and how fast can it still fly? | With 30 ms lag, 10 ms delay and noise, figure-eight at 10 cm RMS: cascade 4.28 m/s, SE(3) 5.27 m/s. The stability limits are within 6% of the prediction. | A linear model of one axis (roots and phase margin) |
| [Quadrotor: SE(3) controller against the cascade](experiments/quadrotor_se3/NOTES.md) | How do the two controllers compare on fast paths and from a large tilt? | Fastest 1 m circle at 10 cm RMS error: cascade 3.25 m/s, SE(3) 5.22 m/s when the motors keep roll and pitch first (3.34 m/s without). | The paper's equations, finite differences, and the motor thrust bound (5.52 m/s) |
| [Unitree G1: stand under a push](experiments/g1_stand/NOTES.md) | How large a push on the pelvis can a stiff pose hold, and a capture-point balance controller, take with no step? | Hold against balance. Forward: 9.98 and 18.28 N·s. Backward: 7.20 and 8.54 N·s. Sideways: 19.89 and 22.36 N·s. Balance lands within 6% of the pendulum bound (medians). Probes on the nominal start tuned the gains. | Capture-point bound of an inverted pendulum (17.58, 8.03, 22.36 N·s). Its push-length term came after a probe. In the MuJoCo contact forces, the ankle effort stays below its limit (38 of 50 N m), and the center of pressure reaches the foot edge before each fall (seed 0). That last part is a consistency check, not proof, because any fall tips over a foot edge. |

The prediction and the surprise for each result are in its `NOTES.md`. Several predictions were wrong, and the notes keep them.

### Imitation learning

| Demo | Question | Result |
|---|---|---|
| [ACT against Diffusion Policy](imitation/README.md) | With the same demonstrations and a similar GPU budget, which policy completes a LIBERO task more often on the same 50 start states? Two tasks: a short pick and place, and a long task with two objects. | No clear winner on either task (short: 50/50 and 50/50; long: 46/50 and 47/50). Per action on the GPU, ACT is about 75 times cheaper than Diffusion Policy at 100 denoising steps, and about 8 times cheaper at 10. |

![ACT and Diffusion Policy side by side on LIBERO-Object task 0](docs/media/imitation_obj0.gif)

LIBERO-Object task 0, the same start state. ACT left, Diffusion Policy right. Both succeed.

## How an experiment works

1. Write the question and, where possible, a prediction in `NOTES.md` before any run. The notes say when a probe ran first and no blind prediction was recorded.
2. Find each limit by bisection, for each of 5 seeds. Each seed changes the start state and the sensor noise.
3. Check the limit against at least one outside proof. Examples are an analytic bound, a second solver, a delayed linear model from `mjd_transitionFD`, or the video.
4. Save `result.json`, the plots and the videos next to the script.

## Platform

Each controller is a block with a declared rate, latency, input signals, output signals and compute budget. Each run gets a content hash, so you can replay it bitwise. The hash covers the MuJoCo version, the full compiled model, the graph with each block's class, spec and `digest`, and the seed. Two runs with the same hash replay bitwise on the same machine, except the wall-clock timing rows.

The concept is in [ROADMAP.md](ROADMAP.md).

```sh
uv run --extra dev pytest -q
uv run --extra dev ruff check
uv run --extra dev pyright
```

To build the drone docs as a website, then open `docs/drone/_build/index.html`:

```sh
uv run --extra docs sphinx-build -W docs/drone docs/drone/_build
```

## Layout

| Path | Contents |
|---|---|
| `src/robot_pg/` | Blocks, controllers, scenarios, the rollout loop, replay and the CLI |
| `src/robot_pg/robots/` | Robot models: cart-pole, the prototype cart-pole (`cartpole_playground`), diff-drive, Panda, Unitree G1 |
| `experiments/<name>/` | One script, `NOTES.md`, results, plots and videos for each experiment |
| `imitation/` | ACT against Diffusion Policy with LeRobot: runner, notebook, eval timing, results table |
| `docs/drone/` | The drone docs website and the script that makes its figures |
| `tests/` | Unit tests |

## Credits

- The Unitree G1 and Panda models come from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).
- Each model folder keeps its license file and a `VENDORED.txt` with the source commit.
- The imitation demo uses [LeRobot](https://github.com/huggingface/lerobot) and the `lerobot/libero` dataset of the [LIBERO](https://libero-project.github.io) benchmark.

## License

The code is under the MIT license in [LICENSE](LICENSE). Each vendored model keeps its own license file in its folder.

## Next

The next work is a JEPA world model with MPPI planning, first on the cart-pole and then from pixels. The steps, the checks and the open decisions are in [docs/world-model-plan.md](docs/world-model-plan.md). The imitation track is closed and gets no more runs.

These two steps are parked until the world-model work decides their place:

- Train the cart-pole PPO again from random starts with pushes, and run the same sweeps against the LQR.
- Give the G1 a capture step, the only way past the foot-edge bound, and get its balance gains from a linear model instead of a grid.
