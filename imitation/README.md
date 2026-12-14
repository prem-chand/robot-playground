# ACT against Diffusion Policy on two LIBERO tasks

This demo trains two imitation-learning policies on the same human demonstrations and tests them on the same 50 start states. It does this for two tasks. The policies are ACT (Action Chunking with Transformers) and Diffusion Policy. Both come from [LeRobot](https://github.com/huggingface/lerobot) 0.7.0.

The tasks:

- **LIBERO-Object task 0**: "pick up the alphabet soup and place it in the basket". 44 demonstrations, 136 to 195 steps each. The env allows 280 steps.
- **LIBERO-10 task 0**: "put both the alphabet soup and the tomato sauce in the basket". This is a long task with two pick-and-place stages. 33 demonstrations, 245 to 367 steps each. The env allows 520 steps.

The robot is a simulated Franka Panda arm in MuJoCo (robosuite). The policy sees two 256×256 camera images (third person and wrist) and an 8-value robot state. It sends a 7-value action (end-effector delta and gripper).

The question: with the same data, the same compute budget and the same test, which policy completes the task more often? And what does each policy cost per action? Both tasks use the same settings and the same training steps.

[PLAN.md](PLAN.md) is the plan that came before the runs. It lists where the runs differ from it.

## Results

<!-- RESULTS:BEGIN -->
### LIBERO-Object task 0: pick up the alphabet soup and place it in the basket

44 demonstrations, 136 to 195 steps each. The env allows 280 steps.

| Policy | Success (95% interval) | Steps to finish, successes (mean ± sd) | Time per action, ms (per network call) | Train GPU hours | Train steps | Note |
|---|---|---|---|---|---|---|
| ACT | 50/50 = 100% (93% to 100%) | 132 ± 5 | 0.7 (6.0), batch 10 | 3.2 | 260,000 |  |
| ACT + temporal ens. | 50/50 = 100% (93% to 100%) | 133 ± 6 | 6.4 (6.4), batch 10 |  |  | eval only, ACT checkpoint |
| Diffusion Policy | 50/50 = 100% (93% to 100%) | 139 ± 9 | 54.3 (429.9), batch 10 | 3.2 | 150,000 |  |
| DP, 10 denoising steps | 50/50 = 100% (93% to 100%) | 141 ± 11 | 5.7 (45.3), batch 10 |  |  | eval only, DP checkpoint |

**Verdict:** No clear winner: the 95% intervals of ACT (93% to 100%) and Diffusion Policy (93% to 100%) overlap.

### LIBERO-10 task 0: put both the alphabet soup and the tomato sauce in the basket

33 demonstrations, 245 to 367 steps each. The env allows 520 steps.

| Policy | Success (95% interval) | Steps to finish, successes (mean ± sd) | Time per action, ms (per network call) | Train GPU hours | Train steps | Note |
|---|---|---|---|---|---|---|
| ACT | 46/50 = 92% (81% to 97%) | 264 ± 31 | 0.7 (6.0), batch 10 | 3.2 | 260,000 |  |
| ACT, 20 settle steps | 49/50 = 98% (90% to 100%) | 268 ± 43 | 0.7 (5.5), batch 10 |  |  | eval only, ACT checkpoint, env waits 20 steps after reset |
| Diffusion Policy | 47/50 = 94% (84% to 98%) | 264 ± 27 | 53.8 (429.6), batch 10 | 3.1 | 150,000 |  |
| DP, 20 settle steps | 48/50 = 96% (87% to 99%) | 262 ± 25 | 53.9 (428.5), batch 10 |  |  | eval only, DP checkpoint, env waits 20 steps after reset |

**Verdict:** No clear winner: the 95% intervals of ACT (81% to 97%) and Diffusion Policy (84% to 98%) overlap.

![Success rate with 95% intervals for both tasks](results/success_rate.png)

![ACT and Diffusion Policy side by side on LIBERO-Object task 0](../docs/media/imitation_obj0.gif)

LIBERO-Object task 0, eval episode 0 (the same start state for both). ACT left, Diffusion Policy right. Both succeed: ACT in 127 steps, Diffusion Policy in 144.

![ACT and Diffusion Policy side by side on LIBERO-10 task 0](../docs/media/imitation_long0.gif)

LIBERO-10 task 0, eval episode 0 (the same start state for both). ACT left, Diffusion Policy right. Both succeed: ACT in 248 steps, Diffusion Policy in 242.

The clips play in real time (20 steps per second). The clip that finishes first holds its last frame.

What the runs show:

- **Success: no clear winner on either task.** Both policies complete LIBERO-Object task 0 in all 50 episodes. On the long LIBERO-10 task 0, ACT completes 46 and Diffusion Policy 47. Every failure on the long task runs to the 520-step limit.
- **Cost per action: ACT is much cheaper.** For a batch of 10 environments, ACT takes 0.7 ms per action (6 ms per network call). Diffusion Policy with its 100 denoising steps takes 54 ms per action (430 ms per network call), about 75 times more. With 10 denoising steps, Diffusion Policy takes 5.7 ms per action, about 8 times more than ACT, with no loss of success on LIBERO-Object task 0.
- **Falling objects at the start.** With 20 settle steps, ACT completes 49 and Diffusion Policy 48 of the 50 long-task episodes. These intervals overlap with the stock rows, so 50 episodes cannot show that the falling objects cause failures.
- **Same budget.** Each training run took 3.1 to 3.2 GPU hours on one RTX 5090. Every eval ran with only the desktop apps on the GPU (about 1 GiB), so no row needs a †.

Each eval saves 10 rollout videos in `runs/imitation/eval/<run>/videos/`. `imitation/make_video.sh` puts two of them side by side.
<!-- RESULTS:END -->

How to read the table:

- **Success** is the number of the 50 episodes that complete the task, with a 95% Wilson interval.
- Each task has its own verdict. If the two 95% intervals overlap, the result is **no clear winner**. Fifty episodes cannot separate two policies that are close. The verdict line comes from the script, not from a person.
- **Steps to finish** counts only the successful episodes. The control rate is 20 Hz, so 100 steps is 5 s.
- **Time per action** is the mean wall-clock time of one `select_action` call on the GPU, for a batch of 10 parallel environments. Most calls return an action from the queue of the current chunk. A few calls run the network. The value in brackets is the mean time of the calls that run the network. The first call of an eval includes the CUDA warm-up, so the script leaves it out. A † marks timing from an eval that shared the GPU with another job. `eval_timed.py` samples the GPU memory of other processes during each eval.
- **GPU hours** is the wall-clock time of training on one RTX 5090.

## How to reproduce

You need Linux, an NVIDIA GPU with EGL, and [uv](https://docs.astral.sh/uv/). Training downloads about 2 GB of the `lerobot/libero` dataset from the Hugging Face Hub.

### On a local GPU

```sh
imitation/run_local.sh setup        # venv with lerobot 0.7.0 and CUDA 12.8 torch, in ~/.venvs (outside the repo)
imitation/run_local.sh check        # Python, torch, GPU architecture, video decoder
imitation/run_local.sh bg smoke     # 200 training steps and one short eval episode
imitation/run_local.sh bg all       # ACT, DP, the four evals and the results table
TASK=long0 imitation/run_local.sh bg episodes smoke train-act eval-act train-dp eval-dp eval-act-settle eval-dp-settle results
```

`TASK` selects the task: `obj0` (LIBERO-Object task 0, the default) or `long0` (LIBERO-10 task 0).

`bg` runs the steps with `nohup` and writes the log to `imitation/logs/`. Outputs go to `runs/imitation/` (gitignored). Each GPU step first checks that the GPU is free. The limits are in `run_local.sh --help`. `imitation/run_local.sh --help` lists all steps, and `resume-act` and `resume-dp` continue a stopped run from its last checkpoint. Checkpoints are saved every 5000 steps.

### On Kaggle

`imitation/act_vs_dp.ipynb` runs the same steps on a Kaggle GPU notebook. Each long cell states its expected time and its "done" sign. Use a T4. The P100 is too old for the CUDA 12.8 torch wheel. A Kaggle session has a time limit, so the notebook has resume cells. The last cell makes a zip of the eval outputs.

### The commands

The steps are plain LeRobot commands. For ACT:

```sh
lerobot-train --dataset.repo_id=lerobot/libero --dataset.episodes='[813,818,...]' \
  --policy.type=act --policy.chunk_size=20 --policy.n_action_steps=20 \
  --policy.push_to_hub=false --batch_size=32 --steps=N --save_freq=25000 --seed=1000 \
  --output_dir=runs/imitation/train/act_obj0

lerobot-eval --policy.path=runs/imitation/train/act_obj0/checkpoints/last/pretrained_model \
  --env.type=libero --env.task=libero_object --env.task_ids='[0]' --env.init_states=true \
  --env.observation_height=256 --env.observation_width=256 \
  --eval.n_episodes=50 --eval.batch_size=10 --seed=1000 --output_dir=runs/imitation/eval/act_obj0
```

For the long task, use `--env.task=libero_10` and the episodes of LIBERO-10 task 0. Diffusion Policy uses `--policy.type=diffusion --policy.horizon=16 --policy.n_action_steps=8 --policy.crop_shape='[224,224]'`. `imitation/eval_timed.py` wraps `lerobot-eval` with the same flags. It also records the steps of each episode and the time of each action in `timing.json`.

`imitation/find_episodes.py` finds the episodes of a task in `lerobot/libero` (44 for LIBERO-Object task 0, 33 for LIBERO-10 task 0). `imitation/make_video.sh` puts two rollout videos side by side with a caption above each.

## Extras

Eval-only variants use the same checkpoints. On LIBERO-Object task 0:

- **ACT with temporal ensembling.** The policy runs the network at each step (`n_action_steps=1`) and averages the overlapping chunks with weight `exp(-0.01 i)` (`temporal_ensemble_coeff=0.01`).
- **Diffusion Policy with 10 denoising steps** in place of 100 (`num_inference_steps=10`). This shows the speed and success trade.

On LIBERO-10 task 0:

- **20 settle steps.** After a reset, the LeRobot LIBERO env runs 10 no-op steps before the first observation. In LIBERO-10 task 0, three distractor objects (ketchup, milk, orange juice) are still in the air at that point. They land about 5 steps later. Some demonstrations also show objects that move in the first frames (for example, the orange juice tips over in episode 13). So it is not clear which start is closer to the data. `eval_timed.py --settle_steps=20` makes the env wait 20 steps, so the objects are at rest at the first observation. These rows show whether the falling objects change the result. The main rows use the stock env.

## Demo video

`imitation/make_demo_video.sh` builds the 90 s demo video (1920×1080, no audio) at `runs/imitation/video/demo_final.mp4`. It uses ffmpeg, the eval outputs, three dataset demos and a results chart. The failure clips need the videos of all 50 long-task episodes. LeRobot saves only 10, so run `TASK=long0 imitation/run_local.sh eval-act-render eval-dp-render` first. `AUTHOR` sets the name on the end card. The failure labels describe the picked episodes, so check them if the episodes change.

## Limits

Read the results with these limits:

- **Two tasks, one training seed each.** A different task or seed can change the order. The interval covers only the variation of the 50 start states.
- **Fifty episodes.** A 95% interval at 50 episodes is about ±13 percentage points near 50% success.
- **Normalization from the full dataset.** LeRobot 0.7.0 cannot split `lerobot/libero` into a one-task dataset (`lerobot-edit-dataset` fails with `KeyError: 'meta/episodes/chunk_index'`). The runs select the task episodes with `--dataset.episodes`. The policies then normalize with the mean and the standard deviation of all 40 tasks, not of the one task.
- **Diffusion Policy settings differ from the LeRobot defaults.** The 0.7.0 defaults (horizon 64, 32 action steps, no crop) suit PushT. This demo uses horizon 16 and 8 action steps, as in the Diffusion Policy paper for image tasks, and a 224×224 random crop of the 256×256 image.
- **ACT chunk of 20 steps.** The dataset metadata says 10 fps. But each frame is one 20 Hz control step of the simulator, so a chunk of 20 actions is 1 s of motion. The long task keeps the same chunk and the same Diffusion Policy horizon. Each policy has the image and the state at each chunk, so it does not need a chunk that covers the full task.
- **Image size.** The LIBERO env in LeRobot renders 360×360 by default. The dataset images are 256×256. The checkpoint check compares only the channel count, so a wrong size passes silently. The evals set 256×256 explicitly.
- **Rendering differs from the dataset.** The camera views, the image orientation and the state layout of the eval env match the dataset (`imitation/check_obs.py` checks them). But the env renders a darker floor texture than the dataset frames. Both policies see the same shift.
- **Falling objects at the start of LIBERO-10 task 0.** See Extras. The main rows use the stock env, as a LeRobot user gets it.
- **Same compute, not the same steps.** Both policies get a similar GPU-hour budget. Diffusion Policy is larger and slower per step, so it trains for fewer steps.
- **Time per action depends on the GPU and the batch.** The values are for an RTX 5090 with 10 parallel environments.
