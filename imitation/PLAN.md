# Plan: ACT against Diffusion Policy on a LIBERO task

This file is the plan that came before the demo. The results and the final commands are in [README.md](README.md). The section [What changed in the runs](#what-changed-in-the-runs) lists where the runs differ from this plan.

## Goal

Train ACT and Diffusion Policy on the same public demonstrations of one Franka Panda task. Test both policies on the same 50 start states. Compare success, cost per action and training cost.

## Task and data

Main choice: LIBERO, one task, Franka Panda in MuJoCo.

- **Dataset:** `lerobot/libero` on the Hugging Face Hub. 1,693 demonstrations over 40 tasks, about 40 to 50 for each task. The download is 1.9 GB. The LeRobot docs recommend it over `HuggingFaceVLA/libero` (69.9 GB).
- **Inputs:** `observation.images.image` (third-person camera, 256×256), `observation.images.image2` (wrist camera, 256×256) and `observation.state` (8 values: end-effector position, orientation and gripper).
- **Actions:** 7 values, an end-effector delta and the gripper.
- **Task:** LIBERO-Object task 0, a pick and place into a basket. Use one task only, because ACT and Diffusion Policy in LeRobot do not read the language instruction.
- **Sim for the eval:** the LeRobot LIBERO env (`--env.type=libero --env.task=libero_object --env.task_ids='[0]'`). It runs on Linux only.

Fallback, if LIBERO does not run: ALOHA sim, transfer cube. The dataset is `lerobot/aloha_sim_transfer_cube_human` (50 human demonstrations). The env is `--env.type=aloha --env.task=AlohaTransferCube-v0`. This is the task of the ACT paper, and LeRobot has an ACT checkpoint for it (`lerobot/act_aloha_sim_transfer_cube_human`).

## Compute

A free or low-cost GPU is sufficient. Both policies use a ResNet-18 image encoder.

- **Kaggle Notebooks:** a free weekly GPU quota and sessions of up to about 12 hours. Two runs fit in one week.
- **Google Colab (free T4):** sessions can stop without warning. Save checkpoints often (`--save_freq`) and resume with `--config_path`.
- **A local NVIDIA GPU with 8 GB or more:** the simplest choice.

Budget about 3 to 5 GPU hours for each run. Measure the time of one training step in the first 10 minutes. Then set `--steps` so that each run fits the budget.

## Setup and commands

LeRobot 0.7.0 needs Python 3.12 or newer. Check the flag names with `lerobot-train --help` before a long run, because LeRobot changes quickly.

These are the planned commands. They use `lerobot/libero_obj0`, a one-task dataset that the runs did not make. The commands that ran are in [README.md](README.md#the-commands).

```sh
pip install "lerobot[training,diffusion,libero]"
export MUJOCO_GL=egl
```

Video decoding needs `torchcodec` or `pyav`.

Find the episodes of the task: get the task text from LIBERO, then find the episodes with the same text in the dataset metadata.

Train ACT. The planned chunk is 20 steps, because the default chunk of 100 steps is too long for this dataset.

```sh
lerobot-train --dataset.repo_id=lerobot/libero_obj0 \
  --policy.type=act --policy.chunk_size=20 --policy.n_action_steps=20 \
  --policy.push_to_hub=false --policy.device=cuda \
  --batch_size=32 --steps=50000 --save_freq=5000 \
  --output_dir=outputs/train/act_obj0 --job_name=act_obj0
```

Train Diffusion Policy. Set a 224×224 random crop of the 256×256 image, because the defaults suit PushT.

```sh
lerobot-train --dataset.repo_id=lerobot/libero_obj0 \
  --policy.type=diffusion --policy.crop_shape='[224,224]' \
  --policy.push_to_hub=false --policy.device=cuda \
  --batch_size=32 --steps=50000 --save_freq=5000 \
  --output_dir=outputs/train/dp_obj0 --job_name=dp_obj0
```

Evaluate both on the same 50 start states:

```sh
lerobot-eval --policy.path=outputs/train/act_obj0/checkpoints/last/pretrained_model \
  --env.type=libero --env.task=libero_object --env.task_ids='[0]' \
  --env.init_states=true --eval.n_episodes=50 --eval.batch_size=10 \
  --policy.device=cuda --output_dir=outputs/eval/act_obj0
```

Two eval-only variants use the same checkpoints:

- ACT with temporal ensembling: `--policy.n_action_steps=1 --policy.temporal_ensemble_coeff=0.01`.
- Diffusion Policy with 10 denoising steps: `--policy.num_inference_steps=10`.

## Success checks

Use the same task, the same demonstrations, the same 50 start states and a similar GPU budget.

| Metric | Source |
|---|---|
| Success rate with 95% interval | `pc_success` and its interval from `lerobot-eval`, 50 episodes |
| Steps to finish (successful episodes) | Episode lengths from the eval output |
| Time per action | Time of the policy call in the eval. Compare Diffusion Policy at 100 and 10 denoising steps. |
| Training cost | GPU hours and steps to the best checkpoint |
| Failure types | Notes on 10 failed rollouts for each policy (grasp miss, drop, stuck, wrong place) |

The demo passes when:

- Both policies train and evaluate end to end with the same setup.
- At least one policy gets more than 50% success. If both get less, debug before you record (crop size, chunk size, more steps).
- The result is honest. If the two intervals overlap, the verdict is "no clear winner".

Stretch: train both on 10 and 25 demonstrations to compare data efficiency.

## Video shot list (60 to 90 s)

| Time | Shot | On screen |
|---|---|---|
| 0 to 5 s | Title card | "ACT vs Diffusion Policy on a Franka Panda (LIBERO, MuJoCo)" |
| 5 to 15 s | 3 demonstration clips in a grid | "Public demonstrations, one pick-and-place task" |
| 15 to 35 s | ACT and Diffusion Policy side by side from the same start state, both succeed | Policy name above each side |
| 35 to 50 s | One failure of each, side by side | A short label for each failure type |
| 50 to 65 s | Results chart | Success with interval, time per action, GPU hours |
| 65 to 80 s | One finding | For example, the effect of temporal ensembling or fewer denoising steps |
| 80 to 90 s | End card | Name and the repo link |

`lerobot-eval` saves rollout MP4s. ffmpeg (`hstack`) puts two clips side by side.

## What changed in the runs

The runs follow this plan, with these differences. [README.md](README.md) has the details.

- **Episode selection.** `lerobot-edit-dataset` could not split `lerobot/libero` in LeRobot 0.7.0. The runs select the task episodes with `--dataset.episodes` on the full dataset. Thus the policies normalize with the statistics of all 40 tasks, not of the one task.
- **Second task.** The runs add LIBERO-10 task 0, a long task with two objects.
- **Demonstrations for each task.** LIBERO-Object task 0 has 44 demonstrations. LIBERO-10 task 0 has 33, fewer than the estimate of 40 to 50.
- **Diffusion Policy settings.** The runs use horizon 16 and 8 action steps, with the 224×224 crop.
- **Image size.** The evals set the env images to 256×256 to match the dataset.
- **Settle steps.** On LIBERO-10 task 0, two more eval-only variants let the env wait 20 no-op steps after reset, not 10.
- **Training steps.** ACT trained for 260,000 steps and Diffusion Policy for 150,000, each in 3.1 to 3.2 GPU hours on one RTX 5090.
- **Data efficiency.** The stretch ran on LIBERO-Object task 0 only, with one training seed for each subset size. No prediction was written before these runs. The subset runs shared the GPU with another job.
