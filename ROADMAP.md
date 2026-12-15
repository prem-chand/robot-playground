# Robot Playground: Project Concept

**Document type:** Descriptive and procedural\
**Writing standard:** ASD-STE100 (Simplified Technical English)\
**Default physics engine:** MuJoCo

## 1. Purpose

This document gives the concept for the Robot Playground project.

The Robot Playground is a software platform for experiments with learned world models and sampling-based planners in simulation. The world models are JEPA models that predict in a latent space. The planner is MPPI, a form of MPC.

The detailed steps, the checks, and the PR sequence for each phase are in [docs/world-model-plan.md](docs/world-model-plan.md).

## 2. Abbreviations

| Abbreviation | Meaning |
|---|---|
| CEM | Cross-Entropy Method |
| CMA-ES | Covariance Matrix Adaptation Evolution Strategy |
| CNN | Convolutional Neural Network |
| CPU | Central Processing Unit |
| DoF | Degree of Freedom |
| EMA | Exponential Moving Average |
| GPU | Graphics Processing Unit |
| JEPA | Joint-Embedding Predictive Architecture |
| LQR | Linear Quadratic Regulator |
| MJCF | MuJoCo XML model format |
| MLP | Multi-Layer Perceptron |
| MPC | Model Predictive Control |
| MPPI | Model Predictive Path Integral control |
| PPO | Proximal Policy Optimization |
| SIGReg | Sketched Isotropic Gaussian Regularization |
| Sim-to-real | Transfer from simulation to real hardware |
| VICReg | Variance-Invariance-Covariance Regularization |

## 3. Thesis

A latent world model is useful for control only if a planner can use it. The loss of the model and the quality of its images do not show this.

The Robot Playground has one main function. It measures how much control performance a planner keeps when the true dynamics are replaced by a learned latent model. It also finds where the model error breaks the plan.

All the capabilities in this document support this function.

## 4. Positioning

The prior work on latent world models and planning includes PLDM, DINO-WM, V-JEPA 2, LeWorldModel, and TD-MPC2. The links are in [docs/world-model-plan.md](docs/world-model-plan.md#prior-work).

This project reports each result against two references on the same start states:

- The same planner with the true dynamics.
- A controller with a known limit, such as an LQR with an analytic bound.

Thus each gap in performance has a cause:

- A gap between the true dynamics and the learned model is model error.
- A gap between the state cost and the latent goal cost is cost error.
- A gap between MPPI and the LQR is planner error.

The project does not train large models. It uses small robots and small models, so that each result is cheap to run again.

## 5. Architecture

### 5.1 Three Parts of a Planner

Each planner in the project has three parts. You can replace each part independently.

| Part | Interface | Examples |
|---|---|---|
| Dynamics | `step(z, u) -> z_next`, in batches of `K` samples | MuJoCo (the oracle), a JEPA latent model |
| Cost | `cost(z, u) -> (K,)`, summed over the horizon | A state cost, a distance to a goal embedding |
| Optimizer | `plan(z0) -> u` | MPPI, CEM, gradient descent through the model |

The oracle is MPPI with MuJoCo as the dynamics. It steps `K` copies of the robot with `mujoco.rollout`. The oracle gives the best result that the cost and the optimizer can get.

The planner is a controller like any other. It reads an observation and writes an action. It runs inside `lab.rollout`, which applies latency, pushes, and sensor noise.

### 5.2 Controller Contract

Each controller declares these properties:

- Control rate
- Latency
- Observation specification
- Action specification
- Compute budget

A planner must declare its real compute time as its latency. MPPI does not fit the per-tick budget of a simple controller. Thus it runs at its own rate, and its action reaches the plant after the measured compute time.

### 5.3 Reproducibility

Give each run a content hash. The hash includes these items:

- Robot model
- Controller
- Random seed
- Engine version

With this hash, you can replay each result exactly.

These rules apply to planners and models:

- MPPI uses a seeded random generator. Two plans from the same state and seed give the same action bitwise.
- Torch trains each model. The project exports the weights to an `.npz` file and runs the forward pass in NumPy. Thus replay does not depend on torch.
- The `digest` of a planner block covers the MPPI settings, the seed, and the SHA-256 of the weights.
- Importing `robot_pg` does not load torch.

## 6. Core Capabilities

### 6.1 Reward-Free Datasets

A world model learns from episodes, not from rewards. Each dataset stores the observations, the actions, the seed of each episode, and a content hash.

Collect the episodes from a mix of policies:

- Smoothed random actions
- A classical controller with action noise
- The oracle planner with action noise

Measure the coverage of the state space for each dataset. A model cannot predict states that the data does not contain.

### 6.2 JEPA World Models

The model has two parts:

- An encoder `f(obs) -> z`. The observation is the robot state or a camera image.
- A predictor `g(z, u) -> z_next`.

The model has no decoder. It trains on a multi-step prediction loss in the latent space. A regularizer prevents collapse. The default regularizer is SIGReg (LeJEPA). VICReg and an EMA target encoder are ablations.

Do these checks on each model:

1. Measure the standard deviation of each latent dimension and the effective rank of the latent covariance. A collapsed model fails, whatever its loss.
2. Fit a linear probe from the latent to the true MuJoCo state on held-out episodes. Report the probe accuracy against the prediction horizon.
3. Compare the model with an MLP of the same size that predicts the raw state.

### 6.3 Planning Costs in Latent Space

A model with no decoder cannot compute a state cost. The default cost is the squared distance from the predicted latent to the latent of a goal observation, plus an action cost.

This cost can be a weak measure of how near the goal is. Thus test the cost with the true dynamics before you use it with the learned model. Run the oracle with the state cost and then with the latent goal cost. The difference is the cost error.

### 6.4 Model-Gap Meter

The model-gap meter measures the difference between a learned model and MuJoCo.

The meter does these steps:

1. It runs the learned model open-loop from recorded states and actions.
2. It maps the predicted latents to the state with the linear probe.
3. It measures the divergence from the MuJoCo state over a time horizon.

The meter also runs along each failed episode of a planner. This shows if the model error was large before the failure.

### 6.5 Falsification

Do not report only the success rate. Find the conditions that cause each planner to fail.

Sweep these parameters to the failure point, with bisection or CMA-ES:

- Push size
- Model mass error
- Latency
- Number of MPPI samples and the horizon

Report the failure frontier for the oracle, the latent planner, and the LQR on the same seeds.

### 6.6 Classical Analysis of the Planner

Near an equilibrium, a planner acts like a linear feedback controller.

Do these steps:

1. Fit the local gain of the planner around the equilibrium.
2. Compare the gain with the LQR for the same plant and the same cost.
3. Calculate the stability margins of each closed loop.

With a quadratic cost and the Riccati terminal cost, the oracle MPPI action approaches the LQR action as the number of samples increases. This is a check of the planner code. The latent planner can then be compared with a known answer.

## 7. Long-Term Capabilities

These capabilities come after the phases in Section 8.

### 7.1 Pretrained Encoders

Compare an encoder that trains from the start with a frozen pretrained encoder, such as DINOv2 or V-JEPA 2. Measure the planner result and the compute time of each.

### 7.2 Gradient Planning

The latent model is differentiable. Compare MPPI and CEM with gradient descent through the model, at the same compute budget.

### 7.3 Learned Costs and Value

Add a learned value or a learned cost to the latent model. Measure if it extends the horizon that the planner can use.

### 7.4 Legged Robots

Apply the method to the Unitree G1 balance task. Compare the latent planner with the capture-point controller of `experiments/g1_stand`.

### 7.5 Real Data

Train a world model on data from a real robot. Use the model-gap meter to compare the model with the robot data.

## 8. Sequence of Work

Do the phases in this sequence. Each phase ends in a check against an outside reference. Do not start a phase before the check of the previous phase passes.

#### Phase 1: Oracle Planner

1. Make MPPI with MuJoCo as the dynamics on the cart-pole.
2. Make sure that, near the upright, the MPPI action approaches the LQR gain.
3. Measure the push limit and the swing-up success against the LQR.

#### Phase 2: Data and Model

1. Collect a reward-free cart-pole dataset (Section 6.1).
2. Train a JEPA model on the cart-pole state (Section 6.2).
3. Pass the collapse check and the probe check.

#### Phase 3: Latent Planner

1. Plan with MPPI in the latent space (Section 6.3).
2. Run the oracle with the state cost, the oracle with the latent goal cost, and the latent planner on the same seeds.
3. Add the model-gap meter (Section 6.4) and the falsification sweeps (Section 6.5).

#### Phase 4: Pixels and the Arm

1. Train the same model from 64×64 camera images of the cart-pole.
2. Plan the Panda reach to a goal image. Compare with the damped least-squares reach of `experiments/panda_reach`.

#### Phase 5: Long-Term Capabilities

1. Start the capabilities in Section 7.

## 9. Existing Work

The repo has earlier experiments that are not part of this concept:

- Classical controllers with limits: the Panda reach, the cart-pole LQR, and the G1 balance. The new work uses them as references.
- The cart-pole PPO against the LQR.
- The imitation track, ACT against Diffusion Policy on LIBERO. This track is closed.

These experiments stay in the repo with their results. They get no new runs unless a phase in Section 8 uses them as a reference.
