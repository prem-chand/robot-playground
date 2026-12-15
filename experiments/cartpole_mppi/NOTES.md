# Cart-pole MPPI on the true dynamics: the oracle

Plan: [WM-1](../../docs/world-model-plan.md). Run: `uv run --extra dev --extra viz python experiments/cartpole_mppi/run.py`. Numbers: `result.json`.

This is the oracle for the world-model track. The planner uses the true MuJoCo dynamics. Later PRs swap those dynamics for a learned latent model. The planner code does not change.

## Setup

- Plant: `robots/cartpole/cartpole.xml`. Force limit ±20 N. Physics step 2 ms.
- Planner: `robot_pg.planning.Mppi` with `Oracle`. The oracle holds each control for 10 physics steps, so `control_dt` is 20 ms. One `mujoco.rollout` call plays the whole horizon.
- Defaults: K = 256 samples, horizon 1.5 s (H = 75 control steps), 1 update for each plan. σ and λ come from a short probe on the nominal start. The probe runs after this prediction. Its choice goes in this file.
- Cost, in the experiment and not in the library. Let `e = [x, 2 sin(wrap(θ)/2), ẋ, θ̇]`. The wrap puts θ in (-π, π], so a pole at 2π counts as upright. Near upright, `e` matches the state to second order.
  - Stage: `eᵀQe` on steps 1 to H-1 and `uᵀRu` on all H controls.
  - Terminal: `e_Hᵀ P e_H` on step H.
  - Rail: a large weight times `max(0, |x| - 2.5)²` on every step.
- LQR check. `A_c = A^10` and `B_c = Σ A^i B` come from `lab.linearize`, with i from 0 to 9. Q = diag(1, 10, 0.1, 0.1) and R = 0.01 for each control step. `P` solves the discrete Riccati equation for `(A_c, B_c)`, and `K_c` is its gain. With this stage and terminal split, the exact optimum of the linear problem is `u0 = -K_c z0` for any H.
- Push: a 0.1 s force on the pole, with the same sign and start time as `cartpole_lqr` (`draw(seed)`). 6 s episodes. Same sensor noise as `cartpole_lqr`. 5 seeds.
- Failure rules, each with the angle wrapped:
  - (a) the LQR rule: |θ| > π/2 or |x| > 3 m.
  - (b) rail only: |x| > 3 m.
  - Recovered: no failure and |θ| < 0.05 rad at the end.
- Swing-up: the pole starts hanging, at π plus the `draw` offset. 6 s. Success: for the whole last 1 s, |θ| < 0.1 rad and |θ̇| < 0.5 rad/s, with the cart inside ±3 m. 50 start states, seeds 0 to 49.
- Baselines on the same seeds. The 2 ms LQR comes from `cartpole_lqr/result.json` and does not run again. A new LQR with `K_c` runs every 20 ms.
- Latency. The main rows use latency 0. They say "compute not charged". One sweep uses latencies 0, 20 and 60 ms, and the measured plan time. The measured value is a constant in `timing.json`. It is never live wall time, because replay is bitwise. Every MPPI number in `result.json` and in the plots names its latency.
- Sweeps, one factor at a time around the defaults: K in {64, 256, 1024}, horizon in {0.5, 1.0, 1.5, 3.0} s, and three values of λ.

## Question

1. Near upright, does MPPI on the true dynamics give the LQR action? How does the gap fall with K?
2. How large a push can MPPI recover from, against the LQR at 2 ms (0.883 N·s) and the LQR at 20 ms?
3. Can MPPI swing the pole up from hanging?
4. What happens to the push limit when the plan time counts as latency?

## Timing probes before the prediction

The timing probes ran before this prediction. They were the only runs. No closed-loop run happened. The measured facts:

- `mujoco.rollout` costs about 4 µs for each cart-pole physics step.
- One call for K = 256 samples over 750 physics steps takes 812 ms on 1 thread and 123 ms on 12 threads.
- 75 chained calls, one for each control step, take 165 ms on 12 threads. That is slower than one call.
- 1 thread and 12 threads give bitwise equal states. One call and 75 chained calls give bitwise equal end states.

So the dynamics shape is a whole-horizon rollout, not a call for each step.

## Prediction (recorded 2026-12-15, before any closed-loop run)

- The author: pending.
- Claude:
  - LQR check: the gap to -K_c z0 falls about as 1/√K and is below 2% at K = 4096.
  - Push limit, LQR rule, latency 0: 1.0 to 1.2 N·s, about 20% above the 2 ms LQR (0.883 N·s).
  - Push limit, rail only: about 2 N·s, because MPPI can swing the pole up again.
  - LQR at 20 ms: about 0.80 N·s.
  - Swing-up at the default: 45 of 50 start states.
  - At the measured plan time as latency, the push limit falls below 0.3 N·s.

## Result

## Outside proof
