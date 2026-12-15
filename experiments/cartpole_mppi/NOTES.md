# Cart-pole MPPI on the true dynamics: the oracle

Plan: [WM-1](../../docs/world-model-plan.md). Run: `uv run --extra dev --extra viz python experiments/cartpole_mppi/run.py`. Numbers: `result.json`. The full run needs about 17 CPU-hours. On this laptop (6 cores, 12 threads, Intel i7-9750H) that is about 2.5 h of wall time with the default 12 workers, and about 3.4 h with 5 busy cores. That was an estimate from measured plan times. The real full run took 3.0 h on 12 workers. See Run cost below. Finished jobs go to `runs/cartpole_mppi/`, so an interrupted run resumes. `--quick` proves the script end to end in under 1 min (23 s on this laptop) and writes to `runs/cartpole_mppi_quick/`.

This is the oracle for the world-model track. The planner uses the true MuJoCo dynamics. Later PRs swap those dynamics for a learned latent model. The planner code does not change.

## Setup

- Plant: `robots/cartpole/cartpole.xml`. Force limit ±20 N. Physics step 2 ms.
- Planner: `robot_pg.planning.Mppi` with `Oracle`. The oracle holds each control for 10 physics steps, so `control_dt` is 20 ms. One `mujoco.rollout` call plays the whole horizon.
- Defaults. There are two, one for each task. Both use K = 256 samples, latency 0 and 1 update for each plan. The planner seed is 1000 plus the episode seed, so it does not share a random stream with the sensor noise.
  - Push default: horizon 0.2 s (H = 10), σ = 6 N, λ = 10. It serves both push rules, the push sweeps and the latency sweep.
  - Swing-up default: horizon 1.5 s (H = 75), σ = 12 N, λ = 1000. It serves the swing-up rows and the swing-up sweeps.
  - Why two. The worker probe below chose one pair for both tasks. That pair swings up, but it does not hold a push. The worker probe found no pair that did both at a 1.5 s horizon. The operator probe below tested pushes only, and it found a setting that holds a push of 0.8 N·s. Before the full run I inferred, but did not test, that a 0.2 s horizon cannot swing the pole up. That inference was wrong. See Result, item 6. Both choices came from probes that ran after the prediction commit and before any sweep.
  - Caveat for the push default. The operator probe used seeds 0 and 1 and 5 settings. Push seeds 0 to 4 of the sweeps include those two seeds. So the push default was chosen on 2 of its own 5 evaluation seeds, and its sweep rows are not a clean test of the choice.
- Probe: `run.py --probe` ran after the prediction commit and before any sweep. It chose σ = 12 N and λ = 1000. Stage 1 ran swing-ups from the exact hang and pushes of 0.8 N·s. It tried σ in {3, 6, 12} N and λ in {30, 100, 300, 1000}, on seeds 1000 to 1002. No pair recovered from the 0.8 N·s push. So stage 2 added pushes of 0.1 and 0.3 N·s on the same pairs and seeds. The score is the swing-up successes plus the pushes that left the pole up, with a tie going to the lower RMS tilt. The chosen pair scored 6 of 9: 3 of 3 swing-ups and 3 of 6 pushes. No pair did both well. At σ = 12 N and λ = 300, 5 of 6 pushes left the pole up, but 0 of 3 swing-ups passed. The table is in `probe.json`. The probe seeds are not evaluation seeds.
- Probe record. Before the probe, one plan from the hang showed the cost spread of the samples, and three manual swing-ups (seed 1000, 12 threads) tried (σ, λ) = (6, 30), (6, 3) and (12, 300). The pole reached |θ| < 0.1 at 1.6 to 2.3 s in all three. None met the hold rule: the last second had |θ| up to 0.07 to 0.24 rad and |θ̇| up to 0.76 to 1.31 rad/s. The grid changed three times before the probe ran: once after the cost spread and twice after the manual swing-ups. I added stage 2 after stage 1 showed no signal on pushes. After the probe, a manual check at the chosen pair (6 s, seeds 1000 and 1001) showed these facts. With no push, the final |θ| was 0.055 and 0.043 rad, against the 0.05 rad limit of "recovered". A push of 0.3 N·s made the pole fall on both seeds, and so did 0.6 and 0.8 N·s. So the push limit at this pair, the swing-up default, is probably far below the LQR's, and the prediction of 1.0 to 1.2 N·s will probably fail. The prediction stays as written.
- Operator probe, after the prediction commit and before any sweep. The worker probe default failed pushes, so the operator ran this table: push 6 s, the LQR failure rule, K = 256, seeds 0 and 1, latency 0. Each cell is the number of seeds that recovered.

  | horizon s, σ N, λ | no push | 0.8 N·s | 1.0 N·s |
  |---|---|---|---|
  | 0.2, 3, 1 | 2/2 | 1/2 | 0/2 |
  | 0.2, 3, 10 | 2/2 | 0/2 | 0/2 |
  | 0.2, 6, 10 | 2/2 | 2/2 | 0/2 |
  | 0.5, 3, 10 | 1/2 | 0/2 | 0/2 |
  | 0.5, 6, 30 | 1/2 | 1/2 | 0/2 |

  The row 0.2 s, σ = 6 N, λ = 10 is the only one with 2/2 at 0.8 N·s, so it is the push default. For comparison, the 20 ms LQR holds 0.84 N·s on the same seeds. The table does not tell the push limit of this row. On these 2 seeds it lies between 0.8 and 1.0 N·s if recovery is monotone in the impulse, which the bisection also assumes. The worker probe is the paragraph above. The two probes used different seeds and different settings.
- Weights and hold, measured in 3 s upright runs (seed 1000). The effective sample size of the weights is (Σw)²/Σw². At σ = 3 N and λ = 30 its median was 1.3 of 256. It was 2.3 at λ = 100, and 2.2 at σ = 1 and λ = 10. So at low λ a plan is close to its one best sample, and the control is noisy (std of u about 6 to 12 N). At the swing-up pair, σ = 12 N and λ = 1000, the median was 171 of 256. The hold is quiet there: RMS tilt 0.015 rad, peak |u| 5 N. At σ = 12 N and λ = 300 the median was 24.5, with RMS tilt 0.038 rad. At the swing-up pair the weights are nearly flat, so each plan moves the sequence only a little. I infer, but did not test, that this is why that pair reacts slowly to a push. Plain MPPI has no filter and no extra noise term, and the brief rules both out.
- Other looks after the prediction commit and before the sweeps. Timing runs on seeds 0 to 4, with the same code as the full run, gave 5 of 5 swing-ups at the swing-up default. The same runs gave push limits of 0.867, 0.871, 0.848, 0.863 and 0.844 N·s at the push default (LQR rule). I ran them to count plans, not to tune. No setting changed after them. The full run computes both again. I ran the LQR check on the oracle at 10 steps for 3 states. At K = 64 the gaps were 1.7%, 25% and 0.9%. At K = 1024 they were 0.04% and 1.7% for the first two states. The 25% came from a state with |K_c z0| of 0.6 N, where terms cancel. So I replaced that state with one that has |K_c z0| of 3.2 N, and all 3 states now have |K_c z0| above 2.4 N. I also ran the 20 ms LQR push limit for seeds 0 and 1: 0.840 and 0.848 N·s with the LQR rule, and the same with the rail-only rule. The prediction for it was about 0.80 N·s.
- Cost, in the experiment and not in the library. Let `e = [x, 2 sin(wrap(θ)/2), ẋ, θ̇]`. `2 sin(θ/2)` alone has period 4π, so it flips the sign of the error at 2π. The code wraps θ to (-π, π] first. A pole at 2π then counts as upright, and the cross terms of `P` keep their sign. Near upright, `e` matches the state to second order.
  - Stage: `eᵀQe` on steps 1 to H-1 and `uᵀRu` on all H controls.
  - Terminal: `e_Hᵀ P e_H` on step H.
  - Rail: a large weight times `max(0, |x| - 2.5)²` on every step.
- LQR check settings. The check uses its own σ = 0.3 N and λ = 0.009, with 60 updates at a frozen state. At K = 4096 each update is one `rollout` call. The defaults are too coarse for a gap of a few percent. The check runs at horizons of 10 and 75 steps, with K in {64, 256, 1024, 4096} and 3 small states. The short horizon shows the error of the pipeline. The long horizon adds the sampling error of 75 action dimensions.
- Limits of the check, known before the run. A NumPy run on the linear problem at σ = 0.3 N gave mean gaps of 25% to 96% at 75 steps for K from 4096 down to 256. The 75 action dimensions make the sampling error large. More updates did not remove it. So the 75-step rows will probably miss the 2% prediction, and they are not at a fixed point. The 10-step rows test the pipeline. Read them as the score of the prediction only with this note.
- LQR check. `A_c = A^10` and `B_c = Σ A^i B` come from `lab.linearize`, with i from 0 to 9. Q = diag(1, 10, 0.1, 0.1) and R = 0.01 for each control step. `P` solves the discrete Riccati equation for `(A_c, B_c)`, and `K_c` is its gain. With this stage and terminal split, the exact optimum of the linear problem is `u0 = -K_c z0` for any H.
- Push: a 0.1 s force on the pole, with the same sign and start time as `cartpole_lqr` (`draw(seed)`). 6 s episodes. Same sensor noise as `cartpole_lqr`. 5 seeds, 10 bisection steps on [0, 4] N·s.
- Failure rules, each with the angle wrapped:
  - (a) the LQR rule: |θ| > π/2 or |x| > 3 m.
  - (b) rail only: |x| > 3 m.
  - Recovered: no failure and |θ| < 0.05 rad at the end.
- Swing-up: the pole starts hanging, at π plus the `draw` offset. 6 s. Success: for the whole last 1 s, |θ| < 0.1 rad and |θ̇| < 0.5 rad/s, with the cart inside ±3 m. The default row uses 50 start states, seeds 0 to 49. Every other swing-up row uses 10 start states, seeds 0 to 9.
- Baselines on the same seeds. The 2 ms LQR comes from `cartpole_lqr/result.json` and does not run again. A new LQR with `K_c` runs every 20 ms.
- Latency. The main rows use latency 0. They say "compute not charged". The latency sweep belongs to the push default. It uses latencies 0, 20 and 60 ms, and the measured plan time of the push default. The measured value is a constant in `timing.json`. It is never live wall time, because replay is bitwise. Every MPPI number in `result.json` and in the plots names its latency.
- Measured plan time (`run.py --measure`), 9 runs each, alternating 1 thread and 12 threads. Medians, with the range in brackets:
  - Push default (K = 256, H = 10): 109 ms on 1 thread (107 to 111) and 16.7 ms on 12 threads (15.6 to 19.5).
  - Swing-up default (K = 256, H = 75): 808 ms on 1 thread (804 to 967) and 118 ms on 12 threads (114 to 185).

  The rollout is nearly all of a plan. The latency constant is the 12-thread median at the push default, 16.7 ms. The first draft of this script used 125 ms. That was the plan time at H = 75, and it does not fit a push default of H = 10. The prediction below, "at the measured plan time, the push limit falls below 0.3 N·s", was written against that 125 ms. The measured row now delays by 16 ms (the constant rounded to ticks), so it sits close to the 20 ms row. It is no longer the test the prediction named. `lab.rollout` rounds the latency to 2 ms ticks. The sweep keeps one plan for each control step and delays each action. A real planner of this speed would also plan less often. The sweep does not model that.
- Run cost, from measured times. A plan costs 108 ms at the push default (K = 256, H = 10) and 776 ms at the swing-up default (K = 256, H = 75), on 1 thread with 5 processes busy. The time is not linear in K: K = 1024 at H = 10 took 564 ms and at H = 75 took 3.15 s. A real swing-up episode at the default took 242 s for 300 plans. One real push bisection at the push default (10 episodes) took 2135 plans on average over seeds 0 to 4, which is 71% of the 3000 plans of ten full episodes, and 200 to 263 s. A fallen pole ends a push episode early. The CPU-hours of each block:
  - Push rows, LQR rule, 11 rows of 5 seeds: 6.3 h if every row ends early as often as the push default does, and 8.9 h if no episode ends early. The K = 1024 row and the 1.0 s row take 1.7 h and 1.6 h of the 6.3.
  - Push, rail-only rule at the push default: 0.45 h. A fallen pole does not end the episode, so I count full episodes.
  - Swing-up rows: 9.3 h. The default row with 50 start states is 3.2 h, and the K = 1024 row is 2.6 h.
  - LQR check: 0.94 h. The one job at K = 4096 and H = 75 took 750 s, and the run has 3 of them.
  - The 20 ms LQR baseline and the two videos are under 0.1 h.
  - Total: 17.0 h, or 19.6 h with no early ends. With 12 workers, each plan took 1.79 times longer at the push default and 1.66 times longer at the swing-up default. So 12 workers act as 6.7 to 7.2 cores, and the wall time is 2.4 to 2.9 h. With `--workers 5` it is 3.4 to 3.9 h. The longest single job is about 20 minutes.
  - This is an estimate, not a run. The other rows may end early more or less often than the push default.
- Sweeps, one factor at a time around the default of the same task. A push row reports the push limit and a swing-up row reports the swing-up count. No row reports both. The tables are `MPPI push rows` and `MPPI swing-up rows` in `result.json`.
  - Push, LQR rule, 5 seeds: K in {64, 256, 1024}, horizon in {0.1, 0.2, 0.5, 1.0} s, λ in {3, 10, 30}, latency in {0, 20, 60, measured} ms. The rail-only push limit runs at the push default only.
  - Swing-up: K in {64, 256, 1024}, horizon in {0.5, 1.0, 1.5, 3.0} s, λ in {300, 1000, 3000}.
  - A bisection that never fails is flagged, because its limit is then the bracket top of 4 N·s.
- Job cache. A job key holds the whole `Config` (K, horizon, σ, λ, latency), the seed and the episode length. A row with other settings never reads the cache of another row. The cache file name also holds a hash of `run.py`, the planner, `lab.py` and the cart-pole model. Any edit to those files starts a new cache.

## Question

1. Near upright, does MPPI on the true dynamics give the LQR action? How does the gap fall with K?
2. How large a push can MPPI recover from, against the LQR at 2 ms (0.883 N·s) and the LQR at 20 ms?
3. Can MPPI swing the pole up from hanging?
4. What happens to the push limit when the plan time counts as latency?

## Timing probes before the prediction

The timing probes ran before this prediction. Apart from the unit tests, they were the only runs. No closed-loop run happened. The measured facts:

- `mujoco.rollout` costs about 4 µs for each cart-pole physics step.
- One call for K = 256 samples over 750 physics steps takes 812 ms on 1 thread and 123 ms on 12 threads.
- 75 chained calls, one for each control step, take 165 ms on 12 threads. That is slower than one call.
- 1 thread and 12 threads give bitwise equal states. One call and 75 chained calls give bitwise equal end states.

So the dynamics shape is a whole-horizon rollout, not a call for each step.

## Prediction (recorded 2026-12-15, before any closed-loop run)

- The author: none. The author chose to give no prediction (2026-12-15, before the full run).
- Claude:
  - LQR check: the gap to -K_c z0 falls about as 1/√K and is below 2% at K = 4096.
  - Push limit, LQR rule, latency 0: 1.0 to 1.2 N·s, about 20% above the 2 ms LQR (0.883 N·s).
  - Push limit, rail only: about 2 N·s, because MPPI can swing the pole up again.
  - LQR at 20 ms: about 0.80 N·s.
  - Swing-up at the default: 45 of 50 start states.
  - At the measured plan time as latency, the push limit falls below 0.3 N·s.

## Result

![limits](limits.png)

The full run took 3 h on 12 workers and ended with exit 0. `diagnose.py` ran after it. It replays the weak rows and records how each one fails (`diagnose.json`).

Read the latency label on each MPPI number:

- "Latency 0 (compute not charged)" means that the action applies at once. The plan time does not count.
- Only the push latency rows charge a delay. The measured row uses 16.7 ms, the 12-thread median plan time of the push default, rounded to 16 ms. The median plan fits in the 20 ms period (the slowest of 9 runs took 19.5 ms), so this row is the only real-time MPPI number on this laptop. On 1 thread the same plan takes 109 ms.
- No swing-up number charges compute. A swing-up plan takes 118 ms on 12 threads, against a 20 ms period. So no swing-up number is a real-time result.
- The LQR rows charge no delay. The LQR needs microseconds.

| Quantity | Result | Claude's prediction | Verdict |
|---|---|---|---|
| LQR check, 10 steps, K = 4096, gap of the first action to -K_c z0, latency 0 (compute not charged) | 0.10% to 0.62% (3 states) | below 2% | holds |
| LQR check, 10 steps, median gap at K = 64, 256, 1024, 4096 | 1.7%, 1.1%, 0.25%, 0.23% | falls as 1/√K | not shown. The gap does not fall from 1024 to 4096, and 3 states are too few |
| LQR check, 75 steps, K = 4096 | 26% to 54% | below 2% | fails, as the limits note before the run said |
| Push limit, LQR rule, push default, latency 0 (compute not charged) | 0.844 to 0.871 N·s, median 0.863 | 1.0 to 1.2 N·s | fails |
| Push limit, LQR rule, LQR at 20 ms | 0.836 to 0.848 N·s, median 0.840 | about 0.80 N·s | 5% above the prediction |
| Push limit, rail only, push default, latency 0 (compute not charged) | no failure up to the 4 N·s bracket top, but not a limit (item 4) | about 2 N·s | no limit exists to score |
| Swing-up, swing-up default, latency 0 (compute not charged) | 49 of 50 start states | 45 of 50 | holds |
| Push limit, LQR rule, push default, measured plan time as latency (16 ms) | 0.707 to 0.734 N·s, median 0.723 | below 0.3 N·s, written against 125 ms | not tested as written. No row ran at 125 ms |

The author gave no prediction. The 2 ms LQR of `cartpole_lqr` holds 0.883 N·s on the same seeds.

1. **MPPI is about equal to the LQR at the same period.** At latency 0 (compute not charged), MPPI beats the 20 ms LQR on all 5 seeds, by 0.008 to 0.027 N·s (1% to 3%). The bisection step is 0.004 N·s. MPPI stays below the 2 ms LQR on all 5 seeds. Call it about equal to the 20 ms LQR, not better. The K = 1024 row has seed 1 at 0.828 N·s, below the LQR, so the gap is inside the spread of the planner seeds. Also, the push default was chosen on seeds 0 and 1 of its own 5 seeds (Setup). With the measured plan time as latency, MPPI falls to 0.723 N·s, 14% below the 20 ms LQR.
2. **Push sweeps**, LQR rule, median of 5 seeds in N·s. Each row changes one factor of the push default. All rows are latency 0 (compute not charged), except the latency rows.
   - K = 64, 256, 1024: 0.848, 0.863, 0.879.
   - Horizon 0.1, 0.2, 0.5, 1.0 s: 0.582, 0.863, 0.832, 0.523.
   - λ = 3, 10, 30: 0.836, 0.863, 0.750.
   - Latency 0, 16 (measured), 20, 60 ms: 0.863, 0.723, 0.703, 0.441.
3. **Most push limits measure a fall.** `diagnose.py` did not replay the K = 64, K = 1024 and λ = 3 rows. It ran each seed with no push and one bisection step above its limit. With no push, every seed of these rows ended recovered. One step above the limit, the pole fell past π/2 on every seed: the push default, horizon 0.1 s and 0.5 s, λ = 30, latency 20 ms and the measured latency. Two rows measure something else:
   - Latency 60 ms, seed 4: the limit of 0 is not a fall. With no push, the pole stays up but ends at -0.061 rad, outside the 0.05 rad band of "recovered". The other 4 seeds fall above their limits, at 0.42 to 0.46 N·s.
   - Horizon 1.0 s: the hold oscillates. With no push, the last second has |θ| up to 0.075 to 0.12 rad and |θ̇| up to 1.0 to 1.25 rad/s. Seed 3 fails "recovered" with no push at all. One step above the limit, 4 of 5 seeds stay up and end 0.08 to 0.18 rad off upright. So this row measures where an oscillation is at the last sample. It is not a push limit.
4. **Rail-only recovery is not monotone in the push.** The bisection reports no failure up to 4 N·s on all 5 seeds, but it probed only 2 N·s and above. `diagnose.py` ran 1.0, 1.5, 2.0 and 4.0 N·s on seeds 0 to 2:
   - At 1.5, 2.0 and 4.0 N·s, MPPI lets the pole go over, swings it up again and passes the swing-up hold test on all 3 seeds. The pole turns once, and twice at 4 N·s.
   - At 1.0 N·s it fails on 2 of 3 seeds. On seed 2 the cart left the rail at 4.35 s. On seed 0 the pole still spins at 6 s.
   - Seed 1 at 1.0 N·s passes "recovered", but in its last second the pole still swings through the bottom (|θ| up to 3.14 rad). The end test sees only the last sample.

   So the rail-only number is not a limit, and the bisection does not apply to this rule.
5. **The swing-up default is a tuned point.** Swing-up rows, latency 0 (compute not charged), 10 start states each:
   - K = 64, 256 (50 start states), 1024: 4, 49 of 50, 10.
   - Horizon 0.5, 1.0, 1.5 (50 start states), 3.0 s: 7, 0, 49 of 50, 6.
   - λ = 300, 1000 (50 start states), 3000: 1, 49 of 50, 0.

   The probe chose σ and λ at this point, on other seeds. Every row that moves one factor does worse, except K = 1024. `diagnose.py` replayed up to 3 failed seeds of each row. "Passed upright" below means that |θ| fell below 0.1 rad at some sample, so a pole that spins through the top counts.
   - The pole passed upright, then failed the 1 s hold test near upright: the one default failure (seed 21, |θ̇| up to 0.56 rad/s), K = 64 (3 of 3), horizon 0.5 s (2 of 3) and λ = 300 (3 of 3). The hold test needs |θ| < 0.1 rad and |θ̇| < 0.5 rad/s for the whole last second.
   - The pole never passed upright in 6 s: λ = 3000 (3 of 3) and horizon 1.0 s (2 of 3). The third 1.0 s seed passed upright at 5.75 s.
   - Horizon 3.0 s: two seeds spin at the end (|θ| up to 2.9 and 3.1 rad in the last second), and one holds at 0.17 rad. The third 0.5 s seed also still swings in the last second (|θ| up to 0.89 rad).

   I did not find why 1.0 s fails where 0.5 s and 1.5 s mostly pass. The cost is a sum over the horizon, so one λ weighs a different cost spread at each horizon. That is a guess, not a test.
6. **The push default also swings up.** `diagnose.py` ran a swing-up with the push default (0.2 s, σ = 6 N, λ = 10) on seeds 0 to 2. All 3 passed the hold test, upright at 1.9 to 3.1 s. That is 3 seeds, not 50. It contradicts the Setup inference that a 0.2 s horizon cannot swing up. Two caveats:
   - The cart came close to the 3 m rail: 2.76 m on seed 0 and 2.96 m on seed 1.
   - These swing-ups charge no latency. Its plan takes 16.7 ms, so a real-time swing-up looks possible, but no run tested it.

   So one setting may serve both tasks. Which default the oracle uses in WM-4 is an open decision.
7. **Plot defect.** In `limits.png` the legend covers the measured-latency row. Its value is in the table above. A fix to the plot code changes the hash of `run.py` and drops the job cache, so the fix waits for the next change to `run.py`.

## Outside proof

- **Second implementation.** `K_c` matches `python-control` to 1.8e-15, and `P` matches exactly. The Riccati residual is 2.7e-13.
- **The linear model is the oracle near upright.** Ten MuJoCo steps from z = 1e-3 with u = 0.1 N match `A_c z + B_c u` to 8.2e-7 of its size. So the LQR check compares MPPI with the true optimum of the plant it plans on.
- **The oracle is the plant.** The oracle equals a manual `mj_step` loop with a zero-order hold, bitwise. 1 thread and 12 threads give bitwise equal states (`tests/test_mppi.py`).
- **The planner alone.** On the exact linear model in NumPy, MPPI lands within 3% of `-K_c z0`. The worst of 10 seeds is 0.94% (`tests/test_mppi.py`).
- **Ordering of the baselines.** The 20 ms LQR (0.840 N·s) holds less than the 2 ms LQR (0.883 N·s), as expected for a slower loop. MPPI at 20 ms falls between them.
- **The gap against λ.** The plan asked for the LQR-check gap against K and λ. The check ran against K and the horizon at one λ (0.009). No λ sweep of the gap ran.
- **Failure modes.** `diagnose.py` replays one step above each push limit and records the failure. Items 3 to 5 above quote it.
- **Video.** `swing_up.mp4` is the swing-up default on seed 0. `push_at_limit.mp4` is the push default at 95% of the seed 0 limit, latency 0 (compute not charged).

## Surprise

1. **A 1 N·s push is harder than a 4 N·s push** under the rail-only rule. My guess, not tested: a large push throws the pole round once, and MPPI catches it on the way up. A push that just tips the pole over leaves it low, and MPPI must pump it up again within the rail.
2. **One update with 256 samples and a 0.2 s horizon matches the LQR** on pushes, within 3%, at the same period.
3. **The end test of "recovered" is weak.** It passes a pole that still swings through the bottom, and it fails a pole that holds at 0.06 rad. The hold test of the swing-up looks at the whole last second. WM-4 compares a learned model with this oracle, so it should score push recovery with a hold test over a window. The rows of this run keep the rule that the prediction named.
