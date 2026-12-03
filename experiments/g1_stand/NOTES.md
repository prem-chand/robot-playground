# Unitree G1 standing: push limits of a pose hold and a capture-point balance

Run: `uv run --extra dev --extra viz python experiments/g1_stand/run.py` (about 5 min on 6 workers). Numbers: `result.json`.

## Setup

- Model: `robots/unitree_g1/scene.xml` from MuJoCo Menagerie, loaded as `g1`. Its `stand` keyframe loads as `home`. 33.3 kg, center of mass 0.692 m above the floor, 29 position servos (kp 500, damping ratio 1). Ankle torque limit ±50 N m. Foot friction 0.6. dt 2 ms.
- Support: 4 contact spheres under each foot. From the home center of mass, the support edge is 11.7 cm forward, 5.3 cm back and 14.8 cm to the side.
- Hold: each servo holds its `home` angle. No feedback above the servos.
- Balance: the hold, plus a capture-point offset on four servo targets.
  - The capture point is ξ = c + v/ω. Here c is the center of mass, v is its velocity, and ω = √(g/z) = 3.77/s.
  - The error e is ξ minus the home center of mass.
  - Both ankle pitch targets move by 2.0 rad per m of e_x. Both hip roll targets move by 1.0 rad per m of e_y.
  - The controller runs every tick (500 Hz).
- Push: a horizontal force on the pelvis for 0.1 s. Forward (+x), backward (−x) or sideways (±y). No stepping.
- Failure: the pelvis drops below 0.6 m, or it tilts more than 0.6 rad. "Stands" also needs the pelvis above 0.75 m and its tilt below 0.1 rad at 4 s.
- Seeds (5): each seed draws these items.
  - Joint offsets of ±0.01 rad on all 29 joints at the start.
  - A push start from 1.0 to 1.2 s, and the sign of the sideways push.
  - Sensor noise: σ 1e-3 on qpos and 1e-2 on qvel.
- Limit: J* comes from 14 steps of bisection on 0 to 40 N s, for each seed.

## Question

How large a push can the G1 take before it falls, for a stiff pose hold and for a capture-point balance controller? How close does each controller come to the limit that the foot size sets?

## Prediction (recorded 2026-12-02, before any push run)

Before this, one run held the stand pose for 10 s with no push. The pelvis stayed at 0.79 m. No push ran before these predictions.

- The author: the hold controller survives a backward push of 10 to 20 N s.
- Claude: the limits follow the distance from the center of mass to the foot edge in the push direction (5.3 cm back, 11.7 cm forward, 14.8 cm to the side). A hand estimate of the capture-point bound m ω d gives about 6.7, 14.7 and 18.6 N s.
  - Hold: backward 5.0 to 6.5 N s, forward 11 to 14 N s, sideways 14 to 18 N s. That is 75% to 95% of the bound, because the joints are stiff servos and not rigid, and the push lasts 0.1 s and is not an impulse.
  - Balance: within 10% of the hold in each direction. Ankle feedback cannot move the center of pressure past the foot edge. The hip term can add at most about 20% backward.
  - Neither controller goes above 1.3 times the bound in any direction.

The list above keeps the words recorded before the push runs. "The bound" in it is the instant-push bound m ω d. The sections below call it the instant-push bound. The question to the author named a balance controller with ankle and hip feedback. The final controller has no ankle roll term and no hip pitch term (see "Probes after the prediction").

## Probes after the prediction

These probes ran after the prediction and before the 5-seed sweep. They chose the controller, so the sweep tests the controller on the same kind of push that tuned it. The probes used the nominal start: no joint offsets, no sensor noise, and the push at 1.0 s. Thus their limits differ a little from seed 0 of the sweep. For example, the probe gave a hold limit of 10.1 N s forward and the sweep gave 9.95 N s. The probe scripts are not in the repo.

1. A coarse hold grid (3 to 26 N s) in each direction.
2. Sign checks. A static +0.05 rad on both ankle pitch targets tips the robot back. −0.05 rad moves the center of mass 5.6 cm forward. +0.03 rad of ankle roll moves it +5 mm in y. +0.03 rad of hip roll moves it −13 mm in y.
3. Gain grids, with the limit on the nominal start by bisection:
   - Ankle pitch gain 0, 0.5, 1, 2 and 4 gave forward limits of 10.1, 16.0, 17.8, 18.1 and 19.2 N s, and backward limits of 7.1, 7.9, 8.2, 8.3 and 8.2 N s.
   - Hip pitch feedback did not raise the backward limit at any gain, so it is not in the controller.
   - Ankle roll feedback lowered the sideways limit at every gain (19.8 N s with none, 17.7 N s at gain 4), so it is not in the controller.
   - Hip roll gain 0.5, 1 and 2 gave sideways limits of 21.3, 22.2 and 23.3 N s. Left and right pushes agreed to 0.02 N s.
   - The chosen gains (ankle pitch 2, hip roll 1) are round values below the best value of each grid. Both grids still rise at their top gain, so the gains are not tuned to the optimum.
4. The first sign of the roll terms was wrong. With it, a hip roll gain of 1 fell with a sideways push of 0.95 N s.

The capture bound in "Outside proof" adds a correction for the 0.1 s push length. Claude found it after the balance probe on the nominal start passed 14.7 N s forward, above the instant-push estimate. The correction is standard pendulum physics, but this order makes it a check after the fact, not a blind one.

## Result

![limits](limits.png)

| Push | Hold J* (5 seeds) | Balance J* (5 seeds) | Capture bound | Prediction (hold) |
|---|---|---|---|---|
| Forward | 9.83 to 10.28 N s (median 9.98) | 17.94 to 19.19 N s (median 18.28) | 17.58 N s | Claude 11 to 14 |
| Backward | 6.88 to 7.36 N s (median 7.20) | 7.88 to 8.66 N s (median 8.54) | 8.03 N s | author 10 to 20, Claude 5.0 to 6.5 |
| Sideways | 19.65 to 20.08 N s (median 19.89) | 22.05 to 22.50 N s (median 22.36) | 22.36 N s | Claude 14 to 18 |

Median J* divided by the capture bound: hold 0.57 forward, 0.90 backward and 0.89 sideways. Balance 1.04, 1.06 and 1.00.

The predictions were wrong in several places:

- The author's backward range (10 to 20 N s) is above the hold limit of 7.2 N s, and above the bound of 8.0 N s.
- Claude's hold ranges were too low backward and sideways, and too high forward.
- Claude's "balance within 10% of hold" was wrong. Balance adds 83% forward, 19% backward and 12% sideways.
- "Neither controller goes above 1.3 times the instant-push bound" held for the medians (balance 1.25, 1.28 and 1.20) but not for every seed. Balance forward on seed 2 reached 19.19 N s, 1.31 times the bound.

## Outside proof

- **Capture bound (analytic, first order).** A linear inverted pendulum, with its center of pressure held at the support edge from the start of a push of length T, can absorb J = m ω d · ωT / (1 − e^(−ωT)). Here ωT = 0.377, so the push-length factor is 1.20. `run.py` computes m, the center-of-mass height and d from the compiled model.
  - The pendulum ignores whole-body rotation, the drop in height, and foot slip. Thus it is an estimate and not a strict upper bound.
  - Balance lands at 0.98 to 1.09 times it per seed (medians 1.04, 1.06 and 1.00). The hold medians are 0.57 forward, 0.90 backward and 0.89 sideways.
- **Contact forces (MuJoCo).** `ground_check` replays seed 0 at 0.98 J* (stands) and at 1.05 J* (falls). It reads each contact force from the push to the fall, or to the end of the run.
  - The peak ankle effort in the 6 runs that fall is 7 to 38 N m, below the 50 N m limit. Thus the ankle torque limit does not cause these falls (seed 0).
  - In those runs, the center of pressure reaches 97.6% to 100% of the support edge before the fall. The edge comes from the foot spheres at the same tick. This is consistent with a fall over the foot edge. It is a weak check, because any body that tips over turns about the foot edge, and the ratio cannot go above 1.
- **Foot slip (seed 0, 0.98 J*).** The feet slide 48 to 56 mm in the sideways runs that stand, and 2 to 7 mm in the forward and backward runs that stand. Thus sliding is part of the sideways response. This experiment does not separate friction from the foot edge as the cause of the sideways fall.
- **Video.**
  - `hold_backward_stands.mp4` (0.95 J*) stands. `hold_backward_falls.mp4` (1.10 J*) tips back.
  - `balance_backward_stands.mp4` and `balance_backward_falls.mp4` show the same for balance.
  - At the balance controller's forward limit (0.95 times 18.28 N s), `hold_forward_at_balance_limit.mp4` tips forward and `balance_forward_at_balance_limit.mp4` stands.

## Surprise

1. **The hold is weakest forward, where the foot is longest.** It uses only 57% of the forward bound, but 90% of the backward bound. At 0.98 J* on seed 0, its center of pressure does reach the toe (98% of the edge), with 19 N m of ankle effort. Balance puts 35 N m on the ankles and keeps the robot up at nearly twice the push. A likely cause (inferred, not measured): the servo builds ankle torque only as the body tilts, so the center of pressure reaches the toe too late. The capture-point term moves it to the toe as soon as the capture point moves.
2. **Ankle roll feedback makes sideways balance worse. Hip roll feedback makes it better.** A likely cause (inferred, not measured): with both feet down, the hips move weight from one foot to the other across the 30 cm stance. The ankles can move the center of pressure only across one foot's width.
3. **Balance lands within 6% of the pendulum bound in all three directions (medians),** with simple proportional feedback on four joints. The probes at higher gains passed the bound: 19.2 N s forward at ankle pitch gain 4, and 23.3 N s sideways at hip roll gain 2. Thus the bound is an estimate and not a ceiling.
4. **The backward balance limit spreads by 9% across seeds** (7.88 to 8.66 N s, range over median). Every other limit spreads by 7% or less. Seeds 2 and 3 are low. The hold's backward limit is also low on seeds 2 and 3 (6.88 and 6.94 N s), so the draw affects both controllers. The 5 seeds do not show which part of the draw causes this.
5. **The balance controller makes the center of pressure jitter at rest.** From 0.2 s to the push on seed 0, its std along x is 18.5 mm for balance and 2.4 mm for the hold. A likely cause (inferred, not tested): the sensor noise on qvel goes through the capture-point term into the ankle targets at 500 Hz. The jitter uses part of the 5.3 cm backward margin.

## Next extension

- Get the gains from a model instead of a grid on the nominal start. For example, use an LQR on the `lab.linearize` model of the standing robot, as for the cart-pole. Then the sweep does not test on the pushes it was tuned on.
- Add a step. A capture step is the only way past the foot-edge bound.
- Filter the capture-point velocity, and measure how much of the backward margin the jitter costs.
- Sweep latency and foot friction on the balance controller. Friction 0.6 already lets the feet slide 5 cm sideways.
