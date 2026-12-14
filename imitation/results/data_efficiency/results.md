### 10 of 44 demonstrations

1,564 frames. Another job used about 10.7 GiB of the GPU during the training and the evals.

| Policy | Success (95% interval) | Steps to finish, successes (mean ± sd) | Time per action, ms (per network call) | Train GPU hours | Train steps | Note |
|---|---|---|---|---|---|---|
| ACT | 49/50 = 98% (90% to 100%) | 137 ± 6 | 1.0 (10.7), batch 10 † | 4.9 | 260,000 |  |
| Diffusion Policy | 48/50 = 96% (87% to 99%) | 140 ± 9 | 79.0 (621.0), batch 10 † | 4.7 | 150,000 |  |

† Other jobs used GPU memory during these evals: ACT (10.7 GiB), Diffusion Policy (10.7 GiB). Their timing is not from an idle GPU.

**Verdict:** No clear winner: the 95% intervals of ACT (90% to 100%) and Diffusion Policy (87% to 99%) overlap.

### 25 of 44 demonstrations

3,875 frames. The 25 include the 10 above. Another job used about 10.7 GiB of the GPU during the training. Each eval also shared the GPU (see †).

| Policy | Success (95% interval) | Steps to finish, successes (mean ± sd) | Time per action, ms (per network call) | Train GPU hours | Train steps | Note |
|---|---|---|---|---|---|---|
| ACT | 50/50 = 100% (93% to 100%) | 139 ± 22 | 0.9 (10.6), batch 10 † | 4.6 | 260,000 |  |
| Diffusion Policy | 40/50 = 80% (67% to 89%) | 141 ± 29 | 81.3 (646.6), batch 10 † | 4.6 | 150,000 |  |
| DP at step 100,000 | 39/50 = 78% (65% to 87%) | 145 ± 27 | 71.3 (568.8), batch 10 † |  |  | eval only, earlier DP checkpoint |
| DP at step 135,000 | 40/50 = 80% (67% to 89%) | 142 ± 22 | 71.2 (568.9), batch 10 † |  |  | eval only, earlier DP checkpoint |

† Other jobs used GPU memory during these evals: ACT (10.7 GiB), Diffusion Policy (10.7 GiB), DP at step 100,000 (16.4 GiB), DP at step 135,000 (16.4 GiB). Their timing is not from an idle GPU.

**Verdict:** ACT has the higher success rate (100% against 80%), and the 95% intervals do not overlap.

### All 44 demonstrations

6,867 frames. These are the main runs from the table above.

| Policy | Success (95% interval) | Steps to finish, successes (mean ± sd) | Time per action, ms (per network call) | Train GPU hours | Train steps | Note |
|---|---|---|---|---|---|---|
| ACT | 50/50 = 100% (93% to 100%) | 132 ± 5 | 0.7 (6.0), batch 10 | 3.2 | 260,000 |  |
| Diffusion Policy | 50/50 = 100% (93% to 100%) | 139 ± 9 | 54.3 (429.9), batch 10 | 3.2 | 150,000 |  |

**Verdict:** No clear winner: the 95% intervals of ACT (93% to 100%) and Diffusion Policy (93% to 100%) overlap.

