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

