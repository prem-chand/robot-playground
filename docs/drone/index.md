# The drone, step by step

This site explains the quadrotor in [robot-playground](https://github.com/prem-chand/robot-playground): what it does, the physics that moves it, and the code that flies it.

Read the chapters in order. Each chapter uses only what came before it.

```{toctree}
:numbered:
:maxdepth: 1
:caption: Chapters

01-overview
02-frames
03-dynamics
04-control
```

## How a chapter works

A chapter starts with one question. It answers in plain words first. Then it shows a figure, the equations, the code and a measured result.

The code blocks come straight from the source files, so they match the repository. A script, `docs/drone/make_figures.py`, makes each figure, video and result table from the simulator.

## Chapters that are not written yet

These chapters follow when the work exists. A chapter gets written only when its results are measured.

| Chapter | Question |
|---|---|
| 5. Trajectory tracking | How well does the drone follow a moving target, and where does it break? |
| 6. Planning | How does the drone fly through hoops and around obstacles? |
| 7. Vision | How does the drone find hoops and obstacles with a camera? |
| 8. Results and limits | What works, what does not, and why? |
