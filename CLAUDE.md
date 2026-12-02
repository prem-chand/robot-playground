# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

Python 3.12 only. Use `uv`.

```sh
uv sync --extra dev --extra viz
uv run robot-pg doctor                      # prints versions, ends with "ok"
uv run --extra dev pytest -q
uv run --extra dev pytest tests/test_schedule.py::test_name -q   # one test
uv run --extra dev ruff check
uv run --extra dev pyright                  # covers src, tests, scripts
uv run robot-pg inspect <robot> | --scenario <name>
uv run robot-pg render --robot <name> --keyframe home --out out.png
uv run python scripts/bench_robots.py       # robot bench
```

Before a commit, pytest, ruff, and pyright must all pass.

## Writing style

Write prose, comments, docs, and commit messages in ASD-STE100 (short sentences, active voice, no semicolons). ROADMAP.md uses the same standard. Keep code comments rare. Docstrings state a non-obvious invariant.

## Architecture

robot-pg runs robot experiments in MuJoCo. A controller is a block with a declared rate, latency, inputs, outputs, and compute budget. [ROADMAP.md](ROADMAP.md) holds the concept and the phase plan. The code is in Phase 1 (foundations).

Data flow for one run:

1. `robots/` gives a `RobotSpec` (MJCF from `robots/<name>/`, a `home` keyframe, an `ee` site, a `FailRule`). `RobotSpec.episode(scenario, seed)` builds the model with the scenario patched in.
2. `scenarios/` gives a `Scenario` with `Reference` generators (`Path`, `Targets`, `Velocity`) and disturbances. Robots and scenarios stay decoupled. Both register by name in `ROBOTS` and `SCENARIOS` (`SCENARIOS` discovers modules with pkgutil).
3. `contract.py` is the frozen controller contract: `SignalSpec`, `BlockSpec`, `Block`, `Graph`, `External`.
4. `schedule.py` (`compile_graph`) turns a `Graph` into a per-tick `Schedule`. It resolves rates, latency, and feedback (`<name>_prev`).
5. `plant.py` wraps `MjModel`. `parse_model` derives actuator kinds and signals from the MJCF (not from flags). `MujocoPlant` implements `sense`/`act`.
6. `runtime.py` has `Session` and `run`. `Session` couples plant and schedule. After `RunUnstable` it refuses to advance until `reset`.
7. `trajectory.py` records one row per physics tick and saves NPZ. `provenance.py` makes the run content hash (MuJoCo version, compiled model, graph with block `digest`s, seed).
8. `controllers/` holds classical blocks (`JointPd`, `PathPursuit`, `Reach`, ...) and `drive`, which serves a scenario reference to a graph's external slot.

## Invariants that are easy to break

- Replay is bitwise. A block that changes behavior must change its `digest`, because the content hash trusts it.
- `Schedule.tick` returns a live read-only view of the command, and `Schedule.frame` is a live view too. Copy both before you keep them. The recorder must copy, and tests must check per-tick literal rows.
- A command signal's `SignalSpec.unit` is its kind: `N m`/`N` torque, `rad`/`m` position, `rad/s`/`m/s` velocity. `check_command` rejects any other unit (an empty one too) before tick 0. Give each command producer a unit.
- Actuator kind comes from the MJCF, never from a flag.
- A model opts into conventions by name: site `ee` publishes `ee_pos` and `ee_jacobian`, keyframe `home` is the reset state.
- Importing `robot_pg` must not load torch (`tests/test_import_isolation.py`). Keep heavy imports lazy, as `cli.py` does.
- On Linux with no display and a loadable libEGL, `robot_pg/__init__.py` sets `MUJOCO_GL=egl` before any `import mujoco`. Without libEGL, `MUJOCO_GL=egl` makes `import mujoco` fail, so do not drop that check. A script that imports `mujoco` before `robot_pg` does not get this default.
- Per-tick hot paths have a perf budget (about 30 µs). Avoid per-tick copies there, except where the rule above requires one.

## Repo layout notes

- `docs/plan-evidence/` is excluded from ruff. `docs/ROADMAP.rtf` is the original of ROADMAP.md.
- `.audit/` holds per-PR todo and TSV decision logs. `.audit/`, `docs/lab-audit.md` and `orca.yaml` are local only and gitignored, because the repo is public. `graft/` is gitignored. `runs/` is gitignored output. In an Orca worktree, `runs` is a link to `runs/<workspace>/` in the main checkout.
- `.github/workflows/ci.yml` runs doctor, pytest, ruff and pyright on Ubuntu for each push to main and each PR.
- `scripts/vendor_menagerie.py` vendors robot models. `examples/` holds small run scripts.
- Work on branches in place. Orca may make worktrees. Agents must not make their own worktrees. Branches are named `p1-NN` after the plan PRs.
