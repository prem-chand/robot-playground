# CLAUDE.md

## Commands

Use `uv` with Python 3.12. Pass the extras, or the dev tools are missing.

```sh
uv sync --extra dev --extra viz      # add --extra rl for torch and gymnasium
uv run --extra dev pytest -q
uv run --extra dev ruff check
uv run --extra dev pyright
```

pytest, ruff and pyright must pass before each commit. CI runs the same gates. `uv run robot-pg --help` lists the CLI.

## Writing style

Write prose, comments, docs and commit messages in ASD-STE100: short sentences, active voice, no semicolons. Keep code comments rare. A docstring states a non-obvious invariant.

## Architecture

A controller is a block with a declared rate, latency, inputs, outputs and compute budget. `contract.py` is the frozen block contract. `schedule.py` compiles a `Graph` into a per-tick `Schedule`. Robots (`robots/`) and scenarios (`scenarios/`) stay decoupled and register by name. [ROADMAP.md](ROADMAP.md) holds the concept and the phase plan.

## Invariants that are easy to break

- Replay is bitwise. A block that changes behavior must change its `digest`, because the run content hash trusts it.
- `Schedule.tick` and `Schedule.frame` return live read-only views. Copy them before you keep them. The recorder must copy, and tests must check per-tick literal rows.
- A command signal's `SignalSpec.unit` is its kind: `N m`/`N` torque, `rad`/`m` position, `rad/s`/`m/s` velocity. `check_command` rejects any other unit, an empty one too. Give each command producer a unit.
- Actuator kind comes from the MJCF, never from a flag.
- A model opts into conventions by name: site `ee` publishes `ee_pos` and `ee_jacobian`, and keyframe `home` is the reset state.
- Importing `robot_pg` must not load torch (`tests/test_import_isolation.py`). Keep heavy imports lazy, as `cli.py` does.
- On Linux with no display, `robot_pg/__init__.py` sets `MUJOCO_GL=egl` only if libEGL loads. Without libEGL, `MUJOCO_GL=egl` makes `import mujoco` fail. A script that imports `mujoco` before `robot_pg` does not get this default.
- Per-tick hot paths have a budget of about 30 µs. Avoid per-tick copies there, except the copies the views rule requires.

## Repo

- The repo is public. Write only what a stranger may read. Commit with the GitHub noreply email.
- Work on branches in place. Orca may make worktrees. Agents must not make their own worktrees.
- In an Orca worktree, `runs/` is a link to the main checkout's `runs/`, so run output stays when Orca removes the worktree.
- `scripts/vendor_menagerie.py` vendors robot models from MuJoCo Menagerie.
