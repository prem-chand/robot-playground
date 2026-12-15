"""The true MuJoCo dynamics as an MPPI `Dynamics`."""

from types import TracebackType
from typing import Self

import mujoco
import numpy as np
from mujoco import rollout

from robot_pg.contract import Array


class Oracle:
    """`z` is `r_[qpos, qvel]`. One call plays a whole horizon, because a call
    for each control step costs more than the physics.

    Each control holds for `substeps` physics steps. External forces are
    unknown here, so a push on the plant is a model error. Close it, or use it
    in a `with` block, to stop the thread pool.
    """

    def __init__(self, model: mujoco.MjModel, substeps: int, nthread: int = 1) -> None:
        nstate = mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        if nstate != 1 + model.nq + model.nv:
            raise ValueError(
                "z holds qpos and qvel only, so the model needs no act or plugin state"
            )
        self._model, self._substeps, self._nstate = model, substeps, nstate
        self._rollout = rollout.Rollout(nthread=nthread)
        self._data = [mujoco.MjData(model) for _ in range(max(1, nthread))]

    @property
    def nz(self) -> int:
        return self._model.nq + self._model.nv

    def __call__(self, z0: Array, controls: Array) -> Array:
        start = np.zeros((1, self._nstate))
        start[0, 1:] = z0
        held = np.repeat(controls, self._substeps, axis=1)
        states, _ = self._rollout.rollout(self._model, self._data, start, held)
        return np.ascontiguousarray(states[:, self._substeps - 1 :: self._substeps, 1:])

    def close(self) -> None:
        self._rollout.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
