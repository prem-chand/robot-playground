"""On Linux with no display, MuJoCo renders through EGL unless MUJOCO_GL is set.

MuJoCo reads MUJOCO_GL once, on `import mujoco`, so this must run before any
robot_pg module imports mujoco.
"""

import os
import sys

if sys.platform.startswith("linux") and not (
    os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
):
    os.environ.setdefault("MUJOCO_GL", "egl")
