"""On Linux with no display, MuJoCo renders through EGL unless MUJOCO_GL is set.

MuJoCo reads MUJOCO_GL once, on `import mujoco`, so this must run before any
robot_pg module imports mujoco. With MUJOCO_GL=egl and no libEGL, `import
mujoco` fails, so the default applies only when libEGL loads.
"""

import ctypes
import os
import sys


def _egl_loads() -> bool:
    try:
        ctypes.CDLL("libEGL.so.1")
    except OSError:
        return False
    return True


if (
    sys.platform.startswith("linux")
    and "MUJOCO_GL" not in os.environ
    and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    and _egl_loads()
):
    os.environ["MUJOCO_GL"] = "egl"
