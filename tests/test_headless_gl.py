import ctypes.util
import os
import subprocess
import sys

import pytest

PROBE = "import os, robot_pg, mujoco; print(os.environ.get('MUJOCO_GL'))"
LINUX = sys.platform.startswith("linux")
HAS_EGL = LINUX and ctypes.util.find_library("EGL") is not None


def _mujoco_gl_after_import(**env: str) -> str:
    base = {
        k: v
        for k, v in os.environ.items()
        if k not in ("DISPLAY", "WAYLAND_DISPLAY", "MUJOCO_GL")
    }
    out = subprocess.run(
        [sys.executable, "-c", PROBE],
        env=base | env,
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.strip()


@pytest.mark.skipif(not HAS_EGL, reason="needs Linux with libEGL")
def test_linux_with_no_display_renders_through_egl():
    assert _mujoco_gl_after_import() == "egl"


@pytest.mark.skipif(not LINUX or HAS_EGL, reason="needs Linux without libEGL")
def test_linux_without_egl_keeps_the_mujoco_default():
    assert _mujoco_gl_after_import() == "None"


@pytest.mark.skipif(not LINUX, reason="Linux only")
def test_linux_with_a_display_keeps_the_mujoco_default():
    assert _mujoco_gl_after_import(DISPLAY=":0") == "None"


@pytest.mark.skipif(LINUX, reason="not Linux")
def test_other_platforms_keep_the_mujoco_default():
    assert _mujoco_gl_after_import() == "None"


def test_a_value_the_user_sets_wins():
    assert _mujoco_gl_after_import(MUJOCO_GL="glfw") == "glfw"
