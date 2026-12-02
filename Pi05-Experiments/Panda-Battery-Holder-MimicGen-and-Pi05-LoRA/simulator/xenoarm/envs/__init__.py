"""Simulator dependencies are loaded only for the selected backend."""

import os


def use_first_egl_device():
    """Render on EGL device 0, and hide the job's GPU from the simulator process.

    Call before importing robosuite or LIBERO. Simulators never use CUDA (the policy runs in
    its own server), but the GPU scheduler gives every job CUDA_VISIBLE_DEVICES=<gpu>:
    - robosuite read it as an EGL device index, and the server's EGL (Mesa) lists one device,
      so simulators on any GPU but 0 failed ("between 0 and 0 (inclusive), got 3");
    - with MUJOCO_EGL_DEVICE_ID=0 set as well, robosuite asserts at import that the id is in
      CUDA_VISIBLE_DEVICES, so every evaluation placed on a GPU other than 0 failed (11/23).
    """
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")


def make_env(config):
    backend = config["backend"]
    if backend == "mujoco_smoke":
        from .smoke import SmokeEnv

        return SmokeEnv(config)
    if backend == "libero":
        from .libero import LiberoEnv

        return LiberoEnv(config)
    if backend == "robosuite":
        from .robosuite_multi import RobosuiteMultiRobotEnv

        return RobosuiteMultiRobotEnv(config)
    raise ValueError(f"Unknown environment backend: {backend}")
