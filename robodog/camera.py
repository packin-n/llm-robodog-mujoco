"""Onboard front-camera pipeline.

Owner: Student A — Chen ZiHan (Task 2.ii)

A background thread renders `dog_front_camera` (rigidly attached to the trunk)
off-screen at a fixed perception rate (default 10 Hz) from the latest qpos
snapshot published by DogSim at 50 Hz.  It uses its *own* MjData and GL
context, so rendering never blocks the 200 Hz physics / 50 Hz policy loop.

Other members use only:
    cam = OnboardCamera(sim); cam.start()
    frame = cam.latest()          # Frame(rgb HxWx3 uint8, sim_time, frame_id) or None
    frame = cam.wait_next(last_id)  # blocks until a newer frame exists
This is the ONLY image source used by Task 4.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import mujoco
import numpy as np

from robodog.sim import FRONT_CAMERA


@dataclass
class Frame:
    rgb: np.ndarray
    sim_time: float
    frame_id: int
    qpos: np.ndarray   # robot state at capture time (for evaluation logging only)
    cam_pos: np.ndarray = None   # camera pose from the robot's own kinematics (proprioception)
    cam_mat: np.ndarray = None
    fovy_deg: float = 80.0


class OnboardCamera:
    def __init__(self, sim, rate_hz=10.0, width=640, height=480, camera=FRONT_CAMERA):
        self.sim, self.rate_hz = sim, float(rate_hz)
        self.width, self.height, self.camera = width, height, camera
        self._frame = None
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread = None
        self.listeners = []        # callables(Frame) invoked in the camera thread
        self.render_ms = 0.0

    def start(self):
        self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    def _loop(self):
        model = self.sim.model
        renderer = mujoco.Renderer(model, height=self.height, width=self.width)
        data = mujoco.MjData(model)
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, self.camera)
        fovy = float(model.cam_fovy[cam_id])
        period_sim = 1.0 / self.rate_hz
        last_t = -1e9
        fid = 0
        try:
            while not self._stop.is_set():
                snap = self.sim.qpos_snapshot
                if snap is not None and snap[0] < last_t:     # simulation was reset
                    last_t = -1e9
                if snap is None or snap[0] - last_t < period_sim - 1e-6:
                    time.sleep(0.002)
                    continue
                t, qpos = snap
                last_t = t
                t0 = time.perf_counter()
                with self.sim.runtime.model_lock:
                    data.qpos[:] = qpos
                    mujoco.mj_forward(model, data)
                    renderer.update_scene(data, camera=self.camera)
                    rgb = renderer.render().copy()
                    cam_pos = data.cam_xpos[cam_id].copy()
                    cam_mat = data.cam_xmat[cam_id].reshape(3, 3).copy()
                self.render_ms = (time.perf_counter() - t0) * 1000
                fid += 1
                frame = Frame(rgb, t, fid, qpos, cam_pos, cam_mat, fovy)
                with self._cond:
                    self._frame = frame
                    self._cond.notify_all()
                for fn in list(self.listeners):
                    fn(frame)
        finally:
            renderer.close()

    def latest(self):
        return self._frame

    def wait_next(self, last_id=0, timeout=2.0):
        with self._cond:
            self._cond.wait_for(lambda: self._frame is not None and self._frame.frame_id > last_id,
                                timeout=timeout)
            return self._frame


def render_camera_once(sim, camera=FRONT_CAMERA, width=640, height=480, renderer=None):
    """Synchronous render of the current sim state (used by offline scripts)."""
    own = renderer is None
    if own:
        renderer = mujoco.Renderer(sim.model, height=height, width=width)
    renderer.update_scene(sim.data, camera=camera)
    img = renderer.render().copy()
    if own:
        renderer.close()
    return img
