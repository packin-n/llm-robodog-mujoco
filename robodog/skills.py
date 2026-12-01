"""Motion-skills API used by Task 3 (LLM executor) and Task 4 (goto_object).

Owner: Student A — Chen ZiHan (Task 2.iv)

MotionSkills installs itself as DogSim.command_source, i.e. it replaces the
keyboard get_commands() of eg/play.py while the rest of the 50 Hz policy loop is
unchanged.  Skills are executed *inside* the control loop (one tick = 20 ms of
simulated time), from a FIFO queue of tasks:

  move(vx, vy, wz, duration)   timed velocity command (open loop, sim-time based)
  turn(angle_deg)              closed-loop turn on the yaw read from mj_data.qpos
  open_loop_turn(angle_deg)    wz = const for angle / nominal_rate (for comparison)
  set_velocity(vx, vy, wz)     streaming command (Task 4 servoing), until changed
  stop()                       clears the queue, zero command

All public calls are thread-safe; by default they block the *calling* thread
(chat / executor thread) until the skill is finished, never the simulation.
"""
from __future__ import annotations

import math
import threading
from collections import deque

import numpy as np

from robodog.log import log
from robodog.sim import wrap_angle

CONTROL_DT = 0.02          # 50 Hz policy tick


class _Task:
    def __init__(self):
        self.done = threading.Event()
        self.result = {}
        self.cancelled = False

    def start(self, sk):  # noqa: D401
        pass

    def command(self, sk):
        raise NotImplementedError

    def finish(self, **result):
        self.result.update(result)
        self.done.set()


class TimedMove(_Task):
    def __init__(self, vx, vy, wz, duration):
        super().__init__()
        self.cmd = np.array([vx, vy, wz], dtype=np.float32)
        self.duration = float(duration)

    def start(self, sk):
        self.t_end = sk.sim.sim_time + self.duration
        self.xy0 = sk.sim.base_xy()

    def command(self, sk):
        if sk.sim.sim_time >= self.t_end - 1e-9:
            d = float(np.linalg.norm(sk.sim.base_xy() - self.xy0))
            self.finish(distance=d)
            return None
        return self.cmd


class ClosedLoopTurn(_Task):
    """Proportional yaw controller with a minimum rate and a settle check."""
    KP, W_MAX, W_MIN = 3.0, 1.0, 0.5   # W_MIN: the policy ignores |wz| < ~0.3 (deadband)
    LEAD_S = 0.0                        # predicted coast time (yaw-rate lead)
    TOL = math.radians(1.5)
    SETTLE_S = 0.4
    RECORRECT = 2.0                     # re-enter control if settled error > RECORRECT * TOL
    TIMEOUT_PER_RAD = 3.0

    def __init__(self, angle_deg, quiet=False):
        super().__init__()
        self.angle = math.radians(float(angle_deg))
        self.quiet = quiet

    def start(self, sk):
        self.target = sk.yaw_unwrapped + self.angle
        self.t0 = sk.sim.sim_time
        self.timeout = 3.0 + self.TIMEOUT_PER_RAD * abs(self.angle)
        self.settle_until = None

    def command(self, sk):
        err = self.target - sk.yaw_unwrapped
        now = sk.sim.sim_time
        if self.settle_until is not None:
            if now >= self.settle_until:
                err = self.target - sk.yaw_unwrapped
                if abs(err) > self.RECORRECT * self.TOL and now - self.t0 < self.timeout:
                    self.settle_until = None            # drifted during settling: correct again
                else:
                    self.finish(target_deg=math.degrees(self.angle),
                                final_error_deg=math.degrees(err), time_s=now - self.t0)
                    if not self.quiet:
                        log(f"[TURN] target={math.degrees(self.angle):.1f} deg "
                              f"final_error={abs(math.degrees(err)):.1f} deg")
                    return None
            return np.zeros(3, dtype=np.float32)
        pred = err - self.LEAD_S * sk.sim.yaw_rate()      # error expected after coasting
        if abs(pred) < self.TOL or pred * err < 0 or now - self.t0 > self.timeout:
            self.settle_until = now + self.SETTLE_S
            return np.zeros(3, dtype=np.float32)
        wz = float(np.clip(self.KP * err, -self.W_MAX, self.W_MAX))
        if abs(wz) < self.W_MIN:
            wz = math.copysign(self.W_MIN, err)
        return np.array([0.0, 0.0, wz], dtype=np.float32)


class OpenLoopTurn(TimedMove):
    """Turn by timing only: duration = angle / nominal_rate (for the comparison)."""
    def __init__(self, angle_deg, wz=0.8, nominal_rate=None):
        rate = nominal_rate if nominal_rate is not None else abs(wz)  # assumes wz [rad/s] is tracked
        duration = abs(math.radians(angle_deg)) / rate
        super().__init__(0.0, 0.0, math.copysign(abs(wz), angle_deg), duration)
        self.angle_deg = angle_deg

    def start(self, sk):
        super().start(sk)
        self.yaw0 = sk.yaw_unwrapped
        self.settle_end = None

    def command(self, sk):
        now = sk.sim.sim_time
        if now < self.t_end:
            return self.cmd
        if self.settle_end is None:
            self.settle_end = now + 0.4
        if now < self.settle_end:
            return np.zeros(3, dtype=np.float32)
        turned = math.degrees(sk.yaw_unwrapped - self.yaw0)
        self.finish(target_deg=self.angle_deg, turned_deg=turned,
                    final_error_deg=self.angle_deg - turned)
        log(f"[OPENLOOP] target={self.angle_deg:.1f} deg turned={turned:.1f} deg "
              f"error={abs(self.angle_deg - turned):.1f} deg")
        return None


class Velocity(_Task):
    """Streaming velocity command, kept until replaced or cancelled."""
    def __init__(self, vx, vy, wz):
        super().__init__()
        self.cmd = np.array([vx, vy, wz], dtype=np.float32)

    def command(self, sk):
        return self.cmd


class MotionSkills:
    def __init__(self, sim):
        self.sim = sim
        self._lock = threading.Lock()
        self._queue = deque()
        self._active = None
        self._prev_yaw = sim.yaw()
        self.yaw_unwrapped = self._prev_yaw
        sim.command_source = self._command
        sim.action_handler = self._on_shortcut

    # --------------------------------------------------------- sim-thread side
    def _command(self, sim):
        y = sim.yaw()
        self.yaw_unwrapped += wrap_angle(y - self._prev_yaw)
        self._prev_yaw = y
        with self._lock:
            while True:
                if self._active is None:
                    if not self._queue:
                        return None             # idle: keyboard / panel stays in control
                    self._active = self._queue.popleft()
                    self._active.start(self)
                if self._active.cancelled:
                    self._active.finish(cancelled=True)
                    self._active = None
                    continue
                cmd = self._active.command(self)
                if cmd is not None:
                    return cmd
                self._active = None             # finished: start the next task this tick

    # --------------------------------------------------------- public API
    def _submit(self, task, block):
        with self._lock:
            if isinstance(self._active, Velocity) and not isinstance(task, Velocity):
                self._active.cancelled = True
            self._queue.append(task)
        if block:
            task.done.wait()
        return task

    def move(self, vx, vy, wz, duration, block=True):
        """Timed move: normalised velocity command held for `duration` seconds of sim time."""
        return self._submit(TimedMove(vx, vy, wz, duration), block).result

    def turn(self, angle_deg, block=True, quiet=False):
        """Closed-loop in-place turn by `angle_deg` (positive = left / CCW)."""
        return self._submit(ClosedLoopTurn(angle_deg, quiet), block).result

    def open_loop_turn(self, angle_deg, wz=0.8, block=True):
        return self._submit(OpenLoopTurn(angle_deg, wz), block).result

    def set_velocity(self, vx, vy, wz):
        """Streaming command for the Task 4 servo loop (non-blocking)."""
        with self._lock:
            if isinstance(self._active, Velocity) and not self._queue:
                self._active.cmd = np.array([vx, vy, wz], dtype=np.float32)
                return
        self._submit(Velocity(vx, vy, wz), block=False)

    def stop(self):
        """Cancel everything and command zero velocity."""
        with self._lock:
            for t in self._queue:
                t.cancelled = True
                t.finish(cancelled=True)
            self._queue.clear()
            if self._active is not None:
                self._active.cancelled = True
        return True

    @property
    def busy(self):
        with self._lock:
            return self._active is not None or bool(self._queue)

    # --------------------------------------------------------- keyboard tests
    def _on_shortcut(self, key):
        """Keyboard / panel shortcuts that exercise the skills (Task 2.iv)."""
        acts = {
            "skill_move": lambda: self.move(0.8, 0.0, 0.0, 2.0, block=False),
            "skill_turn_l90": lambda: self.turn(90, block=False),
            "skill_turn_r90": lambda: self.turn(-90, block=False),
            "skill_turn_180": lambda: self.turn(180, block=False),
            "skill_open_loop_90": lambda: self.open_loop_turn(90, block=False),
            "stop": self.stop,            # panel E-Stop / viewer X key
        }
        if key in acts:
            log(f"[SKILL] shortcut {key}")
            acts[key]()
