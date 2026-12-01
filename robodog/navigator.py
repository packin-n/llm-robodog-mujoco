"""goto_object(class, color): camera-only search and approach.

Owner: Student B — Qiu YuXin (Task 4.iii)

Perception thread (10 Hz, one YOLO pass per camera frame):
    OnboardCamera (Task 2) -> Detector (YOLO + HSV colour) -> latest detections

Controller (runs in the executor thread at the perception rate, commands go
through the Task 2 skills API `set_velocity`):

  SEARCH   target not in the frame -> rotate in place (wz = 0.7, ~0.35 rad/s).
           [SEARCH] is printed once.  After a full 360 deg of yaw (from the
           robot's own qpos, i.e. proprioception) without a detection -> FAIL.
  APPROACH the matching box (class AND colour) is tracked; the steering command
           is proportional to the horizontal offset of the box centre from the
           image centre; forward speed is reduced while the heading error is
           large and when the object is close.
           Range is estimated from the image only:
             * ground objects (chair, ball): back-project the bottom-centre of the
               box onto the floor plane z = 0 using the camera pose from the
               robot's forward kinematics (camera height + pitch);
             * elevated objects (stop sign): pinhole size model  d = f * H / h_px.
           A class-dependent offset converts "nearest visible point" to object
           centre.  Several consecutive misses are tolerated (gait shake).
  ARRIVE   estimated distance <= STOP_DIST -> zero velocity, settle, then
           re-detect on a fresh frame (C1).  [FOUND] is printed with d computed
           from the ground-truth pose (C2, logging only) and [MISSION].

Ground-truth object poses are used ONLY to compute d for the log / evaluation;
they never enter the controller.
"""
from __future__ import annotations

import math
import threading
import time

import numpy as np

from robodog.log import log as _log
from robodog.perception import Detector, draw_detections
from robodog.sim import load_objects

# class -> (range model, parameter, centre offset [m])
RANGE_MODEL = {
    "chair": ("ground", None, 0.20),
    "sports ball": ("ground", None, 0.02),
    "stop sign": ("size", 0.48, 0.03),
}
DEFAULT_RANGE = ("ground", None, 0.15)
# Bonus (rough terrain): on stairs the objects do NOT stand on z = 0, so the
# floor-plane back-projection is invalid. The navigator then switches to the
# pinhole size model, which needs each class's physical height [m].
OBJECT_HEIGHT_M = {"chair": 0.96, "sports ball": 0.28, "stop sign": 0.48}
DEFAULT_HEIGHT_M = 0.50


class Perception:
    """Continuously runs YOLO on the newest camera frame."""

    def __init__(self, camera, weights="models/yolov8s.pt", detector=None):
        import torch
        torch.set_num_threads(4)                  # leave CPU for the physics loop
        self.camera = camera
        # `detector` lets the bonus swap YOLO for VLM grounding (robodog/vlm.py);
        # any object with .detect(rgb) -> list[Detection] works.
        self.detector = detector if detector is not None else Detector(weights, conf=0.12)
        self.lock = threading.Lock()
        self.latest = None                        # (frame, detections)
        self.seq = 0
        self.annotated = None
        self.highlight = None
        self.infer_ms = 0.0
        self._stop = threading.Event()
        threading.Thread(target=self._loop, name="perception", daemon=True).start()

    def _loop(self):
        last = 0
        while not self._stop.is_set():
            f = self.camera.wait_next(last, timeout=1.0)
            if f is None or f.frame_id == last:
                continue
            last = f.frame_id
            t0 = time.perf_counter()
            if getattr(self.detector, "wants_frame", False):     # VLM adapter: yaw compensation
                dets = self.detector.detect(f.rgb, f)
            else:
                dets = self.detector.detect(f.rgb)
            self.infer_ms = (time.perf_counter() - t0) * 1000
            with self.lock:
                self.latest = (f, dets)
                self.seq += 1
                self.annotated = draw_detections(f.rgb, dets, self.highlight)

    def wait_next(self, last_seq, timeout=2.0):
        t_end = time.time() + timeout
        while time.time() < t_end:
            with self.lock:
                if self.seq > last_seq and self.latest is not None:
                    return self.seq, self.latest[0], self.latest[1]
            time.sleep(0.005)
        return last_seq, None, []

    def stop(self):
        self._stop.set()


def estimate_range(det, frame, base_xy, W=640, H=480, mode="auto"):
    """Distance from trunk to object centre [m] from one detection (no ground truth).

    mode="size" forces the pinhole model for every class (rough terrain, where the
    object is not standing on the z = 0 plane).
    """
    model, param, offset = RANGE_MODEL.get(det.cls, DEFAULT_RANGE)
    if mode == "size" and model != "size":
        model, param = "size", OBJECT_HEIGHT_M.get(det.cls, DEFAULT_HEIGHT_M)
    f = (H / 2) / math.tan(math.radians(frame.fovy_deg) / 2)
    x1, y1, x2, y2 = det.bbox
    if model == "ground":
        if y2 >= H - 2:                 # contact point below the image: object very close
            v = H - 1
        else:
            v = y2
        u = 0.5 * (x1 + x2)
        ray_cam = np.array([(u - W / 2) / f, -(v - H / 2) / f, -1.0])   # MuJoCo camera: -z forward
        ray = frame.cam_mat @ ray_cam
        if ray[2] >= -1e-6:
            return float("inf")
        t = -frame.cam_pos[2] / ray[2]
        p = frame.cam_pos + t * ray
        return float(np.hypot(*(p[:2] - base_xy))) + offset
    # size model: pinhole with the known physical height of the object
    h = max(1.0, y2 - y1)
    if y1 <= 1 or y2 >= H - 1:          # truncated box: fall back to the width
        h = max(h, x2 - x1)
    d_cam = f * param / h
    cam_fwd = float(np.hypot(*(frame.cam_pos[:2] - base_xy)))
    return d_cam + cam_fwd + offset


class ObjectNavigator:
    MAX_BLIND_M = 0.20        # max distance walked on odometry alone
    STOP_DIST_BY_CLASS = {"chair": 0.75}   # chairs: legs stick out 0.22 m; YOLO weak when very close
    STOP_DIST = 0.65          # target estimated centre distance [m] (C2 requires <= 0.80)
    TIMEOUT_S = 60.0
    SEARCH_WZ = 0.7
    MISS_TOLERANCE = 8        # frames (~0.8 s) before a tracked target is declared lost
    CONFIRM_FRAMES = 2
    # --- rough terrain only (bonus) ---
    ROUGH_MIN_VX = 0.55       # a riser cannot be mounted at the flat-ground crawl speed
    MAX_ADVANCES = 4          # re-searches allowed after advancing past an occluding crest
    ADVANCE_S = 2.5           # ~1.7 m at vx = 0.7
    ROUGH_ARRIVE_FILL = 0.97  # box height / image height at which the box is too close to scale
    #   calibrated from the trials: 0.85 stopped chairs at 0.88-0.91 m, just outside the
    #   0.80 m proximity criterion; a 0.96 m chair reaches 0.97 fill at ~0.78 m.
    debug = False

    def __init__(self, sim, skills, camera, perception, log=_log, map_name="lab",
                 range_mode="auto"):
        self.sim, self.skills, self.camera, self.perc = sim, skills, camera, perception
        self.log = log
        self.map_name = map_name
        # "auto": floor-plane model on the flat lab map, size model on rough terrain
        self.range_mode = ("size" if (range_mode == "auto" and map_name != "lab")
                           else range_mode)
        # rough terrain: momentum for risers + advance-and-research past a crest
        self.rough = map_name != "lab"
        self._cancel = threading.Event()
        # VLM grounding (bonus) delivers one detection every few seconds instead of
        # every frame: sweep slowly enough that a sample lands while the object is
        # still in view, wait out update gaps instead of creeping blind, and budget
        # more time overall.  (min_period only exists on the VLM adapter.)
        self.det_period = float(getattr(perception.detector, "min_period", 0.0) or 0.0)
        self.slow_det = self.det_period >= 0.5
        if self.slow_det:
            self.SEARCH_WZ = 0.45     # lowest command the policy turns reliably on
            self.MISS_TOLERANCE = 40  # ~4 s: spans one failed/late VLM cycle
            self.TIMEOUT_S = 120.0
        self.objects = load_objects(map_name)   # ground truth: logging / evaluation ONLY
        self.found_image = None            # annotated frame that satisfied C1 (evidence)
        self._trigger_img = None

    def cancel(self):
        self._cancel.set()

    # ------------------------------------------------------------ helpers
    ACQUIRE_CONF = 0.35       # confidence needed to lock on while searching
    TRACK_CONF = 0.12         # confidence enough to keep a locked target (hysteresis)

    @staticmethod
    def _match(dets, cls, color, min_conf):
        cands = [d for d in dets if d.cls == cls and (color is None or d.color == color)
                 and d.conf >= min_conf]
        return max(cands, key=lambda d: d.conf * math.sqrt(d.area)) if cands else None

    def _gt_distance(self, cls, color):
        """Planar distance trunk -> nearest ground-truth object of that class/colour (logging)."""
        xy = self.sim.base_xy()
        ds = [(math.hypot(xy[0] - o["position"][0], xy[1] - o["position"][1]), o["name"])
              for o in self.objects if o["class"] == cls and (color is None or o["color"] == color)]
        return min(ds) if ds else (float("nan"), "?")

    # ------------------------------------------------------------ behaviour
    def goto_object(self, cls, color=None, timeout=None):
        timeout = timeout or self.TIMEOUT_S
        self._cancel.clear()
        self.found_image = None
        sk, sim = self.skills, self.sim
        t0 = sim.sim_time
        seq = self.perc.seq
        state = "SEARCH"
        search_yaw0 = sk.yaw_unwrapped
        search_announced = False
        misses, hits = 0, 0
        last_seen_side = 1.0
        last_detect_log = -1e9
        last_rng = float("inf")
        anchor = None              # (range, base_xy) of the last frame with visible floor contact
        arrive_attempts = 0
        advances = 0
        stuck_t, stuck_yaw = sim.sim_time, sk.yaw_unwrapped
        stop_dist = self.STOP_DIST_BY_CLASS.get(cls, self.STOP_DIST)
        W = self.camera.width
        result = None
        try:
            while result is None:
                if self._cancel.is_set():
                    result = ("FAIL", "cancelled")
                    break
                if sim.sim_time - t0 > timeout:
                    result = ("FAIL", "timeout")
                    break
                seq, frame, dets = self.perc.wait_next(seq)
                if frame is None:
                    continue
                target = self._match(dets, cls, color,
                                     self.ACQUIRE_CONF if state == "SEARCH" else self.TRACK_CONF)
                self.perc.highlight = target
                if target is not None and sim.sim_time - last_detect_log >= 1.0:
                    self.log(target.log())
                    last_detect_log = sim.sim_time

                if state == "SEARCH":
                    if target is not None:
                        hits += 1
                        if hits >= self.CONFIRM_FRAMES:
                            state, misses = "APPROACH", 0
                            sk.set_velocity(0, 0, 0)
                            continue
                    else:
                        hits = 0
                    if not search_announced and target is None:
                        self.log("[SEARCH] target not visible, rotating")
                        search_announced = True
                        search_yaw0 = sk.yaw_unwrapped
                    if abs(sk.yaw_unwrapped - search_yaw0) > 2 * math.pi + math.radians(20):
                        # On rough terrain a target can be hidden behind a crest, where no
                        # amount of rotating in place will reveal it: advance and re-search.
                        if self.rough and advances < self.MAX_ADVANCES:
                            advances += 1
                            self.log(f"[SEARCH] not visible after a full turn, "
                                     f"advancing ({advances}/{self.MAX_ADVANCES})")
                            sk.set_velocity(0.7, 0, 0)
                            t_adv = sim.sim_time + self.ADVANCE_S
                            while sim.sim_time < t_adv and not self._cancel.is_set():
                                time.sleep(0.01)
                            sk.set_velocity(0, 0, 0)
                            search_yaw0 = sk.yaw_unwrapped
                            stuck_t, stuck_yaw = sim.sim_time, sk.yaw_unwrapped
                            continue
                        result = ("FAIL", "not-found-after-full-turn")
                        break
                    # stuck (e.g. a leg caught on furniture): no yaw progress -> back off
                    if sim.sim_time - stuck_t > 5.0:
                        if abs(sk.yaw_unwrapped - stuck_yaw) < math.radians(15):
                            self.log("[SEARCH] rotation blocked, backing off")
                            sk.set_velocity(-0.5, 0, 0)
                            t_back = sim.sim_time + 1.0
                            while sim.sim_time < t_back:
                                time.sleep(0.01)
                            search_yaw0 = sk.yaw_unwrapped
                        stuck_t, stuck_yaw = sim.sim_time, sk.yaw_unwrapped
                    sk.set_velocity(0, 0, self.SEARCH_WZ * last_seen_side)
                    continue

                # ---------------- APPROACH
                if target is None:
                    misses += 1
                    if anchor is not None and anchor[0] < 1.3 and misses <= 3 * self.MISS_TOLERANCE:
                        # lost while close (box fills the frame): dead-reckon the range, but never
                        # walk more than MAX_BLIND_M without seeing the object
                        walked = float(np.hypot(*(frame.qpos[:2] - anchor[1])))
                        rng = anchor[0] - walked
                        if rng > stop_dist:
                            # creep on odometry, but at most MAX_BLIND_M; then stand and wait
                            # for a re-detection (or fall back to SEARCH after the miss budget)
                            sk.set_velocity(0.25 if walked < self.MAX_BLIND_M else 0.0, 0, 0)
                            continue
                    elif misses > self.MISS_TOLERANCE:
                        self.log("[SEARCH] target lost, rotating")
                        if self.debug:
                            self.log(f"[DEBUG] lost with last_rng={last_rng:.2f}")
                        state, hits = "SEARCH", 0
                        search_yaw0 = sk.yaw_unwrapped
                        stuck_t, stuck_yaw = sim.sim_time, sk.yaw_unwrapped
                        continue
                    else:                                 # ride through gait shake, never blindly when close
                        sk.set_velocity(0.3 if last_rng > 1.2 and not self.slow_det else 0.0, 0, 0)
                        continue
                else:
                    misses = 0
                    err = (target.cx - W / 2) / (W / 2)          # -1 (left) .. +1 (right)
                    last_seen_side = -1.0 if err > 0 else 1.0
                    # A VLM box the adapter could NOT reproject to the current camera
                    # (elevated object) carries cap_xy: its scale is still that of the
                    # capture frame, so ranges derived from it are ranges AT CAPTURE and
                    # walk-compensation must start from the capture position.
                    cap_xy = getattr(target, "cap_xy", None)
                    ref_xy = frame.qpos[:2] if cap_xy is None else np.asarray(cap_xy, float)
                    meas = estimate_range(target, frame, frame.qpos[:2], mode=self.range_mode)
                    eff_model = ("size" if self.range_mode == "size"
                                 else RANGE_MODEL.get(cls, DEFAULT_RANGE)[0])
                    truncated = (target.bbox[3] >= self.camera.height - 3
                                 and eff_model == "ground")
                    clipped = target.bbox[0] <= 2 or target.bbox[2] >= W - 3
                    fresh = True
                    if clipped or not math.isfinite(meas) or meas > 8.0:
                        # box cut by the image side, or only a backrest top above the horizon: its
                        # bottom-centre is not the floor contact -> no new range, keep the previous one
                        rng = last_rng if math.isfinite(last_rng) else 5.0
                        fresh = False
                    elif not truncated:
                        rng = meas
                        anchor = (meas, ref_xy.copy())
                    elif anchor is None:
                        # bottom-truncated box: the lowest visible floor point is in FRONT of the
                        # object, so meas is only a LOWER bound -> add a margin, do not anchor on it
                        rng = meas + 0.15
                    else:
                        # floor contact hidden below the image: propagate by odometry
                        rng = anchor[0] - float(np.hypot(*(frame.qpos[:2] - anchor[1])))
                    # latency compensation: the frame is ~0.1-0.25 s old (render + YOLO); subtract the
                    # distance walked since it was captured (odometry)
                    if fresh:
                        rng -= float(np.hypot(*(sim.base_xy() - ref_xy)))
                    if self.rough:
                        # Too close to scale: a box that fills the frame is truncated, so
                        # h_px no longer measures the object and the size model over-reads.
                        # Stop on apparent size instead (large objects at close range only).
                        fill = (target.bbox[3] - target.bbox[1]) / float(self.camera.height)
                        if fill >= self.ROUGH_ARRIVE_FILL:
                            rng = min(rng, stop_dist)
                    last_rng = rng
                    if self.debug:
                        self.log(f"[DEBUG] est_range={rng:.2f} gt_d={self._gt_distance(cls, color)[0]:.2f} "
                                 f"err_x={err:+.2f} bbox={[int(v) for v in target.bbox]}")
                if rng <= stop_dist:
                    self._trigger_img = frame.rgb if target is not None else None
                    result = self._arrive(cls, color, t0, trigger=target)
                    if result is None:                        # not re-detected: back off, retry
                        arrive_attempts += 1
                        if arrive_attempts >= 3:
                            result = ("FAIL", "lost-at-arrival")
                            break
                        self.log("[APPROACH] target not confirmed at stop, backing off")
                        sk.set_velocity(-0.5, 0, 0)          # ~0.5 m: floor contact visible again
                        t_back = sim.sim_time + 1.2
                        while sim.sim_time < t_back:
                            time.sleep(0.01)
                        sk.set_velocity(0, 0, 0)
                        last_rng, misses, anchor = float("inf"), 0, None
                        continue
                    break
                wz = float(np.clip(-1.6 * err, -1.0, 1.0))
                if abs(wz) > 0.08:
                    wz = math.copysign(max(abs(wz), 0.45), wz)   # policy yaw deadband
                if abs(err) > 0.45:
                    vx = 0.0                                       # turn towards it first
                else:
                    vx = 0.8 if rng > 1.8 else 0.55 if rng > 1.1 else 0.3
                    if self.rough:
                        # climbing needs momentum: the flat-ground taper stalls on a riser
                        vx = max(vx, self.ROUGH_MIN_VX)
                    elif self.slow_det:
                        vx = min(vx, 0.55)    # one box every ~3 s: don't outrun perception
                sk.set_velocity(vx, 0.0, wz)
        finally:
            sk.stop()
            self.perc.highlight = None
        status, reason = result
        if status == "SUCCESS":
            self.log("[MISSION] status=SUCCESS")
        else:
            self.log(f"[MISSION] status=FAIL reason={reason}")
        return {"status": status, "reason": reason, "t": sim.sim_time - t0,
                "d": self._gt_distance(cls, color)[0]}

    def _arrive(self, cls, color, t0, trigger=None):
        """Stop, then confirm C1: the live frame that triggered the stop (if the stop was
        triggered by a detection) or any live frame during a 1 s settle window; log C2/C3."""
        sk, sim = self.skills, self.sim
        sk.set_velocity(0, 0, 0)
        seq = self.perc.seq
        t_end = sim.sim_time + 1.0                     # settle + confirmation window
        best, seen = trigger, []
        best_img = self._trigger_img
        while sim.sim_time < t_end:
            seq, frame, dets = self.perc.wait_next(seq, timeout=0.5)
            if frame is None:
                continue
            seen.append(",".join(f"{d.color}-{d.cls}:{d.conf:.2f}" for d in dets) or "-")
            target = self._match(dets, cls, color, self.TRACK_CONF)
            if target is not None:
                best, best_img = target, frame.rgb     # keep the latest confirmation
        if best is not None and best_img is not None:
            self.found_image = draw_detections(best_img, [best], best)
        if best is None:
            if self.debug:
                self.log(f"[DEBUG] arrival not confirmed, frames saw: {seen}")
            return None
        d, _ = self._gt_distance(cls, color)          # C2 check, logging only
        self.log(best.log())
        if d > 0.80:
            return ("FAIL", f"proximity d={d:.2f} m > 0.80 m")
        self.log(f"[FOUND] class={cls} color={best.color} t={sim.sim_time - t0:.1f} s d={d:.2f} m")
        return ("SUCCESS", "")
