"""Vision-Language Model access: scene description, visual question answering and
VLM object grounding (bonus).

Owner: Student B — Qiu YuXin (Bonus: VLM perception and VQA)

Two capabilities, both on the SAME onboard camera frame that Task 4 already uses:

  ask(rgb, question)  -> free-text answer about the current view.  Powers the
                         "what can you see?" / "is there anything red?" commands
                         (the `vqa` action added to the Task 3 schema in bonus mode).
  detect(rgb)         -> list[Detection] with the SAME shape that the YOLO path
                         (robodog/perception.py) returns, so ObjectNavigator can run
                         on VLM boxes instead of YOLO ones with no other change.
                         `tools/eval_vlm_yolo.py` compares the two detectors.

Gemini returns boxes as `box_2d = [ymin, xmin, ymax, xmax]` normalised to 0..1000
(its documented convention); we convert to pixel xyxy.  Unlike the YOLO path the
colour is named by the model itself, so this also replaces the HSV colour vote.

Keys come from the environment only (GEMINI_API_KEY), exactly as in llm_parser.py.
"""
from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from robodog.log import log
from robodog.perception import COLOR_NAMES, Detection

VLM_TIMEOUT_S = 40
DEFAULT_VLM_MODEL = "gemini-3.1-flash-lite"

# USD per 1M tokens (input, output); images are billed as input tokens and are
# already included in prompt_token_count, so the same list price applies.
VLM_PRICES = {
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.5-flash": (1.50, 9.00),
}

DESCRIBE_PROMPT = (
    "You are the onboard vision system of a small quadruped robot dog. "
    "This is the live image from its forward-facing camera. "
    "Describe what the robot can see in 1-3 short sentences: the objects, their colours and "
    "roughly where they are (left / centre / right) and how far away they look. "
    "Mention only what is actually visible. Do not invent objects. Plain text, no markdown."
)

VQA_PROMPT = (
    "You are the onboard vision system of a small quadruped robot dog. "
    "This is the live image from its forward-facing camera. "
    "Answer the operator's question about the image in at most 2 short sentences. "
    "If the image does not contain the answer, say so plainly. "
    "Do not invent objects. Plain text, no markdown.\n\nQuestion: "
)

DETECT_PROMPT = (
    "Detect every distinct physical object in this image from the robot's forward camera.\n"
    "Return a JSON array; one entry per object, with:\n"
    '  "label": the COCO class name (use exactly: chair, sports ball, stop sign, '
    "person, couch, potted plant, dining table, tv, bottle, ... ),\n"
    '  "color": the dominant colour of the object, one of: '
    + ", ".join(COLOR_NAMES) + ",\n"
    '  "confidence": 0.0-1.0, how sure you are,\n'
    '  "box_2d": [ymin, xmin, ymax, xmax] normalised to 0-1000.\n'
    "Report only objects you can actually see. Do not report the floor, walls or the sky. "
    "Return the JSON array only."
)

DETECT_SCHEMA = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": {
            "label": {"type": "string"},
            "color": {"type": "string"},
            "confidence": {"type": "number"},
            "box_2d": {"type": "array", "items": {"type": "integer"}},
        },
        "required": ["label", "color", "confidence", "box_2d"],
    },
}


@dataclass
class VLMAnswer:
    text: str = ""
    latency_s: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    error: str = ""
    detections: list = field(default_factory=list)

    def stat_line(self, model):
        return (f"[VLM] {model} latency={self.latency_s:.2f} s "
                f"tokens={self.tokens_in}+{self.tokens_out} cost=${self.cost_usd:.6f}")


def to_jpeg(rgb: np.ndarray, quality=88) -> bytes:
    """RGB uint8 -> JPEG bytes (the camera frame is what the VLM sees)."""
    import cv2
    ok, buf = cv2.imencode(".jpg", rgb[..., ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


class VLM:
    """Gemini vision wrapper. Raises RuntimeError at construction if no key is set."""

    def __init__(self, model=DEFAULT_VLM_MODEL, timeout_s=VLM_TIMEOUT_S):
        from google import genai
        from google.genai import types
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set (the VLM bonus needs a vision model)")
        self.client = genai.Client(api_key=key,
                                   http_options=types.HttpOptions(timeout=timeout_s * 1000))
        self.model = model
        self.calls = 0
        self.total_cost = 0.0

    # ------------------------------------------------------------ core call
    def _generate(self, rgb, prompt, json_schema=None) -> VLMAnswer:
        from google.genai import types
        cfg = {"temperature": 0.0}
        if json_schema is not None:
            cfg["response_mime_type"] = "application/json"
            cfg["response_json_schema"] = json_schema
        t0 = time.perf_counter()
        try:
            r = self.client.models.generate_content(
                model=self.model,
                contents=[types.Part.from_bytes(data=to_jpeg(rgb), mime_type="image/jpeg"),
                          types.Part(text=prompt)],
                config=types.GenerateContentConfig(**cfg),
            )
        except Exception as exc:
            return VLMAnswer(error=f"{type(exc).__name__}: {str(exc)[:160]}",
                             latency_s=time.perf_counter() - t0)
        lat = time.perf_counter() - t0
        u = r.usage_metadata
        tin = (u.prompt_token_count or 0) if u else 0
        tout = (u.candidates_token_count or 0) if u else 0
        pin, pout = VLM_PRICES.get(self.model, (0.0, 0.0))
        cost = (tin * pin + tout * pout) / 1e6
        self.calls += 1
        self.total_cost += cost
        return VLMAnswer(text=(r.text or "").strip(), latency_s=lat,
                         tokens_in=tin, tokens_out=tout, cost_usd=cost)

    # ------------------------------------------------------------ public API
    def describe(self, rgb) -> VLMAnswer:
        """Scene description: 'what can you see?'"""
        return self._generate(rgb, DESCRIBE_PROMPT)

    def ask(self, rgb, question: str) -> VLMAnswer:
        """Visual question answering about the current camera frame."""
        q = (question or "").strip() or "What can you see?"
        return self._generate(rgb, VQA_PROMPT + q)

    def detect(self, rgb, classes=None, min_conf=0.30) -> VLMAnswer:
        """VLM object grounding: returns .detections as robodog.perception.Detection."""
        ans = self._generate(rgb, DETECT_PROMPT, json_schema=DETECT_SCHEMA)
        if ans.error:
            return ans
        H, W = rgb.shape[:2]
        try:
            items = json.loads(re.sub(r"^```(?:json)?|```$", "", ans.text, flags=re.M).strip())
        except Exception as exc:
            ans.error = f"bad JSON: {exc}"
            return ans
        out = []
        for it in items if isinstance(items, list) else []:
            try:
                box = [float(v) for v in it["box_2d"]]
                if len(box) != 4:
                    continue
                ymin, xmin, ymax, xmax = box
                x1, x2 = xmin / 1000.0 * W, xmax / 1000.0 * W
                y1, y2 = ymin / 1000.0 * H, ymax / 1000.0 * H
                x1, x2 = sorted((max(0.0, x1), min(float(W), x2)))
                y1, y2 = sorted((max(0.0, y1), min(float(H), y2)))
                if x2 - x1 < 2 or y2 - y1 < 2:
                    continue
                conf = float(it.get("confidence", 0.5))
                if conf < min_conf:
                    continue
                cls = str(it.get("label", "")).strip().lower()
                if classes and cls not in classes:
                    continue
                color = str(it.get("color", "")).strip().lower()
                if color not in COLOR_NAMES:
                    color = "unknown"
                out.append(Detection(cls, conf, (x1, y1, x2, y2), color, 1.0))
            except (KeyError, TypeError, ValueError):
                continue
        ans.detections = out
        return ans


class VLMDetectorAdapter:
    """Drop-in replacement for perception.Detector that grounds with the VLM.

    Same .detect(rgb) -> list[Detection] contract, so robodog.navigator.Perception
    can run on VLM boxes (`--grounding vlm`).  The VLM is ~1-3 s per call versus
    ~60 ms for YOLOv8s on CPU, so the API call runs in its own worker thread:
    detect() always returns the latest cached boxes immediately (the perception
    loop and the camera overlay keep running at frame rate) and at most one call
    is in flight, at least `min_period_s` apart.  A 429 / RESOURCE_EXHAUSTED
    answer (free-tier quota) backs off 15 -> 120 s instead of retrying blindly.

    Two corrections make the cached boxes usable between (and after) calls:
      * expiry: boxes older than `stale_s` are dropped, so a failed/backed-off
        call does not leave a frozen box painted on the video indefinitely;
      * motion compensation: a box is ~2-4 s old when it is consumed, during
        which the robot has rotated tens of degrees and/or walked up to a couple
        of metres.  Perception passes the current camera frame (`wants_frame`);
        the box's bottom-centre is back-projected onto the floor (z = 0) with the
        CAPTURE camera pose, and that fixed world point is re-projected through
        the CURRENT camera: the box follows the object across the image as the
        robot turns and grows as it approaches.  Boxes whose bottom ray misses
        the floor (elevated objects such as the stop sign, or a non-flat map)
        fall back to a pure yaw shift; those carry `cap_xy` (base position at
        capture) so the navigator can subtract the distance walked since then
        from its range estimate.  Boxes that leave the view are dropped.
    """

    wants_frame = True        # Perception passes the full camera frame, not just rgb

    def __init__(self, vlm: VLM, classes=None, min_conf=0.30, min_period_s=2.0,
                 stale_s=None):
        self.vlm = vlm
        self.classes, self.min_conf, self.min_period = classes, min_conf, min_period_s
        # one full call cycle is latency + min_period; allow ~2 cycles before expiry
        self.stale_s = stale_s if stale_s is not None else max(8.0, 2 * min_period_s + 4.0)
        self._last = []
        self._cap = None                          # (t, (yaw, base_xy)) of the cached boxes
        self._lock = threading.Lock()
        self._busy = False                        # one API call in flight at most
        self._next_t = -1e9                       # earliest start of the next call
        self._backoff = 0.0
        self.last_latency_s = 0.0
        self.errors = 0

    @staticmethod
    def _frame_pose(frame):
        """(camera yaw, base xy, cam_pos, cam_mat) of a camera frame, or None."""
        if (frame is None or getattr(frame, "cam_mat", None) is None
                or getattr(frame, "cam_pos", None) is None):
            return None
        m = np.asarray(frame.cam_mat, float).copy()
        fwd = -m[:, 2]                            # MuJoCo camera looks along -z
        return (math.atan2(fwd[1], fwd[0]), np.asarray(frame.qpos[:2], float).copy(),
                np.asarray(frame.cam_pos, float).copy(), m)

    def _to_current(self, dets, cap, frame, rgb):
        """Cached boxes moved/scaled to where the object is NOW.

        The box bottom-centre is assumed to rest on the floor: back-project it with
        the capture camera, re-project the resulting world point with the current
        camera, and scale the box by the ratio of camera-to-point distances.  If the
        bottom ray does not hit the floor (elevated object), only the yaw turned
        since capture is compensated and the box keeps its stale scale (`cap_xy` is
        then set so the navigator can account for the walk since capture)."""
        pose = self._frame_pose(frame)
        if not dets or pose is None or cap is None:
            return list(dets)
        H, W = rgb.shape[:2]
        f = (H / 2) / math.tan(math.radians(frame.fovy_deg) / 2)
        dyaw = (pose[0] - cap[0] + math.pi) % (2 * math.pi) - math.pi
        dx_yaw = f * dyaw                         # pan left -> scene moves right in the image
        out = []
        for d in dets:
            x1, y1, x2, y2 = d.bbox
            box, cap_xy = None, cap[1]
            ray = cap[3] @ np.array([(0.5 * (x1 + x2) - W / 2) / f,
                                     -(y2 - H / 2) / f, -1.0])
            if ray[2] < -1e-6:                    # bottom ray hits the floor plane z = 0
                p = cap[2] + (-cap[2][2] / ray[2]) * ray
                pc = pose[3].T @ (p - pose[2])    # floor point in the CURRENT camera frame
                if pc[2] < -0.05:
                    u = W / 2 + f * pc[0] / -pc[2]
                    v = H / 2 - f * pc[1] / -pc[2]
                    s = float(np.linalg.norm(p - cap[2]) / np.linalg.norm(p - pose[2]))
                    if 0.2 < s < 8.0:
                        w, h = (x2 - x1) * s, (y2 - y1) * s
                        box, cap_xy = (u - w / 2, v - h, u + w / 2, v), None
            if box is None:                       # elevated / behind: yaw shift only
                box = (x1 + dx_yaw, y1, x2 + dx_yaw, y2)
            bx1, by1, bx2, by2 = box
            if bx2 <= 2 or bx1 >= W - 2 or by2 <= 2 or by1 >= H - 2:
                continue                          # moved out of the field of view
            nd = Detection(d.cls, d.conf,
                           (max(0.0, bx1), max(0.0, by1), min(float(W), bx2), min(float(H), by2)),
                           d.color, d.color_frac)
            nd.cap_xy = cap_xy                    # None: box geometry is current
            out.append(nd)
        return out

    def detect(self, rgb, frame=None):
        now = time.perf_counter()
        with self._lock:
            start = not self._busy and now >= self._next_t
            if start:
                self._busy = True
            cached, cap = list(self._last), self._cap
        if start:
            threading.Thread(target=self._call,
                             args=(rgb.copy(), (now, self._frame_pose(frame))),
                             name="vlm-detect", daemon=True).start()
        if cap is None or now - cap[0] > self.stale_s:
            return []                             # too old: no box beats a wrong box
        return self._to_current(cached, cap[1], frame, rgb)  # never block the perception loop

    def _call(self, rgb, cap):
        ans = self.vlm.detect(rgb, classes=self.classes, min_conf=self.min_conf)
        now = time.perf_counter()
        with self._lock:
            self.last_latency_s = ans.latency_s
            if ans.error:
                self.errors += 1
                if "429" in ans.error or "RESOURCE_EXHAUSTED" in ans.error:
                    self._backoff = min(max(2 * self._backoff, 15.0), 120.0)
                    self._next_t = now + self._backoff
                    log(f"[VLM] quota exhausted (429), backing off {self._backoff:.0f} s "
                        f"-- free tier: raise --vlm-period, or use --grounding yolo")
                else:
                    self._next_t = now + self.min_period
                    log(f"[VLM] detect error: {ans.error}")
            else:
                self._backoff = 0.0
                self._last, self._cap = ans.detections, cap
                self._next_t = now + self.min_period
            self._busy = False
