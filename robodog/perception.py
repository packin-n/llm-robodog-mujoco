"""YOLO object detection + HSV colour grounding on onboard-camera frames.

Owner: Student B — Qiu YuXin (Task 4.ii)

Detector.detect(rgb) runs Ultralytics YOLO (COCO-80, CPU) and assigns each box
a colour name computed from the pixels inside the box:
  1. convert the box crop to HSV (OpenCV: H in [0,180), S,V in [0,255]);
  2. keep only "chromatic" pixels (S >= 90 and V >= 50) — this drops the grey
     floor, white wall, white STOP letters and dark shadows;
  3. vote those pixels into named hue bins (red wraps around 0/180) and return
     the bin with the most votes, provided it covers >= 8 % of the box;
     otherwise the object is achromatic (white / grey / black by median V).
Voting into bins avoids the wrap-around problem that a plain median hue has
for red (hue ~ 2 and ~ 178 would average to cyan).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# hue bins in OpenCV units (0..180)
HUE_BINS = [
    ("red", 0, 8), ("orange", 8, 21), ("yellow", 21, 34), ("green", 34, 86),
    ("cyan", 86, 98), ("blue", 98, 130), ("purple", 130, 155), ("pink", 155, 168),
    ("red", 168, 181),
]
COLOR_NAMES = ["red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink",
               "white", "gray", "black"]


@dataclass
class Detection:
    cls: str
    conf: float
    bbox: tuple          # (x1, y1, x2, y2) pixels
    color: str
    color_frac: float    # fraction of box pixels supporting the colour

    @property
    def cx(self):
        return 0.5 * (self.bbox[0] + self.bbox[2])

    @property
    def area(self):
        return (self.bbox[2] - self.bbox[0]) * (self.bbox[3] - self.bbox[1])

    def log(self):
        b = ",".join(str(int(v)) for v in self.bbox)
        return f"[DETECT] class={self.cls} color={self.color} conf={self.conf:.2f} bbox=[{b}]"


def classify_color(rgb_crop: np.ndarray):
    """Return (colour name, support fraction) for an RGB crop."""
    if rgb_crop.size == 0:
        return "unknown", 0.0
    hsv = cv2.cvtColor(rgb_crop, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0].ravel(), hsv[..., 1].ravel(), hsv[..., 2].ravel()
    chroma = (s >= 90) & (v >= 50)
    n = h.size
    if chroma.sum() >= 0.08 * n:
        votes = {}
        hc = h[chroma]
        for name, lo, hi in HUE_BINS:
            votes[name] = votes.get(name, 0) + int(((hc >= lo) & (hc < hi)).sum())
        name = max(votes, key=votes.get)
        return name, votes[name] / n
    med_v = float(np.median(v))
    return ("white" if med_v > 170 else "gray" if med_v > 70 else "black"), 1.0 - chroma.mean()


class Detector:
    def __init__(self, weights="models/yolov8s.pt", conf=0.30, imgsz=640, classes=None):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.conf, self.imgsz = conf, imgsz
        self.names = self.model.names
        self.classes = classes      # optional list of COCO names to keep

    def detect(self, rgb: np.ndarray):
        # Ultralytics expects BGR for numpy input
        res = self.model.predict(rgb[..., ::-1], conf=self.conf, imgsz=self.imgsz,
                                 verbose=False, device="cpu")[0]
        out = []
        H, W = rgb.shape[:2]
        for box in res.boxes:
            cls = self.names[int(box.cls)]
            if self.classes and cls not in self.classes:
                continue
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
            # colour from the central 70 % of the box (less background at the edges)
            mx, my = 0.15 * (x2 - x1), 0.15 * (y2 - y1)
            crop = rgb[int(max(0, y1 + my)):int(min(H, y2 - my)),
                       int(max(0, x1 + mx)):int(min(W, x2 - mx))]
            color, frac = classify_color(crop)
            out.append(Detection(cls, float(box.conf), (x1, y1, x2, y2), color, frac))
        return out


def draw_detections(rgb, dets, highlight=None, min_conf=0.30):
    vis = rgb.copy()
    for d in dets:
        if d.conf < min_conf and d is not highlight:
            continue
        x1, y1, x2, y2 = [int(v) for v in d.bbox]
        col = (255, 220, 0) if d is highlight else (0, 255, 0)
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
        label = f"{d.color} {d.cls} {d.conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ty = y1 if y1 >= th + 6 else y1 + th + 6          # keep the label inside the image
        cv2.rectangle(vis, (x1, ty - th - 6), (x1 + tw + 4, ty), col, -1)
        cv2.putText(vis, label, (x1 + 2, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return vis
