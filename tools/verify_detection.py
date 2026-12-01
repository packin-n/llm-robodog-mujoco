"""Verify that YOLO detects our scene objects on rendered robot-camera frames.

Owner: Student A — Chen ZiHan (Task 2.iii)

Places the robot (standing, policy running) at several poses in the lab scene,
renders the onboard front camera, runs YOLO and saves annotated images to
results/detection_check/.  Prints a per-object detection summary.

    python tools/verify_detection.py [--model yolov8n.pt] [--map lab_stairs]
"""
import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from robodog.sim import DogSim, load_objects  # noqa: E402
from robodog.camera import render_camera_once  # noqa: E402
from robodog.perception import Detector, draw_detections  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "yolov8s.pt"))
    ap.add_argument("--map", default="lab", choices=("lab", "lab_stairs"))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    suffix = "" if args.map == "lab" else "_stairs"
    out = Path(args.out or (ROOT / "results" / f"detection_check{suffix}"))
    out.mkdir(parents=True, exist_ok=True)

    sim = DogSim(headless=True, maps=(args.map,), realtime=False)
    det = Detector(args.model)
    objs = load_objects(args.map)
    hits = {o["name"]: 0 for o in objs}
    views = 0
    for o in objs:
        ox, oy = o["position"]
        for dist in (3.0, 2.0, 1.2):
            for off_deg in (-20, 0, 20):
                # robot stands `dist` metres from the object on the side facing the origin
                a = math.atan2(-oy, -ox) + math.radians(off_deg)
                if args.map != "lab":
                    # stairs run along +x: approach every object from the -x side, which is
                    # where the robot actually comes from, instead of "towards the origin"
                    a = math.pi + math.radians(off_deg)
                rx, ry = ox + dist * math.cos(a), oy + dist * math.sin(a)
                yaw = math.degrees(math.atan2(oy - ry, ox - rx))
                sim.set_pose(rx, ry, yaw)
                sim.run_steps(0.6)
                img = render_camera_once(sim)
                dets = det.detect(img)
                views += 1
                ok = any(d.cls == o["class"] and d.color == o["color"] for d in dets)
                hits[o["name"]] += ok
                if off_deg == 0:
                    vis = draw_detections(img, dets)
                    cv2.imwrite(str(out / f"{o['name']}_d{dist:.1f}.jpg"), vis[..., ::-1])
                print(f"{o['name']:12s} d={dist:.1f} off={off_deg:+3d}  "
                      + ", ".join(f"{d.cls}/{d.color}/{d.conf:.2f}" for d in dets))
    summary = "Summary (class+colour detected / 9 views):\n" + "\n".join(
        f"  {k:12s} {v}/9" for k, v in hits.items())
    print("\n" + summary)
    (out.parent / f"detection_summary{suffix}.txt").write_text(summary + "\n")
    sim.close()


if __name__ == "__main__":
    main()
