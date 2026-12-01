"""Bonus evaluation: VLM bounding boxes vs YOLO + HSV grounding.

Owner: Student B — Qiu YuXin (Bonus: VLM grounding comparison)

Both detectors are run on the IDENTICAL clean camera render (the frames saved by
verify_detection.py are already annotated, so they cannot be reused here), for every
object at several distances:

  YOLO path : Ultralytics YOLOv8s (COCO-80, CPU) + the HSV hue-bin colour vote
              (robodog/perception.py) - the Task 4 system.
  VLM path  : Gemini returns {label, color, confidence, box_2d} directly
              (robodog/vlm.py) - class AND colour come from the model itself.

Reported per view: did each detector find the right class, the right class+colour,
its box, the IoU between the two boxes, latency and API cost.

    python tools/eval_vlm_yolo.py                    # 18 views (6 objects x 3 distances)
    python tools/eval_vlm_yolo.py --offsets -20 0 20 # 54 views (more VLM calls / cost)
Writes results/eval_vlm_yolo.{csv,md} and side-by-side images in results/vlm_yolo_frames/.
"""
import argparse
import csv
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
from robodog.llm_parser import CLASS_ALIASES  # noqa: E402
from robodog.vlm import VLM  # noqa: E402


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def norm_cls(c):
    c = (c or "").strip().lower()
    return CLASS_ALIASES.get(c, c)


def best(dets, cls, color=None):
    """Highest-confidence detection of that class (and colour, if given)."""
    c = [d for d in dets if norm_cls(d.cls) == cls and (color is None or d.color == color)]
    return max(c, key=lambda d: d.conf) if c else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "yolov8s.pt"))
    ap.add_argument("--vlm-model", default="gemini-3.1-flash-lite")
    ap.add_argument("--map", default="lab", choices=("lab", "lab_stairs"))
    ap.add_argument("--distances", nargs="+", type=float, default=[3.0, 2.0, 1.2])
    ap.add_argument("--offsets", nargs="+", type=float, default=[0.0])
    ap.add_argument("--min-conf", type=float, default=0.30)
    args = ap.parse_args()

    out = ROOT / "results"
    frames = out / "vlm_yolo_frames"
    frames.mkdir(parents=True, exist_ok=True)

    sim = DogSim(headless=True, maps=(args.map,), realtime=False)
    yolo = Detector(args.model, conf=args.min_conf)
    vlm = VLM(args.vlm_model)
    objs = load_objects(args.map)

    rows = []
    for o in objs:
        ox, oy = o["position"]
        gt_cls, gt_color = o["class"], o["color"]
        for dist in args.distances:
            for off_deg in args.offsets:
                a = math.atan2(-oy, -ox) + math.radians(off_deg)
                rx, ry = ox + dist * math.cos(a), oy + dist * math.sin(a)
                yaw = math.degrees(math.atan2(oy - ry, ox - rx))
                sim.set_pose(rx, ry, yaw)
                sim.run_steps(0.6)
                img = render_camera_once(sim)            # ONE clean frame for both detectors

                import time
                t0 = time.perf_counter()
                ydets = yolo.detect(img)
                y_ms = (time.perf_counter() - t0) * 1000

                ans = vlm.detect(img, min_conf=args.min_conf)
                vdets = ans.detections
                if ans.error:
                    print(f"  [VLM] {o['name']} d={dist}: {ans.error}")

                yb_cls, vb_cls = best(ydets, gt_cls), best(vdets, gt_cls)
                yb_col, vb_col = best(ydets, gt_cls, gt_color), best(vdets, gt_cls, gt_color)
                box_iou = (iou(yb_cls.bbox, vb_cls.bbox) if (yb_cls and vb_cls) else float("nan"))

                rows.append(dict(
                    object=o["name"], gt_class=gt_cls, gt_color=gt_color,
                    dist_m=dist, off_deg=off_deg,
                    yolo_class=bool(yb_cls), yolo_color=bool(yb_col),
                    yolo_conf=round(yb_cls.conf, 2) if yb_cls else "",
                    yolo_said_color=yb_cls.color if yb_cls else "",
                    vlm_class=bool(vb_cls), vlm_color=bool(vb_col),
                    vlm_conf=round(vb_cls.conf, 2) if vb_cls else "",
                    vlm_said_color=vb_cls.color if vb_cls else "",
                    iou=round(box_iou, 3) if box_iou == box_iou else "",
                    yolo_ms=round(y_ms, 1), vlm_s=round(ans.latency_s, 2),
                    vlm_cost_usd=round(ans.cost_usd, 6), vlm_error=ans.error))
                print(f"{o['name']:12s} d={dist:.1f} off={off_deg:+.0f}  "
                      f"YOLO {'Y' if yb_col else ('c' if yb_cls else '-')} "
                      f"({yb_cls.color if yb_cls else '-'})  "
                      f"VLM {'Y' if vb_col else ('c' if vb_cls else '-')} "
                      f"({vb_cls.color if vb_cls else '-'})  IoU={box_iou:.2f}"
                      if box_iou == box_iou else
                      f"{o['name']:12s} d={dist:.1f} off={off_deg:+.0f}  "
                      f"YOLO {'Y' if yb_col else ('c' if yb_cls else '-')}  "
                      f"VLM {'Y' if vb_col else ('c' if vb_cls else '-')}  IoU=-")

                if off_deg == 0:      # side-by-side evidence: YOLO left, VLM right
                    left = draw_detections(img, ydets)
                    right = draw_detections(img, vdets)
                    for im, tag in ((left, "YOLOv8s + HSV"), (right, f"VLM {args.vlm_model}")):
                        cv2.rectangle(im, (0, 0), (im.shape[1], 22), (0, 0, 0), -1)
                        cv2.putText(im, tag, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                                    (255, 255, 255), 1)
                    pair = np.hstack([left, np.full((left.shape[0], 4, 3), 255, np.uint8), right])
                    cv2.imwrite(str(frames / f"{o['name']}_d{dist:.1f}.jpg"), pair[..., ::-1])
    sim.close()

    with open(out / "eval_vlm_yolo.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    n = len(rows)
    ious = [r["iou"] for r in rows if r["iou"] != ""]

    def rate(k):
        return sum(bool(r[k]) for r in rows)
    lines = [
        "| Detector | Class found | Class+colour | Mean conf | Latency | Cost (18 views) |",
        "|---|---|---|---|---|---|",
        f"| YOLOv8s + HSV (Task 4) | {rate('yolo_class')}/{n} | {rate('yolo_color')}/{n} | "
        f"{np.mean([r['yolo_conf'] for r in rows if r['yolo_conf'] != '']):.2f} | "
        f"{np.mean([r['yolo_ms'] for r in rows]):.0f} ms | $0 (local CPU) |",
        f"| VLM {args.vlm_model} | {rate('vlm_class')}/{n} | {rate('vlm_color')}/{n} | "
        f"{np.mean([r['vlm_conf'] for r in rows if r['vlm_conf'] != '']):.2f} | "
        f"{np.mean([r['vlm_s'] for r in rows]):.2f} s | "
        f"${sum(r['vlm_cost_usd'] for r in rows):.4f} |",
        "",
        f"Box agreement (views where both found the object): mean IoU "
        f"{np.mean(ious):.3f} over {len(ious)}/{n} views"
        + (f", median {np.median(ious):.3f}" if ious else ""),
        "",
        "| Object | d (m) | YOLO class/colour | VLM class/colour | IoU |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['object']} | {r['dist_m']} | "
            f"{'yes' if r['yolo_class'] else 'no'} / {r['yolo_said_color'] or '-'} | "
            f"{'yes' if r['vlm_class'] else 'no'} / {r['vlm_said_color'] or '-'} | "
            f"{r['iou'] or '-'} |")
    (out / "eval_vlm_yolo.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines[:8]))
    print(f"\nwrote {out / 'eval_vlm_yolo.md'} and {frames}")


if __name__ == "__main__":
    main()
