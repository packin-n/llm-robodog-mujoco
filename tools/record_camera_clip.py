"""Record evidence for Task 2.ii: onboard camera frames (with YOLO boxes) during a
timed move and a closed-loop turn, side by side with a third-person view.

Owner: Student A — Chen ZiHan (Task 2.ii)

    python tools/record_camera_clip.py        -> results/camera_clip.mp4 + results/camera_frames/*.jpg
"""
import sys
from pathlib import Path

import cv2
import imageio
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from robodog.sim import DogSim  # noqa: E402
from robodog.skills import MotionSkills, TimedMove, ClosedLoopTurn  # noqa: E402
from robodog.camera import render_camera_once  # noqa: E402
from robodog.perception import Detector, draw_detections  # noqa: E402


def main():
    out = ROOT / "results"
    (out / "camera_frames").mkdir(parents=True, exist_ok=True)
    sim = DogSim(headless=True, maps=("lab",), realtime=False)
    sk = MotionSkills(sim)
    det = Detector(str(ROOT / "models" / "yolov8s.pt"))
    cam_r = mujoco.Renderer(sim.model, 480, 640)
    tp_r = mujoco.Renderer(sim.model, 480, 640)
    tp = mujoco.MjvCamera()
    tp.type = mujoco.mjtCamera.mjCAMERA_TRACKING
    tp.trackbodyid = sim.trunk_id
    tp.distance, tp.azimuth, tp.elevation = 2.6, 200.0, -25.0
    writer = imageio.get_writer(out / "camera_clip.mp4", fps=10, macro_block_size=8)
    tasks = [TimedMove(0.8, 0, 0, 3.0), ClosedLoopTurn(90), ClosedLoopTurn(-180)]
    log = []
    sim.run_steps(0.5)
    n = 0
    for task in tasks:
        sk._submit(task, block=False)
        while not task.done.is_set():
            for _ in range(5):                        # 5 control ticks = 0.1 s -> 10 Hz frames
                sim.step_control()
            rgb = render_camera_once(sim, renderer=cam_r)
            dets = det.detect(rgb)
            ann = draw_detections(rgb, dets)
            tp_r.update_scene(sim.data, camera=tp)
            third = tp_r.render()
            cv2.putText(ann, f"onboard dog_front_camera  t={sim.sim_time:.1f}s", (8, 470),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            c = sim.command
            cv2.putText(third, f"cmd vx={c[0]:+.2f} vy={c[1]:+.2f} wz={c[2]:+.2f}  "
                        f"yaw={np.degrees(sim.yaw()):+.1f} deg", (8, 470),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            frame = np.hstack([third, ann])
            writer.append_data(frame)
            if n % 10 == 0:
                cv2.imwrite(str(out / "camera_frames" / f"frame_{n:04d}.jpg"), frame[..., ::-1])
            n += 1
        log.append(task.result)
    writer.close()
    print("results:", log)
    print("frames:", n, "->", out / "camera_clip.mp4")
    sim.close()


if __name__ == "__main__":
    main()
