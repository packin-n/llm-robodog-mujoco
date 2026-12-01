"""Task 4 evaluation: search-and-approach trials with different targets / start poses.

Owner: Student B — Qiu YuXin (Task 4.iv)

Runs headless in real time (so the 10 Hz perception rate matches the live system).
For each trial: teleport the robot to the start pose, call goto_object() exactly as
the chat executor does, and record detection, grounding, success, final distance d.
Ground truth is used here ONLY for scoring.

    python tools/eval_goto.py [--trials 0 3 5]
    python tools/eval_goto.py --map lab_stairs --timeout 90     # bonus: rough terrain
Writes results/eval_goto[_stairs].csv/.md and final frames in results/goto_frames[_stairs]/.
"""
import argparse
import csv
import math
import sys
import threading
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from robodog.sim import DogSim, load_objects  # noqa: E402
from robodog.skills import MotionSkills  # noqa: E402
from robodog.camera import OnboardCamera  # noqa: E402
from robodog.navigator import Perception, ObjectNavigator  # noqa: E402

# (class, colour, x, y, yaw_deg, note)
TRIALS = [
    ("chair", "green", 0.0, 0.0, 0, "both chairs visible: disambiguation"),
    ("chair", "red", 0.0, 0.0, 0, "both chairs visible: disambiguation"),
    ("chair", "blue", 0.0, 0.0, 0, "not initially visible (left)"),
    ("sports ball", "orange", 0.0, 0.0, 0, "not initially visible (behind)"),
    ("sports ball", "blue", 0.0, 0.0, 0, "not initially visible (right-rear)"),
    ("stop sign", "red", 0.0, 0.0, 0, "not initially visible (behind)"),
    ("chair", "green", 1.0, -2.0, 90, "side start, red chair closer"),
    ("chair", "red", -1.0, 1.0, -45, "diagonal start"),
    ("sports ball", "orange", 1.0, 1.0, 180, "facing target"),
    ("stop sign", "red", 0.0, 1.5, -90, "target at side"),
    ("chair", "blue", 2.0, 0.0, 180, "far start"),
    ("sports ball", "blue", -1.5, -1.0, 90, "not visible (behind right)"),
    ("chair", "purple", 0.0, 0.0, 0, "negative: object does not exist"),
]

# Bonus: the same task on the rough-terrain map. The green chair stands on the stair
# landing (z = 0.36 m), the other objects are on the floor beyond the flight, so every
# trial except the last requires climbing. Ranging switches to the pinhole size model
# because the floor-plane assumption does not hold here (see navigator.py).
STAIRS_TRIALS = [
    ("stop sign", "red", 0.0, 0.0, 0, "on the landing: climb six steps"),
    ("chair", "green", 0.0, 0.0, 0, "past the descending flight: up and over"),
    ("sports ball", "orange", 0.0, 0.0, 0, "past the flight, small target"),
    ("chair", "red", 0.0, 0.0, 0, "furthest target, past the flight"),
    ("stop sign", "red", 1.2, 0.0, 0, "start at the foot of the stairs"),
    ("chair", "green", 6.6, 0.0, 0, "start past the flight (flat ground)"),
    ("chair", "purple", 0.0, 0.0, 0, "negative: object does not exist"),
]
TRIALS_BY_MAP = {"lab": TRIALS, "lab_stairs": STAIRS_TRIALS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", nargs="*", type=int)
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--map", default="lab", choices=tuple(TRIALS_BY_MAP),
                    help="lab (default) or lab_stairs (bonus: objects on rough terrain)")
    ap.add_argument("--timeout", type=float, default=None,
                    help="per-trial timeout [s]; climbing needs more than the flat default")
    args = ap.parse_args()
    trials = TRIALS_BY_MAP[args.map]
    suffix = "" if args.map == "lab" else "_stairs"
    idx = args.trials if args.trials else range(len(trials))
    out = ROOT / "results"
    frames_dir = out / f"goto_frames{suffix}"
    frames_dir.mkdir(parents=True, exist_ok=True)

    sim = DogSim(headless=True, maps=(args.map,), realtime=True)
    sk = MotionSkills(sim)
    cam = OnboardCamera(sim, rate_hz=10).start()
    perc = Perception(cam, weights=str(ROOT / "models" / "yolov8s.pt"))
    logs = []

    def log(msg):
        logs.append(msg)
        print(msg, flush=True)
    nav = ObjectNavigator(sim, sk, cam, perc, log=log, map_name=args.map)
    if args.timeout:
        nav.TIMEOUT_S = args.timeout

    # --- contact monitor (evaluation only): robot geom touching any scene geom except the floor
    import mujoco
    m = sim.model
    def in_robot(body):
        while body not in (0, sim.trunk_id):
            body = m.body_parentid[body]
        return body == sim.trunk_id
    robot_geoms = {g for g in range(m.ngeom) if in_robot(m.geom_bodyid[g])}
    # On flat ground only the floor may be touched. On rough terrain the robot is
    # SUPPOSED to walk on the map geometry, so all terrain geoms are excluded and
    # "contact" then means bumping into a scene object.
    if args.map == "lab":
        ignore = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "map_lab_0")}
    else:
        ignore = {g for g in range(m.ngeom)
                  if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "")
                  .startswith(f"map_{args.map}_")}
    contact = {"hit": False}

    def contact_hook(s):
        d = s.data
        for i in range(d.ncon):
            g1, g2 = d.contact[i].geom1, d.contact[i].geom2
            if (g1 in robot_geoms) != (g2 in robot_geoms) and not ({g1, g2} & ignore):
                if not contact["hit"]:
                    b = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) for g in (g1, g2)]
                    print(f"[EVAL] contact at t={s.sim_time:.1f}: {b}", flush=True)
                contact["hit"] = True
    sim.control_hooks.append(contact_hook)
    nav.debug = args.debug
    objects = load_objects(args.map)

    rows = []
    for i in idx:
        cls, color, x, y, yaw, note = trials[i]
        print(f"\n===== trial {i}: goto {color} {cls} from ({x},{y},{yaw}) — {note}")
        with sim.lock:
            sim.set_pose(x, y, yaw)
            sk.__init__(sim)
        logs.clear()
        contact["hit"] = False
        box = {}
        th = threading.Thread(target=lambda: box.update(r=nav.goto_object(cls, color)), daemon=True)
        sim.run(duration=1.0)                          # settle, camera warm-up
        th.start()
        sim.run(until=lambda s: not th.is_alive())
        r = box["r"]
        bx, by = sim.base_xy()
        # which object is the robot actually next to? (grounding check, scoring only)
        near = min(objects, key=lambda o: math.hypot(bx - o["position"][0], by - o["position"][1]))
        dnear = math.hypot(bx - near["position"][0], by - near["position"][1])
        detected = any(l.startswith("[DETECT]") for l in logs)
        exists = any(o["class"] == cls and o["color"] == color for o in objects)
        grounded = (near["class"] == cls and near["color"] == color) if dnear < 1.2 else None
        vis = nav.found_image if nav.found_image is not None else perc.annotated
        if vis is not None:
            cv2.imwrite(str(frames_dir / f"trial{i:02d}_{color}_{cls.replace(' ', '_')}.jpg"),
                        vis[..., ::-1])
        rows.append(dict(trial=i, target=f"{color} {cls}", start=f"({x:g},{y:g},{yaw:g})", note=note,
                         detected=detected if exists else "n/a", grounded=grounded if exists else "n/a",
                         status=r["status"], reason=r["reason"], time_s=round(r["t"], 1),
                         d_m=round(r["d"], 2) if exists else "n/a",
                         searched=any(l.startswith("[SEARCH]") for l in logs),
                         contact=contact["hit"]))
        print(rows[-1])
    cam.stop(); perc.stop(); sim.close()

    with open(out / f"eval_goto{suffix}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    lines = ["| # | Target | Start (x,y,yaw) | Situation | Detected | Right object | Result | t (s) | d (m) | Contact |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        res = r["status"] + ("" if r["status"] == "SUCCESS" else f" ({r['reason']})")
        lines.append(f"| {r['trial']} | {r['target']} | {r['start']} | {r['note']} | {r['detected']} | "
                     f"{r['grounded']} | {res} | {r['time_s']} | {r['d_m']} | {'yes' if r['contact'] else 'no'} |")
    pos = [r for r in rows if r["detected"] != "n/a"]
    if pos:
        n = len(pos)
        succ = [r for r in pos if r["status"] == "SUCCESS"]
        lines += ["", f"Detection accuracy: {sum(r['detected'] is True for r in pos)}/{n}; "
                      f"grounding accuracy: {sum(r['grounded'] is True for r in pos)}/{n}; "
                      f"approach success: {len(succ)}/{n}; "
                      f"mean d (success): {sum(r['d_m'] for r in succ) / max(1, len(succ)):.2f} m; "
                      f"mean time (success): {sum(r['time_s'] for r in succ) / max(1, len(succ)):.1f} s; "
                      f"trials with contact: {sum(r['contact'] for r in rows)}/{len(rows)}"]
    (out / f"eval_goto{suffix}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
