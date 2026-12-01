"""Bonus evaluation: multi-goal missions ("visit the ball and then both chairs").

Owner: Both members (Bonus: multi-goal missions)

A multi-goal mission is ONE utterance that becomes several ordered goto_object
actions.  Nothing in the robot changes for this: the Task 3 parser already emits an
ordered action list and the executor already runs it leg by leg, aborting the rest if
a leg fails.  This script measures how well that holds up end to end.

For each mission it
  1. (optional, --llm) parses the real English utterance with CommandParser and checks
     that the action list matches the expected target sequence - this is the part the
     29-utterance parser evaluation already scores, repeated here on the live robot;
  2. submits the actions to the REAL Executor (same object the chat interface uses);
  3. records per-leg success, the leg order actually visited, total time and distance.

    python tools/eval_multigoal.py                 # offline: uses the expected action lists
    python tools/eval_multigoal.py --llm           # also parse each utterance with the LLM
    python tools/eval_multigoal.py --map lab_stairs
Writes results/eval_multigoal.{csv,md} and results/multigoal_frames/.
"""
import argparse
import csv
import math
import os
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from robodog.sim import DogSim, load_objects  # noqa: E402
from robodog.skills import MotionSkills  # noqa: E402
from robodog.camera import OnboardCamera  # noqa: E402
from robodog.navigator import Perception, ObjectNavigator  # noqa: E402
from robodog.executor import Executor  # noqa: E402

# utterance -> ordered (class, colour) legs.  Start pose is (0,0,0) unless given.
MISSIONS = {
    "lab": [
        ("visit the orange ball and then both chairs",
         [("sports ball", "orange"), ("chair", "green"), ("chair", "red")], (0.0, 0.0, 0)),
        ("go to the green chair and then the red chair",
         [("chair", "green"), ("chair", "red")], (0.0, 0.0, 0)),
        ("first find the stop sign, then go to the blue ball",
         [("stop sign", "red"), ("sports ball", "blue")], (0.0, 0.0, 0)),
        ("go to the blue chair, then the orange ball, then the stop sign",
         [("chair", "blue"), ("sports ball", "orange"), ("stop sign", "red")], (0.0, 0.0, 0)),
        ("visit both balls",
         [("sports ball", "orange"), ("sports ball", "blue")], (1.0, 1.0, 180)),
    ],
    "lab_stairs": [
        ("go to the green chair on the landing and then the orange ball",
         [("chair", "green"), ("sports ball", "orange")], (0.0, 0.0, 0)),
        ("visit the orange ball and then the red chair",
         [("sports ball", "orange"), ("chair", "red")], (6.8, 0.0, 0)),
    ],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default="lab", choices=("lab", "lab_stairs"))
    ap.add_argument("--missions", nargs="*", type=int)
    ap.add_argument("--llm", action="store_true", help="also parse each utterance with the LLM")
    ap.add_argument("--providers", nargs="+",
                    default=["gemini:gemini-3.1-flash-lite", "ollama:qwen2.5:3b"])
    ap.add_argument("--timeout", type=float, default=60.0, help="per-leg timeout [s]")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    missions = MISSIONS[args.map]
    idx = args.missions if args.missions else range(len(missions))
    suffix = "" if args.map == "lab" else "_stairs"
    out = ROOT / "results"
    frames = out / f"multigoal_frames{suffix}"
    frames.mkdir(parents=True, exist_ok=True)

    sim = DogSim(headless=True, maps=(args.map,), realtime=True)
    sk = MotionSkills(sim)
    cam = OnboardCamera(sim, rate_hz=10).start()
    perc = Perception(cam, weights=str(ROOT / "models" / "yolov8s.pt"))

    logs = []

    def log(msg):
        logs.append(msg)
        print(msg, flush=True)

    nav = ObjectNavigator(sim, sk, cam, perc, log=log, map_name=args.map)
    nav.debug = args.debug
    nav.TIMEOUT_S = args.timeout
    executor = Executor(sim, sk, nav)
    objects = load_objects(args.map)

    parser = None
    if args.llm:
        from robodog.llm_parser import CommandParser
        parser = CommandParser(args.providers)
        print("[LLM] " + ", ".join(f"{p.name}/{p.model}" for p in parser.providers))

    rows = []
    for i in idx:
        utterance, legs, (x, y, yaw) = missions[i]
        print(f"\n===== mission {i}: \"{utterance}\"  ({len(legs)} legs)")
        parsed_ok, parse_note, cmd_line = "n/a", "", ""
        actions = [{"type": "goto_object", "class": c, "color": col} for c, col in legs]
        if parser is not None:
            res = parser.parse(utterance, remember=False)
            cmd_line = res.cmd_line()
            print("  " + cmd_line)
            got = [(a.get("class"), a.get("color")) for a in res.actions
                   if a["type"] == "goto_object"]
            parsed_ok = (res.status == "ok" and got == legs)
            if not parsed_ok:
                parse_note = f"expected {legs}, got {got}"
                print(f"  [PARSE MISMATCH] {parse_note} - executing the expected legs instead")

        with sim.lock:
            sim.set_pose(x, y, yaw)
            sk.__init__(sim)
        logs.clear()
        t0 = sim.sim_time
        sim.run(duration=1.0)                       # settle + camera warm-up
        n_before = len(executor.history)
        executor.submit(actions)
        # the executor appends to .history exactly once per finished job: race-free wait
        sim.run(until=lambda s: len(executor.history) > n_before)
        job = executor.history[-1]
        total_t = sim.sim_time - t0

        n_ok = sum(1 for m in logs if m.startswith("[MISSION] status=SUCCESS"))
        fails = [m.split("reason=")[1] for m in logs
                 if m.startswith("[MISSION] status=FAIL") and "reason=" in m]
        order = [(m.split("class=")[1].split(" color=")[0],
                  m.split(" color=")[1].split(" t=")[0]) for m in logs if m.startswith("[FOUND]")]
        bx, by = sim.base_xy()
        near = min(objects, key=lambda o: math.hypot(bx - o["position"][0], by - o["position"][1]))
        vis = nav.found_image if nav.found_image is not None else perc.annotated
        if vis is not None:
            cv2.imwrite(str(frames / f"mission{i:02d}_leg{n_ok}of{len(legs)}.jpg"), vis[..., ::-1])
        rows.append(dict(mission=i, utterance=utterance, legs=len(legs),
                         parsed=parsed_ok, parse_note=parse_note,
                         legs_ok=n_ok, order_ok=(order == legs),
                         visited=" -> ".join(f"{col} {c}" for c, col in order) or "-",
                         status=job["status"], completed=f"{job['completed']}/{len(actions)}",
                         fail_reason=(fails[0] if fails else ""),
                         time_s=round(total_t, 1), ended_at=near["name"]))
        print("  " + str(rows[-1]))

    cam.stop(); perc.stop(); sim.close()

    with open(out / f"eval_multigoal{suffix}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    lines = ["| # | Mission | Legs | Parsed | Legs reached | Order | Executor | t (s) |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['mission']} | {r['utterance']} | {r['legs']} | {r['parsed']} | "
                     f"{r['legs_ok']}/{r['legs']} | {'yes' if r['order_ok'] else 'no'} | "
                     f"{r['status']}{': ' + r['fail_reason'] if r['fail_reason'] else ''} "
                     f"({r['completed']}) | {r['time_s']} |")
    n = len(rows)
    full = sum(r["legs_ok"] == r["legs"] for r in rows)
    legs_tot = sum(r["legs"] for r in rows)
    legs_ok = sum(r["legs_ok"] for r in rows)
    lines += ["", f"Missions fully completed: {full}/{n}; legs reached: {legs_ok}/{legs_tot}; "
                  f"order correct: {sum(r['order_ok'] for r in rows)}/{n}; "
                  f"mean mission time: {sum(r['time_s'] for r in rows) / max(1, n):.1f} s"]
    if any(r["parsed"] != "n/a" for r in rows):
        lines[-1] += (f"; utterances parsed to the exact leg sequence: "
                      f"{sum(r['parsed'] is True for r in rows)}/{n}")
    (out / f"eval_multigoal{suffix}.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    sys.stdout.flush()
    os._exit(0)      # as in main.py: interpreter shutdown must not tear down GL/torch threads


if __name__ == "__main__":
    main()
