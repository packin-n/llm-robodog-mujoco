"""Why timed open-loop turning is inaccurate: open-loop vs closed-loop turn(), and
yaw-rate tracking of the policy.

Owner: Student A — Chen ZiHan (Task 2.iv)

Runs headless and faster than real time.  Writes results/turn_experiment.csv,
results/turn_experiment.md (table for the report) and results/turn_experiment.png.

    python tools/turn_experiment.py
"""
import csv
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from robodog.sim import DogSim  # noqa: E402
from robodog.skills import MotionSkills, ClosedLoopTurn, OpenLoopTurn, TimedMove  # noqa: E402

OUT = ROOT / "results"


def run_task(sim, sk, task, max_s=40):
    sk._submit(task, block=False)
    t0 = sim.sim_time
    while not task.done.is_set() and sim.sim_time - t0 < max_s:
        sim.step_control()
    return task.result, sim.sim_time - t0


def yaw_rate_tracking(sim, sk):
    rows = []
    for wz in (0.2, 0.4, 0.6, 0.8, 1.0):
        sim.set_pose(0, 0, 0); sk.__init__(sim)
        sim.run_steps(0.5)
        task = TimedMove(0, 0, wz, 4.0)
        sk._submit(task, block=False)
        rates = []
        t0 = sim.sim_time
        while not task.done.is_set():
            sim.step_control()
            if sim.sim_time - t0 > 1.5:          # steady state only
                rates.append(sim.yaw_rate())
        rows.append((wz, float(np.mean(rates)), float(np.std(rates))))
        print(f"wz_cmd={wz:.1f}  measured yaw rate={np.mean(rates):.3f} +- {np.std(rates):.3f} rad/s")
    return rows


def forward_speed(sim, sk):
    rows = []
    for vx in (0.3, 0.5, 0.8, 1.0):
        sim.set_pose(0, 0, 0); sk.__init__(sim)
        sim.run_steps(0.5)
        res, _ = run_task(sim, sk, TimedMove(vx, 0, 0, 3.0))
        rows.append((vx, res["distance"] / 3.0))
        print(f"vx_cmd={vx:.1f}  mean speed over 3 s={res['distance'] / 3.0:.3f} m/s")
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    sim = DogSim(headless=True, maps=("lab",), realtime=False)
    sk = MotionSkills(sim)
    rate_rows = yaw_rate_tracking(sim, sk)
    speed_rows = forward_speed(sim, sk)

    rows = []
    for angle in (45, 90, 180, -90, 360):
        for rep in range(3):
            for mode in ("open_loop", "closed_loop"):
                sim.set_pose(0, 0, 0); sk.__init__(sim)
                sim.run_steps(0.6 + 0.1 * rep)
                if mode == "open_loop":
                    task = OpenLoopTurn(angle, wz=0.8)
                else:
                    task = ClosedLoopTurn(angle)
                res, dt = run_task(sim, sk, task)
                err = abs(res["final_error_deg"])
                rows.append(dict(angle=angle, rep=rep, mode=mode, abs_error_deg=round(err, 2),
                                 time_s=round(dt, 2)))
    with open(OUT / "turn_experiment.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    # summary table
    lines = ["| Target | Open-loop mean abs err (deg) | Closed-loop mean abs err (deg) | Closed-loop time (s) |",
             "|---|---|---|---|"]
    summary = []
    for angle in (45, 90, 180, -90, 360):
        ol = [r["abs_error_deg"] for r in rows if r["angle"] == angle and r["mode"] == "open_loop"]
        cl = [r["abs_error_deg"] for r in rows if r["angle"] == angle and r["mode"] == "closed_loop"]
        ct = [r["time_s"] for r in rows if r["angle"] == angle and r["mode"] == "closed_loop"]
        summary.append((angle, np.mean(ol), np.mean(cl)))
        lines.append(f"| {angle:+d} | {np.mean(ol):.1f} (max {np.max(ol):.1f}) | "
                     f"{np.mean(cl):.1f} (max {np.max(cl):.1f}) | {np.mean(ct):.1f} |")
    lines += ["", "| wz command | measured yaw rate (rad/s) | ratio |", "|---|---|---|"]
    for wz, m, s in rate_rows:
        lines.append(f"| {wz:.1f} | {m:.3f} +- {s:.3f} | {m / wz:.2f} |")
    lines += ["", "| vx command | mean forward speed over 3 s (m/s) |", "|---|---|"]
    for vx, v in speed_rows:
        lines.append(f"| {vx:.1f} | {v:.3f} |")
    (OUT / "turn_experiment.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    x = np.arange(len(summary))
    ax[0].bar(x - 0.2, [s[1] for s in summary], 0.4, label="open-loop (timed)", color="#d62728")
    ax[0].bar(x + 0.2, [s[2] for s in summary], 0.4, label="closed-loop turn()", color="#2ca02c")
    ax[0].set_xticks(x, [f"{s[0]:+d}°" for s in summary]); ax[0].set_ylabel("mean |final error| (deg)")
    ax[0].set_title("Turn accuracy (3 trials each)"); ax[0].legend()
    ax[1].plot([r[0] for r in rate_rows], [r[1] for r in rate_rows], "o-", label="measured")
    ax[1].plot([0, 1], [0, 1], "k--", label="ideal (1:1)")
    ax[1].set_xlabel("wz command"); ax[1].set_ylabel("steady yaw rate (rad/s)")
    ax[1].set_title("Policy yaw-rate tracking"); ax[1].legend()
    fig.tight_layout(); fig.savefig(OUT / "turn_experiment.png", dpi=150)
    sim.close()


if __name__ == "__main__":
    main()
