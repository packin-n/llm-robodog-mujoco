"""End-to-end integration test: feeds typed commands into the real chat pipeline
(LLM parser -> executor -> skills / navigator) while the simulation runs in real time.

Owner: Both members (integration)

    python tools/scripted_session.py [--viewer]   -> results/session_transcript.txt
    python tools/scripted_session.py --bonus      -> results/session_transcript_bonus.txt

--bonus exercises the bonus path (multi-goal missions + VQA on the live camera frame);
the default command list is left untouched so the Task 3/4 transcript stays reproducible.
"""
import argparse
import io
import sys
import threading
import time
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from robodog.sim import DogSim  # noqa: E402
from robodog.skills import MotionSkills  # noqa: E402
from robodog.camera import OnboardCamera  # noqa: E402
from robodog.navigator import Perception, ObjectNavigator  # noqa: E402
from robodog.llm_parser import CommandParser  # noqa: E402
from robodog.executor import Executor, ChatInterface  # noqa: E402

COMMANDS = [
    "walk forward for three seconds, then turn back",
    "do that again, but slower",
    "fly to the roof",
    "向左转",
    "go to the green chair",
    "now go to the red one",
    "find the orange ball",
    "turn right 90 degrees and then walk backwards for two seconds",
]

# Bonus: one multi-goal mission, scene description and a targeted visual question.
BONUS_COMMANDS = [
    "what can you see?",
    "visit the orange ball and then both chairs",
    "is there anything red in front of you?",
    "go to the blue chair and then tell me what you see",
]


class Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()
        return len(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--bonus", action="store_true",
                    help="run the bonus command list (multi-goal + VQA) instead")
    ap.add_argument("--vlm-model", default="gemini-3.1-flash-lite")
    ap.add_argument("--providers", nargs="+", default=["gemini:gemini-3.1-flash-lite",
                                                     "openrouter:nvidia/nemotron-3-super-120b-a12b:free"])
    args = ap.parse_args()
    out = ROOT / "results" / ("session_transcript_bonus.txt" if args.bonus
                              else "session_transcript.txt")
    commands = BONUS_COMMANDS if args.bonus else COMMANDS
    f = open(out, "w", encoding="utf-8")
    tee = Tee(sys.stdout, f)
    with redirect_stdout(tee):
        sim = DogSim(headless=not args.viewer, maps=("lab",))
        sk = MotionSkills(sim)
        cam = OnboardCamera(sim).start()
        perc = Perception(cam, weights=str(ROOT / "models" / "yolov8s.pt"))
        nav = ObjectNavigator(sim, sk, cam, perc)
        vlm = None
        if args.bonus:
            from robodog.vlm import VLM
            vlm = VLM(args.vlm_model)
        ex = Executor(sim, sk, nav, camera=cam, vlm=vlm,
                      vqa_dir=(ROOT / "results" / "vqa_frames") if args.bonus else None)
        chat = ChatInterface(CommandParser(args.providers, bonus=args.bonus), ex)

        def feeder():
            time.sleep(2)
            for c in commands:
                print(f"You> {c}", flush=True)
                chat.handle(c)
                time.sleep(0.5)
                while ex.busy.is_set() or not ex.jobs.empty():
                    time.sleep(0.2)
                time.sleep(1.0)
            sim.stop_event.set()
        threading.Thread(target=feeder, daemon=True).start()
        sim.run()
        cam.stop(); perc.stop(); sim.close()
    f.close()


if __name__ == "__main__":
    main()
