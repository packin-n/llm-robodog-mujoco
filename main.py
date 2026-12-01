"""EE5112 MiniLab 1.3 — Command your robot dog (LLM + YOLO powered quadruped).

Integration entry point (BOTH members).  Wires the two members' modules together:
  Task 2 (Student A, Chen ZiHan):          robodog/sim.py, robodog/camera.py, robodog/skills.py, robodog/scene/
  Task 3 (Students A and B, shared): robodog/llm_parser.py, robodog/executor.py, prompts/system_prompt.txt
  Task 4 (Student B, Qiu YuXin):           robodog/perception.py, robodog/navigator.py

Usage (inside WSL / Linux, from the project root):
  python main.py                      # native MuJoCo viewer + camera inset + terminal chat
  python main.py --gui                # browser control panel (http://localhost:8765) + chat
  python main.py --no-chat            # Task 2 demo: keyboard driving and skill shortcuts only
  python main.py --providers gemini:gemini-3.1-flash-lite openrouter:nvidia/nemotron-3-super-120b-a12b:free

Bonus (see README section 6):
  python main.py --bonus              # + VQA: "what can you see?" through the VLM
  python main.py --bonus --speech     # + speech input: type 'listen' and speak
  python main.py --bonus --map lab_stairs      # objects on the rough-terrain stairs map
  python main.py --bonus --grounding vlm       # VLM bounding boxes instead of YOLO
"""
import argparse
import os
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from robodog.sim import DogSim, EXTRA_MAPS  # noqa: E402
from robodog.skills import MotionSkills  # noqa: E402
from robodog.camera import OnboardCamera  # noqa: E402

# priority order; the parser falls back to the next provider on any error / timeout
DEFAULT_PROVIDERS = ["gemini:gemini-3.1-flash-lite", "openrouter:nvidia/nemotron-3-super-120b-a12b:free",
                     "ollama:qwen2.5:3b"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gui", action="store_true", help="browser control panel instead of the native viewer")
    ap.add_argument("--headless", action="store_true", help="no display (automated runs)")
    ap.add_argument("--no-chat", action="store_true", help="disable the LLM chat (Task 2 demo)")
    ap.add_argument("--no-perception", action="store_true", help="disable YOLO (Task 3 only)")
    ap.add_argument("--providers", nargs="+", default=DEFAULT_PROVIDERS,
                    help="LLM providers in priority order, e.g. gemini:<model> openrouter:<model>")
    ap.add_argument("--camera-hz", type=float, default=10.0, help="perception frame rate")
    ap.add_argument("--camera-window", action="store_true",
                    help="show the onboard camera in its own resizable window "
                         "instead of the viewer inset")
    ap.add_argument("--spawn", nargs=3, type=float, default=[0.0, 0.0, 0.0], metavar=("X", "Y", "YAW_DEG"))
    ap.add_argument("--save-frames", type=str, default=None,
                    help="directory to save annotated camera frames (evidence)")
    ap.add_argument("--duration", type=float, default=None, help="stop after N simulated seconds")
    ap.add_argument("--all-maps", action="store_true", help="also load the bundled terrain maps")
    # ---------------- bonus options ----------------
    ap.add_argument("--map", default="lab",
                    help="map to start on: lab (default), lab_stairs (bonus: objects on "
                         "stairs), or a bundled terrain map")
    ap.add_argument("--bonus", action="store_true",
                    help="enable the bonus extensions (VQA: 'what can you see?')")
    ap.add_argument("--grounding", choices=("yolo", "vlm"), default="yolo",
                    help="grounding for goto_object: YOLO+HSV (default) or VLM boxes")
    ap.add_argument("--vlm-model", default="gemini-3.1-flash-lite", help="vision model")
    ap.add_argument("--vlm-period", type=float, default=2.0,
                    help="min seconds between VLM detection calls (--grounding vlm)")
    ap.add_argument("--speech", action="store_true",
                    help="speech input: type 'listen' in the chat, then speak")
    ap.add_argument("--stt-backend", default="gemini",
                    help="gemini[:model] (default, no install) or whisper[:size] (offline)")
    ap.add_argument("--stt-seconds", type=float, default=5.0, help="recording length [s]")
    ap.add_argument("--audio", default=None,
                    help="transcribe this .wav at startup and execute it (no microphone needed)")
    args = ap.parse_args()

    # Only the bundled terrains are ever composed alongside the selected map: our two
    # object maps (lab, lab_stairs) reuse the same body and asset names, so composing
    # both into one model makes the map manager fail to find lab_stairs' geoms.
    others = EXTRA_MAPS if (args.all_maps or args.no_chat) else ()
    maps = (args.map,) + tuple(m for m in others if m != args.map)
    sim = DogSim(gui=args.gui, headless=args.headless, maps=maps,
                 spawn_xy=args.spawn[:2], spawn_yaw_deg=args.spawn[2])
    skills = MotionSkills(sim)
    camera = OnboardCamera(sim, rate_hz=args.camera_hz).start()

    perception = navigator = vlm = None
    if args.bonus or args.grounding == "vlm":        # bonus: shared vision model
        from robodog.vlm import VLM
        try:
            vlm = VLM(args.vlm_model)
            print(f"[VLM] {args.vlm_model} ready")
        except Exception as exc:
            print(f"[VLM] unavailable: {exc}")
    if not args.no_perception:
        from robodog.perception import draw_detections  # noqa: F401
        from robodog.navigator import Perception, ObjectNavigator
        detector = None
        if args.grounding == "vlm":
            if vlm is None:
                sys.exit("--grounding vlm needs a working VLM (set GEMINI_API_KEY)")
            from robodog.vlm import VLMDetectorAdapter
            detector = VLMDetectorAdapter(vlm, min_period_s=args.vlm_period)
            print(f"[VLM] grounding with {args.vlm_model} (YOLO disabled, "
                  f"min period {args.vlm_period:.1f} s)")
        perception = Perception(camera, weights=str(ROOT / "models" / "yolov8s.pt"),
                                detector=detector)
        navigator = ObjectNavigator(sim, skills, camera, perception, map_name=args.map)
        if navigator.range_mode == "size":
            print(f"[NAV] {args.map}: rough terrain -> pinhole size range model")

    if args.save_frames:
        out = Path(args.save_frames)
        out.mkdir(parents=True, exist_ok=True)
        import cv2

        def saver(frame):
            if frame.frame_id % 5 == 0:
                img = perception.annotated if perception and perception.annotated is not None else frame.rgb
                cv2.imwrite(str(out / f"frame_{frame.frame_id:05d}.jpg"), img[..., ::-1])
        camera.listeners.append(saver)

    # --- camera inset + status text in the native viewer (Task 2.ii evidence)
    state = {"last": None}

    def overlay_hook(s):
        v = s.viewer
        if v is None or s.count % 20:           # ~10 Hz
            return
        if not args.camera_window:
            img = perception.annotated if perception is not None else None
            if img is None:
                f = camera.latest()
                img = f.rgb if f is not None else None
            if img is not None and img is not state["last"]:
                state["last"] = img
                vp = v.viewport
                if vp is not None:
                    w = max(160, vp.width // 2)
                    h = int(w * img.shape[0] / img.shape[1])
                    import cv2
                    interp = cv2.INTER_AREA if w < img.shape[1] else cv2.INTER_LINEAR
                    small = cv2.resize(img, (w, h), interpolation=interp)
                    v.set_images((mujoco.MjrRect(vp.width - w - 10, vp.height - h - 10, w, h),
                                  small))
        c = s.command
        v.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                     "cmd vx/vy/wz\nheight (Shift+R/F)\nyaw\nsim t",
                     f"{c[0]:+.2f} {c[1]:+.2f} {c[2]:+.2f}\n{s.height_cmd:.2f} m\n{np.degrees(s.yaw()):+.1f} deg\n{s.sim_time:.1f} s"))
    sim.control_hooks.append(overlay_hook)

    # --- optional separate camera window (WSLg shows it as a normal window)
    if args.camera_window and not args.headless:
        import cv2

        def camera_window():
            name = "Onboard camera"
            try:
                cv2.namedWindow(name, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(name, 960, 720)
            except Exception as exc:
                print(f"[CAM] separate window unavailable: {exc}", flush=True)
                return
            last_id = 0
            while not sim.stop_event.is_set():
                f = camera.wait_next(last_id, timeout=0.5)
                if f is not None and f.frame_id != last_id:
                    last_id = f.frame_id
                    img = (perception.annotated
                           if perception is not None and perception.annotated is not None
                           else f.rgb)
                    cv2.imshow(name, img[..., ::-1])
                cv2.waitKey(1)                  # keeps the window event loop alive
            cv2.destroyAllWindows()

        threading.Thread(target=camera_window, name="camwin", daemon=True).start()

    # --- fall detection: reset if the trunk is on the ground (safety net)
    fall = {"n": 0}

    def fall_hook(s):
        fall["n"] = fall["n"] + 1 if s.data.qpos[2] < 0.15 else 0
        if fall["n"] > 50:
            print("[SAFETY] robot fell, resetting", flush=True)
            skills.stop()
            s.reset()
            fall["n"] = 0
    sim.control_hooks.append(fall_hook)

    if not args.no_chat:
        from robodog.llm_parser import CommandParser
        from robodog.executor import Executor, ChatInterface
        parser = CommandParser(args.providers, bonus=args.bonus)
        print("[LLM] providers: " + ", ".join(f"{p.name}/{p.model}" for p in parser.providers))
        if args.bonus:
            print("[BONUS] vqa enabled (ask: 'what can you see?')")
        executor = Executor(sim, skills, navigator, camera=camera, vlm=vlm,
                            vqa_dir=(ROOT / "results" / "vqa_frames") if args.bonus else None)

        # Panel E-Stop / viewer X: a full abort (queued jobs + navigation + active
        # skill), not just the skills queue that MotionSkills' handler covers.
        skills_action = sim.action_handler
        def estop_action(key):
            if key == "stop":
                print("[ESTOP] aborting current and queued commands", flush=True)
                executor.abort()
            elif skills_action:
                skills_action(key)
        sim.action_handler = estop_action
        speech = None
        if args.speech or args.audio:
            from robodog.stt import SpeechInput, microphone_available
            try:
                speech = SpeechInput(backend=args.stt_backend, seconds=args.stt_seconds,
                                     wav_dir=ROOT / "results" / "speech")
                print(f"[STT] backend={args.stt_backend} "
                      f"microphone={'yes' if microphone_available() else 'no (use --audio FILE.wav)'}")
            except Exception as exc:
                print(f"[STT] unavailable: {exc}")
        ChatInterface(parser, executor, on_quit=sim.stop_event.set, speech=speech,
                      initial_audio=args.audio).start()
    else:
        print("\n[TASK2] drive   : arrows (up/down = walk, left/right = turn) or numpad "
              "8/2/4/6/7/9  -- MuJoCo claims neither, nothing else happens\n"
              "        also    : SHIFT + W/S/A/D/Q/E, SHIFT+T reset, SHIFT+R/F height.\n"
              "                  MuJoCo binds a view toggle to every letter (W=wireframe,\n"
              "                  S=shadow, D=static bodies) but skips the shortcut while a\n"
              "                  modifier is held, so with Shift the letters drive only.\n"
              "                  Bare letters still drive; the toggles they flip are undone\n"
              "                  automatically, except W/S/R (wireframe/shadow/reflection)\n"
              "                  which live in a scene struct mujoco hides from Python.\n"
              "        skills  : 1 = move(0.8,0,0,2 s)  2 = turn(+90)  3 = turn(-90)  "
              "4 = turn(180)  5 = open-loop turn 90\n"
              "                  (the digits also toggle MuJoCo's geom groups, which hides\n"
              "                  parts of the scene -- undone automatically; Shift does not\n"
              "                  help there, it just hits the site groups instead)\n"
              "        (browser panel: same keys / buttons, no conflicts; switch maps there)\n",
              flush=True)

    try:
        sim.run(duration=args.duration)
    except KeyboardInterrupt:
        pass
    except Exception:
        # os._exit() below would otherwise kill the process before the traceback is
        # printed, turning any failure in the control loop into a silent "[INFO] bye".
        import traceback
        traceback.print_exc()
    finally:
        camera.stop()
        if perception:
            perception.stop()
        sim.close()
        print("[INFO] bye", flush=True)
        # background GL / torch threads must not be torn down by interpreter shutdown
        # (that aborts with "terminate called without an active exception")
        os._exit(0)


if __name__ == "__main__":
    main()
