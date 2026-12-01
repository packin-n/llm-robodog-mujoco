# Command Your Robot Dog: LLM Command Parsing + YOLOv8 Object Search in MuJoCo

NUS EE5112 (Human-Robot Interaction) MiniLab 1.3, Group 16 — **Chen ZiHan** (Task 2; shared Task 3: executor and chat thread) and **Qiu Yuxin** (Task 3: LLM parser and prompt; Task 4: object search and approach); Tasks 1 and 5 together.

**Platform:** `quadruped_mujoco` (MuJoCo 3.14, pre-trained ONNX walking policy) — no ROS. Windows 11 + WSL2 Ubuntu 24.04, Python 3.12.3, CPU only.

<p align="center"><img src="docs/media/robodog_object_search.gif" width="80%" alt="Robot dog searching for and approaching an orange ball"></p>

**Results (from [`results/`](results))**: 29-command LLM parsing benchmark (gemini-3.1-flash-lite 29/29, local qwen2.5:3b 20/29);
YOLOv8 object search: detection/grounding 12/12, approach 11/12, no contacts, mean 11.6 s.
📄 [Report (PDF)](docs/report.pdf) · 🎬 Videos: [language commands](docs/media/task3_language_commands.mp4) · [object search](docs/media/task4_object_search.mp4)

2-member group: Task 3 is the shared task (Student B wrote the parser and prompt, Student A the
executor and chat thread); Student B leads Task 4. Bonus ownership is listed in section 3.

A simulated quadruped executes typed English commands: motion sequences parsed by a cloud LLM
into JSON (Task 3), and object search + approach with YOLO and HSV colour grounding on the
onboard camera (Task 4). Everything except the LLM runs locally on CPU.

```
User (terminal) --text--> CommandParser (cloud LLM, JSON schema) --actions--> Executor thread
                                                                                   |
        +--------------------- MotionSkills (move / turn / set_velocity) <---------+-- ObjectNavigator
        v                                                                              ^   (goto_object)
DogSim: ONNX policy 50 Hz -> PD torques 200 Hz (MuJoCo)  --qpos--> OnboardCamera 10 Hz --> Perception (YOLOv8s + HSV)
```

---

## 1. Dependencies

* Linux or WSL2; Python 3.10–3.12; about 2 GB of disk (PyTorch CPU wheels); no GPU needed
* Python packages: `requirements.txt` (mujoco, onnxruntime, ultralytics, opencv-python, openai,
  google-genai, …) plus CPU PyTorch (`pip install torch torchvision --index-url
  https://download.pytorch.org/whl/cpu`)
* The example platform `quadruped_mujoco` (included in `./quadruped_mujoco`, installed with `pip -e`)
* An API key for at least one LLM service (free tiers are enough):
  * Google AI Studio: `GEMINI_API_KEY` (model `gemini-3.1-flash-lite`, default)
  * OpenRouter: `OPENROUTER_API_KEY` (model `nvidia/nemotron-3-super-120b-a12b:free`, fallback;
    the free tier allows 50 requests/day)
  * optional local fallback / comparison: [Ollama](https://ollama.com) with `qwen2.5:3b`
    (`ollama serve` on 127.0.0.1:11434, then `ollama pull qwen2.5:3b`; no key, CPU only)
* Optional for bonus speech: a microphone reachable from WSLg, or `faster-whisper` for fully
  offline STT (`--stt-backend whisper`)

Keys are read **only from environment variables** and are never stored in the code or in this
repository — set your own keys before running:
```bash
export GEMINI_API_KEY="<your Google AI Studio key>"
export OPENROUTER_API_KEY="<your OpenRouter key>"
```

---

## 2. How to launch (reproduce)

Assume you cloned this repository and has Python 3.10–3.12 on Linux/WSL2.

```bash
cd minilab                                # this folder
python3 -m venv .venv && source .venv/bin/activate
#   (Ubuntu without python3-venv: python3 -m venv --without-pip .venv && \
#    curl -sS https://bootstrap.pypa.io/get-pip.py | .venv/bin/python)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e quadruped_mujoco          # the example platform (included; upstream: github.com/aoqianz/quadruped_mujoco)
python robodog/scene/build_scene.py      # (re)generate the scene MJCF, meshes, textures
python main.py                           # full system: viewer + camera inset + terminal chat
```
YOLO weights (`models/yolov8s.pt`) are included; otherwise Ultralytics downloads them on first use.

| What | Command |
|---|---|
| Full system (Tasks 3+4): native viewer with camera inset + terminal chat | `python main.py` |
| Same, with the browser panel instead (http://localhost:8765) | `python main.py --gui` |
| Task 2 demo: keyboard driving, skill shortcuts, 6 maps | `python main.py --no-chat` (or `--gui --no-chat`) |
| Original example player (both display modes) | `python quadruped_mujoco/eg/play.py` / `--gui` |
| Choose LLM providers | `python main.py --providers openrouter:nvidia/nemotron-3-super-120b-a12b:free gemini:gemini-3.1-flash-lite` |

**How to type a Task 3 / Task 4 command (English only):** type the command at the `You>` prompt
in the terminal and confirm with ENTER. After ENTER the robot **starts moving by itself** — no
further trigger, no teleoperation — and continues until `[DONE]` (motion commands) or
`[MISSION] status=SUCCESS` / `[MISSION] status=FAIL reason=…` (object search, timeout 60 s).
Impossible, unsafe, empty or non-English requests are rejected with `[CMD] rejected reason=…`.
Typing `stop` pre-empts any motion immediately; `quit` exits.

**Scene / map files used for marking** (inside this submission):

* Scene MJCF: `robodog/scene/lab_scene.xml` (terrain-only map composed with the robot by
  quadruped_mujoco's `compose_scene`); stairs variant: `robodog/scene/stairs_scene.xml`
* Object meshes/textures: generated procedurally by `robodog/scene/build_scene.py` (no downloads)
* Ground-truth object poses: `robodog/scene/objects.yaml` (+ `objects_stairs.yaml`) — used only
  for the distance logging `d` and evaluation, never inside the controller
* LLM prompts: `prompts/system_prompt.txt` (+ `prompts/system_prompt_bonus.txt` for `--bonus`)

Example session (real output; regenerate with `python tools/scripted_session.py`):
```
You> walk forward for three seconds, then turn back
[CMD] actions=move(vx=0.8, 3.0 s), turn(180 deg) n=2
Robot: Walking forward for 3 seconds, then turning around.
[EXEC] action=1/2 move vx=0.8 vy=0.0 wz=0.0 t=3.0 s
[EXEC] action=2/2 turn angle=180.0 deg
[TURN] target=180.0 deg final_error=2.9 deg
[DONE] actions=2 t=8.6 s
You> fly to the roof
[CMD] rejected reason=impossible
Robot: I am a walking robot dog and cannot fly to the roof.
You> go to the green chair
[CMD] goto_object class=chair color=green
Robot: Searching for the green chair.
[EXEC] action=1/1 goto_object class=chair color=green
[FOUND] class=chair color=green t=5.8 s d=0.73 m
[MISSION] status=SUCCESS
You> find the orange ball
[CMD] goto_object class=sports ball color=orange
Robot: Searching for the orange ball.
[SEARCH] target not visible, rotating
[FOUND] class=sports ball color=orange t=25.0 s d=0.60 m
[MISSION] status=SUCCESS
```

**Keyboard controls (native viewer).** The **arrow keys** (up/down walk, left/right turn) and
the **numpad** (8/2 walk, 4/6 strafe, 7/9 turn) are claimed by nothing in MuJoCo, so they drive
the robot and change nothing else. For the letter controls (**W/S/A/D/Q/E** drive, **T** reset,
**R/F** body height) **hold Shift**: MuJoCo's viewer binds a rendering toggle to *every* letter
(W = wireframe, S = shadow, …), but it skips the shortcut whenever a modifier is held while the
keycode still reaches our `key_callback` — so `Shift+W` walks forward without touching the
rendering. Bare letters still drive, and `DogSim._restore_view_flags` puts back what they
disturbed, except wireframe/shadow/reflection, which live in the viewer's own `MjvScene` that
MuJoCo does not expose to Python. Skill shortcuts: **1** `move(0.8,0,0,2 s)`, **2** `turn(+90)`,
**3** `turn(-90)`, **4** `turn(180)`, **5** open-loop 90° turn (for comparison). The browser
panel has the same keys and buttons plus a map selector (lab scene, 26RC track, stairs, Perlin
rough, cross slope, Google Barkour). Note on `Shift+R`/`Shift+F` (body height, 0.02 m per press,
range 0.20–0.35 m): the policy only tracks the height command **while walking**; standing still
it holds ~0.32 m regardless.

---

## 3. Code structure

```text
minilab/
├── main.py                  # entry point: wires sim + camera + perception + parser + executor
├── requirements.txt
├── prompts/                 # LLM system prompts (Task 3; _bonus appended by --bonus)
├── robodog/
│   ├── sim.py               # DogSim: ONNX policy 50 Hz over 200 Hz MuJoCo physics, viewer keys
│   ├── camera.py            # OnboardCamera: offscreen trunk camera, 10 Hz
│   ├── skills.py            # MotionSkills: move(vx,vy,wz,t), closed-loop turn(angle)
│   ├── llm_parser.py        # CommandParser: JSON-schema LLM calls, provider fallback
│   ├── executor.py          # Executor thread: runs the action list, [EXEC]/[DONE]
│   ├── perception.py        # YOLOv8s + HSV colour grounding, [DETECT]
│   ├── navigator.py         # ObjectNavigator: search/approach, [SEARCH]/[FOUND]/[MISSION]
│   ├── stt.py               # bonus: speech input, [STT]
│   ├── vlm.py               # bonus: VQA + VLM grounding, [VLM]
│   └── scene/               # build_scene.py, lab_scene.xml, stairs_scene.xml, objects*.yaml
├── quadruped_mujoco/        # example platform (installed with pip -e)
├── tools/                   # evaluation scripts (section 5 below)
├── results/                 # evaluation tables, CSVs and logs used in the report
├── report/                  # the group report (PDF)
└── docs/                    # report.pdf, media/ (GIF and compressed Task 3/4 videos)
```

| Path | Role | Owner |
|------|------|-------|
| `robodog/sim.py`, `robodog/camera.py`, `robodog/skills.py`, `robodog/scene/*` | Task 2: platform, camera pipeline, scene, motion skills | Student A |
| `tools/verify_detection.py`, `tools/turn_experiment.py`, `tools/record_camera_clip.py` | Task 2 evidence scripts | Student A |
| `robodog/llm_parser.py`, `prompts/system_prompt.txt`, `tools/eval_parser.py` | Task 3: LLM parser, prompt, parser evaluation | Student B |
| `robodog/executor.py` | Task 3: executor + chat thread (shared) | Student A |
| `robodog/perception.py`, `robodog/navigator.py`, `tools/eval_goto.py` | Task 4: YOLO + HSV, search & approach, evaluation | Student B |
| `main.py`, `README.md`, `report/`, the three task videos | Tasks 1 & 5 | Both |
| `robodog/stt.py`, stairs map in `build_scene.py`, stairs range model in `navigator.py` | Bonus: speech, rough terrain | Student A |
| `robodog/vlm.py`, `tools/eval_vlm_yolo.py` | Bonus: VQA + VLM grounding vs YOLO | Student B |
| `tools/eval_multigoal.py`, `prompts/system_prompt_bonus.txt`, bonus schema in `llm_parser.py`, Video_Bonus | Bonus: multi-goal, shared | Both |

---

## 4. Task write-ups (pointers into the report)

* **Task 1 (ALL):** report §2 — comparison of structured-output parsing, SayCan, Code as
  Policies, LLM agents over middleware (ROSGPT/ROSA), RT-2 and VLM grounding; how the walking
  policy is trained (PPO in massively parallel simulation) and why the LLM stays out of the fast
  loop (two-rate architecture). No implementation.
* **Task 2 (Student A):** report §3 — control pipeline (velocity commands → 46-D observation,
  6-frame history → ONNX policy 50 Hz → PD torques 200 Hz, IsaacGym↔MuJoCo rear-leg remapping),
  camera at 10 Hz (justified), scene with 6 objects / 3 COCO classes incl. same-class colour
  pairs, and the open-loop vs closed-loop turn table (`results/turn_experiment.*`).
* **Task 3 (shared):** report §4 — JSON schema (`move / turn / goto_object / stop / chat`),
  schema-constrained decoding, multi-turn chat with dialogue history in a separate thread.
  Parser evaluation: **29 utterances (14 valid, 6 paraphrases, 9 invalid) × 3 LLM services**
  (`results/eval_parser.*`): gemini-3.1-flash-lite 29/29, gemini-3.5-flash-lite 28/29, local
  qwen2.5:3b 20/29. Single-step and multi-step commands are supported, e.g. "walk forward for
  three seconds" (1 action) and "walk forward for three seconds, then turn back" (2 actions).
* **Task 4 (Student B):** report §5 — YOLOv8s on the Task 2 frames, median-hue HSV colour
  grounding, rotate-and-redetect search, bbox-centred approach. Evaluation: **13 trials**
  (`results/eval_goto.*`): detection 12/12, grounding 12/12, approach 11/12, mean d = 0.68 m,
  0 contacts; the negative trial (purple chair) correctly fails after a full turn.
* **Task 5 (ALL):** report §6 — deliverables, versions, reproducibility.

---

## 5. Experiments (reproduce the report tables)

To keep the submission small, only the summary tables (`results/*.md`, `results/*.csv`) and logs
ship with the zip; the annotated frames and video clips listed below are regenerated by running
the corresponding script.

| Script | Output |
|---|---|
| `python tools/verify_detection.py` | `results/detection_check/*.jpg`: YOLO on robot-height renders of every object |
| `python tools/turn_experiment.py` | `results/turn_experiment.{md,csv,png}`: open-loop vs closed-loop turns, velocity tracking |
| `python tools/record_camera_clip.py` | `results/camera_clip.mp4`: onboard camera + third-person view during move/turn |
| `python tools/eval_parser.py` | `results/eval_parser.{md,csv}`: 29 utterances x 3 LLMs (accuracy, latency, cost) |
| `python tools/eval_goto.py` | `results/eval_goto.{md,csv}`, `results/goto_frames/`: 13 search-and-approach trials (final runs: `eval_goto_runC/D.*`) |
| `python tools/scripted_session.py` | `results/session_transcript.txt`: end-to-end chat session through the real pipeline |
| `python tools/eval_multigoal.py` | `results/eval_multigoal.{md,csv}`: multi-goal missions (bonus) |
| `python tools/eval_vlm_yolo.py` | `results/eval_vlm_yolo.{md,csv}`: VLM boxes vs YOLO (bonus) |
| `python tools/eval_goto.py --map lab_stairs --timeout 90` | `results/eval_goto_stairs.{md,csv}`: search-and-approach on rough terrain (bonus) |

---

## 6. Bonus features

All five optional bonus features are implemented. They are **additive**: the Task 2/3/4
pipeline is untouched and `prompts/system_prompt.txt` plus the Task 3 JSON schema are
**frozen**, so the section 5 results stay reproducible. `--bonus` appends
`prompts/system_prompt_bonus.txt` to the prompt and switches the parser to
`BONUS_RESPONSE_SCHEMA`, which adds one action type (`vqa`) and one field (`question`).

| Bonus | How to run it | Evidence |
|---|---|---|
| Multi-goal missions | `python main.py`, then `visit the orange ball and then both chairs` | `python tools/eval_multigoal.py` -> `results/eval_multigoal.{md,csv}`, `results/multigoal_frames/` |
| Speech input | `python main.py --bonus --speech`, type `listen`, then speak | `[STT]` lines (saves `results/speech/*.wav`), Video_Bonus |
| Scene description + VQA | `python main.py --bonus`, then `what can you see?` | `[VLM]` lines (saves `results/vqa_frames/`), Video_Bonus |
| VLM boxes instead of YOLO | `python main.py --bonus --grounding vlm` | `python tools/eval_vlm_yolo.py` -> `results/eval_vlm_yolo.{md,csv}`, `results/vlm_yolo_frames/` |
| Objects on rough terrain | `python main.py --bonus --map lab_stairs` | `python tools/eval_goto.py --map lab_stairs --timeout 90` -> `results/eval_goto_stairs.{md,csv}` |

Notes:

* **Speech** uses Gemini audio by default (`--stt-backend gemini`), so it needs **no extra
  Python package and no model download** — it reuses `GEMINI_API_KEY`. `--stt-backend whisper`
  is fully offline when `faster-whisper` is installed (optional). WSLg forwards the Windows
  microphone through `/mnt/wslg/PulseServer`; if no microphone is reachable, record a `.wav`
  on the Windows side and run `python main.py --bonus --audio cmd.wav` instead. Either way the
  transcript is printed as `[STT] text="..."` and then follows exactly the same parser path as
  a typed command.
* **VQA** sends the current onboard camera frame (the same `OnboardCamera` frame Task 4 uses)
  to the VLM. The parser is told not to answer from imagination: it only emits
  `vqa(question=...)` and the vision model produces the answer.
* **`--grounding vlm`** replaces YOLO + HSV completely — Gemini returns class, colour *and*
  box, and `ObjectNavigator` steers on those boxes with no other change. It is throttled
  (`--vlm-period`, default 2 s) because one VLM call costs ~1-3 s against ~60 ms for YOLOv8s
  on CPU; `tools/eval_vlm_yolo.py` quantifies that trade-off (accuracy, IoU, latency, cost).
  Because a box is already seconds old when it is consumed, the adapter motion-compensates
  cached boxes: the box's floor-contact point is back-projected with the capture camera pose
  and re-projected through the current one, so the box follows the object (and grows on
  approach) while the robot moves between calls; elevated objects fall back to a yaw-only
  shift. Boxes expire after ~8 s, so a failed or quota-limited call never leaves a frozen
  box on screen; the navigator also searches more slowly and allows 120 s per `goto_object`
  in this mode.
* **Rough terrain**: build the map once with `python robodog/scene/build_scene.py stairs`
  (writes `robodog/scene/stairs_scene.xml` and `objects_stairs.yaml`). Six steps up, a landing
  at z = 0.36 m, five steps down; the stop sign stands on the landing, the two chairs and the
  ball are past the descending flight, so every trial requires going up and over. Because an
  object on the landing does not stand on z = 0, the floor-plane back-projection is invalid and
  `ObjectNavigator` switches to the pinhole size range model (`range_mode="auto"`). Three
  further changes apply **only** on rough terrain, so `--map lab` behaves exactly as in
  section 5: a forward-speed floor, advance-and-research, and arrival on apparent size.
  Result: 6/6 approaches, 6/6 detections, no object contact. Detection evidence:
  `python tools/verify_detection.py --map lab_stairs` -> `results/detection_check_stairs/`.

---

## 7. Task 5 — Videos and submission checklist (ALL)

| File | Linked task | Content |
|------|-------------|---------|
| `README.md` | 5 | This file: group, contributions, all five task pointers, install/run |
| `docs/report.pdf` | 1–5 | Group report: cover page, task write-ups, evaluation tables, AI usage declaration |
| `Video_Task2.mp4` (not included, size) | 2 | Scene with objects, onboard camera view, timed move, closed-loop turn with `[TURN]` visible |
| [`task3_language_commands.mp4`](docs/media/task3_language_commands.mp4) | 3 | Typed English commands, terminal visible throughout: a multi-step command incl. a turn, a follow-up, a rejected command, `[CMD]`/`[EXEC]`/`[DONE]` |
| [`task4_object_search.mp4`](docs/media/task4_object_search.mp4) | 4 | Typed object-search commands, terminal visible throughout: same-class disambiguation ("go to the red chair") and an initially-not-visible target ("find the orange ball"), `[CMD]`/`[SEARCH]`/`[DETECT]`/`[FOUND]`/`[MISSION]` |
| `Video_Bonus.mp4` (not included, size) | bonus | Speech + multi-goal (`[STT]`), VQA (`[VLM]`), VLM grounding, stairs navigation |

---

## Found criterion (course-defined — do not change)

An object counts as **found** only when all three hold at the same time:

1. **C1 Detection:** the onboard camera pipeline labels that class **and** that colour from the
   live camera frame at the moment of stopping (ground-truth poses are never used to steer).
2. **C2 Proximity:** planar Euclidean distance from the robot base (trunk) origin to the object
   centre is **≤ 0.80 m**; d = sqrt((x_base − x_obj)² + (y_base − y_obj)²), z ignored.
3. **C3 Logging:** one line to the terminal, e.g. `[FOUND] class=chair color=green t=14.2 s d=0.61 m`.

`[MISSION] status=FAIL reason=…` is reported after a full turn without detection or after the
60 s timeout (90 s on the stairs map). The robot stops before contact (0 contacts in all trials).

---

## 8. Limitations

* The local fallback LLM (qwen2.5:3b via Ollama) has weak JSON discipline: 20/29 on the parser
  benchmark (typical failures: sign conventions for `turn`, collapsing multi-step commands).
  The cloud defaults (29/29 and 28/29) are the graded configuration.
* Cloud latency varies: median ~1.6–2.4 s per parse, with rare outliers (max 112 s observed on
  gemini-3.5-flash-lite); the chat runs in its own thread so the simulation never blocks.
* The approach stops at a fixed range margin; one trial grazed the 0.80 m bound exactly
  (d = 0.80 m, counted as FAIL in `results/eval_goto.md`).
* The onboard camera shakes with the gait; detection uses consecutive-miss hysteresis, but
  distant objects (> ~4 m) are below YOLO's reliable size at 10 Hz.
* VLM grounding (`--grounding vlm`) is ~1–3 s per call vs ~60 ms for YOLOv8s, so it is
  throttled and visibly less reactive.
* Speech input through WSLg depends on the Windows microphone being forwarded; a `.wav` file
  (`--audio`) is the fallback.

---

## 9. References / third-party code

* `quadruped_mujoco` (example platform, pre-trained ONNX policy, maps) — https://github.com/aoqianz/quadruped_mujoco — simulation platform; our code adds the scene, skills, parser, perception and navigation layers.
* Ultralytics YOLO (`yolov8s.pt`, COCO-pretrained) — https://docs.ultralytics.com — object detection (Task 4).
* MuJoCo — https://mujoco.org — physics and rendering.
* Google Gemini API / OpenRouter / Ollama — LLM services for the Task 3 parser and bonus VLM.
* Full academic references: report §References.
