"""Command executor and multi-turn terminal chat.

Owner: Student A — Chen ZiHan (Task 3.iii; Task 3 shared with Student B)

Threads (none of them ever blocks the simulation loop in the main thread):
  chat thread     : input() -> CommandParser (cloud LLM, ~1-2 s) -> [CMD] -> Executor
  executor thread : runs the validated actions in order through the Task 2 skills
                    API (move / turn) and the Task 4 navigator (goto_object);
                    prints [EXEC] ... and [DONE] ...
In bonus mode the executor also serves `vqa` actions by sending the current onboard
camera frame to the VLM (robodog/vlm.py) and printing [VLM] + the answer.
A "stop" command pre-empts everything immediately (skills.stop + navigator.cancel).
"""
from __future__ import annotations

import queue
import sys
import threading

from robodog.llm_parser import fmt_action


ESTOP_WORDS = {"stop", "halt", "freeze", "stop now", "emergency stop"}
# bonus: typing one of these records from the microphone instead of reading a line
LISTEN_WORDS = {"listen", "voice", "speak", "mic", "microphone"}


from robodog.log import log  # noqa: E402


class Executor:
    def __init__(self, sim, skills, navigator=None, camera=None, vlm=None, vqa_dir=None):
        self.sim, self.skills, self.nav = sim, skills, navigator
        self.camera, self.vlm = camera, vlm          # bonus: VQA on the live frame
        self.vqa_dir = vqa_dir                       # optional: save the frame the VLM saw
        self.vqa_log = []                            # [(question, answer, latency_s, cost)]
        self.jobs = queue.Queue()
        self.abort_flag = threading.Event()
        self.busy = threading.Event()
        self.history = []            # finished jobs (for evaluation)
        threading.Thread(target=self._loop, name="executor", daemon=True).start()

    def submit(self, actions):
        self.jobs.put(list(actions))

    def abort(self):
        """Stop NOW: clear pending jobs, cancel the running skill / navigation."""
        self.abort_flag.set()
        try:
            while True:
                self.jobs.get_nowait()
        except queue.Empty:
            pass
        if self.nav:
            self.nav.cancel()
        self.skills.stop()

    def _loop(self):
        while True:
            actions = self.jobs.get()
            self.abort_flag.clear()
            self.busy.set()
            try:
                self._run(actions)
            except Exception as exc:                    # never kill the executor thread
                log(f"[EXEC] error: {exc!r}")
                self.skills.stop()
            finally:
                self.busy.clear()

    def _run_vqa(self, question, idx=0):
        """Bonus: answer `question` about the newest onboard camera frame. True on success."""
        if self.vlm is None or self.camera is None:
            log("[VLM] unavailable: run with --bonus and a valid GEMINI_API_KEY")
            return False
        frame = self.camera.latest()
        if frame is None:
            log("[VLM] no camera frame available yet")
            return False
        ans = self.vlm.ask(frame.rgb, question)
        if ans.error:
            log(f"[VLM] error: {ans.error}")
            return False
        log(ans.stat_line(self.vlm.model))
        log(f"Robot: {ans.text}")
        self.vqa_log.append((question, ans.text, ans.latency_s, ans.cost_usd))
        if self.vqa_dir:                       # evidence: the exact frame the VLM was shown
            try:
                import cv2
                from pathlib import Path as _P
                d = _P(self.vqa_dir)
                d.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(d / f"vqa_{len(self.vqa_log):02d}_f{frame.frame_id:05d}.jpg"),
                            frame.rgb[..., ::-1])
            except Exception as exc:
                log(f"[VLM] could not save frame: {exc!r}")
        return True

    def _run(self, actions):
        n = len(actions)
        t0 = self.sim.sim_time
        completed = 0
        status = "ok"
        for i, a in enumerate(actions, 1):
            if self.abort_flag.is_set():
                status = "aborted"
                break
            t = a["type"]
            if t == "move":
                log(f"[EXEC] action={i}/{n} move vx={a['vx']:.1f} vy={a['vy']:.1f} "
                    f"wz={a['wz']:.1f} t={a['duration']:.1f} s")
                r = self.skills.move(a["vx"], a["vy"], a["wz"], a["duration"])
                if r.get("cancelled"):
                    status = "aborted"
                    break
            elif t == "turn":
                log(f"[EXEC] action={i}/{n} turn angle={a['angle_deg']:.1f} deg")
                r = self.skills.turn(a["angle_deg"])
                if r.get("cancelled"):
                    status = "aborted"
                    break
            elif t == "goto_object":
                log(f"[EXEC] action={i}/{n} goto_object class={a['class']} color={a['color'] or 'any'}")
                if self.nav is None:
                    log("[MISSION] status=FAIL reason=perception-disabled")
                    status = "failed"
                    break
                r = self.nav.goto_object(a["class"], a["color"])
                if r["status"] != "SUCCESS":
                    status = "failed" if r["reason"] != "cancelled" else "aborted"
                    break
            elif t == "vqa":
                q = a.get("question") or "What can you see?"
                log(f'[EXEC] action={i}/{n} vqa question="{q}"')
                r = self._run_vqa(q, i)
                if not r:
                    status = "failed"
                    break
            elif t == "stop":
                log(f"[EXEC] action={i}/{n} stop")
                self.skills.stop()
            elif t == "chat":
                pass
            completed += 1
        dt = self.sim.sim_time - t0
        if status == "ok":
            log(f"[DONE] actions={n} t={dt:.1f} s")
        else:
            log(f"[DONE] actions={completed}/{n} t={dt:.1f} s status={status}")
        self.history.append({"actions": actions, "status": status, "completed": completed, "t": dt})


class ChatInterface:
    """Multi-turn terminal chat. The dialogue history lives in the CommandParser."""

    def __init__(self, parser, executor, on_quit=None, show_llm_stats=True,
                 speech=None, initial_audio=None):
        self.parser, self.executor, self.on_quit = parser, executor, on_quit
        self.show_llm_stats = show_llm_stats
        self.speech, self.initial_audio = speech, initial_audio    # bonus: --speech / --audio
        self.thread = threading.Thread(target=self._loop, name="chat", daemon=True)

    def start(self):
        self.thread.start()
        return self

    def handle(self, text):
        """Parse one utterance and dispatch it (also used by scripted tests)."""
        if text.strip(" !.").lower() in ESTOP_WORDS:
            # Safety fast path: an emergency stop must not wait ~1-2 s for the cloud LLM.
            self.executor.abort()
            log("[CMD] actions=stop n=1")
            log("Robot: Stopping.")
            return None
        res = self.parser.parse(text)
        if self.show_llm_stats and res.provider and res.provider != "prefilter":
            log(f"[LLM] {res.provider}/{res.model} latency={res.latency_s:.2f} s "
                f"tokens={res.tokens_in}+{res.tokens_out} cost=${res.cost_usd:.6f}")
        log(res.cmd_line())
        if res.reply:
            log(f"Robot: {res.reply}")
        if res.status != "ok":
            return res
        for a in res.actions:
            if a["type"] == "chat" and a["reply"] and a["reply"] != res.reply:
                log(f"Robot: {a['reply']}")
        motion = [a for a in res.actions if a["type"] != "chat"]
        if not motion:
            return res
        if motion[0]["type"] == "stop":
            self.executor.abort()
            motion = motion[1:]
        if motion:
            if self.executor.busy.is_set():
                log("[CMD] queued after the current command")
            self.executor.submit(motion)
        return res

    def _loop(self):
        log("\n=== Robot dog ready. Type an English command and press ENTER "
            "('quit' to exit). ===")
        if self.speech is not None:
            log("=== Speech input: type 'listen' and then speak the command. ===")
            if self.initial_audio:
                tr = self.speech.transcribe_file(self.initial_audio)
                if tr.text:
                    self.handle(tr.text)
        while True:
            try:
                text = input("You> ")
            except (EOFError, KeyboardInterrupt):
                break
            if text.strip().lower() in ("quit", "exit"):
                break
            if self.speech is not None and text.strip().lower() in LISTEN_WORDS:
                tr = self.speech.listen()          # bonus: microphone -> [STT] -> same path
                if not tr.text:
                    continue
                text = tr.text
            try:
                self.handle(text)
            except Exception as exc:
                log(f"[CMD] rejected reason=internal-error ({exc!r})")
        if self.on_quit:
            self.on_quit()
