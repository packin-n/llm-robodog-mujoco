"""LLM command parser: one English utterance -> ordered list of JSON commands.

Owner: Student B — Qiu YuXin (Task 3.i / 3.ii; Task 3 shared with Student A)

Method: schema-constrained structured output.
  * Google AI Studio (Gemini 3.x Flash-Lite): response_mime_type="application/json" + response_json_schema
    (the decoder is constrained to the schema).
  * OpenRouter (OpenAI-compatible, e.g. NVIDIA Nemotron-3-Super): response_format={"type":"json_schema",
    "strict": true}; for models without strict decoding we fall back to json_object mode.
The model output is *always* re-validated in code (types, ranges, known action names,
COCO class names) before anything reaches the robot — the LLM is never trusted directly.

API keys are read from the environment only: GEMINI_API_KEY, OPENROUTER_API_KEY.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from robodog.log import log

LLM_TIMEOUT_S = 20          # per-call limit before falling back to the next provider
PROMPT_FILE = Path(__file__).resolve().parents[1] / "prompts" / "system_prompt.txt"

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush",
]
CLASS_ALIASES = {"ball": "sports ball", "football": "sports ball", "soccer ball": "sports ball",
                 "basketball": "sports ball", "stop": "stop sign", "sign": "stop sign",
                 "sofa": "couch", "plant": "potted plant", "stool": "chair", "seat": "chair",
                 "table": "dining table", "television": "tv", "phone": "cell phone"}
COLORS = ["red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink",
          "white", "gray", "black"]
COLOR_ALIASES = {"grey": "gray", "violet": "purple", "navy": "blue", "light blue": "cyan",
                 "dark green": "green", "crimson": "red", "scarlet": "red"}

_NULLABLE_NUM = {"type": ["number", "null"]}
_NULLABLE_STR = {"type": ["string", "null"]}
ACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "type": {"type": "string", "enum": ["move", "turn", "goto_object", "stop", "chat"]},
        "vx": _NULLABLE_NUM, "vy": _NULLABLE_NUM, "wz": _NULLABLE_NUM,
        "duration": _NULLABLE_NUM, "angle_deg": _NULLABLE_NUM,
        "class": _NULLABLE_STR, "color": _NULLABLE_STR, "reply": _NULLABLE_STR,
    },
    "required": ["type", "vx", "vy", "wz", "duration", "angle_deg", "class", "color", "reply"],
    "additionalProperties": False,
}
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["ok", "rejected", "clarify"]},
        "reason": {"type": "string"},
        "reply": {"type": "string"},
        "actions": {"type": "array", "items": ACTION_SCHEMA},
    },
    "required": ["status", "reason", "reply", "actions"],
    "additionalProperties": False,
}

# ---------------------------------------------------------------- bonus extension
# The Task 3 schema above is FROZEN: the §4.3 parser evaluation was measured with it.
# The bonus adds one action type (`vqa`) plus a `question` field as a separate schema,
# selected by CommandParser(bonus=True) together with prompts/system_prompt_bonus.txt.
BONUS_PROMPT_FILE = Path(__file__).resolve().parents[1] / "prompts" / "system_prompt_bonus.txt"
BONUS_ACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "type": {"type": "string",
                 "enum": ["move", "turn", "goto_object", "stop", "chat", "vqa"]},
        "vx": _NULLABLE_NUM, "vy": _NULLABLE_NUM, "wz": _NULLABLE_NUM,
        "duration": _NULLABLE_NUM, "angle_deg": _NULLABLE_NUM,
        "class": _NULLABLE_STR, "color": _NULLABLE_STR, "reply": _NULLABLE_STR,
        "question": _NULLABLE_STR,
    },
    "required": ["type", "vx", "vy", "wz", "duration", "angle_deg", "class", "color", "reply",
                 "question"],
    "additionalProperties": False,
}
BONUS_RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["ok", "rejected", "clarify"]},
        "reason": {"type": "string"},
        "reply": {"type": "string"},
        "actions": {"type": "array", "items": BONUS_ACTION_SCHEMA},
    },
    "required": ["status", "reason", "reply", "actions"],
    "additionalProperties": False,
}

# USD per 1M tokens (input, output) — list prices used to estimate cost per call.
# Free-tier calls are billed $0; the "list" figure shows what a paid key would cost.
# Gemini: ai.google.dev/gemini-api/docs/pricing (paid tier, Sep 2026). OpenRouter ":free"
# variants cost $0 (rate-limited); the paid variant's price is looked up in eval_parser.py.
PRICES = {
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.5-flash": (1.50, 9.00),
    "nvidia/nemotron-3-super-120b-a12b:free": (0.0, 0.0),
    "qwen2.5:3b": (0.0, 0.0),                    # local Ollama: no API cost (CPU time only)
}


@dataclass
class ParseResult:
    status: str                       # ok | rejected | clarify
    reason: str = ""
    reply: str = ""
    actions: list = field(default_factory=list)
    provider: str = ""
    model: str = ""
    latency_s: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    raw: str = ""
    error: str = ""

    def cmd_line(self) -> str:
        """The [CMD] log line required by the lab."""
        if self.status != "ok":
            return f"[CMD] rejected reason={self.reason or self.status}"
        if len(self.actions) == 1 and self.actions[0]["type"] == "goto_object":
            a = self.actions[0]
            return f"[CMD] goto_object class={a['class']} color={a['color'] or 'any'}"
        return f"[CMD] actions={', '.join(fmt_action(a) for a in self.actions)} n={len(self.actions)}"


def fmt_action(a) -> str:
    t = a["type"]
    if t == "move":
        parts = [f"vx={a['vx']:.1f}"]
        if a["vy"]:
            parts.append(f"vy={a['vy']:.1f}")
        if a["wz"]:
            parts.append(f"wz={a['wz']:.1f}")
        return f"move({', '.join(parts)}, {a['duration']:.1f} s)"
    if t == "turn":
        return f"turn({a['angle_deg']:.0f} deg)"
    if t == "goto_object":
        return f"goto_object({a['color'] or 'any'} {a['class']})"
    if t == "vqa":
        q = (a.get("question") or "").strip()
        return f"vqa(\"{q[:48]}\")" if q else "vqa"
    return t


# ----------------------------------------------------------------- validation
def looks_non_english(text: str) -> bool:
    """Cheap pre-filter: mostly non-Latin letters (CJK, Cyrillic, Arabic, ...).
    Latin-script languages (French, Malay, ...) are left to the LLM."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    non_ascii = sum(1 for c in letters if ord(c) > 0x24F)
    return non_ascii / len(letters) > 0.3


def _num(v, name, lo, hi):
    if v is None:
        raise ValueError(f"{name} missing")
    v = float(v)
    if not (lo <= v <= hi):
        raise ValueError(f"{name}={v} out of range [{lo}, {hi}]")
    return v


def validate(obj: dict, bonus: bool = False) -> ParseResult:
    """Schema + semantic validation of the LLM JSON. Raises ValueError if unusable.

    `bonus` additionally allows the `vqa` action (see BONUS_RESPONSE_SCHEMA).
    """
    status = obj.get("status")
    if status not in ("ok", "rejected", "clarify"):
        raise ValueError(f"bad status {status!r}")
    res = ParseResult(status=status, reason=str(obj.get("reason") or ""),
                      reply=str(obj.get("reply") or ""))
    if status != "ok":
        if status == "clarify" and not res.reason:
            res.reason = "ambiguous"
        return res
    actions = obj.get("actions") or []
    if not actions:
        raise ValueError("status ok but no actions")
    out = []
    for a in actions:
        t = a.get("type")
        if t == "move":
            vx = _num(a.get("vx") or 0.0, "vx", -1, 1)
            vy = _num(a.get("vy") or 0.0, "vy", -1, 1)
            wz = _num(a.get("wz") or 0.0, "wz", -1, 1)
            dur = _num(a.get("duration"), "duration", 0.05, 30)
            if vx == vy == wz == 0:
                raise ValueError("move with zero velocity")
            out.append({"type": "move", "vx": vx, "vy": vy, "wz": wz, "duration": dur})
        elif t == "turn":
            ang = _num(a.get("angle_deg"), "angle_deg", -1080, 1080)
            if ang == 0:
                raise ValueError("turn by 0 deg")
            out.append({"type": "turn", "angle_deg": ang})
        elif t == "goto_object":
            cls = str(a.get("class") or "").strip().lower()
            cls = CLASS_ALIASES.get(cls, cls)
            if cls not in COCO_CLASSES:
                raise ValueError(f"unknown object class {cls!r}")
            color = a.get("color")
            if color:
                color = COLOR_ALIASES.get(color.strip().lower(), color.strip().lower())
                if color not in COLORS:
                    raise ValueError(f"unknown colour {color!r}")
            out.append({"type": "goto_object", "class": cls, "color": color or None})
        elif t == "stop":
            out.append({"type": "stop"})
        elif t == "chat":
            out.append({"type": "chat", "reply": str(a.get("reply") or res.reply)})
        elif t == "vqa" and bonus:
            q = str(a.get("question") or "").strip()
            out.append({"type": "vqa", "question": q or "What can you see?"})
        else:
            raise ValueError(f"unknown action type {t!r}")
    res.actions = out
    return res


def extract_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise
        return json.loads(m.group(0))


# ----------------------------------------------------------------- providers
class GeminiProvider:
    name = "gemini"
    schema = RESPONSE_SCHEMA        # replaced by BONUS_RESPONSE_SCHEMA in bonus mode

    def __init__(self, model="gemini-3.1-flash-lite"):
        from google import genai
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set")
        from google.genai import types
        # bounded wait: a stuck call falls back to the next provider instead of hanging
        self.client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=LLM_TIMEOUT_S * 1000))
        self.model = model

    def _thinking(self, types):
        # Parsing needs no deliberation: use the smallest thinking setting (latency!).
        if self.model.startswith("gemini-2"):
            return types.ThinkingConfig(thinking_budget=0)
        return types.ThinkingConfig(thinking_level=self.thinking_level)

    thinking_level = "minimal"

    def complete(self, system, messages):
        from google.genai import types
        contents = [types.Content(role="user" if m["role"] == "user" else "model",
                                  parts=[types.Part(text=m["content"])]) for m in messages]
        cfg = types.GenerateContentConfig(
            system_instruction=system, temperature=0.0,
            response_mime_type="application/json", response_json_schema=self.schema,
            thinking_config=self._thinking(types),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        r = self.client.models.generate_content(model=self.model, contents=contents, config=cfg)
        u = r.usage_metadata
        return r.text, (u.prompt_token_count or 0), (u.candidates_token_count or 0)


class OpenRouterProvider:
    """Any OpenAI-compatible endpoint (OpenRouter by default)."""
    name = "openrouter"
    schema = RESPONSE_SCHEMA           # replaced by BONUS_RESPONSE_SCHEMA in bonus mode

    def __init__(self, model="nvidia/nemotron-3-super-120b-a12b:free", base_url="https://openrouter.ai/api/v1",
                 key_env="OPENROUTER_API_KEY", strict=True, name="openrouter", timeout=LLM_TIMEOUT_S):
        from openai import OpenAI
        self.name = name
        key = os.environ.get(key_env) if key_env else "ollama"   # local Ollama needs no key
        if not key:
            raise RuntimeError(f"{key_env} is not set")
        self.client = OpenAI(api_key=key, base_url=base_url, timeout=timeout, max_retries=1)
        self.model, self.strict = model, strict

    def complete(self, system, messages):
        if self.strict:
            rf = {"type": "json_schema",
                  "json_schema": {"name": "robot_command", "strict": True, "schema": self.schema}}
        else:
            rf = {"type": "json_object"}
        extra = {"reasoning": {"enabled": False}}        # no chain-of-thought: lower latency
        r = self.client.chat.completions.create(
            model=self.model, temperature=0.0, response_format=rf,
            messages=[{"role": "system", "content": system}] + messages,
            extra_body=extra,
        )
        u = r.usage
        return (r.choices[0].message.content or ""), (u.prompt_tokens if u else 0), \
            (u.completion_tokens if u else 0)


def make_provider(spec: str):
    """'gemini[:model]', 'openrouter[:model]' or 'ollama[:model]'."""
    kind, _, model = spec.partition(":")
    if kind == "gemini":
        return GeminiProvider(model or "gemini-3.1-flash-lite")
    if kind == "openrouter":
        model = model or "nvidia/nemotron-3-super-120b-a12b:free"
        return OpenRouterProvider(model, strict="gemma" not in model)
    if kind == "ollama":        # local CPU model, OpenAI-compatible endpoint, no key, no cost
        host = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434")
        return OpenRouterProvider(model or "qwen2.5:3b", base_url=f"http://{host}/v1",
                                  key_env=None, name="ollama", timeout=90)   # first call loads the model
    raise ValueError(f"unknown provider {spec!r}")


# ----------------------------------------------------------------- parser
class CommandParser:
    """Stateful parser: keeps the dialogue history for follow-up references."""

    def __init__(self, providers=("gemini", "openrouter"), history_turns=8, bonus=False):
        self.providers = []
        for p in providers:
            try:
                self.providers.append(make_provider(p) if isinstance(p, str) else p)
            except Exception as exc:          # a missing key must not kill the app
                log(f"[LLM] provider {p} unavailable: {exc}")
        if not self.providers:
            raise RuntimeError("no LLM provider available (set GEMINI_API_KEY or OPENROUTER_API_KEY)")
        self.bonus = bool(bonus)
        self.system = PROMPT_FILE.read_text()
        if self.bonus:
            # append-only extension; the frozen Task 3 prompt is still the first part
            self.system = self.system.rstrip() + "\n\n" + BONUS_PROMPT_FILE.read_text()
            for p in self.providers:
                p.schema = BONUS_RESPONSE_SCHEMA
        self.history = []                 # alternating user / assistant(JSON) messages
        self.history_turns = history_turns

    def parse(self, text: str, remember=True) -> ParseResult:
        text = (text or "").strip()
        if not text:
            return ParseResult("rejected", "empty", "Please type a command.")
        if looks_non_english(text):
            return ParseResult("rejected", "non-English",
                               "Please give the command in English.", provider="prefilter")
        msgs = self.history[-2 * self.history_turns:] + [{"role": "user", "content": text}]
        last_err = ""
        for prov in self.providers:                     # first provider, then fallback(s)
            t0 = time.perf_counter()
            try:
                raw, tin, tout = prov.complete(self.system, msgs)
                lat = time.perf_counter() - t0
                res = validate(extract_json(raw), self.bonus)
            except Exception as exc:
                last_err = f"{prov.name}:{type(exc).__name__}: {str(exc)[:160]}"
                log(f"[LLM] {last_err}")
                continue
            pin, pout = PRICES.get(prov.model, (0.0, 0.0))
            res.provider, res.model, res.latency_s = prov.name, prov.model, lat
            res.tokens_in, res.tokens_out, res.raw = tin, tout, raw
            res.cost_usd = (tin * pin + tout * pout) / 1e6
            if remember:
                self.history += [{"role": "user", "content": text},
                                 {"role": "assistant", "content": json.dumps(
                                     {"status": res.status, "reason": res.reason, "reply": res.reply,
                                      "actions": res.actions})}]
            return res
        return ParseResult("rejected", "parser-error", "Sorry, I could not understand that.",
                           error=last_err)
