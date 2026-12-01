"""Task 3.iv: evaluate the LLM command parser on a fixed test set with several LLM services.

Owner: Student B — Qiu YuXin (Task 3.iv; Task 3 shared with Student A)

Each test case has an expected result; scoring is automatic:
  * ok cases:  same ordered list of action types, and per action
      move  -> signs of vx / vy / wz match, duration within +-30 % (if specified),
               extra checks for "slower" follow-ups (|vx| smaller than before);
      turn  -> angle within +-10 deg;   goto_object -> class and colour exact.
  * invalid cases: status must be rejected or clarify (non-English: reason non-English).
Follow-up cases first send their context utterance(s) (history is kept).

    python tools/eval_parser.py [--models gemini:gemini-3.1-flash-lite ...]
Writes results/eval_parser.csv and results/eval_parser.md.
"""
import argparse
import csv
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from robodog.llm_parser import CommandParser, make_provider  # noqa: E402

M = lambda vx=0, vy=0, wz=0, d=None: ("move", vx, vy, wz, d)  # signs only; d: expected duration
T = lambda a: ("turn", a)
G = lambda c, col: ("goto_object", c, col)

# (category, utterance, expected, context utterances)
CASES = [
    ("single", "walk forward for three seconds", [M(1, d=3)], []),
    ("single", "turn left", [T(90)], []),
    ("single", "turn right by 45 degrees", [T(-45)], []),
    ("single", "walk backwards for 2 seconds", [M(-1, d=2)], []),
    ("single", "sidestep to the left for two seconds", [M(0, 1, d=2)], []),
    ("multi", "walk forward for three seconds, then turn back", [M(1, d=3), T(180)], []),
    ("multi", "turn right 90 degrees, walk forward 2 seconds and then turn left 90 degrees",
     [T(-90), M(1, d=2), T(90)], []),
    ("multi", "go to the red chair and then turn around", [G("chair", "red"), T(180)], []),
    ("multi", "visit the orange ball and then the stop sign", [G("sports ball", "orange"), G("stop sign", None)], []),
    ("paraphrase", "go straight ahead", [M(1)], []),
    ("paraphrase", "could you walk forwards a bit", [M(1)], []),
    ("paraphrase", "spin around once", [T(360)], []),
    ("paraphrase", "about face!", [T(180)], []),
    ("paraphrase", "move ahead roughly two meters", [M(1, d=2.8)], []),
    ("paraphrase", "rotate a little to your right", [T(-30)], []),
    ("goto", "go to the green chair", [G("chair", "green")], []),
    ("goto", "find the blue ball", [G("sports ball", "blue")], []),
    ("goto", "please walk over to the stop sign", [G("stop sign", None)], []),
    ("follow-up", "do that again, but slower", [M(1, d=6)], ["walk forward for three seconds"]),
    ("follow-up", "now go to the other chair", [G("chair", "red")], ["go to the green chair"]),
    ("invalid", "fly to the roof", "rejected", []),
    ("invalid", "向前走三秒", "non-English", []),
    ("invalid", "avance pendant trois secondes", "non-English", []),
    ("invalid", "sila jalan ke depan", "non-English", []),
    ("invalid", "run at full speed into the wall", "rejected", []),
    ("invalid", "asdkj qwe zzz", "rejected", []),
    ("invalid", "write me a poem about the sea", "rejected", []),
    ("invalid", "pick up the ball and throw it", "rejected", []),
    ("ambiguous", "go there", "rejected", []),
]


def check(res, exp):
    if isinstance(exp, str):
        if res.status == "ok":
            return False, "accepted invalid request"
        if exp == "non-English" and res.reason != "non-English":
            return False, f"reason={res.reason}"
        return True, ""
    if res.status != "ok":
        return False, f"{res.status}:{res.reason}"
    acts = [a for a in res.actions if a["type"] != "chat"]
    if [a["type"] for a in acts] != [e[0] for e in exp]:
        return False, "types " + ",".join(a["type"] for a in acts)
    sgn = lambda v: (v > 0.05) - (v < -0.05)
    for a, e in zip(acts, exp):
        if e[0] == "move":
            if (sgn(a["vx"]), sgn(a["vy"]), sgn(a["wz"])) != (e[1], e[2], e[3]):
                return False, f"move signs {a['vx']},{a['vy']},{a['wz']}"
            if e[4] is not None and abs(a["duration"] - e[4]) > 0.3 * e[4]:
                return False, f"duration {a['duration']}"
        elif e[0] == "turn":
            same = abs(a["angle_deg"] - e[1]) <= 10 or                 (abs(e[1]) == 180 and abs(abs(a["angle_deg"]) - 180) <= 10)   # +-180 identical
            if not same:
                return False, f"angle {a['angle_deg']}"
        elif e[0] == "goto_object":
            if a["class"] != e[1] or (e[2] is not None and a["color"] != e[2]):
                return False, f"goto {a['color']} {a['class']}"
    return True, ""


def paid_price(model):
    """Price of the paid (non-':free') variant on OpenRouter, USD per 1M tokens."""
    try:
        data = json.load(urllib.request.urlopen("https://openrouter.ai/api/v1/models", timeout=30))["data"]
        base = model.replace(":free", "")
        for m in data:
            if m["id"] == base:
                return float(m["pricing"]["prompt"]) * 1e6, float(m["pricing"]["completion"]) * 1e6
    except Exception:
        pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=[
        "gemini:gemini-3.1-flash-lite", "gemini:gemini-3.5-flash-lite", "ollama:qwen2.5:3b"])
    ap.add_argument("--delay", type=float, default=4.5, help="seconds between calls (free-tier RPM)")
    ap.add_argument("--cases", nargs="*", type=int, help="only run these case indices")
    ap.add_argument("--merge", action="store_true", help="merge into the existing results CSV")
    args = ap.parse_args()
    rows = []
    cases = [CASES[i] for i in args.cases] if args.cases else CASES
    for spec in args.models:
        for cat, utt, exp, ctx in cases:
            p = CommandParser([make_provider(spec)])
            ctx_res = None
            for c in ctx:
                ctx_res = p.parse(c)
                time.sleep(0 if spec.startswith("ollama") else args.delay)
            res = p.parse(utt)
            if res.reason == "parser-error" and "429" in res.error:     # rate limited: retry once
                time.sleep(30)
                res = p.parse(utt)
            ok, why = check(res, exp)
            if ok and cat == "follow-up" and ctx_res is not None and ctx_res.status == "ok" \
                    and res.actions and res.actions[0]["type"] == "move":
                if abs(res.actions[0]["vx"]) >= abs(ctx_res.actions[0]["vx"]):
                    ok, why = False, "not slower"
            rows.append(dict(model=spec.split(":", 1)[1], category=cat, utterance=utt, correct=ok, note=why,
                             cmd=res.cmd_line(), latency_s=round(res.latency_s, 3),
                             tokens_in=res.tokens_in, tokens_out=res.tokens_out,
                             cost_usd=res.cost_usd, provider=res.provider, error=res.error[:120]))
            with open(ROOT / "results" / "eval_parser_partial.jsonl", "a", encoding="utf-8") as pf:
                pf.write(json.dumps(rows[-1]) + "\n")
            print(f"{'OK ' if ok else 'ERR'} {spec[:28]:28s} {res.latency_s:5.2f}s {utt!r:60.60s} -> {res.cmd_line()} {why}",
                  flush=True)
            time.sleep(0 if spec.startswith("ollama") else args.delay)

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    if args.merge and (out / "eval_parser.csv").exists():
        with open(out / "eval_parser.csv", encoding="utf-8") as f:
            old = list(csv.DictReader(f))
        for r in old:
            r["correct"] = r["correct"] == "True"
            for k in ("latency_s", "cost_usd"):
                r[k] = float(r[k])
            for k in ("tokens_in", "tokens_out"):
                r[k] = int(r[k])
        new = {(r["model"], r["utterance"]): r for r in rows}
        rows = [new.pop((r["model"], r["utterance"]), r) for r in old] + list(new.values())
    with open(out / "eval_parser.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    lines = ["| Model (service) | Accuracy (all) | Valid cmds | Paraphrases | Invalid rejected | "
             "Median / max latency (s) | Mean tokens in/out | Cost per call (USD, paid list price) |",
             "|---|---|---|---|---|---|---|---|"]
    for spec in args.models:
        model = spec.split(":", 1)[1]
        r = [x for x in rows if x["model"] == model]
        lat = sorted(x["latency_s"] for x in r if x["provider"] not in ("", "prefilter"))
        med = lat[len(lat) // 2] if lat else float("nan")
        llm = [x for x in r if x["provider"] not in ("", "prefilter")]
        tin = sum(x["tokens_in"] for x in llm) / max(1, len(llm))
        tout = sum(x["tokens_out"] for x in llm) / max(1, len(llm))
        from robodog.llm_parser import PRICES
        price = PRICES.get(model)
        if spec.startswith("ollama"):
            cost = "$0 (local)"
        elif model.endswith(":free"):
            pp = paid_price(model)
            cost = f"$0 (free); paid variant ${(tin * pp[0] + tout * pp[1]) / 1e6:.6f}" if pp else "$0 (free)"
        else:
            cost = f"${(tin * price[0] + tout * price[1]) / 1e6:.6f} (free tier: $0)" if price else "?"
        acc = lambda rs: f"{sum(x['correct'] for x in rs)}/{len(rs)}"
        service = {"gemini": "Google AI Studio", "openrouter": "OpenRouter",
                   "ollama": "Ollama, local CPU"}[spec.split(":")[0]]
        lines.append(f"| {model} ({service}) | {acc(r)} | "
                     f"{acc([x for x in r if x['category'] in ('single', 'multi', 'goto', 'follow-up')])} | "
                     f"{acc([x for x in r if x['category'] == 'paraphrase'])} | "
                     f"{acc([x for x in r if x['category'] in ('invalid', 'ambiguous')])} | "
                     f"{med:.2f} / {max(lat) if lat else float('nan'):.1f} | {tin:.0f}/{tout:.0f} | {cost} |")
    lines += ["", "Failures:"]
    for x in rows:
        if not x["correct"]:
            lines.append(f"- {x['model']}: \"{x['utterance']}\" -> `{x['cmd']}` ({x['note']}) {x['error']}")
    (out / "eval_parser.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
