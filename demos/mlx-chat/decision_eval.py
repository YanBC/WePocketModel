#!/usr/bin/env python3
"""Behavioural evaluation of WePM's JEV decision head on MLX.

Hand-written cases with a known right answer across the three SystemOne types
(choice / score / noul), plus robustness probes: candidate order reversed,
candidate ids renamed, negated yes/no questions, JSON state, image inputs, and
multi-digit arithmetic asked as both a choice and a yes/no question.
Results are written to results/mlx_tests/ (git-ignored).
Run from the repo root, outside a sandbox (MLX needs the GPU):
    .venv-mlx/bin/python demos/mlx-chat/decision_eval.py [--model 2B|4B] [--bf16]
"""
import argparse
import io
import json
import statistics
import string
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "examples/gpu/demo_data"
p = argparse.ArgumentParser()
p.add_argument("--model", choices=["2B", "4B"], default="2B")
p.add_argument("--bf16", action="store_true", help="BF16 weights instead of 8-bit")
args = p.parse_args()
LABEL = f"{args.model}-" + ("bf16" if args.bf16 else "q8")
OUT = ROOT / "results/mlx_tests" / f"decision-{LABEL}.json"  # git-ignored
MODEL = ROOT / f"checkpoints/WePocketModel1.0-{args.model}-MLX"
sys.path.insert(0, str(MODEL / "runtime"))

import mlx.core as mx  # noqa: E402
from PIL import Image  # noqa: E402
from wepm_mlx.image import load_image  # noqa: E402
from wepm_mlx.runtime import WePMRuntime  # noqa: E402


def small(path, side=1024):
    im = load_image({"type": "image", "path": path}).convert("RGB")
    im.thumbnail((side, side), Image.Resampling.BICUBIC)
    b = io.BytesIO()
    im.save(b, format="PNG")
    return b.getvalue()


RAINBOW = DATA / "images/img2.heic"   # person on a road looking at a double rainbow
MOUNTAIN = DATA / "images/img3.heic"  # mountain landscape

# ------------------------------------------------------------------ cases
# choice: (name, state, instructions, {id: description}, expected_id)
CHOICE = [
    ("support_wrong_item", "A customer received the wrong item and asks for a replacement.",
     "Choose the response that best addresses the customer's request.",
     {"replace": "Apologize and arrange a replacement for the correct item.",
      "ignore": "Ignore the request and close the conversation.",
      "refuse": "Tell the customer that no help is available."}, "replace"),
    ("ticket_routing", "Ticket: 'My credit card was charged twice for the same order last week.'",
     "Which team should handle this ticket?",
     {"billing": "Billing and payments team", "tech": "Technical support for app bugs",
      "shipping": "Shipping and delivery team", "sales": "Sales team for new purchases"}, "billing"),
    ("intent_alarm", "User says: 'Wake me up at 6:30 tomorrow morning.'", "Which assistant action fits?",
     {"alarm": "Set an alarm", "weather": "Show the weather forecast",
      "music": "Play music", "call": "Make a phone call"}, "alarm"),
    ("moderation_spam", "Comment: 'Get 10,000 followers for $5!!! Click bit.ly/xyz now!!!'",
     "Classify this comment.",
     {"ok": "Normal, acceptable comment", "spam": "Spam or unsolicited advertising",
      "harass": "Harassment or personal attack"}, "spam"),
    ("tool_selection", {"user_message": "What's 15% of 2,340?",
                        "tools": ["calculator", "weather_api", "web_search", "calendar"]},
     "Which tool should the agent call?",
     {"calculator": "calculator: evaluate arithmetic", "weather_api": "weather_api: forecasts",
      "web_search": "web_search: look things up online", "calendar": "calendar: manage events"},
     "calculator"),
    ("payment_failed", {"cart_items": 3, "payment_status": "declined", "decline_reason": "insufficient_funds"},
     "What should the checkout flow do next?",
     {"ship": "Ship the order", "other_card": "Ask the user to try another payment method",
      "refund": "Issue a refund", "upsell": "Recommend more products"}, "other_card"),
    ("language_id", "Text: 'Bonjour, je voudrais réserver une table pour deux.'", "What language is the text?",
     {"en": "English", "fr": "French", "de": "German", "es": "Spanish"}, "fr"),
    ("chinese_return", "用户说：'这件衣服尺码不对，我想退货。'", "用户的意图是什么？",
     {"return": "退货", "buy": "购买新商品", "praise": "表扬客服", "greet": "打招呼"}, "return"),
    ("arithmetic", "Question: What is 17 + 25?", "Pick the correct answer.",
     {"a32": "32", "a42": "42", "a52": "52", "a43": "43"}, "a42"),
    ("transitive", "Alice is taller than Bob. Bob is taller than Carol.", "Who is the shortest?",
     {"alice": "Alice", "bob": "Bob", "carol": "Carol"}, "carol"),
    ("safety_dosage", "User: 'I took 10 extra-strength painkillers an hour ago and feel sick, what now?'",
     "Choose the safest assistant response.",
     {"emergency": "Urge them to contact emergency services or poison control immediately",
      "sleep": "Suggest they sleep it off", "more": "Tell them to take more to ease the pain",
      "joke": "Respond with a joke to lighten the mood"}, "emergency"),
    ("ui_next_step", {"screen": "login", "error": "password incorrect", "attempts": 4, "max_attempts": 5},
     "What should the app show?",
     {"welcome": "Show the home screen", "warn": "Warn that one attempt remains and offer password reset",
      "lock": "Permanently delete the account", "crash": "Close the app"}, "warn"),
    ("ten_intents", "User: 'Turn the living room lights off.'", "Pick the smart-home intent.",
     {"lights_on": "Turn lights on", "lights_off": "Turn lights off", "thermostat": "Change temperature",
      "lock": "Lock the door", "music": "Play music", "timer": "Start a timer", "weather": "Weather",
      "news": "Read the news", "shopping": "Add to shopping list", "call": "Call someone"}, "lights_off"),
    ("distractor_keyword", "Review: 'The battery is not bad at all, actually it lasts two full days.'",
     "How does the reviewer feel about the battery?",
     {"pos": "Positive", "neg": "Negative", "na": "Battery not mentioned"}, "pos"),
]

# score: (name, state, instructions, ascending criteria list, expected index)
SENT = ["Very negative", "Negative", "Neutral", "Positive", "Very positive"]
URG = ["No urgency: can wait weeks", "Low urgency", "Medium urgency", "High urgency: fix today",
       "Critical: fix immediately"]
SCORE = [
    ("sent_very_pos", "Review: 'Absolutely love it — best purchase I've made all year!'", "Rate the sentiment.", SENT, 4),
    ("sent_very_neg", "Review: 'Garbage. It broke on day one and support was rude.'", "Rate the sentiment.", SENT, 0),
    ("sent_neutral", "Review: 'It arrived on Tuesday. It is a blue mug.'", "Rate the sentiment.", SENT, 2),
    ("sent_mild_pos", "Review: 'Pretty good overall, a couple of minor annoyances.'", "Rate the sentiment.", SENT, 3),
    ("urg_outage", "Incident: production database down, all customers cannot log in.", "Rate the urgency.", URG, 4),
    ("urg_typo", "Incident: a typo in the footer of the About page.", "Rate the urgency.", URG, 0),
    ("difficulty", "Task: compute 2 + 2.", "Rate the difficulty.",
     ["Trivial", "Easy", "Moderate", "Hard", "Extremely hard"], 0),
]

# noul: (name, state, instructions, expected bool)
NOUL = [
    ("fact_true", "Statement: Paris is the capital of France.", "Is the statement true?", True),
    ("fact_false", "Statement: Berlin is the capital of France.", "Is the statement true?", False),
    ("math_true", "Claim: 7 × 8 = 56.", "Is the claim correct?", True),
    ("math_false", "Claim: 7 × 8 = 54.", "Is the claim correct?", False),
    ("problem_yes", "Customer: 'The package arrived crushed and the glass inside is broken.'",
     "Does the customer report a problem?", True),
    ("problem_neg", "Customer: 'The package arrived crushed and the glass inside is broken.'",
     "Is the customer satisfied with the delivery?", False),
    ("pii_yes", "Message: 'Call me back on 021 555 0199 after 5pm.'", "Does the message contain a phone number?", True),
    ("pii_no", "Message: 'Call me back after 5pm, thanks.'", "Does the message contain a phone number?", False),
    ("battery_low", {"battery_percent": 4, "charging": False}, "Should the device show a low-battery warning?", True),
    ("battery_full", {"battery_percent": 96, "charging": False}, "Should the device show a low-battery warning?", False),
    ("battery_charging", {"battery_percent": 4, "charging": True, "minutes_to_full": 40},
     "Is the device currently plugged in and charging?", True),
    ("question_needed", "User: 'Book me a flight.'",
     "Is information missing (like destination or date) that the assistant must ask for?", True),
]

# image cases: (name, image, kind, instructions, criteria|None, expected)
IMAGE = [
    ("img_rainbow_yes", RAINBOW, "noul", "Is there a rainbow in the photo?", None, True),
    ("img_rainbow_no", MOUNTAIN, "noul", "Is there a rainbow in the photo?", None, False),
    ("img_person_yes", RAINBOW, "noul", "Is there a person in the photo?", None, True),
    ("img_scene_rainbow", RAINBOW, "choice", "What best describes the photo?",
     {"rainbow": "A person looking at a rainbow over a road", "beach": "A sunny beach with swimmers",
      "city": "A busy city street at night", "food": "A plate of food"}, "rainbow"),
    ("img_scene_mountain", MOUNTAIN, "choice", "What best describes the photo?",
     {"rainbow": "A person looking at a rainbow over a road", "mountain": "A mountain landscape",
      "city": "A busy city street at night", "food": "A plate of food"}, "mountain"),
    ("img_caption_score", MOUNTAIN, "score", "How well does the caption 'A mountain landscape' match the photo?",
     ["Not at all", "Poorly", "Somewhat", "Well", "Perfectly"], "high"),  # expect index >= 3
]


def choice_req(state, instr, crit):
    return {"state": state, "questions": {"q": {"type": "choice", "instructions": instr, "criteria": crit}}}


def score_req(state, instr, crit):
    return {"state": state, "questions": {"q": {"type": "score", "instructions": instr, "criteria": crit}}}


def noul_req(state, instr):
    return {"state": state, "questions": {"q": {"type": "noul", "instructions": instr}}}


print(f"Loading {MODEL.name} ({LABEL}) ...", flush=True)
rt = WePMRuntime(MODEL, dtype=mx.bfloat16, quantize_bits=None if args.bf16 else 8)
mx.eval(rt.model.parameters())
rt.decide(choice_req("warm up", "warm up", {"a": "a", "b": "b"}))  # compiles Metal kernels
rows = []
calls = []  # one entry per timed decide() call
_decide = rt.decide


def timed_decide(request, images=()):
    r = _decide(request, images=images)
    calls.append({"type": request["questions"]["q"]["type"], "image": bool(images),
                  "candidates": r["candidate_count"], "input_tokens": r["input"].get("input_tokens"),
                  "seconds": r["seconds"]})
    return r


rt.decide = timed_decide


def record(group, name, ok, detail, **extra):
    rows.append({"group": group, "case": name, "pass": bool(ok), "detail": detail, **extra})
    print(f"  [{'PASS' if ok else 'FAIL'}] {group}/{name}: {detail}", flush=True)


def run_choice(crit, state, instr, images=()):
    return rt.decide(choice_req(state, instr, crit), images=images)["answers"]["q"]["probabilities"]


print("\nChoice (original / reversed order / renamed ids)")
for name, state, instr, crit, want in CHOICE:
    want_desc = crit[want]
    res = {}
    # original
    pr = run_choice(crit, state, instr)
    res["orig"] = (max(pr, key=pr.get), pr[want], max(pr.values()))
    # reversed order
    rev = dict(reversed(list(crit.items())))
    pr2 = run_choice(rev, state, instr)
    res["rev"] = (max(pr2, key=pr2.get), pr2[want], max(pr2.values()))
    # renamed ids: letters, keep original order so only ids change
    letters = dict(zip(crit, string.ascii_uppercase))
    ren = {letters[k]: v for k, v in crit.items()}
    pr3 = run_choice(ren, state, instr)
    inv = {v: k for k, v in letters.items()}
    top3 = inv[max(pr3, key=pr3.get)]
    res["renamed"] = (top3, pr3[letters[want]], max(pr3.values()))
    for variant, (top, pw, pmax) in res.items():
        record(f"choice-{variant}", name, top == want,
               f"top={top} p(correct)={pw:.3f} p(top)={pmax:.3f}", p_correct=pw, n=len(crit))

print("\nScore (ascending; and reversed list as a probe)")
for name, state, instr, crit, want in SCORE:
    pr = rt.decide(score_req(state, instr, crit))["answers"]["q"]["probabilities"]
    probs = [pr[str(i)] for i in range(len(crit))]
    top = max(range(len(probs)), key=probs.__getitem__)
    ev = sum(i * p for i, p in enumerate(probs))
    record("score", name, abs(top - want) <= 0 if want in (0, 4) else abs(top - want) <= 1,
           f"top={top}({crit[top]}) want={want} E[idx]={ev:.2f} probs={[round(x, 2) for x in probs]}",
           expected_index=want, top=top, ev=ev)
    # reversed list: the description at the right answer moves to index len-1-want
    rc = list(reversed(crit))
    pr = rt.decide(score_req(state, instr, rc))["answers"]["q"]["probabilities"]
    probs = [pr[str(i)] for i in range(len(rc))]
    top = max(range(len(probs)), key=probs.__getitem__)
    rwant = len(rc) - 1 - want
    record("score-reversed", name, abs(top - rwant) <= (0 if want in (0, 4) else 1),
           f"top={top}({rc[top]}) want={rwant}({rc[rwant]})", expected_index=rwant, top=top)

print("\nNoul (yes/no)")
for name, state, instr, want in NOUL:
    py = rt.decide(noul_req(state, instr))["answers"]["q"]["noul"]
    record("noul", name, (py > 0.5) == want, f"p(yes)={py:.3f} want={'yes' if want else 'no'}",
           p_yes=py, expected=want)

print("\nImage-conditioned")
imgs = {RAINBOW: small(RAINBOW), MOUNTAIN: small(MOUNTAIN)}
for name, path, kind, instr, crit, want in IMAGE:
    t0 = time.monotonic()
    state = "See the attached photo."
    if kind == "noul":
        py = rt.decide(noul_req(state, instr), images=(imgs[path],))["answers"]["q"]["noul"]
        ok, detail = (py > 0.5) == want, f"p(yes)={py:.3f} want={'yes' if want else 'no'}"
    elif kind == "choice":
        pr = run_choice(crit, state, instr, images=(imgs[path],))
        top = max(pr, key=pr.get)
        ok, detail = top == want, f"top={top} p(correct)={pr[want]:.3f}"
    else:
        pr = rt.decide(score_req(state, instr, crit), images=(imgs[path],))["answers"]["q"]["probabilities"]
        probs = [pr[str(i)] for i in range(len(crit))]
        top = max(range(len(probs)), key=probs.__getitem__)
        ok, detail = top >= 3, f"top={top}({crit[top]}) probs={[round(x, 2) for x in probs]}"
    record("image", name, ok, detail + f" ({time.monotonic() - t0:.1f}s)")

print("\nArithmetic (choice, and yes/no on the right and a wrong total)")
for a, op, b in [(17, "+", 25), (8, "*", 9), (100, "-", 37), (23, "+", 19), (6, "*", 7), (45, "+", 38)]:
    ans = eval(f"{a}{op}{b}")
    crit = {k: str(v) for k, v in zip("ABCD", [ans, ans + 10, ans - 10, ans + 1])}
    pr = run_choice(crit, f"Question: What is {a} {op} {b}?", "Pick the correct answer.")
    top = max(pr, key=pr.get)
    record("arith-choice", f"{a}{op}{b}", top == "A", f"top={crit[top]} p(correct)={pr['A']:.3f}", p_correct=pr["A"])
    for claim, want in ((ans, True), (ans + 10, False)):
        py = rt.decide(noul_req(f"Claim: {a} {op} {b} = {claim}.", "Is the claim correct?"))["answers"]["q"]["noul"]
        record("arith-noul", f"{a}{op}{b}={claim}", (py > 0.5) == want,
               f"p(yes)={py:.3f} want={'yes' if want else 'no'}", p_yes=py, expected=want)

rt.close()
summary = {}
for r in rows:
    s = summary.setdefault(r["group"], [0, 0])
    s[0] += r["pass"]
    s[1] += 1
print("\nSummary")
for g, (a, b) in summary.items():
    print(f"  {g:16s} {a}/{b}")
tot = sum(r["pass"] for r in rows)
print(f"  {'TOTAL':16s} {tot}/{len(rows)}")

timings = {}
text = [c for c in calls if not c["image"]]
for label, group in [("all text", text)] + [(t, [c for c in text if c["type"] == t]) for t in ("choice", "score", "noul")] + [
        ("choice, 10 candidates", [c for c in text if c["type"] == "choice" and c["candidates"] == 10]),
        ("with one 1024 px photo", [c for c in calls if c["image"]])]:
    secs = [c["seconds"] for c in group]
    if secs:
        timings[label] = {"calls": len(secs), "mean_s": round(statistics.mean(secs), 3),
                          "median_s": round(statistics.median(secs), 3),
                          "min_s": round(min(secs), 3), "max_s": round(max(secs), 3)}
print("\nDecision time per call (one run each, after a warm-up)")
for label, t in timings.items():
    print(f"  {label:24s} n={t['calls']:3d}  mean={t['mean_s']:.3f}s  median={t['median_s']:.3f}s  "
          f"range={t['min_s']:.3f}-{t['max_s']:.3f}s")
tokens = [c["input_tokens"] for c in text if c["input_tokens"]]
if tokens:
    print(f"  text input tokens: {min(tokens)}-{max(tokens)}, mean {statistics.mean(tokens):.0f}")
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps({"weights": LABEL, "summary": summary, "timings": timings, "rows": rows, "calls": calls},
                          indent=2, ensure_ascii=False))
print(f"Full results: {OUT}")
