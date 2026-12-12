#!/usr/bin/env python3
"""Smoke and performance tests for WePM 2B/4B on MLX.

Loads the model once, checks that generation, embedding and decision work on the
repository's sample data, then records speed and memory. Results are written to
results/mlx_tests/ (git-ignored).
Run from the repo root:
    .venv-mlx/bin/python demos/mlx-chat/run_tests.py [--model 2B|4B] [--quantize-bits 8]
"""

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "examples/gpu/demo_data"

parser = argparse.ArgumentParser()
parser.add_argument("--model", choices=["2B", "4B"], default="4B")
parser.add_argument("--quantize-bits", type=int, choices=[4, 8])
args = parser.parse_args()
MODEL = ROOT / f"checkpoints/WePocketModel1.0-{args.model}-MLX"
# Each model repo ships its own runtime: import the one that matches the weights.
sys.path.insert(0, str(MODEL / "runtime"))

import mlx.core as mx  # noqa: E402
from wepm_mlx.runtime import WePMRuntime  # noqa: E402

IMG2 = DATA / "images/img2.heic"  # weather scene
IMG3 = DATA / "images/img3.heic"  # mountain landscape
GIB = 2**30
results = {"smoke": {}, "performance": {}}
checks = []


def check(name, ok, detail=""):
    checks.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))


def text(t):
    return {"type": "text", "text": t}


def image(p):
    return {"type": "image", "path": p}


def peak_reset():
    mx.reset_peak_memory()


def peak():
    return round(mx.get_peak_memory() / GIB, 2)


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b))


label = f"{args.model}-" + (f"q{args.quantize_bits}" if args.quantize_bits else "bf16")
OUT = ROOT / "results/mlx_tests" / f"results-{label}.json"  # git-ignored
OUT.parent.mkdir(parents=True, exist_ok=True)
results["config"] = {"weights": label}

print(f"Loading {MODEL.name} ({label}) ...")
peak_reset()
t0 = time.monotonic()
rt = WePMRuntime(MODEL, dtype=mx.bfloat16, quantize_bits=args.quantize_bits)
# MLX loads weights lazily; force them into memory so load time and memory are real.
mx.eval(rt.model.parameters())
load_s = time.monotonic() - t0
results["performance"]["load"] = {
    "seconds": round(load_s, 2),
    "active_memory_gib": round(mx.get_active_memory() / GIB, 2),
    "peak_memory_gib": peak(),
}
print(f"  loaded in {load_s:.1f}s, {results['performance']['load']['active_memory_gib']} GiB resident")

# Warm-up: the first call compiles Metal kernels, so keep it out of the timings.
rt.generate([text("Hi")], 2)

# ---------------------------------------------------------------- tier 1
print("\nTier 1: smoke tests")

g = rt.generate([text("Describe WePM in one sentence.")], 64)
results["smoke"]["generate_text"] = {"text": g["text"], "finish": g["finish_reason"]}
print(f"  text -> {g['text']!r}")
check("text generation returns non-empty text", g["text"].strip())

g = rt.generate([image(IMG3), text("Describe this image in two sentences.")], 96)
results["smoke"]["generate_image"] = {"text": g["text"], "input": g["input"]}
print(f"  image -> {g['text']!r}")
check("image generation (HEIC input) returns non-empty text", g["text"].strip())

g = rt.generate(
    [
        text("First inspect this weather scene:"), image(IMG2),
        text("Then compare it with this mountain landscape:"), image(IMG3),
        text("Summarize the main visual differences between the two scenes."),
    ],
    128,
)
results["smoke"]["generate_interleaved"] = {"text": g["text"]}
print(f"  interleaved -> {g['text']!r}")
check("interleaved two-image generation returns non-empty text", g["text"].strip())

dims = list(rt.task.embedding_mrl_dims)
e_txt = rt.embed([text("A mountain landscape.")])
e_txt_w = rt.embed([text("A weather scene with clouds and sky.")])
e2 = rt.embed([image(IMG2)])
e3 = rt.embed([image(IMG3)])
full = str(max(dims))
norms = {d: math.sqrt(sum(x * x for x in e3["embeddings"][d])) for d in e3["embeddings"]}
check(f"embedding dims available {dims}", set(e3["embeddings"]) == {str(d) for d in dims})
check("embeddings are L2-normalised at every dim",
      all(abs(n - 1) < 1e-3 for n in norms.values()),
      ", ".join(f"{d}:{n:.4f}" for d, n in norms.items()))
sims = {
    "mountain_text~img3": cosine(e_txt["embeddings"][full], e3["embeddings"][full]),
    "mountain_text~img2": cosine(e_txt["embeddings"][full], e2["embeddings"][full]),
    "weather_text~img2": cosine(e_txt_w["embeddings"][full], e2["embeddings"][full]),
    "weather_text~img3": cosine(e_txt_w["embeddings"][full], e3["embeddings"][full]),
}
sims = {k: round(v, 4) for k, v in sims.items()}
results["smoke"]["embedding"] = {"dims": dims, "similarities": sims}
check("'mountain' text is closer to the mountain photo",
      sims["mountain_text~img3"] > sims["mountain_text~img2"], str(sims))
check("'weather' text is closer to the weather photo",
      sims["weather_text~img2"] > sims["weather_text~img3"])

request = json.loads((DATA / "decision/request.json").read_text())
d = rt.decide(request)
probs = d["answers"]["q"]["probabilities"]
results["smoke"]["decision"] = {"probabilities": {k: round(v, 4) for k, v in probs.items()}}
best = max(probs, key=probs.get)
check("decision picks 'replace' for wrong-item complaint", best == "replace",
      ", ".join(f"{k}={v:.3f}" for k, v in probs.items()))

# ---------------------------------------------------------------- tier 3
print("\nTier 3: performance")


def gen_speed(name, content, n=128, runs=3):
    """Prefill time = generate 1 token; decode rate from the extra tokens of a long run."""
    peak_reset()
    prefill, rates = [], []
    for _ in range(runs):
        prefill.append(rt.generate(content, 1)["seconds"])
        g = rt.generate(content, n)
        extra = len(g["token_ids"]) - 1
        if extra > 0:
            rates.append(extra / (g["seconds"] - prefill[-1]))
    r = {
        "input_tokens": g["input"]["input_tokens"],
        "time_to_first_token_s": round(statistics.median(prefill), 3),
        "decode_tokens_per_s": round(statistics.median(rates), 1) if rates else None,
        "tokens_generated": len(g["token_ids"]),
        "peak_memory_gib": peak(),
    }
    results["performance"][name] = r
    print(f"  {name}: {r}")


gen_speed("generate_text", [text("Write a short paragraph about the history of Auckland.")])
gen_speed("generate_image", [image(IMG3), text("Describe this image in detail.")])
gen_speed("generate_two_images", [image(IMG2), image(IMG3), text("Compare these two images in detail.")])


def embed_speed(name, content, runs=5):
    peak_reset()
    secs = [rt.embed(content)["seconds"] for _ in range(runs)]
    r = {"median_s": round(statistics.median(secs), 3), "per_minute": round(60 / statistics.median(secs)),
         "peak_memory_gib": peak()}
    results["performance"][name] = r
    print(f"  {name}: {r}")


embed_speed("embed_text", [text("Find similar landscape photos.")])
embed_speed("embed_image", [image(IMG3)])

peak_reset()
secs = [rt.decide(request)["seconds"] for _ in range(5)]
results["performance"]["decision"] = {"median_s": round(statistics.median(secs), 3), "peak_memory_gib": peak()}
print(f"  decision: {results['performance']['decision']}")

rt.close()
results["checks"] = checks
OUT.write_text(json.dumps(results, indent=2, ensure_ascii=False))
passed = sum(c["pass"] for c in checks)
print(f"\n{passed}/{len(checks)} checks passed. Full results: {OUT}")
sys.exit(0 if passed == len(checks) else 1)
