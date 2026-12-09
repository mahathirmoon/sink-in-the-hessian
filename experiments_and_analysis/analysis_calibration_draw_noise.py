# Is each start-token effect of Table 1b (paper) larger than calibration-draw noise? (9 Dec 2026, existing data only)
# Effect = D(keep) - D(omit), English or 21-language calibration, damping .01 or .1, draw d0 (master_results.csv).
# Noise: SD of mean D over the calibration draws d0..d4 that exist (EN omit d=.01; 21-language keep d=.1), per model.
# A difference of two independent draws has SD sqrt(2)*SD; we report |effect| / (sqrt(2)*SD) using the SD of the
# same calibration language (the other damping borrows it: draws exist at one damping per language).
# Run: python -I analysis_calibration_draw_noise.py
import csv, os, statistics as st
from math import sqrt

HERE = os.path.dirname(os.path.abspath(__file__))
rows = list(csv.DictReader(open(os.path.join(HERE, "master_results.csv"), encoding="utf-8")))
MODELS = ["Llama-3.2-1B", "Gemma-2-2B", "Llama-3.2-3B", "Mistral-7B", "Llama-3.1-8B", "Qwen3-0.6B", "Qwen3-1.7B", "Qwen3-4B"]


def D(model, calib, damp, fmt, draw="d0"):
    v = {float(r["mean_D"]) for r in rows if r["method"] == "gptq" and r["model"] == model and r["calib"] == calib
         and r["damp"] == damp and r["format"] == fmt and r["draw"] == draw}
    assert len(v) == 1, (model, calib, damp, fmt, draw, v)
    return v.pop()


def sd(model, calib, damp, fmt):
    v = {}
    for r in rows:
        if (r["method"] == "gptq" and r["model"] == model and r["calib"] == calib and r["damp"] == damp
                and r["format"] == fmt and r["draw"]):
            v[r["draw"]] = float(r["mean_D"])
    return st.stdev(v.values()), len(v)


out = ["%-14s %-11s %8s %8s %7s %6s" % ("model", "cell", "effect", "SD", "draws", "ratio")]
summary = {}
for m in MODELS:
    noise = {"EN": sd(m, "EN", "0.01", "mid"), "BAL21": sd(m, "BAL21", "0.1", "bos")}
    for calib in ("EN", "BAL21"):
        for damp in ("0.01", "0.1"):
            e = D(m, calib, damp, "bos") - D(m, calib, damp, "mid")
            s, n = noise[calib]
            ratio = abs(e) / (sqrt(2) * s)
            summary.setdefault(m, []).append(ratio)
            out.append("%-14s %-11s %+8.2f %8.3f %7d %6.1f" % (m, calib + " " + damp, e, s, n, ratio))
out.append("")
for m, r in summary.items():
    out.append("%-14s min ratio %.1f  max ratio %.1f" % (m, min(r), max(r)))
open(os.path.join(HERE, "analysis_calibration_draw_noise.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")
print("\n".join(out))
