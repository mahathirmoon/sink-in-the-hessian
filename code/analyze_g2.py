# G2 analysis: (1) sink dominance across families, (2) 21-language geometry vs measured harm. Writes a figure and a text summary.
import json, sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

gdir, sdir, out = sys.argv[1], sys.argv[2], sys.argv[3]
SURF, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
FAM = {"Llama": "#eb6834", "TinyLlama": "#f2a074", "SmolLM2": "#b8461a", "Mistral": "#8a5cd1", "gemma": "#d64545",
       "Phi-3": "#e0a100", "OLMo": "#6b6b6b", "Qwen2.5": "#7fb3ec", "Qwen3": "#2a78d6"}
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.axisbelow": True, "savefig.facecolor": SURF, "savefig.dpi": 170})


def fam(name):
    for k in ["TinyLlama", "SmolLM2", "Mistral", "gemma", "Phi-3", "OLMo", "Qwen2.5", "Qwen3", "Llama"]:
        if k.lower() in name.lower():
            return k
    return "other"


lines = []
X = json.load(open(os.path.join(gdir, "xmodel_sinks.json")))
lines.append("== Sink dominance across models (sink layer = most extreme first token among the first 8 layers)")
lines.append("%-34s %5s %9s %9s %8s %8s %10s %10s %8s" % ("model", "layer", "ratio mid", "ratio BOS", "top mid", "top BOS",
                                                       "dep mid", "dep BOS", "cos"))
for r in X:
    L = str(r["sink_layer"])
    lines.append("%-34s %5s %8.0fx %8.0fx %8.3f %8.3f %10.2f %10.3f %8.3f" % (
        r["model"].split("/")[-1], L, r["ratio_mid"][L], r["ratio_bos"][L], r["top_share_mid"], r["top_share_bos"],
        r["deperr_mid"], r["deperr_bos"], r["cos_bos_contentsink"]))
share = np.array([r["top_share_mid"] for r in X])
sens = np.array([r["deperr_mid"] / max(r["deperr_bos"], 1e-6) for r in X])
lines.append("Spearman(top share, mismatch sensitivity = dep mid / dep BOS) = %.2f over %d models" % (spearmanr(share, sens)[0], len(X)))
lines.append("Spearman(first-token ratio, sensitivity) = %.2f" % spearmanr([r["ratio_mid"][str(r["sink_layer"])] for r in X], sens)[0])

fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))
ax = axes[0]
seen = set()
for r, s_, v in zip(X, share, sens):
    f = fam(r["model"])
    ax.scatter(s_, v, s=70, color=FAM.get(f, "#999"), edgecolors=SURF, linewidths=1.2, zorder=3, label=f if f not in seen else None)
    seen.add(f)
    ax.annotate(r["model"].split("/")[-1].replace("-Base", "").replace("Meta-", ""), (s_, v), fontsize=7, color=INK2,
                xytext=(4, 3), textcoords="offset points")
ax.set_xscale("logit")
ax.set_yscale("log")
ax.axhline(1, color=MUTED, lw=1, ls=(0, (4, 3)))
ax.set_xlabel("Share of the calibration matrix in its top direction (sink layer, mid-text windows)")
ax.set_ylabel("Mismatch cost: deployment error, mid-text / start-token calibration")
ax.set_title("(a) The more the sink dominates, the more a start-token mismatch costs", loc="left", fontsize=10, color=INK2)
ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
ax.tick_params(length=0)

# ---- 21 languages
lines.append("\n== 21-language geometry vs measured harm (GPTQ English, damping 0.01, minus RTN)")
S6 = json.load(open(os.path.join(sdir, "e3_damping", "summary6.json")))
S8 = json.load(open(os.path.join(sdir, "e4b_scale", "summary8.json")))
harm = {"Llama-1B": S6["Llama-1B"], "Qwen-0.6B": S6["Qwen-0.6B"], "Qwen-1.7B": S6["Qwen-1.7B"], "Llama-3B": S8["Llama-3B"]}
ax = axes[1]
COL = {"Llama-1B": "#eb6834", "Llama-3B": "#b8461a", "Qwen-0.6B": "#7fb3ec", "Qwen-1.7B": "#2a78d6"}
for t in ["Llama-1B", "Llama-3B", "Qwen-0.6B", "Qwen-1.7B"]:
    p = os.path.join(gdir, "geom2_%s.json" % t)
    if not os.path.exists(p):
        continue
    g = json.load(open(p))
    langs = [l for l in g["languages"] if l != "en"]
    h = np.array([harm[t]["variants"]["gptq|EN|0.01"]["diff"][l] for l in langs])
    ov = np.array([1 - np.mean([v["overlap_en"] for v in g["languages"][l].values()]) for l in langs])
    kb = np.array([np.mean([np.log(v["kbar_mid"]) for v in g["languages"][l].values()]) for l in langs])
    er = np.array([np.mean([np.log(v["err_mid"]) for v in g["languages"][l].values()]) for l in langs])
    def rho(a):
        return spearmanr(a, h)[0]
    lines.append("%-10s Spearman with harm over %d languages: 1-overlap %.2f | log kbar %.2f | log layer error GPTQ/RTN %.2f" % (
        t, len(langs), rho(ov), rho(kb), rho(er)))
    ax.scatter(ov, h, s=40, color=COL[t], edgecolors=SURF, linewidths=1, zorder=3, label="%s (Spearman %.2f)" % (t, rho(ov)))
ax.axhline(0, color=INK2, lw=1)
ax.set_xlabel("Distance from English: 1 - top-32 subspace overlap (layer/site average)")
ax.set_ylabel("GPTQ minus RTN degradation (pp)")
ax.set_title("(b) 20 non-English languages: harm vs distance from English", loc="left", fontsize=10, color=INK2)
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.tick_params(length=0)
fig.tight_layout()
fig.savefig(out)
open(os.path.splitext(out)[0] + "_summary.txt", "w").write("\n".join(lines))
print("\n".join(lines))
