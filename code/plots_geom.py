# Fig 5: geometry of the calibration statistics (attention sink and language).
import json, sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

gdir, sdir, out = sys.argv[1], sys.argv[2], sys.argv[3]
SURF, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#8a5cd1"
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.axisbelow": True, "savefig.facecolor": SURF, "savefig.dpi": 170})
TAGS = ["Llama-1B", "Llama-3B", "Qwen-0.6B", "Qwen-1.7B"]
NAME = {"Llama-1B": "Llama-3.2-1B", "Llama-3B": "Llama-3.2-3B", "Qwen-0.6B": "Qwen3-0.6B", "Qwen-1.7B": "Qwen3-1.7B"}
G = {t: json.load(open(os.path.join(gdir, "geometry_%s.json" % t))) for t in TAGS}


def row(t, li, site):
    return [r for r in G[t]["rows"] if r["layer"] == li and r["site"] == site][0]


fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
x = np.arange(len(TAGS))
w = 0.36
# (a) how much of the down_proj calibration matrix is one direction (layer 1 = where massive activations are written)
ax = axes[0]
a1 = [row(t, 1, "down")["top_eig_frac_noBOS"] for t in TAGS]
mag = [row(t, 1, "down")["norm_content_first"] for t in TAGS]
bars = ax.bar(x, a1, 0.55, color=[ORANGE if "Llama" in t else BLUE for t in TAGS], zorder=3)
for i, (v, m) in enumerate(zip(a1, mag)):
    ax.text(i, v + 0.02, "%.1f%%\nsink = %.0fx" % (100 * v, m), ha="center", va="bottom", fontsize=8.5, color=INK2)
ax.set_xticks(x)
ax.set_xticklabels([NAME[t] for t in TAGS], fontsize=8.5)
ax.set_ylim(0, 1.25)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_ylabel("Share of the calibration matrix in its top direction")
ax.set_title("(a) Layer-1 down_proj: one token dominates the Hessian\n(sink = first-token norm / typical token norm)", loc="left", fontsize=9.5, color=INK2)
ax.grid(axis="x", visible=False)
ax.tick_params(length=0)
# (b) error along the deployment sink (start token) direction, GPTQ / RTN, mid-text vs start-token calibration
ax = axes[1]
nb = [row(t, 1, "down")["sinkerr_gptqNoBOS_over_rtn"] for t in TAGS]
bb = [max(row(t, 1, "down")["sinkerr_gptqBOS_over_rtn"], 1e-3) for t in TAGS]
ax.bar(x - w / 2, nb, w, color=ORANGE, label="calibration windows start mid-text", zorder=3)
ax.bar(x + w / 2, bb, w, color=AQUA, label="calibration windows start with the start token", zorder=3)
ax.axhline(1, color=INK2, lw=1, ls=(0, (4, 3)))
ax.text(len(TAGS) - 0.5, 1.15, "RTN", fontsize=8.5, color=MUTED, ha="right")
ax.set_yscale("log")
ax.set_ylim(5e-4, 20)
ax.set_xticks(x)
ax.set_xticklabels([NAME[t] for t in TAGS], fontsize=8.5)
ax.set_ylabel("Error along the start-token direction, GPTQ / RTN")
ax.set_title("(b) Mid-text calibration leaves the deployment sink unprotected\n(layer-1 down_proj; deployment = passages with the start token)", loc="left", fontsize=9.5, color=INK2)
ax.legend(frameon=False, fontsize=8.5, loc="upper left")
ax.grid(axis="x", visible=False)
ax.tick_params(length=0)
# (c) language geometry vs measured harm
ax = axes[2]
S6 = json.load(open(os.path.join(sdir, "e3_damping", "summary6.json")))
S8 = json.load(open(os.path.join(sdir, "e4b_scale", "summary8.json")))
harm = {"Llama-1B": S6["Llama-1B"], "Qwen-0.6B": S6["Qwen-0.6B"], "Qwen-1.7B": S6["Qwen-1.7B"], "Llama-3B": S8["Llama-3B"]}
L = ["ru", "hi", "bn", "zh", "es", "ta", "sw"]
col = {"Llama-1B": ORANGE, "Llama-3B": "#b8461a", "Qwen-0.6B": "#7fb3ec", "Qwen-1.7B": BLUE}
for t in TAGS:
    ov = [1 - np.mean([r["overlap_en_" + l] for r in G[t]["rows"]]) for l in L]
    h = [harm[t]["variants"]["gptq|EN|0.01"]["diff"][l] for l in L]
    rho = spearmanr(ov, h)[0]
    ax.scatter(ov, h, s=46, color=col[t], edgecolors=SURF, linewidths=1.1, zorder=3, label="%s (Spearman %.2f)" % (NAME[t], rho))
ax.axhline(0, color=INK2, lw=1)
ax.set_xlabel("Distance from English: 1 - subspace overlap (top-32 directions)")
ax.set_ylabel("GPTQ minus RTN degradation (pp)")
ax.set_title("(c) Qwen: harm follows language geometry\nLlama-1B: it does not (the sink dominates)", loc="left", fontsize=9.5, color=INK2)
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.tick_params(length=0)
fig.suptitle("Geometry of the calibration statistics", x=0.01, ha="left", fontsize=12, fontweight="bold")
fig.text(0.01, 0.005, "English Wikipedia calibration (64 x 512), damping 0.01, single-layer GPTQ. Panel (c): 7 languages, layer- and site-averaged overlap; "
         "harm from sequential GPTQ runs (E3, E4b).", fontsize=8, color=MUTED)
fig.tight_layout(rect=[0, 0.03, 1, 0.94])
fig.savefig(out)
print("ok")
