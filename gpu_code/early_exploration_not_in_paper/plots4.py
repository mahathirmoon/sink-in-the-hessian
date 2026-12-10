# Figure for experiment 3: calibrated sequential GPTQ versus round-to-nearest, two models.
import json, sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = json.load(open(sys.argv[1])); out_dir = sys.argv[2]; os.makedirs(out_dir, exist_ok=True)
NAME = {"en": "English", "ru": "Russian", "hi": "Hindi", "bn": "Bangla", "sw": "Swahili", "zh": "Chinese", "es": "Spanish",
        "fr": "French", "de": "German", "ja": "Japanese", "ar": "Arabic", "ko": "Korean", "tr": "Turkish", "vi": "Vietnamese",
        "th": "Thai", "id": "Indonesian", "fa": "Persian", "ur": "Urdu", "ta": "Tamil", "te": "Telugu", "yo": "Yoruba"}
SURF, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.axisbelow": True, "savefig.facecolor": SURF, "savefig.dpi": 170})
tags = [t for t in ("0.6B", "1.7B", "Llama-1B") if t in S]
MNAME = {"0.6B": "Qwen3-0.6B-Base", "1.7B": "Qwen3-1.7B-Base", "Llama-1B": "Llama-3.2-1B"}
SER = [("gptq|seq:EN", "English-only calibration (160 sequences)", ORANGE), ("gptq|seq:BAL", "Balanced, 5 languages (5 x 32)", AQUA),
       ("gptq|seq:BAL21", "Balanced, 21 languages (21 x 8)", BLUE)]
ref = S[tags[-1]]["vs_rtn"]["gptq|seq:EN"]
order = sorted(ref, key=lambda l: ref[l]["diff"])
core = S[tags[0]]["core"]
ypos = np.arange(len(order))
fig, axes = plt.subplots(1, len(tags), figsize=(5.4 * len(tags), 7.4), sharey=True)
for ax, t in zip(np.atleast_1d(axes), tags):
    V = S[t]["vs_rtn"]
    for i, l in enumerate(order):
        vals = [V[k][l]["diff"] for k, _, _ in SER]
        ax.plot([min(vals), max(vals)], [i, i], color=GRID, lw=2, zorder=2, solid_capstyle="round")
    for k, lab, col in SER:
        ax.scatter([V[k][l]["diff"] for l in order], ypos, s=46, color=col, edgecolors=SURF, linewidths=1.2, label=lab, zorder=3)
    ax.axvline(0, color=INK2, lw=1, zorder=1)
    nw = sum(1 for l in order if V["gptq|seq:EN"][l]["ci"][0] > 0)
    ax.set_title("%s: English-only calibration is worse\nthan no calibration on %d of %d languages" % (MNAME[t], nw, len(order)),
                 fontsize=10, loc="left", color=INK2)
    ax.set_yticks(ypos)
    ax.set_yticklabels([NAME.get(l, l) + (" *" if l in core else "") for l in order], fontsize=9)
    ax.grid(axis="y", visible=False); ax.tick_params(length=0); ax.spines["left"].set_visible(False)
    ax.set_xlabel("Degradation relative to round-to-nearest (percentage points)")
    lo, hi = ax.get_xlim()
    ax.text(hi, -1.15, "worse than no calibration  \u2192", ha="right", va="center", fontsize=8.5, color=MUTED)
    ax.text(lo, -1.15, "\u2190  better", ha="left", va="center", fontsize=8.5, color=MUTED)
    ax.set_ylim(-1.7, len(order) - 0.4)
h, lab = np.atleast_1d(axes)[0].get_legend_handles_labels()
fig.legend(h, lab, loc="upper right", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.995, 0.955))
fig.suptitle("Sequential 4-bit GPTQ versus plain 4-bit rounding, per language", x=0.01, ha="left", fontsize=12, fontweight="bold")
fig.text(0.01, 0.005, "Zero line = round-to-nearest on the same grid. * = language in the 5-language calibration set. "
         "Sorted by the English-only result on the last model.", fontsize=8, color=MUTED)
fig.tight_layout(rect=[0, 0.025, 1, 0.925])
fig.savefig(os.path.join(out_dir, "fig11_gptq_vs_rounding_three_models.png")); plt.close(fig)
print("ok")
