# E2 figures: (1) layer-level prediction versus measurement, (2) damping sweep.
import json, sys, os, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
out = sys.argv[1]; S = json.load(open(sys.argv[2])); R = {json.load(open(p))["model"]["tag"]: json.load(open(p)) for p in sys.argv[3:]}
os.makedirs(out, exist_ok=True)
SURF, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.axisbelow": True, "savefig.facecolor": SURF, "savefig.dpi": 170})
NAME = {"Qwen-0.6B": "Qwen3-0.6B-Base", "Llama-1B": "Llama-3.2-1B"}
tags = [t for t in ("Qwen-0.6B", "Llama-1B") if t in R]

# ---- figure 12: layer-level prediction versus measurement, English calibration, standard damping
fig, axes = plt.subplots(1, len(tags), figsize=(5.6 * len(tags), 5.0))
for ax, t in zip(np.atleast_1d(axes), tags):
    r = R[t]; J = len(r["jobs"]); j = 0
    ec = {(e["layer"], e["site"], e["job"]): e for e in r["ecal"]}
    P, M, C = [], [], []
    for x in r["rows"]:
        e = ec[(x["layer"], x["site"], j)]
        P.append(e["e_gptq"] / e["e_rtn"] * x["kbar"][j]); M.append(x["eB"][j] / x["eB"][J])
        C.append(BLUE if x["lang"] == "en" else (ORANGE if x["lang"] in ("bn", "hi", "ta", "te") else "#b9b8b1"))
    P, M = np.array(P), np.array(M)
    order = np.argsort([0 if c == "#b9b8b1" else 1 for c in C])
    ax.scatter(P[order], M[order], s=9, c=np.array(C)[order], alpha=0.6, linewidths=0)
    lo, hi = min(P.min(), M.min()) * 0.8, max(P.max(), M.max()) * 1.25
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls="--")
    ax.axhline(1, color=INK2, lw=0.8); ax.axvline(1, color=INK2, lw=0.8)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    st = S[t]["layer"]["EN/0.01"]
    ax.set_title("%s\nR² %.2f, slope %.2f, sign agreement %.0f%%" % (NAME[t], st["r2"], st["slope"], 100 * st["sign_agree"]),
                 loc="left", fontsize=10, color=INK2)
    ax.set_xlabel("Predicted ratio γ × κ̄ (from half A)")
    ax.text(hi * 0.95, 1.04, "GPTQ worse than RTN ↑", ha="right", va="bottom", fontsize=8, color=MUTED)
    ax.tick_params(length=0)
    if ax is np.atleast_1d(axes)[0]:
        ax.set_ylabel("Measured ratio: GPTQ error / RTN error (half B)")
h = [plt.Line2D([], [], marker="o", ls="", color=c, label=l) for c, l in ((BLUE, "English"), (ORANGE, "Bangla, Hindi, Tamil, Telugu"), ("#b9b8b1", "Other 16 languages"))]
fig.legend(handles=h, loc="upper right", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.995, 0.965))
fig.suptitle("Layer level: does gain × mismatch predict where English-calibrated GPTQ beats RTN?", x=0.01, ha="left", fontsize=12, fontweight="bold")
fig.text(0.01, 0.005, "One point per (layer, input site, language). 4-bit, standard damping. Dashed line: perfect prediction.", fontsize=8, color=MUTED)
fig.tight_layout(rect=[0, 0.03, 1, 0.9]); fig.savefig(os.path.join(out, "fig12_law_layer_level.png")); plt.close(fig)

# ---- figure 13: damping sweep
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
lams = [0.01, 0.05, 0.2, 0.5]
cols = {"Qwen-0.6B": BLUE, "Llama-1B": ORANGE}
for t in tags:
    d = S[t]["damping"]
    nw = [d["EN/%g" % l]["n_worse"] for l in lams]; mn = [d["EN/%g" % l]["mean"] for l in lams]
    axes[0].plot(range(4), nw, marker="o", lw=2, ms=7, color=cols[t], mec=SURF, mew=1.5, label=NAME[t])
    axes[1].plot(range(4), mn, marker="o", lw=2, ms=7, color=cols[t], mec=SURF, mew=1.5, label=NAME[t])
    for i, v in enumerate(nw):
        axes[0].annotate(str(v), (i, v), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color=INK2)
    axes[1].axhline(S[t]["rtn"]["mean"], color=cols[t], lw=1, ls=":")
    b = S[t]["model"].get("BAL21/0.01")
    if b:
        mb = float(np.mean([S[t]["rtn"]["D"][l] + b["diff"][l] for l in b["diff"]]))
        axes[1].scatter([3.35], [mb], marker="D", s=40, color=cols[t], zorder=4)
for ax in axes:
    ax.set_xticks(range(4)); ax.set_xticklabels(["λ = %g" % l for l in lams]); ax.tick_params(length=0)
    ax.grid(axis="x", visible=False); ax.spines["left"].set_visible(False); ax.set_xlabel("Damping toward the identity (English calibration)")
axes[0].set_ylim(-1, 21); axes[0].set_title("Languages (of 21) where GPTQ is significantly worse than RTN", loc="left", fontsize=10, color=INK2)
axes[1].set_title("Mean degradation over 21 languages (%)", loc="left", fontsize=10, color=INK2)
axes[1].text(3.35, axes[1].get_ylim()[0], "◆ balanced, 21 languages", ha="right", va="bottom", fontsize=8, color=MUTED)
axes[0].legend(frameon=False, fontsize=9, loc="upper right")
fig.suptitle("Damping: one knob removes the harm of English calibration", x=0.01, ha="left", fontsize=12, fontweight="bold")
fig.text(0.01, 0.005, "Calibration matrix (1-λ)·C + (λ/n)·I; λ = 0.01 is the usual GPTQ setting. Dotted lines: RTN. 4-bit, non-sequential, one calibration draw.",
         fontsize=8, color=MUTED)
fig.tight_layout(rect=[0, 0.03, 1, 0.92]); fig.savefig(os.path.join(out, "fig13_damping.png")); plt.close(fig)
print("ok")
