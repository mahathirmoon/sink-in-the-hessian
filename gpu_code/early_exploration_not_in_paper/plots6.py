# Figures for E3/E4b (damping sweep) and E4a (method comparison).
import json, sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

damp_files, meth_file, out_dir = sys.argv[1].split(","), sys.argv[2], sys.argv[3]
os.makedirs(out_dir, exist_ok=True)
SURF, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.axisbelow": True, "savefig.facecolor": SURF, "savefig.dpi": 170})
MNAME = {"Qwen-0.6B": "Qwen3-0.6B", "Llama-1B": "Llama-3.2-1B", "Qwen-1.7B": "Qwen3-1.7B", "Llama-3B": "Llama-3.2-3B", "Qwen-4B": "Qwen3-4B"}

# ------------------------------------------------------------------ fig14: damping sweep
S = {}
for f in damp_files:
    S.update(json.load(open(f)))
tags = [t for t in ("Qwen-0.6B", "Llama-1B", "Qwen-1.7B", "Llama-3B", "Qwen-4B") if t in S]
fig, axes = plt.subplots(2, len(tags), figsize=(3.3 * len(tags), 6.2), sharex=True, gridspec_kw={"height_ratios": [1.6, 1]})
axes = np.array(axes).reshape(2, len(tags))
for c, t in enumerate(tags):
    V = S[t]["variants"]
    ser = {}
    for k, v in V.items():
        if k.startswith("gptq|"):
            _, cond, d = k.split("|")
            ser.setdefault(cond, []).append((float(d), v["mean"], len(v["worse"])))
    ax, bx = axes[0, c], axes[1, c]
    ax.axhline(V["rtn"]["mean"], color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.text(0.0105, V["rtn"]["mean"], " no calibration (RTN)", va="bottom", fontsize=8, color=MUTED)
    for cond, col, lab in (("EN", ORANGE, "English-only"), ("BAL21", BLUE, "Balanced, 21 languages")):
        if cond not in ser:
            continue
        p = sorted(ser[cond])
        x = [a for a, _, _ in p]
        ax.plot(x, [b for _, b, _ in p], color=col, lw=2, marker="o", ms=6, mec=SURF, mew=1.2, label=lab, zorder=3)
        bx.plot(x, [n for _, _, n in p], color=col, lw=2, marker="o", ms=6, mec=SURF, mew=1.2, zorder=3)
    ax.set_xscale("log")
    ax.set_title(MNAME[t], fontsize=10, loc="left", color=INK2)
    bx.set_ylim(-1, 21.5)
    bx.set_xlabel("GPTQ damping (damp_percent)")
    for a in (ax, bx):
        a.tick_params(length=0)
    bx.set_xticks([0.01, 0.1, 1])
    bx.set_xticklabels(["0.01", "0.1", "1"])
axes[0, 0].set_ylabel("Mean BPB degradation, 21 languages (%)")
axes[1, 0].set_ylabel("Languages worse than RTN")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper right", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.995, 0.965))
fig.suptitle("Sequential 4-bit GPTQ: stronger damping versus balanced calibration", x=0.01, ha="left", fontsize=12, fontweight="bold")
fig.text(0.01, 0.005, "Common defaults: 0.01 (original GPTQ, AutoGPTQ), 0.05 (GPTQModel), 0.1 (Hugging Face transformers). Worse = 95% paired-bootstrap CI above RTN.",
         fontsize=8, color=MUTED)
fig.tight_layout(rect=[0, 0.02, 1, 0.93])
fig.savefig(os.path.join(out_dir, "fig14_damping_sweep.png"))
plt.close(fig)

# ------------------------------------------------------------------ fig15: methods
M = json.load(open(meth_file))
tags = [t for t in ("Qwen-0.6B", "Llama-1B", "Qwen-1.7B") if t in M]
ROWS = [("4-bit GPTQ", "gptq|EN|0.01", "gptq|BAL21|0.01", "rtn"), ("4-bit AWQ-style", "awq|EN", "awq|BAL21", "rtn"),
        ("50% Wanda", "wanda|EN", "wanda|BAL21", "mag"), ("50% SparseGPT", "sgpt|EN|0.01", "sgpt|BAL21|0.01", "mag")]
fig, axes = plt.subplots(1, len(tags), figsize=(4.3 * len(tags), 3.6), sharey=True)
for ax, t in zip(np.atleast_1d(axes), tags):
    V = M[t]["variants"]
    for i, (lab, ke, kb, kr) in enumerate(ROWS):
        y = len(ROWS) - 1 - i
        e, b, r = V[ke]["mean"], V[kb]["mean"], V[kr]["mean"]
        ax.plot([min(e, b), max(e, b)], [y, y], color=GRID, lw=3, zorder=2, solid_capstyle="round")
        ax.scatter([r], [y], marker="|", s=260, color=INK2, lw=2, zorder=3, label="no calibration (RTN / magnitude)" if i == 0 else None)
        ax.scatter([e], [y], s=60, color=ORANGE, edgecolors=SURF, linewidths=1.2, zorder=4, label="English-only" if i == 0 else None)
        ax.scatter([b], [y], s=60, color=BLUE, edgecolors=SURF, linewidths=1.2, zorder=4, label="Balanced, 21 languages" if i == 0 else None)
    ax.set_xscale("log")
    tk = [t_ for t_ in (3, 5, 10, 20, 50, 100, 200) if ax.get_xlim()[0] <= t_ <= ax.get_xlim()[1]]
    ax.set_xticks(tk)
    ax.set_xticklabels([str(t_) for t_ in tk])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_yticks(range(len(ROWS)))
    ax.set_yticklabels([r[0] for r in ROWS][::-1])
    ax.grid(axis="y", visible=False)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    ax.set_title(MNAME[t], fontsize=10, loc="left", color=INK2)
    ax.set_xlabel("Mean BPB degradation, 21 languages (%, log scale)")
h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper right", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.995, 0.93))
fig.suptitle("Does English-only calibration hurt other compression methods too?", x=0.01, ha="left", fontsize=12, fontweight="bold")
fig.text(0.01, 0.005, "Non-sequential, damping 0.01. AWQ-style = per-channel activation scaling with grid-searched exponent, no clipping search.",
         fontsize=8, color=MUTED)
fig.tight_layout(rect=[0, 0.03, 1, 0.86])
fig.savefig(os.path.join(out_dir, "fig15_methods.png"))
plt.close(fig)
print("ok")
