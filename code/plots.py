# Figures for the sanity check. Static PNGs on a light surface.
import json, sys, math, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

res_path, sum_path, out_dir = sys.argv[1], sys.argv[2], sys.argv[3]
r = json.load(open(res_path))
S = json.load(open(sum_path))
os.makedirs(out_dir, exist_ok=True)
langs = r["cfg"]["langs"]
NAME = {"en": "English", "ru": "Russian", "hi": "Hindi", "bn": "Bangla", "sw": "Swahili"}

SURF, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8b1"
plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "figure.facecolor": SURF, "axes.facecolor": SURF,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "savefig.facecolor": SURF, "savefig.dpi": 170,
})
V = S["variants"]
METHODS = [("svd", "0.2", "Whitened SVD, 20% fewer parameters"), ("prune", "0.2", "Structured pruning, 20% of MLP channels"),
           ("gptq", "3", "GPTQ, 3-bit")]
METHODS4 = [("gptq", "4", "GPTQ, 4-bit"), ("prune", "0.1", "Structured pruning, 10% of MLP channels"),
            ("gptq", "3", "GPTQ, 3-bit"), ("svd", "0.1", "Whitened SVD, 10% fewer parameters")]


def style(ax, ylab=None):
    ax.grid(axis="x", visible=False)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    if ylab:
        ax.set_ylabel(ylab)


def fmt(v):
    return ("%.0f" % v) if abs(v) >= 100 else (("%.1f" % v) if abs(v) >= 10 else ("%.2f" % v))


# ---------------------------------------------------------------- Fig 1: who pays under English calibration
fig, axes = plt.subplots(1, len(METHODS4), figsize=(3.6 * len(METHODS4), 3.9))
for ax, (kind, lv, title) in zip(np.atleast_1d(axes), METHODS4):
    v = V["%s|EN|%s" % (kind, lv)]
    y = [v["D"][l] for l in langs]
    lo = [v["D"][l] - v["D_ci"][l][0] for l in langs]
    hi = [v["D_ci"][l][1] - v["D"][l] for l in langs]
    cols = [BLUE if l == "bn" else GRAY for l in langs]
    ax.bar(range(len(langs)), y, width=0.62, color=cols, yerr=[lo, hi], error_kw=dict(ecolor=INK2, lw=1, capsize=2))
    top = max(a + b for a, b in zip(y, hi))
    for i, (a, b) in enumerate(zip(y, hi)):
        ax.text(i, a + b + top * 0.02, fmt(a), ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(range(len(langs)))
    ax.set_xticklabels([NAME[l] for l in langs], fontsize=9)
    ax.set_ylim(min(0, min(y)) , top * 1.14)
    ax.set_title(title, fontsize=10, loc="left", color=INK2)
    style(ax, "Degradation D (%)" if ax is np.atleast_1d(axes)[0] else None)
fig.suptitle("English-only calibration: how much each language loses (bits-per-byte increase, %)", x=0.01, ha="left", fontsize=12, fontweight="bold")
fig.text(0.01, 0.005, "Qwen3-0.6B-Base, %d parallel passages per language, one seed. Bars: point estimate; whiskers: 95%% bootstrap interval. Bangla highlighted." % S["n_items"],
         fontsize=8, color=MUTED)
fig.tight_layout(rect=[0, 0.03, 1, 0.93])
fig.savefig(os.path.join(out_dir, "fig1_who_pays.png"))
plt.close(fig)

# ---------------------------------------------------------------- Fig 2: EN vs MIX vs BAL per language
CONDS = [("EN", "English-only", BLUE), ("MIX", "Mixed (equal tokens)", ORANGE), ("BAL", "Balanced", AQUA)]
fig, axes = plt.subplots(1, len(METHODS4), figsize=(3.9 * len(METHODS4), 4.1))
for ax, (kind, lv, title) in zip(np.atleast_1d(axes), METHODS4):
    allv = [V["%s|%s|%s" % (kind, c, lv)]["D"][l] for c, _, _ in CONDS for l in langs]
    logy = min(allv) > 0 and max(allv) / max(min(allv), 1e-9) > 40
    w = 0.26
    for j, (c, lab, col) in enumerate(CONDS):
        v = V["%s|%s|%s" % (kind, c, lv)]
        y = [v["D"][l] for l in langs]
        ax.bar(np.arange(len(langs)) + (j - 1) * w, y, width=w * 0.88, color=col, label=lab)
    if logy:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v))
        ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(range(len(langs)))
    ax.set_xticklabels([NAME[l] for l in langs], fontsize=9)
    ax.set_title(title + (" (log scale)" if logy else ""), fontsize=10, loc="left", color=INK2)
    style(ax, "Degradation D (%)" if ax is np.atleast_1d(axes)[0] else None)
h, lab = np.atleast_1d(axes)[0].get_legend_handles_labels()
fig.legend(h, lab, loc="upper right", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.995, 0.955))
fig.suptitle("Same budget, three calibration choices: degradation per language", x=0.01, ha="left", fontsize=12, fontweight="bold")
fig.text(0.01, 0.005, "Lower is better. Mixed and Balanced use the same 5 x 32 sequences; English-only uses 160 English sequences.", fontsize=8, color=MUTED)
fig.tight_layout(rect=[0, 0.03, 1, 0.9])
fig.savefig(os.path.join(out_dir, "fig2_calibration_choice.png"))
plt.close(fig)

# ---------------------------------------------------------------- Fig 3: worst-language degradation, all conditions
ROWS = [("MIXskew", "Mixed, skewed (128 EN + 4x8)"), ("MIXdown", "Mixed, downsampled (5x8)"),
        ("BALskew", "Balanced, skewed (128 EN + 4x8)"), ("MIX", "Mixed, equal (5x32)"), ("BAL", "Balanced, equal (5x32)")]
fig, axes = plt.subplots(1, len(METHODS), figsize=(4.3 * len(METHODS), 3.7))
for ax, (kind, lv, title) in zip(np.atleast_1d(axes), METHODS):
    ys, los, his, cols, labs = [], [], [], [], []
    for c, lab in ROWS:
        k = "%s|%s|%s" % (kind, c, lv)
        if k not in V:
            continue
        ys.append(V[k]["worst"]); los.append(V[k]["worst"] - V[k]["worst_ci"][0]); his.append(V[k]["worst_ci"][1] - V[k]["worst"])
        cols.append(BLUE if c.startswith("BAL") else GRAY); labs.append(lab)
    pos = np.arange(len(ys))[::-1]
    ax.barh(pos, ys, height=0.6, color=cols, xerr=[los, his], error_kw=dict(ecolor=INK2, lw=1, capsize=2))
    mx = max(a + b for a, b in zip(ys, his))
    for p, a, b in zip(pos, ys, his):
        ax.text(a + b + mx * 0.02, p, fmt(a), va="center", fontsize=9)
    ax.set_yticks(pos)
    ax.set_yticklabels(labs if ax is np.atleast_1d(axes)[0] else [""] * len(labs), fontsize=9)
    ax.set_xlim(0, mx * 1.16)
    ax.set_title(title, fontsize=10, loc="left", color=INK2)
    ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
    ax.tick_params(length=0); ax.spines["bottom"].set_visible(False)
    ax.set_xlabel("Worst-language degradation (%)")
fig.suptitle("Uneven calibration data: worst-language degradation", x=0.01, ha="left", fontsize=12, fontweight="bold")
fig.text(0.01, 0.005, "Lower is better. Blue: balanced weighting. English-only calibration is left out here (see the first two figures). Whiskers: 95% bootstrap interval over passages (one calibration seed).", fontsize=8, color=MUTED)
fig.tight_layout(rect=[0, 0.03, 1, 0.92])
fig.savefig(os.path.join(out_dir, "fig3_worst_language.png"))
plt.close(fig)

# ---------------------------------------------------------------- Fig 4: mismatch vs measured error ratio
rows = r["layer_stats"]
panels = [("svd", "kappa", "Whitened SVD: worst-case mismatch"), ("svd", "kbar", "Whitened SVD: mean mismatch"),
          ("prune", "kappa", "Pruning: worst-case mismatch"), ("prune", "kbar", "Pruning: mean mismatch")]
fig, axes = plt.subplots(1, 4, figsize=(14.5, 3.9))
for ax, (m, pred, title) in zip(axes, panels):
    xs = np.array([x[pred] for x in rows if ("rB_" + m) in x])
    ys = np.array([x["rB_" + m] for x in rows if ("rB_" + m) in x])
    ax.scatter(xs, ys, s=14, color=BLUE, alpha=0.45, linewidths=0)
    lo, hi = min(xs.min(), ys.min()) * 0.8, max(xs.max(), ys.max()) * 1.25
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls="--")
    ax.text(hi, hi, "r = " + ("κ (bound)" if pred == "kappa" else "κ̄"), ha="right", va="bottom", fontsize=8, color=MUTED)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("κ (largest generalized eigenvalue)" if pred == "kappa" else "κ̄ (mean generalized eigenvalue)")
    h2 = S["h2"].get("%s|%s" % (m, pred))
    sub = (" slope %.2f, within-R² %.2f" % (h2["slope"], h2["r2_within"])) if h2 else ""
    ax.set_title(title + "\n" + sub.strip(), fontsize=9.5, loc="left", color=INK2)
    ax.tick_params(length=0)
    if ax is axes[0]:
        ax.set_ylabel("Measured error ratio r")
fig.suptitle("Does the covariance mismatch predict which language a layer hurts?", x=0.01, ha="left", fontsize=12, fontweight="bold")
fig.text(0.01, 0.005, "One point per (layer, input site, calibration, language). Mismatch from analysis half A, error ratio from half B.", fontsize=8, color=MUTED)
fig.tight_layout(rect=[0, 0.03, 1, 0.9])
fig.savefig(os.path.join(out_dir, "fig4_mismatch.png"))
plt.close(fig)
print("figures written to", out_dir)
