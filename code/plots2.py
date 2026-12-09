# Figures for experiment 2 (extreme skew + 21 languages). Static PNGs on a light surface.
import json, sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = json.load(open(sys.argv[1]))
out_dir = sys.argv[2]
os.makedirs(out_dir, exist_ok=True)
core, extra, langs = S["core"], S["extra"], S["langs"]
NAME = {"en": "English", "ru": "Russian", "hi": "Hindi", "bn": "Bangla", "sw": "Swahili", "zh": "Chinese", "es": "Spanish",
        "fr": "French", "de": "German", "ja": "Japanese", "ar": "Arabic", "ko": "Korean", "tr": "Turkish", "vi": "Vietnamese",
        "th": "Thai", "id": "Indonesian", "fa": "Persian", "ur": "Urdu", "ta": "Tamil", "te": "Telugu", "yo": "Yoruba"}
SURF, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#b9b8b1"
plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "figure.facecolor": SURF, "axes.facecolor": SURF,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "savefig.facecolor": SURF, "savefig.dpi": 170,
})
METHODS = [("prune", "Structured pruning, 10% of MLP channels"), ("gptq", "GPTQ, 4-bit")]


def fmt(v):
    return ("%.0f" % v) if abs(v) >= 100 else ("%.1f" % v)


# ---------------------------------------------------------------- Fig 5: extreme skew
SER = [("MIXskew", "Mixed, skewed (128 EN + 4 x k)", ORANGE), ("MIXdown", "Mixed, downsampled (5 x k)", AQUA),
       ("BALskew", "Balanced, skewed (128 EN + 4 x k)", BLUE)]
for metric, ylab, fname, ttl in (("worst", "Worst-language degradation (%)", "fig5_extreme_skew_worst.png",
                                  "How few sequences per language are enough? Worst-language degradation"),
                                 ("mean", "Mean degradation over 5 languages (%)", "fig6_extreme_skew_mean.png",
                                  "How few sequences per language are enough? Mean degradation")):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for ax, (m, title) in zip(axes, METHODS):
        ks = sorted(int(k.split("|k")[1]) for k in S["skew"] if k.startswith(m + "|"))
        xs = np.arange(len(ks))
        firsts = []
        for j, (name, lab, col) in enumerate(SER):
            off = (j - 1) * 0.07
            avg = []
            for xi, k in zip(xs, ks):
                v = S["skew"]["%s|k%d" % (m, k)][name][metric]
                ax.scatter([xi + off] * len(v), v, s=20, color=col, alpha=0.45, linewidths=0, zorder=3)
                avg.append(float(np.mean(v)))
            ax.plot(xs + off, avg, color=col, lw=2, marker="o", ms=7, mec=SURF, mew=1.5, label=lab, zorder=4)
            firsts.append((avg[0], xs[0] + off))
        firsts.sort()
        span = max(f[0] for f in firsts)
        dy = [0] * len(firsts)
        for i in range(1, len(firsts)):
            if firsts[i][0] - firsts[i - 1][0] < 0.06 * span:
                dy[i - 1] -= 5
                dy[i] += 5
        for (v, x), d in zip(firsts, dy):
            ax.annotate(fmt(v), (x, v), textcoords="offset points", xytext=(-11, d), ha="right", va="center", fontsize=8.5, color=INK2)
        for c, lab in (("BAL", "Balanced, equal data (5 x 32)"),):
            y = S["ref"]["%s|%s" % (m, c)]["%s_core" % metric]
            ax.axhline(y, color=MUTED, lw=1, ls="--", zorder=2)
            ax.text(xs[-1] + 0.42, y, "%s: %s" % (lab, fmt(y)), ha="right", va="bottom", fontsize=8.5, color=MUTED)
        en = S["ref"]["%s|EN" % m]["%s_core" % metric]
        ax.set_xticks(xs)
        ax.set_xticklabels(["k = %d" % k for k in ks])
        ax.set_xlim(-0.55, len(ks) - 0.55)
        ax.set_ylim(bottom=0)
        ax.set_title("%s   (English-only calibration: %s)" % (title, fmt(en)), fontsize=10, loc="left", color=INK2)
        ax.grid(axis="x", visible=False)
        ax.tick_params(length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("Calibration sequences per non-English language")
        if ax is axes[0]:
            ax.set_ylabel(ylab)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper right", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.995, 0.945))
    fig.suptitle(ttl, x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.01, 0.005, "Qwen3-0.6B-Base, five languages, 100 parallel passages each. Lower is better. Small dots: three independent "
             "draws of the calibration sequences; line: their average.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=[0, 0.03, 1, 0.89])
    fig.savefig(os.path.join(out_dir, fname))
    plt.close(fig)

# ---------------------------------------------------------------- Fig 7: 21 languages, per-language degradation
if extra:
    CON = [("EN", "English-only (160 sequences)", ORANGE), ("BAL", "Balanced, 5 languages (5 x 32)", AQUA),
           ("BAL21", "Balanced, 21 languages (21 x 8)", BLUE)]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 7.2), sharey=True)
    order = sorted(langs, key=lambda l: S["ref"]["gptq|EN"]["D"][l])
    ypos = np.arange(len(order))
    for ax, (m, title) in zip(axes, METHODS):
        for i, l in enumerate(order):
            vals = [S["ref"]["%s|%s" % (m, c)]["D"][l] for c, _, _ in CON]
            ax.plot([min(vals), max(vals)], [i, i], color=GRID, lw=2, zorder=2, solid_capstyle="round")
        for c, lab, col in CON:
            ax.scatter([S["ref"]["%s|%s" % (m, c)]["D"][l] for l in order], ypos, s=46, color=col, edgecolors=SURF,
                       linewidths=1.2, label=lab, zorder=3)
        ax.set_xscale("log")
        ax.set_yticks(ypos)
        ax.set_yticklabels([NAME.get(l, l) + (" *" if l in core else "") for l in order], fontsize=9)
        ax.set_title(title, fontsize=10, loc="left", color=INK2)
        ax.grid(axis="y", visible=False)
        ax.tick_params(length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("Degradation D (%), log scale")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: "%g" % v))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper right", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.995, 0.955))
    fig.suptitle("21 languages: who is protected by which calibration set?", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.01, 0.005, "Lower is better. * = one of the five languages in the 5-language calibration set; the other 16 are unseen by it. "
             "Languages sorted by degradation under English-only GPTQ.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=[0, 0.025, 1, 0.92])
    fig.savefig(os.path.join(out_dir, "fig7_21_languages.png"))
    plt.close(fig)

    # ------------------------------------------------------------ Fig 8: 21 languages, summary of all calibration sets
    ROWS = [("EN", "English-only (160)"), ("BAL", "Balanced, 5 languages (5 x 32)"), ("MIXskew21", "Mixed, skewed (128 EN + 20 x 2)"),
            ("MIXdown21", "Mixed, downsampled (21 x 2)"), ("BALskew21", "Balanced, skewed (128 EN + 20 x 2)"),
            ("MIX21", "Mixed, equal (21 x 8)"), ("BAL21", "Balanced, equal (21 x 8)")]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 6.4))
    for r_, (metric, xl) in enumerate((("worst_all", "Worst of 21 languages (%)"), ("mean_all", "Mean over 21 languages (%)"))):
        for ax, (m, title) in zip(axes[r_], METHODS):
            ys = [S["ref"]["%s|%s" % (m, c)][metric] for c, _ in ROWS]
            cis = [S["ref"]["%s|%s" % (m, c)][metric + "_ci"] for c, _ in ROWS]
            pos = np.arange(len(ROWS))[::-1]
            cols = [BLUE if c.startswith("BAL") and c != "BAL" else GRAY for c, _ in ROWS]
            ax.barh(pos, ys, height=0.62, color=cols, xerr=[[y - c[0] for y, c in zip(ys, cis)], [c[1] - y for y, c in zip(ys, cis)]],
                    error_kw=dict(ecolor=INK2, lw=1, capsize=2))
            mx = max(c[1] for c in cis)
            for p, y, c in zip(pos, ys, cis):
                ax.text(c[1] + mx * 0.015, p, fmt(y), va="center", fontsize=9)
            ax.set_yticks(pos)
            ax.set_yticklabels([lab for _, lab in ROWS] if ax is axes[r_][0] else [""] * len(ROWS), fontsize=9)
            ax.set_xlim(0, mx * 1.12)
            if r_ == 0:
                ax.set_title(title, fontsize=10, loc="left", color=INK2)
            ax.grid(axis="y", visible=False)
            ax.tick_params(length=0)
            ax.spines["bottom"].set_visible(False)
            ax.set_xlabel(xl)
    fig.suptitle("21 languages: every calibration set compared", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.01, 0.005, "Lower is better. Blue: balanced weighting over all 21 languages. Whiskers: 95% bootstrap interval over passages "
             "(one calibration draw).", fontsize=8, color=MUTED)
    fig.tight_layout(rect=[0, 0.03, 1, 0.94])
    fig.savefig(os.path.join(out_dir, "fig8_21_languages_summary.png"))
    plt.close(fig)

# ---------------------------------------------------------------- Fig 9: English-only GPTQ versus no calibration
if "en_vs_rtn" in S:
    RED = "#e34948"
    E = S["en_vs_rtn"]
    order = sorted(E, key=lambda l: E[l]["diff"])
    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    xs = np.arange(len(order))
    ys = [E[l]["diff"] for l in order]
    ax.bar(xs, ys, width=0.66, color=[RED if y > 0 else BLUE for y in ys],
           yerr=[[E[l]["diff"] - E[l]["ci"][0] for l in order], [E[l]["ci"][1] - E[l]["diff"] for l in order]],
           error_kw=dict(ecolor=INK2, lw=1, capsize=2))
    for x, l in zip(xs, order):
        y = E[l]["diff"]
        ax.text(x, (E[l]["ci"][1] + 0.25) if y > 0 else (E[l]["ci"][0] - 0.25), "%+.1f" % y, ha="center",
                va="bottom" if y > 0 else "top", fontsize=8.5)
    ax.axhline(0, color=AXIS, lw=1)
    ax.set_xticks(xs)
    ax.set_xticklabels([NAME.get(l, l) for l in order], rotation=40, ha="right", fontsize=9)
    ax.set_ylabel("Extra degradation (percentage points)")
    ax.grid(axis="x", visible=False)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    lo, hi = min(E[l]["ci"][0] for l in order), max(E[l]["ci"][1] for l in order)
    ax.set_ylim(lo - 1.6, hi + 1.6)
    ax.text(0.005, 0.97, "Above zero (red): English-calibrated GPTQ is worse than plain rounding", transform=ax.transAxes, fontsize=9, color=INK2, va="top")
    ax.text(0.005, 0.90, "Below zero (blue): English calibration helps", transform=ax.transAxes, fontsize=9, color=INK2, va="top")
    fig.suptitle("Is English-only calibration better than no calibration? 4-bit GPTQ minus 4-bit round-to-nearest", x=0.01, ha="left",
                 fontsize=12, fontweight="bold")
    fig.text(0.01, 0.005, "Same quantization grid in both. Whiskers: 95% bootstrap interval over passages (100 for the first five languages "
             "of the study, 60 for the rest).", fontsize=8, color=MUTED)
    fig.tight_layout(rect=[0, 0.03, 1, 0.93])
    fig.savefig(os.path.join(out_dir, "fig9_english_calibration_vs_none.png"))
    plt.close(fig)
print("figures written to", out_dir)
