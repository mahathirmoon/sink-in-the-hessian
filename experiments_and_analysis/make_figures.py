# Figures from the analysis JSONs; Fig 3's GPTQ panel and Fig 5 compute mean D directly from the results files.
# Run: python -I make_figures.py -> figures/*.png
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = os.path.join(HERE, "figures"); os.makedirs(OUT, exist_ok=True)
J = lambda f: json.load(open(os.path.join(HERE, f)))
# reference palette (dataviz skill, light mode): blue, orange, aqua, violet; neutral gray for the RTN baseline
BLUE, ORANGE, AQUA, VIOLET, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#8a8984"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight"})
MODELS = ["Llama-3.2-1B", "Qwen3-0.6B", "Qwen3-1.7B", "Gemma-2-2B", "Llama-3.2-3B", "Qwen3-4B", "Llama-3.1-8B", "Mistral-7B",
          "Llama-3.1-8B-Instruct", "Qwen2.5-7B-Instruct"]

# ---- Fig 1: forest plot, GPTQ minus RTN per model (two-level bootstrap CI)
S = J("stats_final.json")["two_level"]
fig, ax = plt.subplots(figsize=(6.2, 4.2))
y = np.arange(len(MODELS))[::-1]
for k, (name, col, lab, off) in enumerate([("EN-mid .01 - RTN", ORANGE, "English, mid windows (standard), damping .01", 0.17),
                                           ("BAL-bos .1 - RTN", BLUE, "Balanced 21 languages, start-token windows, damping .1", -0.17)]):
    p = np.array([S[m][name][0] for m in MODELS]); lo = np.array([S[m][name][1] for m in MODELS]); hi = np.array([S[m][name][2] for m in MODELS])
    ax.errorbar(p, y + off, xerr=[p - lo, hi - p], fmt="o", ms=5, color=col, ecolor=col, elinewidth=1.5, capsize=0, label=lab,
                markeredgecolor=SURF, markeredgewidth=1)
ax.axvline(0, color=INK2, lw=1)
ax.set_yticks(y); ax.set_yticklabels(MODELS); ax.grid(axis="y", visible=False)
ax.set_xlabel("GPTQ minus RTN: change in mean % BPB increase (21 languages)\n< 0: GPTQ better than RTN   |   > 0: GPTQ worse than RTN")
ax.set_title("GPTQ vs round-to-nearest, 4-bit, 95% two-level bootstrap CI", loc="left", color=INK, fontsize=10)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.06), ncol=1)
fig.savefig(os.path.join(OUT, "fig1_gptq_vs_rtn_10models.png")); plt.close(fig)

# ---- Fig 2: X1 surgery, mean D per calibration format (Llama-1B vs Qwen3-1.7B), RTN as reference line
X1 = J("x1x4_analysis.json")
FM = [("mid", "mid"), ("mid-1", "mid\n-pos0"), ("midB", "mid\n+start"), ("bos", "bos"), ("bos-1", "bos\n-start"), ("bosM", "bos-start\n+mid pos0")]
fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.3))
for ax, m in zip(axs, ["Llama-3.2-1B", "Qwen3-1.7B"]):
    v = [X1[m]["x1"][f]["meanD"] for f, _ in FM]
    cols = [BLUE if f in ("midB", "bos") else ORANGE for f, _ in FM]
    ax.bar(range(len(FM)), v, width=0.62, color=cols, edgecolor=SURF, linewidth=2)
    ax.axhline(X1[m]["x1"]["rtn"]["meanD"], color=INK2, ls="--", lw=1)
    for i, val in enumerate(v):
        ax.text(i, val, "%.1f" % val, ha="center", va="bottom", fontsize=7.5, color=INK, zorder=5,
                bbox=dict(facecolor=SURF, edgecolor="none", pad=0.6))
    ax.set_xticks(range(len(FM))); ax.set_xticklabels([l for _, l in FM], fontsize=7.5); ax.grid(axis="x", visible=False)
    ax.set_title(m, loc="left", fontsize=10, color=INK)
axs[0].set_ylabel("mean % BPB increase (GPTQ, EN, .01)")
fig.suptitle("Calibration surgery: which rows of the calibration windows matter", x=0.01, y=1.04, ha="left", fontsize=10, color=INK)
fig.tight_layout()
fig.text(0.01, -0.10, "Dashed line = RTN. Blue = the Hessian contains the start-token row; orange = it does not (-pos0 / -start: position 0 removed). Llama: adding only the start-token row (mid + start row) "
         "recovers ~96% of the bos gain. Qwen: the first position matters, but not the start token.", fontsize=7.5, color=INK2, wrap=True)
fig.savefig(os.path.join(OUT, "fig2_x1_surgery.png")); plt.close(fig)

# ---- Fig 3: X2 small multiples per method (Llama-1B), 4 calibration cells, RTN line
X2 = J("x2x3_analysis.json")
CELLS = [("EN", "mid"), ("EN", "bos"), ("BAL21", "mid"), ("BAL21", "bos")]
import analyze_stats as A
import glob as _g
MAINDIR = {"Llama-3.2-1B": "1_Main_Result_GPTQ_vs_RTN_10_models/E01a_Main_grid_Qwen3-0.6B_and_Llama-3.2-1B", "Qwen3-1.7B": "1_Main_Result_GPTQ_vs_RTN_10_models/E01b_Main_grid_Qwen3-1.7B"}
for model, xm in X2.items():
    main = {}                                  # GPTQ panel: this model's own main-grid runs (A + B files)
    for f in sorted(_g.glob(os.path.join(HERE, MAINDIR[model], "results_%s-[AB].json" % model))):
        R = json.load(open(f))
        for v, per in R["nll_bits"].items():
            main[v] = {l: np.array(x) for l, x in per.items()}
    langs = R["langs"]
    gptq = [np.mean([A.D_lang({"nll": main}, "gptq|%s|0.01|%s|d0" % c, l) for l in langs]) for c in CELLS]
    md = xm["mean_D"]; rtn = md["rtn"]
    has_sg = all("sgpt|%s|0.01|%s|d0" % c in md for c in CELLS)      # SparseGPT only from the per-matrix re-run (-x2s)
    meth = [("GPTQ 4-bit", gptq), ("SparseGPT 50%", [md["sgpt|%s|0.01|%s|d0" % c] for c in CELLS] if has_sg else None),
            ("Wanda 50%", [md["wanda|%s|%s|d0" % c] for c in CELLS]), ("AWQ 4-bit", [md["awq|%s|%s|d0" % c] for c in CELLS])]
    fig, axs = plt.subplots(1, 4, figsize=(9.6, 2.9))
    for ax, (name, v) in zip(axs, meth):
        if v is None:
            ax.set_title(name, loc="left", fontsize=10, color=INK); ax.set_xticks([]); ax.set_yticks([])
            ax.text(0.5, 0.5, "per-matrix\nre-run pending", ha="center", va="center", transform=ax.transAxes, color=INK2)
            continue
        ax.bar(range(4), v, width=0.62, color=[ORANGE, BLUE, ORANGE, BLUE], edgecolor=SURF, linewidth=2,
               hatch=["", "", "////", "////"])
        if name.endswith("4-bit"):
            ax.axhline(rtn, color=INK2, ls="--", lw=1); ax.text(3.45, rtn, "RTN", va="bottom", ha="right", fontsize=7.5, color=INK2)
        for i, val in enumerate(v):
            ax.text(i, val, "%.1f" % val, ha="center", va="bottom", fontsize=7.5, color=INK)
        ax.set_xticks(range(4)); ax.set_xticklabels(["EN\nmid", "EN\nbos", "BAL\nmid", "BAL\nbos"], fontsize=8)
        ax.grid(axis="x", visible=False); ax.set_title(name, loc="left", fontsize=10, color=INK)
        ax.set_ylim(0, max(max(v), rtn if name.endswith("4-bit") else 0) * 1.18)
    axs[0].set_ylabel("mean % BPB increase")
    fig.suptitle("%s: calibration format and language across compression methods (each panel has its own scale)" % model,
                 x=0.01, y=1.04, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    lang_eff = ", ".join("%s %+.1f" % (n.split()[0], v[0] - v[2]) for n, v in meth if v is not None)
    fmt_eff = ", ".join("%s %+.1f" % (n.split()[0], v[0] - v[1]) for n, v in meth if v is not None)
    sw = ("SparseGPT minus Wanda: %+.1f pp with EN-mid, %+.1f pp with BAL-bos." % (
        md["sgpt|EN|0.01|mid|d0"] - md["wanda|EN|mid|d0"], md["sgpt|BAL21|0.01|bos|d0"] - md["wanda|BAL21|bos|d0"])) if has_sg else ""
    fig.text(0.01, -0.13, "Language effect (EN-mid minus BAL-mid, pp): %s.  Format effect (EN-mid minus EN-bos, pp): %s.\n%s"
             % (lang_eff, fmt_eff, sw), fontsize=7.5, color=INK2)
    fig.savefig(os.path.join(OUT, "fig3_x2_methods_%s.png" % model)); plt.close(fig)

# ---- Fig 4: per-language harm (EN-mid - RTN) and gain (BAL-bos - RTN), mean over 10 models
C = J("extra_analysis.json")["C_lang"]
L = sorted(C, key=lambda l: C[l]["harm_ENmid"])
fig, ax = plt.subplots(figsize=(6.2, 5.0))
yy = np.arange(len(L))
ax.barh(yy + 0.2, [C[l]["harm_ENmid"] for l in L], height=0.38, color=ORANGE, label="English, mid (standard) minus RTN")
ax.barh(yy - 0.2, [C[l]["BALbos_vs_rtn"] for l in L], height=0.38, color=BLUE, label="Balanced, bos minus RTN")
ax.axvline(0, color=INK2, lw=1)
ax.set_yticks(yy); ax.set_yticklabels(["%s%s" % (l, "" if C[l]["latin"] else " *") for l in L]); ax.grid(axis="y", visible=False)
ax.set_xlabel("change in % BPB increase vs RTN, mean over 10 models (< 0 better)")
ax.set_title("Per language: who pays for English calibration (* = non-Latin script)", loc="left", fontsize=10, color=INK)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.04))
fig.savefig(os.path.join(OUT, "fig4_per_language.png")); plt.close(fig)

# ---- Fig 5: deployment with vs without the start token (Llama-1B X1 formats), log scale
fig, ax = plt.subplots(figsize=(6.4, 3.1))
FM5 = ["rtn", "mid", "mid-1", "midB", "bos", "bosM", "alt"]
import glob
R = json.load(open(glob.glob(os.path.join(HERE, "2_Cause_Start_Token_Row/E05-06_Start_token_row_surgery_and_extra_samples_Qwen3-0.6B_Llama-3.2-1B", "results_Llama-3.2-1B-x1.json"))[0]))
def mD(tab, v):
    return np.mean([100 * (np.sum(tab[v][l]) / np.sum(tab["base"][l]) - 1) for l in R["langs"]])
key = lambda f: "rtn" if f == "rtn" else "gptq|EN|0.01|%s|d0" % f
s = [mD(R["nll_bits"], key(f)) for f in FM5]; n = [mD(R["nll_bits_nostart"], key(f)) for f in FM5]
x = np.arange(len(FM5))
ax.bar(x - 0.19, s, width=0.36, color=BLUE, label="deployed WITH start token", edgecolor=SURF, linewidth=1.5)
ax.bar(x + 0.19, n, width=0.36, color=ORANGE, label="deployed WITHOUT start token", edgecolor=SURF, linewidth=1.5)
for i in range(len(FM5)):
    ax.text(x[i] - 0.19, s[i], "%.0f" % s[i], ha="center", va="bottom", fontsize=7, color=INK)
    ax.text(x[i] + 0.19, n[i], "%.0f" % n[i], ha="center", va="bottom", fontsize=7, color=INK)
ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(["RTN", "mid", "mid\nno pos-0", "mid +\nstart row", "bos", "bos -start\n+mid pos-0", "alt"])
ax.grid(axis="x", visible=False); ax.set_ylabel("mean % BPB increase (log)")
ax.set_title("Llama-3.2-1B: bos calibration is fragile without the start token; mid + start row is not", loc="left", fontsize=10, color=INK)
ax.legend(loc="upper left")
fig.savefig(os.path.join(OUT, "fig5_nostart_llama1b.png")); plt.close(fig)

# ---- Fig 6: midB across Llama sizes (1B from X1, 3B / 8B from x1midb), RTN as reference line
MB = J("midb_analysis.json") if os.path.exists(os.path.join(HERE, "midb_analysis.json")) else {}
rows6 = [("Llama-3.2-1B", {k: X1["Llama-3.2-1B"]["x1"][f]["meanD"] for k, f in
                           [("RTN", "rtn"), ("mid", "mid"), ("midB", "midB"), ("bos", "bos"), ("bos-1", "bos-1")]})]
rows6 += [(m, MB[m]["mean_D"]) for m in ["Llama-3.2-3B", "Llama-3.1-8B"] if m in MB]
F6 = [("mid", "mid", ORANGE), ("bos-1", "bos\n-start row", ORANGE), ("midB", "mid\n+start row", BLUE), ("bos", "bos", BLUE)]
fig, axs = plt.subplots(1, len(rows6), figsize=(3.3 * len(rows6), 3.0))
axs = np.atleast_1d(axs)
for ax, (m, md6) in zip(axs, rows6):
    v = [md6[k] for k, _, _ in F6]
    ax.bar(range(4), v, width=0.62, color=[c for _, _, c in F6], edgecolor=SURF, linewidth=2)
    ax.axhline(md6["RTN"], color=INK2, ls="--", lw=1)
    for i, val in enumerate(v):
        ax.text(i, val, "%.1f" % val, ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(range(4)); ax.set_xticklabels([l for _, l, _ in F6], fontsize=7.5); ax.grid(axis="x", visible=False)
    sh = (md6["mid"] - md6["midB"]) / (md6["mid"] - md6["bos"])
    ax.set_title("%s  (start row: %.0f%% of bos gain)" % (m, 100 * sh), loc="left", fontsize=9, color=INK)
axs[0].set_ylabel("mean % BPB increase (GPTQ, EN, .01)")
fig.suptitle("One row decides it: adding the start-token row to mid windows recovers the bos gain; removing it loses it",
             x=0.01, y=1.04, ha="left", fontsize=10, color=INK)
fig.tight_layout()
fig.text(0.01, -0.08, "Dashed line = RTN. Blue = the Hessian contains the start-token row; orange = it does not. 'bos - start row' is the sink-exclusion "
         "used by GPTQModel / P-GPTQ.", fontsize=7.5, color=INK2, wrap=True)
fig.savefig(os.path.join(OUT, "fig6_midb_llama_sizes.png")); plt.close(fig)
# ---- Fig 7: 2x2 factorial (start-token row absent/present x start-token context mid/bos), 4 models with X1
X1 = J("x1x4_analysis.json")
M7 = [m for m in ["Llama-3.2-1B", "Gemma-2-2B", "Qwen3-0.6B", "Qwen3-1.7B"] if m in X1]
fig, axs = plt.subplots(1, len(M7), figsize=(2.8 * len(M7), 3.0))
for ax, m in zip(np.atleast_1d(axs), M7):
    x1 = X1[m]["x1"]
    for ctx, (a, b), col, lab in [("mid", ("mid-1", "midB"), ORANGE, "mid windows (no start-token context)"),
                                  ("bos", ("bos-1", "bos"), BLUE, "bos windows (start-token context)")]:
        y = [x1[a]["meanD"], x1[b]["meanD"]]
        ax.plot([0, 1], y, "-o", color=col, lw=2, ms=6, markeredgecolor=SURF, label=lab)
        for xi, yi in zip([0, 1], y):     # orange labels above their point, blue below, so close pairs do not collide
            ax.text(xi + (0.07 if xi else -0.07), yi, "%.1f" % yi, ha="left" if xi else "right",
                    va="bottom" if ctx == "mid" else "top", fontsize=7.5, color=INK)
    ax.axhline(x1["rtn"]["meanD"], color=INK2, ls="--", lw=1)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["start row\nabsent", "start row\npresent"], fontsize=8); ax.set_xlim(-0.45, 1.45)
    ax.grid(axis="x", visible=False); ax.set_title(m, loc="left", fontsize=9.5, color=INK)
np.atleast_1d(axs)[0].set_ylabel("mean % BPB increase (GPTQ, EN, .01)")
np.atleast_1d(axs)[0].legend(loc="lower left", bbox_to_anchor=(0, 1.12), ncol=2, fontsize=8)
fig.tight_layout()
fig.text(0.01, -0.12, "Dashed line = RTN. Left points: mid-1 (orange) and bos-1 (blue); right points: midB = mid-1 + n s s^T (orange) and "
         "bos = bos-1 + n s s^T (blue). Vertical drop = effect of the start-token row; gap between the lines = effect of the start-token context.",
         fontsize=7.5, color=INK2, wrap=True)
fig.savefig(os.path.join(OUT, "fig7_factorial_row_context.png")); plt.close(fig)
# ---- Fig 8: X6 mechanism (Llama-3.2-1B): dose-response, where the start row lives in the Hessian, sink mass vs harm
if os.path.exists(os.path.join(HERE, "x6_analysis.json")):
    X6 = J("x6_analysis.json"); md8 = X6["mean_D"]; Kx = lambda f: "gptq|EN|0.01|%s|d0" % f
    fig, axs = plt.subplots(1, 3, figsize=(11.2, 3.2), gridspec_kw=dict(width_ratios=[1.1, 1.0, 1.1]))
    ax = axs[0]
    dr = X6["dose_response"]; xs = np.arange(len(dr))
    ax.plot(xs, [r["mean_D"] for r in dr], "-o", color=BLUE, lw=2, ms=6, markeredgecolor=SURF, label="mid-1 + alpha n s s^T")
    for xi, r in zip(xs, dr):          # first point sits just under the RTN line: label it below
        ax.text(xi + (0.12 if xi == 0 else 0), r["mean_D"] + (-0.45 if xi == 0 else 0.35), "%.1f" % r["mean_D"],
                ha="left" if xi == 0 else "center", va="top" if xi == 0 else "bottom", fontsize=7.5, color=INK)
    ax.plot([3], [md8[Kx("midR")]], "X", color=ORANGE, ms=9, markeredgecolor=SURF, label="random rank-one r r^T, ||r|| = ||s||")
    ax.axhline(md8[Kx("bos")], color=BLUE, ls=":", lw=1.2); ax.text(5.3, md8[Kx("bos")] - 0.3, "bos", ha="right", va="top", fontsize=7.5, color=BLUE)
    ax.axhline(md8["rtn"], color=INK2, ls="--", lw=1); ax.text(5.3, md8["rtn"] + 0.2, "RTN", ha="right", va="bottom", fontsize=7.5, color=INK2)
    ax.set_xticks(xs); ax.set_xticklabels(["%g" % r["alpha"] for r in dr]); ax.set_xlabel("alpha (weight of the start-token row / n)")
    ax.set_ylabel("mean % BPB increase"); ax.grid(axis="x", visible=False); ax.set_ylim(8, 21)
    ax.set_title("(a) dose-response", loc="left", fontsize=9.5, color=INK); ax.legend(loc="upper right", fontsize=7)
    ax = axs[1]
    sh = X6["start_row_trace_share"]["down"]
    ax.bar(np.arange(len(sh)), sh, width=0.7, color=BLUE, edgecolor=SURF, linewidth=1)
    ax.set_xlabel("layer"); ax.set_ylabel("share of tr(H_bos), down_proj input"); ax.set_ylim(0, 1.08)
    ax.set_xticks(range(0, len(sh), 3))
    ax.text(1, sh[1] + 0.02, "%.3f" % sh[1], ha="center", va="bottom", fontsize=7.5, color=INK); ax.grid(axis="x", visible=False)
    ax.set_title("(b) the start row in the Hessian", loc="left", fontsize=9.5, color=INK)
    ax = axs[2]
    lab = {"rtn": "RTN", Kx("mid"): "mid", Kx("bos"): "bos", Kx("mid-1"): "mid-1", Kx("bos-1"): "bos-1", Kx("midB"): "midB", Kx("midR"): "midR"}
    for v, s8 in X6["sink"].items():
        col = GRAY if v == "rtn" else ORANGE if any(t in v for t in ("|mid|", "mid-1", "bos-1", "midR")) else BLUE
        ax.plot(s8["mean_loss"], md8[v], "o", color=col, ms=6, markeredgecolor=SURF)
        if v in lab:
            ax.text(s8["mean_loss"] + 0.0008, md8[v], lab[v], fontsize=7.5, color=INK, va="center")
    ax.set_xlabel("loss of attention mass on key 0 vs 16-bit (mean over layers)"); ax.set_ylabel("mean % BPB increase")
    ax.set_title("(c) sink mass vs harm (Spearman %.2f)" % X6["spearman"]["D_vs_sink_loss"], loc="left", fontsize=9.5, color=INK)
    fig.suptitle("Llama-3.2-1B: the start-token row is what GPTQ needs - a quarter of its weight suffices, a random row does not help",
                 x=0.01, y=1.04, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.text(0.01, -0.07, "(a) alpha 0 = mid-1, 1 = midB. (b) layer 1 down_proj input: the start row carries %.1f%% of the trace of the bos Hessian "
             "(the massive activation is written here: start-token norm %.0f -> %.0f). (c) blue = start row in the Hessian, orange = not, gray = RTN."
             % (100 * sh[1], X6["premise"]["start_norm_per_layer_input"][1], X6["premise"]["start_norm_per_layer_input"][2]),
             fontsize=7.5, color=INK2, wrap=True)
    fig.savefig(os.path.join(OUT, "fig8_x6_mechanism.png")); plt.close(fig)
# ---- Fig 9: X7 toolkit settings (Llama-3.2-1B): the sink-row conclusion under act-order and the symmetric grid
if os.path.exists(os.path.join(HERE, "x7_analysis.json")):
    X7 = J("x7_analysis.json"); T = X7["table"]
    QCL = [("asym", "asymmetric", BLUE), ("asym_act", "asymmetric + act-order", AQUA), ("sym", "symmetric", VIOLET),
           ("sym_act", "symmetric + act-order", ORANGE)]
    F9 = [("mid", "no start\ntoken"), ("bos", "start\ntoken"), ("bos-1", "start token,\nsink row removed"),
          ("midB", "no start +\nsink row"), ("midA0.25", "no start +\nsink row x0.25")]
    fig, axs = plt.subplots(1, 2, figsize=(11.2, 3.5), gridspec_kw=dict(width_ratios=[1.55, 1.0]))
    ax = axs[0]; w = 0.2; xs = np.arange(len(F9))
    for i, (q, lab, col) in enumerate(QCL):
        ax.bar(xs + (i - 1.5) * w, [T[q][f] for f, _ in F9], width=w * 0.92, color=col, edgecolor=SURF, linewidth=1, label=lab)
    for q, lab, col in QCL[:1] + QCL[2:3]:
        ax.axhline(T[q]["rtn"], color=col, ls="--", lw=1)
    ax.text(len(F9) - 0.45, T["asym"]["rtn"] + 0.6, "RTN asym %.1f" % T["asym"]["rtn"], ha="right", fontsize=7.5, color=BLUE)
    ax.text(len(F9) - 0.45, T["sym"]["rtn"] + 0.6, "RTN sym %.1f" % T["sym"]["rtn"], ha="right", fontsize=7.5, color=VIOLET)
    ax.text(2 + 1.5 * w, T["sym_act"]["bos-1"] + 0.8, "%.1f" % T["sym_act"]["bos-1"], ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(xs); ax.set_xticklabels([l for _, l in F9], fontsize=8); ax.grid(axis="x", visible=False)
    ax.set_ylabel("mean % BPB increase (GPTQ, EN, .01)"); ax.set_ylim(0, 78); ax.legend(loc="upper left", fontsize=7.5, ncol=4, columnspacing=0.8)
    ax.set_title("(a) keeping the sink row wins in every setting", loc="left", fontsize=9.5, color=INK)
    ax = axs[1]
    for v, g in X7["diag"].items():
        if not v.startswith("gptq"):
            continue
        q = {"gptq": "asym", "gptq_act": "asym_act", "gptq_sym": "sym", "gptq_sym_act": "sym_act"}[v.split("|")[0]]
        col = dict((a, c) for a, _, c in QCL)[q]
        removed = v.split("|")[3] == "bos-1"; nosink = v.split("|")[3] == "mid"
        ax.plot(g["sat_down_l1_max"], g["mean_D"], "s" if removed else ("^" if nosink else "o"), color=col, ms=6.5,
                markeredgecolor=SURF)
    ax.plot([], [], "o", color=GRAY, label="sink row in the Hessian"); ax.plot([], [], "s", color=GRAY, label="sink row removed")
    ax.plot([], [], "^", color=GRAY, label="no start token")
    ax.set_xlabel("max column-norm ratio ||Wq[:,c]|| / ||W[:,c]||, layer-1 down_proj"); ax.set_ylabel("mean % BPB increase")
    ax.legend(loc="upper right", fontsize=7.5)
    ax.set_title("(b) column saturation is not the harm (Spearman %.2f)" % X7["spearman_gptq"]["D_vs_sat_down_l1"], loc="left",
                 fontsize=9.5, color=INK)
    fig.suptitle("Llama-3.2-1B: removing the start-token (sink) row hurts most exactly where toolkits remove it (act-order, symmetric)",
                 x=0.01, y=1.04, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig9_x7_toolkit_settings.png")); plt.close(fig)
print("figures:", sorted(os.listdir(OUT)))
