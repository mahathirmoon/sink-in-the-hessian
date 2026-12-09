# Preliminary "data collapse": calibration-deployment divergence vs measured harm (existing runs), 6 models.
import json, numpy as np, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
R = "<LOCAL>"
SURF, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
COL = {"Qwen3-0.6B": "#7fb3ec", "Qwen3-1.7B": "#2a78d6", "Qwen3-4B": "#1a4f99", "Llama-3.2-1B": "#eb6834", "Llama-3.2-3B": "#b8461a", "Llama-3.1-8B": "#7a2e10"}
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "figure.facecolor": SURF, "axes.facecolor": SURF,
                     "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
                     "savefig.facecolor": SURF, "savefig.dpi": 170})
src = {
 "Qwen3-0.6B": [("e3_damping/summary6.json", "Qwen-0.6B", [("EN","mid",0.01,"gptq|EN|0.01"),("EN","mid",0.1,"gptq|EN|0.1"),("BAL21","mid",0.01,"gptq|BAL21|0.01"),("BAL21","mid",0.1,"gptq|BAL21|0.1")])],
 "Llama-3.2-1B": [("e3_damping/summary6.json", "Llama-1B", [("EN","mid",0.01,"gptq|EN|0.01"),("EN","mid",0.1,"gptq|EN|0.1"),("BAL21","mid",0.01,"gptq|BAL21|0.01"),("BAL21","mid",0.1,"gptq|BAL21|0.1")]),
                  ("d3_bos/summary23.json", "Llama-1B-bos", [("EN","bos",0.01,"gptq|EN|0.01|bos"),("BAL21","bos",0.01,"gptq|BAL21|0.01|bos")])],
 "Qwen3-1.7B": [("e3_damping/summary6.json", "Qwen-1.7B", [("EN","mid",0.01,"gptq|EN|0.01"),("EN","mid",0.1,"gptq|EN|0.1"),("BAL21","mid",0.01,"gptq|BAL21|0.01"),("BAL21","mid",0.1,"gptq|BAL21|0.1")]),
                ("d3_bos/summary23.json", "Qwen-1.7B-bos", [("EN","bos",0.01,"gptq|EN|0.01|bos")])],
 "Llama-3.2-3B": [("e4b_scale/summary8.json", "Llama-3B", [("EN","mid",0.01,"gptq|EN|0.01"),("BAL21","mid",0.01,"gptq|BAL21|0.01")])],
 "Llama-3.1-8B": [("e8_llama8b/summary12.json", "Llama-8B", [("EN","mid",0.01,"gptq|EN|0.01"),("EN","mid",0.1,"gptq|EN|0.1"),("BAL21","mid",0.1,"gptq|BAL21|0.1")])],
 "Qwen3-4B": [("e4b_scale/summary8.json", "Qwen-4B", [("EN","mid",0.01,"gptq|EN|0.01"),("BAL21","mid",0.01,"gptq|BAL21|0.01")])],
}
pts = []
for t, lst in src.items():
    G = json.load(open(os.path.join(R, "final/g3_riemann/g3_%s.json" % t)))
    rows = {(r["lang"], r["cal"], r["cal_format"], r["damp"], r["dep_format"]): r for r in G["rows"]}
    for f, tag, cfgs in lst:
        S = json.load(open(os.path.join(R, f)))[tag]["variants"]
        for cal, cf, d, key in cfgs:
            for l, h in S[key]["diff"].items():
                r = rows.get((l, cal, cf, d, "bos"))
                if r:
                    pts.append((t, r["riem"], r["kbar"], h))
from collections import defaultdict
per = defaultdict(list)
for p in pts: per[p[0]].append(p)
for t, ps in per.items():
    print("%-13s n=%3d  rho(riem)=%.2f  rho(kbar)=%.2f" % (t, len(ps), spearmanr([p[1] for p in ps],[p[3] for p in ps])[0], spearmanr([p[2] for p in ps],[p[3] for p in ps])[0]))
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
for ax, (i, name, lg) in zip(axes, [(1, "Affine-invariant Riemannian distance (symmetric)", False), (2, "kappa-bar = mean generalized eigenvalue (one-sided)", True)]):
    x = np.array([p[i] for p in pts]); y = np.array([p[3] for p in pts])
    for t in COL:
        m = np.array([p[0] == t for p in pts])
        ax.scatter(x[m], y[m], s=18, color=COL[t], alpha=0.75, edgecolors="none", label=t)
    if lg:
        ax.set_xscale("log")
    ax.axhline(0, color=INK2, lw=1)
    ax.set_xlabel(name)
    ax.set_title("pooled Spearman %.2f (n = %d)" % (spearmanr(x, y)[0], len(x)), loc="left", fontsize=10, color=INK2)
    ax.tick_params(length=0)
axes[0].set_ylabel("GPTQ minus RTN degradation (pp)")
axes[1].legend(frameon=False, fontsize=8, loc="upper left")
fig.suptitle("Which calibration-deployment divergence tracks the harm? (6 models with harm data so far)", x=0.01, ha="left", fontsize=11.5, fontweight="bold")
fig.text(0.01, 0.01, "Each point: model x calibration (language, format, damping) x language. Attention-input statistics, layers 1, L/4, L/2.",
         fontsize=8, color=MUTED)
fig.tight_layout(rect=[0, 0.03, 1, 0.93])
fig.savefig(os.path.join(R, "final/g3_riemann/fig_collapse_preliminary.png"))
print("ok")
