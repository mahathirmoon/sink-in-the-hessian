# 3D views: (1) the attention-sink spike in the GPTQ calibration space, (2) language clouds.
import json, sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

gdir, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
SURF, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
ORANGE, AQUA, GRAY = "#eb6834", "#1baf7a", "#a9a69c"
LCOL = {"en": "#2a78d6", "ru": "#8a5cd1", "hi": "#eb6834", "bn": "#d64545", "zh": "#e0a100", "es": "#1baf7a", "ta": "#7a4a1e", "sw": "#6b6b6b"}
LNAME = {"en": "English", "ru": "Russian", "hi": "Hindi", "bn": "Bangla", "zh": "Chinese", "es": "Spanish", "ta": "Tamil", "sw": "Swahili"}
MNAME = {"Llama-1B": "Llama-3.2-1B", "Qwen-1.7B": "Qwen3-1.7B"}
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9, "figure.facecolor": SURF, "savefig.facecolor": SURF,
                     "savefig.dpi": 170, "text.color": INK})


def slog(a, s):
    a = np.asarray(a) / s
    return np.sign(a) * np.log10(1 + np.abs(a))


def style(ax):
    ax.set_facecolor(SURF)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor(SURF)
        axis.pane.set_edgecolor(GRID)
        axis._axinfo["grid"]["color"] = GRID
        axis.label.set_color(INK2)
    ax.tick_params(colors=MUTED, labelsize=7)


tags = [t for t in ("Llama-1B", "Qwen-1.7B") if os.path.exists(os.path.join(gdir, "geom2_%s.json" % t))]
G = {t: json.load(open(os.path.join(gdir, "geom2_%s.json" % t))) for t in tags}

# ---- figure 1: the sink spike
for view, (elev, azim) in enumerate([(18, -60), (8, 20)]):
    fig = plt.figure(figsize=(6.2 * len(tags), 5.6))
    for c, t in enumerate(tags):
        sp = G[t]["spike3d"]
        s = sp["typical_norm"]
        ax = fig.add_subplot(1, len(tags), c + 1, projection="3d")
        style(ax)
        T, Cs, Bs = (slog(sp[k], s) for k in ("typical", "content_sink", "bos_sink"))
        ax.scatter(T[:, 0], T[:, 1], T[:, 2], s=4, c=GRAY, alpha=0.35, depthshade=False, label="ordinary tokens")
        ax.scatter(Cs[:, 0], Cs[:, 1], Cs[:, 2], s=46, c=ORANGE, edgecolors=SURF, linewidths=0.8, depthshade=False,
                   label="first token of a mid-text window")
        ax.scatter(Bs[:, 0], Bs[:, 1], Bs[:, 2], s=70, c=AQUA, marker="D", edgecolors=SURF, linewidths=0.8, depthshade=False,
                   label="start token (BOS)")
        sh = sp["eig_share"]
        ax.set_xlabel("direction 1 (%.1f%%)" % (100 * sh[0]), fontsize=8)
        ax.set_ylabel("direction 2 (%.1f%%)" % (100 * sh[1]), fontsize=8)
        ax.set_zlabel("direction 3 (%.1f%%)" % (100 * sh[2]), fontsize=8)
        ax.view_init(elev=elev, azim=azim)
        ratio = G[t]["first_token_ratio"][str(sp["layer"])]
        ax.set_title("%s, layer %d down_proj input\nfirst token = %.0fx an ordinary token" % (MNAME[t], sp["layer"], ratio),
                     fontsize=10, color=INK2, loc="left")
        if c == 0:
            ax.legend(loc="upper left", frameon=False, fontsize=8)
    fig.suptitle("The attention sink in the GPTQ calibration space (top three directions of the calibration matrix)",
                 x=0.01, ha="left", fontsize=11.5, fontweight="bold")
    fig.text(0.01, 0.01, "Axes: signed log10(1 + |coordinate| / mean ordinary-token norm). Percentages = share of the calibration matrix.",
             fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=[0, 0.03, 1, 0.93])
    fig.savefig(os.path.join(out, "fig3d_sink_spike_view%d.png" % (view + 1)))
    plt.close(fig)

# ---- figure 2: language clouds (one point = one FLORES passage, mean activation)
for view, (elev, azim) in enumerate([(20, -55), (12, 35)]):
    fig = plt.figure(figsize=(6.2 * len(tags), 5.6))
    for c, t in enumerate(tags):
        L3 = G[t]["lang3d"]
        Z = np.asarray(L3["passage_means"])
        lab = np.asarray(L3["passage_labels"])
        ax = fig.add_subplot(1, len(tags), c + 1, projection="3d")
        style(ax)
        for l in LCOL:
            m = lab == l
            ax.scatter(Z[m, 0], Z[m, 1], Z[m, 2], s=16, c=LCOL[l], alpha=0.8, depthshade=False, label=LNAME[l])
            cen = Z[m].mean(0)
            ax.text(cen[0], cen[1], cen[2], " " + LNAME[l], fontsize=8, color=INK2)
        v = L3["var"]
        ax.set_xlabel("PC1 (%.0f%%)" % (100 * v[0]), fontsize=8)
        ax.set_ylabel("PC2 (%.0f%%)" % (100 * v[1]), fontsize=8)
        ax.set_zlabel("PC3 (%.0f%%)" % (100 * v[2]), fontsize=8)
        ax.view_init(elev=elev, azim=azim)
        ax.set_title("%s, layer %d attention input" % (MNAME[t], L3["layer"]), fontsize=10, color=INK2, loc="left")
        if c == len(tags) - 1:
            ax.legend(loc="upper right", frameon=False, fontsize=7.5, ncol=2)
    fig.suptitle("Where languages sit in activation space (one point = one parallel FLORES passage)", x=0.01, ha="left",
                 fontsize=11.5, fontweight="bold")
    fig.text(0.01, 0.01, "Same 60 passages in every language; mean activation per passage; PCA over all eight languages.",
             fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=[0, 0.03, 1, 0.93])
    fig.savefig(os.path.join(out, "fig3d_language_clouds_view%d.png" % (view + 1)))
    plt.close(fig)
print("ok")
