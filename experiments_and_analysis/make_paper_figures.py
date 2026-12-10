"""Draws the five figures of the paper from the result and analysis files in this folder:
fig_glance (Figure 1), fig_hero (Figure 2), fig_verdict (Figure 3), fig_dissociation (Figure 4) and
fig_per_language (Figure 5). Writes PDF and PNG files to paper_figures/.
Run: python -I make_paper_figures.py   (needs matplotlib; PDFs carry no creation date, so reruns are byte-identical)
Colours: navy (keep) / coral (omit) / teal / slate, fixed roles, never cycled."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = HERE
OUT = os.path.join(HERE, "paper_figures")
os.makedirs(OUT, exist_ok=True)
PDF_META = {"CreationDate": None}   # no timestamp: the same input gives the same bytes
ORANGE, BLUE, GREEN, INK, MUTED, GRID = "#E76F51", "#1D3557", "#2A9D8F", "#222222", "#666666", "#DDDDDD"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": INK, "axes.linewidth": 0.6, "pdf.fonttype": 42})


def fig_dissociation():
    """Script disparity (non-Latin minus Latin) of extra damage over RTN, per model, under three calibrations."""
    q2 = json.load(open(os.path.join(EXP, "analysis_start_token_effect_by_script.json")))["Q2"]
    rows = [r for r in q2 if r["group"] == "native"] + [r for r in q2 if r["group"] != "native"]
    series = [("standard", "omit (English)", ORANGE), ("start", "keep (English)", BLUE),
              ("lang21", "omit (21 languages)", GREEN)]
    from matplotlib.transforms import blended_transform_factory
    fig, ax = plt.subplots(figsize=(3.1, 2.1))
    h = 0.26
    heads = {0: "Native start token", 5: "Qwen (no default start token)"}   # each group gets its own header row
    ys, labels, hy, y = [], [], [], 0.0
    for i, r in enumerate(rows):
        if i in heads:
            y += 0.3 if i else 0.0
            hy.append((y, heads[i])); y += 0.95
        ys.append(y); labels.append(r["model"]); y += 1.0
    for j, (k, lab, col) in enumerate(series):
        ax.barh([yy + (j - 1) * h for yy in ys], [r[k] for r in rows], height=h - 0.03, color=col, label=lab,
                edgecolor="white", linewidth=0.6)
    ax.axvline(0, color=INK, linewidth=0.7)
    ax.set_yticks(ys); ax.set_yticklabels(labels); ax.set_ylim(y - 0.45, -0.5)   # inverted: first group on top
    ax.set_xlabel("Script gap: non-Latin minus Latin (points)")
    ax.xaxis.grid(True, color=GRID, linewidth=0.5); ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    handles, names = ax.get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=7,
               handlelength=1.2, columnspacing=0.9)
    fig.tight_layout(pad=0.2, rect=(0, 0, 1, 0.9))                      # top band reserved for the legend
    tr = blended_transform_factory(fig.transFigure, ax.transData)       # x: figure edge, y: header row
    for yy, txt in hy:
        ax.text(0.012, yy, txt, transform=tr, ha="left", va="center", fontsize=6.8, color=MUTED, style="italic",
                bbox=dict(fc="white", ec="none", pad=0.4), zorder=5)
    fig.savefig(os.path.join(OUT, "fig_dissociation.pdf"), metadata=PDF_META); fig.savefig(os.path.join(OUT, "fig_dissociation.png"), dpi=200)
    plt.close(fig)


NAMES = {"ta": "Tamil", "bn": "Bangla", "te": "Telugu", "th": "Thai", "ko": "Korean", "ur": "Urdu", "sw": "Swahili",
         "ar": "Arabic", "fa": "Persian", "hi": "Hindi", "tr": "Turkish", "vi": "Vietnamese", "yo": "Yoruba",
         "id": "Indonesian", "ru": "Russian", "ja": "Japanese", "fr": "French", "de": "German", "zh": "Chinese",
         "en": "English", "es": "Spanish"}


def fig_per_language():
    """Native models: each language's start-token benefit relative to the model's mean benefit (English cal., d=0.01)."""
    q4 = json.load(open(os.path.join(EXP, "analysis_start_token_effect_by_script.json")))["Q4"]
    VERM, GREY = "#2A9D8F", "#8C8C8C"
    fig, ax = plt.subplots(figsize=(3.1, 3.3))
    ys = list(range(len(q4)))
    for y, r in zip(ys, q4):
        col = GREY if r["latin"] else VERM
        ax.plot([r["min_ratio"], r["max_ratio"]], [y, y], color=col, alpha=0.35, linewidth=1.0, solid_capstyle="round")
        ax.plot(r["mean_ratio"], y, "o", color=col, markersize=4.2, markeredgecolor="white", markeredgewidth=0.6)
    ax.axvline(1.0, color=INK, linewidth=0.6, linestyle=(0, (3, 2)))
    ax.set_yticks(ys)
    ax.set_yticklabels([NAMES[r["lang"]] for r in q4])
    for t, r in zip(ax.get_yticklabels(), q4):
        if r["lang"] == "bn":
            t.set_fontweight("bold")
    ax.invert_yaxis()
    ax.set_xlabel("Start-token benefit / model's mean benefit")
    ax.xaxis.grid(True, color=GRID, linewidth=0.5); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=7)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", linestyle="", color=VERM, markersize=4.2, label="non-Latin script"),
         Line2D([], [], marker="o", linestyle="", color=GREY, markersize=4.2, label="Latin script")]
    ax.legend(handles=h, loc="lower right", frameon=False, fontsize=7, handletextpad=0.3)
    fig.tight_layout(pad=0.2)
    fig.savefig(os.path.join(OUT, "fig_per_language.pdf"), metadata=PDF_META); fig.savefig(os.path.join(OUT, "fig_per_language.png"), dpi=200)
    plt.close(fig)


def fig_verdict():
    """Same quantized models, four rulers. Omit (no start token) vs keep (start token), English calibration, d = 0.01,
    three Llama base models of the main grid. Orange = without start token, blue = with it (as in Figure 2)."""
    import glob
    import numpy as np
    models = [("Llama-3.2-1B", "1B", "o"), ("Llama-3.2-3B", "3B", "s"), ("Llama-3.1-8B", "8B", "^")]
    keys = {"omit": "gptq|EN|0.01|mid|d0", "keep": "gptq|EN|0.01|bos|d0"}
    data = {}
    for m, _, _ in models:
        f = [x for x in glob.glob(os.path.join(EXP, "1_*", "*", "results_%s-A.json" % m)) if "PARTIAL" not in x][0]
        R = json.load(open(f)); A, W, L = R["nll_bits"], R["wikitext_ppl"], R["langs"]
        dl = lambda k, l: 100 * (np.sum(A[k][l]) / np.sum(A["base"][l]) - 1)
        data[m] = {c: dict(std=W[k][0], dep=W[k][1], D=float(np.mean([dl(k, l) for l in L])), bn=dl(k, "bn"))
                   for c, k in keys.items()}
    panels = [("std", "Standard WikiText-2", "no start token in any window", "log", "wrong pick: omit", False),
              ("dep", "Deployed WikiText-2", "start token in every window", "linear", "right pick: keep", True),
              ("D", "FLORES, 21 languages", "damage D (%)", "linear", "best: keep", True),
              ("bn", "Bangla", "damage D (%)", "linear", "best: keep", True)]
    fig, axes = plt.subplots(1, 4, figsize=(6.3, 2.05), gridspec_kw=dict(wspace=0.55))
    for ax, (key, title, sub, scale, verdict, right) in zip(axes, panels):
        for m, short, mk in models:
            y0, y1 = data[m]["omit"][key], data[m]["keep"][key]
            ax.plot([0, 1], [y0, y1], color="#9A9A9A", linewidth=1.1, zorder=1, solid_capstyle="round")
            ax.scatter([0], [y0], s=26, marker=mk, color=ORANGE, edgecolor="white", linewidth=0.7, zorder=3)
            ax.scatter([1], [y1], s=26, marker=mk, color=BLUE, edgecolor="white", linewidth=0.7, zorder=3)
        ax.set_yscale(scale)
        ax.set_xlim(-0.35, 1.55); ax.set_xticks([0, 1]); ax.set_xticklabels(["omit", "keep"], fontsize=7.5)
        ax.get_xticklabels()[0].set_color(ORANGE); ax.get_xticklabels()[1].set_color(BLUE)
        for t in ax.get_xticklabels():
            t.set_fontweight("bold")
        ax.tick_params(axis="x", length=0, pad=2); ax.tick_params(axis="y", labelsize=6.5, length=2, color=MUTED)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.yaxis.grid(True, color=GRID, linewidth=0.5, which="major"); ax.set_axisbelow(True)
        ax.set_title(title, fontsize=8, fontweight="bold", color=INK, pad=13, loc="left", x=-0.25)
        ax.text(-0.25, 1.035, sub, transform=ax.transAxes, fontsize=6.3, color=MUTED, ha="left", va="bottom",
                style="italic")
        ax.text(0.5, -0.17, verdict, transform=ax.transAxes, ha="center",
                va="top", fontsize=7, fontweight="bold", color=INK if right else "#B23A2E")
    # panel a: the shock values as one stacked label (1B and 3B differ by 4%, so separate labels would collide)
    a = axes[0]
    a.set_ylim(5, 30000)
    order = sorted(models, key=lambda t: -data[t[0]]["keep"]["std"])
    a.text(1.12, 5200, "\n".join("{:,.0f} {}".format(data[m]["keep"]["std"], s) for m, s, _ in order), fontsize=6.1,
           color=INK, va="center", ha="left", linespacing=1.25)
    a.text(0.5, 0.97, "“keep looks broken”", transform=a.transAxes, ha="center", va="top", fontsize=6.5,
           color="#B23A2E", style="italic")
    # model names at the keep end; names whose points nearly coincide share one label
    for ax, key in zip(axes[1:], ("dep", "D", "bn")):
        ys = sorted(((data[m]["keep"][key], short) for m, short, _ in models), reverse=True)
        lo, hi = ax.get_ylim(); gap = 0.07 * (hi - lo); groups = []
        for y, short in ys:
            if groups and abs(groups[-1][0][-1] - y) < gap:
                groups[-1][0].append(y); groups[-1][1].append(short)
            else:
                groups.append(([y], [short]))
        for vals, names in groups:
            ax.text(1.12, float(np.mean(vals)), ", ".join(names), fontsize=6.3, color=INK, va="center", ha="left")
    b = axes[3]
    b.annotate("halved", xy=(0.5, (data["Llama-3.2-1B"]["omit"]["bn"] + data["Llama-3.2-1B"]["keep"]["bn"]) / 2),
               xytext=(0.62, 0.86), textcoords=b.transAxes, fontsize=6.5, color=INK, style="italic",
               arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.5))
    fig.subplots_adjust(left=0.07, right=0.985, top=0.80, bottom=0.2)
    fig.savefig(os.path.join(OUT, "fig_verdict.pdf"), metadata=PDF_META); fig.savefig(os.path.join(OUT, "fig_verdict.png"), dpi=220)
    plt.close(fig)
    return data


def fig_hero():
    """Figure 1. (a) what GPTQ sees: calibration windows with/without the start token S;
    (b) what it protects: sink error per layer, Llama-3.2-1B MLP down projection (E12);
    (c) who pays: damage per language without vs with the start token, mean over the five native models (main grid)."""
    import glob
    import numpy as np
    from matplotlib.patches import FancyBboxPatch
    LATIN = {"en", "es", "fr", "de", "tr", "vi", "id", "sw", "yo"}
    NAMES = dict(en="English", ru="Russian", hi="Hindi", bn="Bangla", sw="Swahili", zh="Chinese", es="Spanish",
                 fr="French", de="German", ar="Arabic", ja="Japanese", ko="Korean", tr="Turkish", vi="Vietnamese",
                 id="Indonesian", fa="Persian", ur="Urdu", ta="Tamil", te="Telugu", th="Thai", yo="Yoruba")
    DEL, RTNC = "#6C757D", "#ADB5BD"
    plt.rcParams["mathtext.fontset"] = "stix"
    fig = plt.figure(figsize=(6.3, 2.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.95, 1.3, 1.2], wspace=0.36, left=0.008, right=0.995, top=0.83,
                          bottom=0.14)
    TY, SY = 0.955, 0.895                                       # figure-level y of panel titles / subtitles

    def title(axis, letter, text, sub, dx=0.0):
        x = axis.get_position().x0 + dx
        fig.text(x, TY, letter + "  " + text, fontsize=8.6, fontweight="bold", color=INK, va="center")
        fig.text(x, SY, sub, fontsize=6.3, color=MUTED, style="italic", va="center")
    # ---- (a) calibration windows: omit / keep / delete
    ax = fig.add_subplot(gs[0]); ax.set_xlim(0, 10); ax.set_ylim(0, 10.2); ax.axis("off")
    title(ax, "a", "Calibration windows", "3 of 160 windows; S = start token", dx=0.006)

    def grid(ytop, label, colr, mode, formula):
        ax.text(0.1, ytop, label, fontsize=7.6, fontweight="bold", color=colr, va="center")
        ax.text(2.35, ytop, formula, fontsize=7.6, color=INK, va="center")
        for r in range(3):
            for c in range(9):
                x0, y0 = 0.1 + c * 1.06, ytop - 1.05 - r * 0.62
                if c == 0 and mode == "keep":
                    fc, ec, ls = BLUE, "none", "-"
                elif c == 0 and mode == "delete":
                    fc, ec, ls = "white", BLUE, (0, (2, 1.5))
                else:
                    fc, ec, ls = "#E6E6E6", "none", "-"
                ax.add_patch(FancyBboxPatch((x0, y0), 0.84, 0.46, boxstyle="round,pad=0,rounding_size=0.13",
                                            fc=fc, ec=ec, linewidth=0.8, linestyle=ls))
                if c == 0 and mode != "omit":
                    ax.text(x0 + 0.42, y0 + 0.23, "S", fontsize=5.6, fontweight="bold", ha="center", va="center",
                            color="white" if mode == "keep" else BLUE)
    grid(9.55, "omit", ORANGE, "omit", r"$H = G_b + \Sigma_i\, s_i^{\prime} s_i^{\prime\top}$")
    grid(6.15, "keep", BLUE, "keep", r"$H = G_b + n\,ss^{\top}$")
    grid(2.75, "delete", DEL, "delete", r"$H = G_b$  (row 0 dropped)")
    # ---- (b) sink error per layer
    E = json.load(open(glob.glob(os.path.join(EXP, "3_*", "E12*", "results_*x6.json"))[0]))["x6"]["d3_start_err"]
    bx = fig.add_subplot(gs[1]); L = np.arange(0, 16)
    lines = [("gptq|EN|0.01|bos-1|d0", DEL, "-", 1.3), ("rtn", RTNC, (0, (3, 2)), 1.1),
             ("gptq|EN|0.01|mid|d0", ORANGE, "-", 1.7), ("gptq|EN|0.01|bos|d0", BLUE, "-", 2.0)]
    for k, col, ls, lw in lines:
        bx.plot(L, np.array(E[k]["down"]), color=col, linestyle=ls, linewidth=lw, solid_capstyle="round",
                zorder=4 if col == BLUE else 3)
    lab = dict(fontsize=6.6, color=INK, va="center")
    bx.text(8.3, 0.1015, "delete", ha="center", **lab)
    bx.text(5.6, 0.0475, "RTN", ha="center", **lab)
    bx.text(12.75, 0.0935, "omit", ha="right", fontweight="bold", **lab)
    bx.text(7.0, 0.0115, "keep", ha="center", fontweight="bold", **lab)
    bx.set_xlim(-0.5, 15.5); bx.set_ylim(0, 0.108); bx.set_xticks([0, 4, 8, 12, 15])
    bx.set_xlabel("layer of Llama-3.2-1B (MLP output projection)", fontsize=6.4, labelpad=1)
    bx.tick_params(labelsize=6.3, length=2, color=MUTED)
    for sp in ("top", "right"):
        bx.spines[sp].set_visible(False)
    bx.yaxis.grid(True, color=GRID, linewidth=0.5); bx.set_axisbelow(True)
    title(bx, "b", "Sink-direction error per layer", r"relative error $\|(\hat W-W)s\|\,/\,\|Ws\|$, $s$ = start-token input", dx=-0.03)
    # ---- (c) per-language damage, mean over native models
    NAT = ["Llama-3.2-1B", "Gemma-2-2B", "Llama-3.2-3B", "Mistral-7B", "Llama-3.1-8B"]
    Dm = {"omit": {}, "keep": {}}
    for m in NAT:
        f = [x for x in glob.glob(os.path.join(EXP, "1_*", "*", "results_%s-A.json" % m)) if "PARTIAL" not in x][0]
        R = json.load(open(f)); A = R["nll_bits"]
        for c, k in (("omit", "gptq|EN|0.01|mid|d0"), ("keep", "gptq|EN|0.01|bos|d0")):
            for l in R["langs"]:
                Dm[c].setdefault(l, []).append(100 * (np.sum(A[k][l]) / np.sum(A["base"][l]) - 1))
    langs = sorted(Dm["omit"], key=lambda l: np.mean(Dm["omit"][l]))
    cx = fig.add_subplot(gs[2])
    for i, l in enumerate(langs):
        o, kk = np.mean(Dm["omit"][l]), np.mean(Dm["keep"][l])
        cx.plot([kk, o], [i, i], color="#C8C8C8", linewidth=1.6, solid_capstyle="round", zorder=1)
        cx.scatter([o], [i], s=13, color=ORANGE, zorder=3, edgecolor="white", linewidth=0.4)
        cx.scatter([kk], [i], s=13, color=BLUE, zorder=3, edgecolor="white", linewidth=0.4)
    cx.set_yticks(range(len(langs)))
    cx.set_yticklabels([NAMES[l] for l in langs], fontsize=5.6)
    for t, l in zip(cx.get_yticklabels(), langs):
        if l == "bn":
            t.set_fontweight("bold"); t.set_fontsize(6.6)
        t.set_color(INK if l not in LATIN else MUTED)
    cx.set_ylim(-0.7, len(langs) - 0.3)
    cx.tick_params(axis="y", length=0, pad=1.5); cx.tick_params(axis="x", labelsize=6.3, length=2, color=MUTED)
    cx.set_xlabel("damage $D$ (%), mean of 5 native models", fontsize=6.4, labelpad=1)
    for s in ("top", "right", "left"):
        cx.spines[s].set_visible(False)
    cx.xaxis.grid(True, color=GRID, linewidth=0.5); cx.set_axisbelow(True)
    ib = langs.index("bn")
    cx.axhspan(ib - 0.5, ib + 0.5, color="#FFF1CC", zorder=0, linewidth=0)
    title(cx, "c", "FLORES damage per language", "English calibration; dark names = non-Latin script", dx=-0.075)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", linestyle="", color=ORANGE, markersize=3.6, label="omit"),
         Line2D([], [], marker="o", linestyle="", color=BLUE, markersize=3.6, label="keep")]
    cx.legend(handles=h, loc="lower right", frameon=False, fontsize=6.4, handletextpad=0.1, borderaxespad=0.1)
    fig.savefig(os.path.join(OUT, "fig_hero.pdf"), metadata=PDF_META); fig.savefig(os.path.join(OUT, "fig_hero.png"), dpi=220)
    plt.close(fig)
    return {l: (float(np.mean(Dm["omit"][l])), float(np.mean(Dm["keep"][l]))) for l in langs}


def fig_glance():
    """Page-1 figure: the study as three steps (calibrate -> what GPTQ protects -> evaluate), one headline number
    per step, and the takeaway. Numbers: 15 models (12 + 3 held-out, Setup); 93-97% / <=15% (Table rq1a); the
    Llama-base line of analysis_evaluation_protocol_ranking.txt (13 cases, standard right 0, start right 13,
    mean cost 11.60). Drawn in point units: 1 data unit = 1 pt."""
    import re
    from matplotlib.patches import FancyBboxPatch
    plt.rcParams["mathtext.fontset"] = "stix"
    txt = open(os.path.join(EXP, "analysis_evaluation_protocol_ranking.txt")).read()
    m = re.search(r"Llama base only\s+cells\s+(\d+) \| standard right\s+(\d+) \| start right\s+(\d+) \| "
                  r"mean cost of standard pick ([\d.]+)", txt)
    n_cases, n_std, n_dep, cost = int(m.group(1)), int(m.group(2)), int(m.group(3)), float(m.group(4))
    DEL, CARD, PALE = "#6C757D", "#F3F5F8", "#D9DDE3"
    W, H = 3.03 * 72, 3.05 * 0.78 * 72
    fig = plt.figure(figsize=(W / 72, H / 72))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    rend = fig.canvas.get_renderer()

    def box(x, y, w, h, fc, ec="none", ls="-", lw=0.8, r=2.0, z=1):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=%g" % r, fc=fc, ec=ec,
                                    linestyle=ls, linewidth=lw, zorder=z))

    def width(t):
        return t.get_window_extent(rend).width * 72 / fig.dpi

    ROW, GAP, TOP, L, SX, SW = 45.5, 4.5, 1.0, 1.0, 146.0, 69.0

    def card(i, name, sub, big, small, col, tint):
        y = TOP + i * (ROW + GAP)
        box(L, y, W - 2 * L, ROW, CARD, r=3.5)
        ax.plot(11.0, y + 9.0, "o", markersize=10.5, color=INK, zorder=5, markeredgewidth=0)
        ax.text(11.0, y + 9.2, str(i + 1), color="white", fontsize=6.8, fontweight="bold", ha="center",
                va="center", zorder=6)
        t = ax.text(20.0, y + 9.0, name, fontsize=8.2, fontweight="bold", color=INK, va="center")
        ax.text(20.0 + width(t) + 4.0, y + 9.4, sub, fontsize=6.0, color=MUTED, style="italic", va="center")
        if big is None:                                           # step 1 has no number panel
            return y
        box(SX, y + 4.0, SW, ROW - 8.0, tint, r=2.5, z=2)
        ax.text(SX + SW / 2, y + 17.0, big, fontsize=12.8, fontweight="bold", color=col, ha="center",
                va="center", zorder=3)
        ax.text(SX + SW / 2, y + 32.0, small, fontsize=5.9, color=INK, ha="center", va="center",
                linespacing=1.2, zorder=3)
        return y

    # 1 calibrate: three ways a window can begin
    y = card(0, "Calibrate", "how does each window begin?", None, None, INK, None)
    MX, MG = 7.5, 5.0                                             # left edge, gap; three cards span the row
    MW = (W - 2 * MX - 2 * MG) / 3
    for k, (lab, col, mode, who) in enumerate((("omit", ORANGE, "omit", "GPTQ ref., HF"),
                                               ("keep", BLUE, "keep", "llm-compressor"),
                                               ("delete", DEL, "delete", "GPTQModel \u201926"))):
        x0, y0, h0 = MX + k * (MW + MG), y + 16.0, 25.5
        box(x0, y0, MW, h0, "white", ec=col, lw=0.9, r=2.4, z=2)  # border in the method's colour
        ax.text(x0 + MW / 2, y0 + 5.6, lab, fontsize=7.4, fontweight="bold", color=col, ha="center",
                va="center", zorder=4)
        n, tw, tg = 6, 7.0, 1.5
        tx = x0 + (MW - (n * tw + (n - 1) * tg)) / 2
        for c in range(n):
            xs = tx + c * (tw + tg)
            if c == 0 and mode == "keep":
                box(xs, y0 + 9.6, tw, 6.4, BLUE, r=1.2, z=4)
            elif c == 0 and mode == "delete":
                box(xs, y0 + 9.6, tw, 6.4, "white", ec=BLUE, ls=(0, (1.6, 1.0)), lw=0.7, r=1.2, z=4)
            else:
                box(xs, y0 + 9.6, tw, 6.4, PALE, r=1.2, z=4)
            if c == 0 and mode != "omit":
                ax.text(xs + tw / 2, y0 + 13.0, "S", fontsize=5.0, fontweight="bold", ha="center", va="center",
                        color="white" if mode == "keep" else BLUE, zorder=5)
        ax.text(x0 + MW / 2, y0 + 20.6, who, fontsize=6.0, color=MUTED, ha="center", va="center", zorder=4)
    # 2 what GPTQ sees
    y = card(1, "GPTQ sees", "what does it protect?", "93\u201397%",
             "of the sink-row benefit;\nrandom row \u2264 15%", BLUE, "#E3E9F2")
    ax.text(9.0, y + 20.5, "S is the same in every window, so it adds", fontsize=6.3, color=INK, va="center")
    ax.text(9.0, y + 29.5, r"one exact term:  $H = G_b + c\,ss^{\top}$", fontsize=7.4, color=INK, va="center")
    ax.text(9.0, y + 38.5, r"GPTQ then protects the sink direction $s$", fontsize=6.3, color=INK, va="center")
    # 3 evaluate
    y = card(2, "Evaluate", "right pick in %d Llama base cases" % n_cases, "+%.1f" % cost,
             "points of extra damage\nfrom the standard pick", ORANGE, "#FBE3DB")
    for j, (lab, k, col) in enumerate((("standard: stream windows, no S", n_std, ORANGE),
                                       ("deployment-matched: S in every window", n_dep, BLUE))):
        yb = y + 25.0 + j * 12.0
        ax.text(9.0, yb - 5.6, lab, fontsize=6.0, color=INK, va="center")
        box(9.0, yb - 2.3, 104.0, 4.6, PALE, r=1.6, z=3)
        if k > 0:
            box(9.0, yb - 2.3, 104.0 * k / n_cases, 4.6, col, r=1.6, z=4)
        ax.text(117.0, yb, "%d/%d" % (k, n_cases), fontsize=6.8, fontweight="bold",
                color=BLUE if k else ORANGE, va="center")
    # takeaway
    yt = TOP + 3 * (ROW + GAP)
    box(L, yt, W - 2 * L, H - yt - 1.0, BLUE, r=3.5)
    ax.text(W / 2, yt + (H - yt - 1.0) / 2, "Calibrate and evaluate with inputs that begin as at deployment",
            fontsize=6.9, fontweight="bold", color="white", ha="center", va="center")
    fig.savefig(os.path.join(OUT, "fig_glance.pdf"), metadata=PDF_META); fig.savefig(os.path.join(OUT, "fig_glance.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    fig_glance()
    fig_dissociation()
    fig_per_language()
    fig_verdict()
    fig_hero()
    print("ok")
