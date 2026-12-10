# X5: does kappa-bar measured at the MLP down_proj input (where the start-token attention-sink spike lives) predict
# GPTQ-minus-RTN harm better than kappa-bar at the attention input (G3)? Run: python -I analyze_x5.py
import json, glob, os, sys
import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze_stats import skip_folder


def load_runs():
    runs = {}
    for f in sorted(glob.glob(os.path.join(HERE, "*", "*", "results_*.json"))):
        if skip_folder(f) or os.path.basename(os.path.dirname(f)).startswith("x"):
            continue
        R = json.load(open(f))
        if "nll_bits" not in R:          # diagnostics-only files (no FLORES grid)
            continue
        if os.path.basename(os.path.dirname(os.path.dirname(f))).startswith(("6_", "7_", "8_", "9_", "10_", "11_")):
            continue                     # this analysis was frozen on 20 Nov 2026, before groups 6_-11_ existed
        name = os.path.basename(f)[8:-5].rsplit("-", 1)[0]
        d = runs.setdefault(name, {"nll": {}, "langs": R["langs"]})
        for v, per in R["nll_bits"].items():
            d["nll"][v] = {l: np.array(x) for l, x in per.items()}
    return runs


def D(d, v, l):
    return 100 * (d["nll"][v][l].sum() / d["nll"]["base"][l].sum() - 1)


runs = load_runs()
pts = []          # (model, variant, lang, features..., harm)
spike_layers = {}
for f in sorted(glob.glob(os.path.join(HERE, "5_Not_in_Paper_Failed_Ideas/E07_NotInPaper_downproj_kbar_and_sink_spike", "x5_*.json"))):
    if os.path.basename(f) == "x5_analysis.json":     # this script's own output
        continue
    x = json.load(open(f)); m = x["tag"]
    if m not in runs or "rtn" not in runs[m]["nll"]:
        continue
    g = json.load(open(os.path.join(HERE, "5_Not_in_Paper_Failed_Ideas/E04_NotInPaper_Hessian_geometry_kbar_prediction", "g3_%s.json" % m)))
    G = {(r["lang"], r["cal"], r["cal_format"], r["damp"], r["dep_format"]): r["kbar"] for r in g["rows"]}
    X = {}
    for r in x["rows"]:
        X.setdefault((r["lang"], r["cal"], r["cal_format"], r["damp"], r["dep_format"]), {})[(r["site"], r["layer"])] = r["kbar"]
    sl = max(x["spike"], key=lambda k: x["spike"][k]["median"]); sl = int(sl)
    spike_layers[m] = (sl, x["spike"][str(sl)]["median"])
    d = runs[m]
    for v in d["nll"]:
        if not v.startswith("gptq|") or not v.endswith("d0") or "ENC4" in v:
            continue
        _, c, dmp, fm, _ = v.split("|")
        for l in d["langs"]:
            k = (l, c, fm, float(dmp), "bos")
            if k not in G or k not in X:
                continue
            xs = X[k]
            down_all = np.exp(np.mean([np.log(xs[("down", L)]) for L in x["layers"]]))
            attn_all = np.exp(np.mean([np.log(xs[("attn", L)]) for L in x["layers"]]))
            pts.append(dict(m=m, v=v, l=l, g3=G[k], down=down_all, attn=attn_all,
                            down_spike=xs[("down", sl)], attn_spike=xs[("attn", sl)], harm=D(d, v, l) - D(d, "rtn", l)))

feats = ["g3", "attn", "down", "down_spike", "attn_spike"]
out = {"spike_layer": spike_layers, "pooled": {}, "within": {}, "lomo": {}}
y = np.array([p["harm"] for p in pts])
print("spike layer per model (layer, median |x0|/median|x|):", {m: (s[0], round(s[1], 1)) for m, s in spike_layers.items()})
print("\npooled n=%d" % len(pts))
for f in feats:
    r = spearmanr([p[f] for p in pts], y)[0]; out["pooled"][f] = r
    print("  Spearman(%-10s, harm) = %+.3f" % (f, r))
ms = sorted(set(p["m"] for p in pts))
print("\nwithin-model Spearman (mean over %d models)" % len(ms))
for f in feats:
    rs = {m: spearmanr([p[f] for p in pts if p["m"] == m], [p["harm"] for p in pts if p["m"] == m])[0] for m in ms}
    out["within"][f] = dict(per_model=rs, mean=float(np.mean(list(rs.values()))))
    print("  %-10s mean %+.3f  | %s" % (f, np.mean(list(rs.values())), " ".join("%s %+.2f" % (m, r) for m, r in rs.items())))
print("\nleave-one-model-out (EN-mid .01; model mean harm ~ log model mean kbar)")
for f in feats:
    lvl = {}
    for m in ms:
        sel = [p for p in pts if p["m"] == m and p["v"] == "gptq|EN|0.01|mid|d0"]
        lvl[m] = (np.log(np.mean([p[f] for p in sel])), np.mean([p["harm"] for p in sel]))
    pr = {}
    for m in lvl:
        tr = [lvl[k] for k in lvl if k != m]
        a, b0 = np.polyfit([t[0] for t in tr], [t[1] for t in tr], 1)
        pr[m] = a * lvl[m][0] + b0
    r = spearmanr([lvl[m][1] for m in lvl], [pr[m] for m in lvl])[0]
    rr = spearmanr([lvl[m][0] for m in lvl], [lvl[m][1] for m in lvl])[0]
    out["lomo"][f] = dict(rho_heldout=r, rho_model_level=rr, models={m: [float(np.exp(lvl[m][0])), lvl[m][1], pr[m]] for m in lvl})
    print("  %-10s held-out rho %+.3f | model-level Spearman(kbar, harm) %+.3f" % (f, r, rr))
json.dump(out, open(os.path.join(HERE, "5_Not_in_Paper_Failed_Ideas/E07_NotInPaper_downproj_kbar_and_sink_spike", "x5_analysis.json"), "w"), indent=1, default=float)
