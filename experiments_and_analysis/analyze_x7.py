# X7 toolkit settings (Llama-3.2-1B, GPTQ English Wikipedia, damping 0.01, sample set d0). Question: does the start-token
# (sink) row conclusion hold under act-order (desc_act) and the symmetric 4-bit grid, the settings in which GPTQModel users
# reported failures with the sink row kept?  Run: python -I analyze_x7.py -> x7_analysis.json
#   qc asym (= main engine, anchors bit-identical to X1/X6), asym_act, sym, sym_act; formats mid, bos, bos-1, midB, midA0.25;
#   baselines rtn (asymmetric grid) for asym/asym_act and rtn_sym (symmetric grid) for sym/sym_act.
#   (a) mean D per qc x format, share of the format gain recovered by the start-token row;
#   (b) two-level bootstrap contrasts inside every qc (same bootstrap as the main grid) + act-order and grid effects;
#   (c) diagnostics: d3 start-row weight error, d4 attention mass on key 0 (loss vs the 16-bit model), d5 column saturation
#       ||W_q[:, c]|| / ||W[:, c]|| at the layer-1 down_proj (where the massive activation forms), Spearman links to mean D.
import json, os, sys
import numpy as np
from scipy.stats import spearmanr
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_stats as A

R = {k: json.load(open(os.path.join(HERE, "3_Mechanism_and_Toolkit_Settings/E13_Act-order_and_symmetric_quantization_Llama-3.2-1B", "results_Llama-3.2-1B-%s.json" % k))) for k in ("x7a", "x7b")}
L = R["x7a"]["langs"]
assert R["x7b"]["langs"] == L
nll = {}
for k, r in R.items():
    for v, p in r["nll_bits"].items():
        arr = {l: np.array(p[l]) for l in L}
        if v in nll:                                   # base (and nothing else) is in both files: must be identical
            assert all(np.array_equal(nll[v][l], arr[l]) for l in L), v
        nll[v] = arr
d = {"langs": L, "nll": nll}
QC = {"asym": "gptq", "asym_act": "gptq_act", "sym": "gptq_sym", "sym_act": "gptq_sym_act"}
RTN = {"asym": "rtn", "asym_act": "rtn", "sym": "rtn_sym", "sym_act": "rtn_sym"}
FM = ["mid", "bos", "bos-1", "midB", "midA0.25"]
K = lambda q, f: "%s|EN|0.01|%s|d0" % (QC[q], f)
mD = lambda v: float(np.mean([A.D_lang(d, v, l) for l in L]))
KEY = "Llama-3.2-1B-x7"
out = {"mean_D": {v: mD(v) for v in nll if v != "base"}, "table": {}, "contrasts": {}, "borderline": {}}

print("== X7 Llama-3.2-1B: mean D (lower is better)")
print("  %-9s %7s %7s %7s %7s %9s %7s | row share midB, midA0.25" % ("qc", "mid", "bos", "bos-1", "midB", "midA0.25", "RTN"))
for q in QC:
    t = {f: mD(K(q, f)) for f in FM}
    t["rtn"] = mD(RTN[q])
    gap = t["mid"] - t["bos"]
    t["row_share_midB"] = (t["mid"] - t["midB"]) / gap if abs(gap) > 1e-9 else None
    t["row_share_midA0.25"] = (t["mid"] - t["midA0.25"]) / gap if abs(gap) > 1e-9 else None
    out["table"][q] = t
    print("  %-9s %7.2f %7.2f %7.2f %7.2f %9.2f %7.2f | %s, %s" % (
        q, t["mid"], t["bos"], t["bos-1"], t["midB"], t["midA0.25"], t["rtn"],
        "%.2f" % t["row_share_midB"] if t["row_share_midB"] is not None else "-",
        "%.2f" % t["row_share_midA0.25"] if t["row_share_midA0.25"] is not None else "-"))

CON = []
for q in QC:
    CON += [(q, "bos-1 - bos", K(q, "bos-1"), K(q, "bos")), (q, "mid - bos", K(q, "mid"), K(q, "bos")),
            (q, "midB - bos", K(q, "midB"), K(q, "bos")), (q, "midA0.25 - bos", K(q, "midA0.25"), K(q, "bos")),
            (q, "bos - RTN", K(q, "bos"), RTN[q]), (q, "mid - RTN", K(q, "mid"), RTN[q]), (q, "bos-1 - RTN", K(q, "bos-1"), RTN[q])]
for f in FM:
    CON += [("act-order (asym grid)", "%s: act - no act" % f, K("asym_act", f), K("asym", f)),
            ("act-order (sym grid)", "%s: act - no act" % f, K("sym_act", f), K("sym", f)),
            ("grid (no act-order)", "%s: sym - asym" % f, K("sym", f), K("asym", f))]
CON += [("grid", "rtn_sym - rtn", "rtn_sym", "rtn")]
print("\n== two-level bootstrap contrasts (mean over 21 languages of D difference; * = 95% CI excludes 0)")
for grp, name, a, b in CON:
    p, lo, hi = A.two_level(d, a, b, key=KEY)
    out["contrasts"].setdefault(grp, {})[name] = [p, lo, hi]
    bl = A.borderline(d, a, b, KEY, lo, hi)
    if bl:
        out["borderline"]["%s | %s" % (grp, name)] = bl
    print("  %-22s %-22s %+7.2f [%+7.2f, %+7.2f] %s %s" % (grp, name, p, lo, hi, "*" if lo > 0 or hi < 0 else "", bl or ""))

# (c) diagnostics: every variant has d3/d4/d5 in the file that produced it; base is in both (d4 of the 16-bit model)
X = {}
for k, r in R.items():
    for name in ("d3_start_err", "d4_sink", "d5_sat"):
        for v, val in r["x7"][name].items():
            X.setdefault(v, {})[name] = val
base_sink = np.array(R["x7a"]["x7"]["d4_sink"]["base"]["mean"])
out["diag"] = {}
vs = [v for v in out["mean_D"] if v in X]
for v in vs:
    s = np.array(X[v]["d4_sink"]["mean"])
    d5l1 = X[v]["d5_sat"]["down"][1]
    out["diag"][v] = dict(mean_D=out["mean_D"][v], sink_loss_mean=float((base_sink - s).mean()),
                          sink_loss_max=float((base_sink - s).max()), sink_loss_max_layer=int((base_sink - s).argmax()),
                          err_down_l1=float(X[v]["d3_start_err"]["down"][1]),
                          sat_down_l1_max=float(d5l1["max_ratio"]), sat_down_l1_n_gt2=int(d5l1["n_gt2"]),
                          sat_down_l1_sink_col=float(d5l1["ratio_sink_col"]),
                          sat_down_max_any_layer=float(max(r_["max_ratio"] for r_ in X[v]["d5_sat"]["down"])))
gq = [v for v in vs if v.split("|")[0] in QC.values()]
y = [out["mean_D"][v] for v in gq]
out["spearman_gptq"] = dict(n=len(gq),
                            D_vs_sink_loss=float(spearmanr(y, [out["diag"][v]["sink_loss_mean"] for v in gq])[0]),
                            D_vs_err_down_l1=float(spearmanr(y, [out["diag"][v]["err_down_l1"] for v in gq])[0]),
                            D_vs_sat_down_l1=float(spearmanr(y, [out["diag"][v]["sat_down_l1_max"] for v in gq])[0]))
out["perm_stats"] = R["x7a"]["x7"].get("perm_stats", []) + R["x7b"]["x7"].get("perm_stats", [])
print("\n== diagnostics: variant, mean D | sink-mass loss (mean, max@layer) | ||(Wq-W)s||/||Ws|| layer-1 down | "
      "column saturation layer-1 down: max ratio, #cols>2, sink column")
for v in sorted(vs, key=lambda v: out["mean_D"][v]):
    g = out["diag"][v]
    print("  %-30s %6.2f | %.4f (%.3f@%d) | %.4f | %.2f %d %.2f" % (
        v, g["mean_D"], g["sink_loss_mean"], g["sink_loss_max"], g["sink_loss_max_layer"], g["err_down_l1"],
        g["sat_down_l1_max"], g["sat_down_l1_n_gt2"], g["sat_down_l1_sink_col"]))
print("  Spearman over %d GPTQ variants: D vs sink loss %.2f, D vs start-row error %.2f, D vs layer-1 saturation %.2f" % (
    len(gq), out["spearman_gptq"]["D_vs_sink_loss"], out["spearman_gptq"]["D_vs_err_down_l1"], out["spearman_gptq"]["D_vs_sat_down_l1"]))
json.dump(out, open(os.path.join(HERE, "x7_analysis.json"), "w"), indent=1, default=float)
