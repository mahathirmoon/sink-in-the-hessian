# midB replication (Llama-3.2-3B, Llama-3.1-8B): python -I analyze_midb.py -> midb_analysis.json
# mid / bos / RTN come from the main grid (the mid anchor and RTN were re-run and are bit-identical); midB and bos-1 from x1midb_*.
import json, os, glob, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import analyze_stats as A

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = {"Llama-3.2-3B": "1_Main_Result_GPTQ_vs_RTN_10_models/E01d_Main_grid_Llama-3.2-3B/results_Llama-3.2-3B-A.json", "Llama-3.1-8B": "1_Main_Result_GPTQ_vs_RTN_10_models/E02a_Big_model_Llama-3.1-8B_English_calibration/results_Llama-3.1-8B-A.json"}
K = lambda f: "gptq|EN|0.01|%s|d0" % f
out = {}
for f in sorted(glob.glob(os.path.join(HERE, "2_Cause_Start_Token_Row/E08_*", "results_*-x1.json"))):
    X = json.load(open(f)); model = os.path.basename(f)[8:-8]
    M = json.load(open(os.path.join(HERE, MAIN[model])))
    for v in ["base", K("mid")] + (["rtn"] if "rtn" in X["nll_bits"] else []):
        md = max(np.abs(np.array(M["nll_bits"][v][l]) - np.array(X["nll_bits"][v][l])).max() for l in M["langs"])
        assert md == 0.0, (model, v, md)
    d = {"langs": M["langs"], "nll": {}, "ns": {}}
    for R in (M, X):
        for v, per in R["nll_bits"].items():
            d["nll"][v] = {l: np.array(x) for l, x in per.items()}
        for v, per in R["nll_bits_nostart"].items():
            d["ns"][v] = {l: np.array(x) for l, x in per.items()}
    mD = lambda v, t="nll": float(np.mean([100 * (d[t][v][l].sum() / d[t]["base"][l].sum() - 1) for l in d["langs"]]))
    o = out[model] = {"mean_D": {}, "mean_D_nostart": {}, "contrasts": {}, "borderline": {}}
    for lab, v in [("RTN", "rtn"), ("mid", K("mid")), ("bos", K("bos")), ("midB", K("midB")), ("bos-1", K("bos-1"))]:
        o["mean_D"][lab], o["mean_D_nostart"][lab] = mD(v), mD(v, "ns")
    o["share_bos_gain_from_start_row"] = (o["mean_D"]["mid"] - o["mean_D"]["midB"]) / (o["mean_D"]["mid"] - o["mean_D"]["bos"])
    o["share_bos_gain_kept_by_bos-1"] = (o["mean_D"]["mid"] - o["mean_D"]["bos-1"]) / (o["mean_D"]["mid"] - o["mean_D"]["bos"])
    for a, b in [("midB", "mid"), ("midB", "bos"), ("midB", "RTN"), ("bos-1", "bos"), ("bos-1", "RTN"), ("midB", "bos-1")]:
        va = {"RTN": "rtn"}.get(a, K(a)); vb = {"RTN": "rtn"}.get(b, K(b))
        c = o["contrasts"]["%s - %s" % (a, b)] = list(A.two_level(d, va, vb, key=model))
        bl = A.borderline(d, va, vb, model, c[1], c[2])
        if bl:
            o["borderline"]["%s - %s" % (a, b)] = bl
    print("==", model, "| mean D (start) / (no start):", ", ".join("%s %.2f/%.1f" % (k, o["mean_D"][k], o["mean_D_nostart"][k]) for k in o["mean_D"]))
    print("   start-token row recovers %.1f%% of the bos gain; bos-1 keeps %.1f%%" % (100 * o["share_bos_gain_from_start_row"], 100 * o["share_bos_gain_kept_by_bos-1"]))
    for k, (p, lo, hi) in o["contrasts"].items():
        print("   %-14s %+6.2f [%+6.2f, %+6.2f]%s %s" % (k, p, lo, hi, " *" if lo > 0 or hi < 0 else "", o["borderline"].get(k, "")))
json.dump(out, open(os.path.join(HERE, "midb_analysis.json"), "w"), indent=1)
