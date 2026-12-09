# X2 (other compressors: SparseGPT 50%, AWQ 4-bit, Wanda 50%, magnitude 50%) and X3 (C4 token-matched calibration;
# original GPTQ recipe C4 128x2048 mid) analysis. Run: python -I analyze_x2x3.py
# Reads x2x3_*/results_*-x2.json (+ -x3c4.json), the SparseGPT per-matrix re-run -x2s.json (x2sgpt_*), and, for ENC4-bos,
# the main-grid r*/results_*-c4.json. SparseGPT keys of -x2.json are superseded (stacked q|k|v pruning) and never used:
# without an -x2s.json file a model has no SparseGPT results.
import json, glob, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze_stats import two_level, D_lang, superseded, borderline  # same bootstrap as the main grid


def load_one(files):
    d = {"nll": {}}
    for f in files:
        R = json.load(open(f))
        d["langs"] = R["langs"]
        for v, per in R["nll_bits"].items():
            if superseded(f, v):
                continue
            x = {l: np.array(x) for l, x in per.items()}
            if v in d["nll"]:   # re-evaluated anchors / base / rtn must be bit-identical across files
                assert all(np.array_equal(d["nll"][v][l], x[l]) for l in x), (f, v)
            d["nll"][v] = x
    return d


def mean_D(d, v):
    return float(np.mean([D_lang(d, v, l) for l in d["langs"]]))


CON = [("C4S-mid - C4S-bos (gptq)", "gptq|C4S|0.01|mid|d0", "gptq|C4S|0.01|bos|d0"),
       ("C4S-mid - EN-mid (gptq)", "gptq|C4S|0.01|mid|d0", "gptq|EN|0.01|mid|d0"),
       ("C4S-mid - RTN", "gptq|C4S|0.01|mid|d0", "rtn"),
       ("C4S-bos - RTN", "gptq|C4S|0.01|bos|d0", "rtn"),
       ("ENC4-mid - RTN (orig. GPTQ recipe)", "gptq|ENC4|0.01|mid|d0", "rtn"),
       ("ENC4-mid - ENC4-bos", "gptq|ENC4|0.01|mid|d0", "gptq|ENC4|0.01|bos|d0")]
for m, tag in [("sgpt", "0.01|"), ("awq", ""), ("wanda", "")]:
    k = lambda c, f: "%s|%s|%s%s|d0" % (m, c, tag, f)
    CON += [("%s EN: mid - bos" % m, k("EN", "mid"), k("EN", "bos")),
            ("%s BAL: mid - bos" % m, k("BAL21", "mid"), k("BAL21", "bos")),
            ("%s mid: EN - BAL" % m, k("EN", "mid"), k("BAL21", "mid")),
            ("%s bos: EN - BAL" % m, k("EN", "bos"), k("BAL21", "bos"))]
CON += [("sgpt EN-mid - wanda EN-mid", "sgpt|EN|0.01|mid|d0", "wanda|EN|mid|d0"),
        ("sgpt BAL-bos - wanda BAL-bos", "sgpt|BAL21|0.01|bos|d0", "wanda|BAL21|bos|d0"),
        ("awq EN-mid - RTN", "awq|EN|mid|d0", "rtn"),
        ("awq EN-mid - gptq EN-mid", "awq|EN|mid|d0", "gptq|EN|0.01|mid|d0")]

if __name__ == "__main__":
    out = {}
    for fx in sorted(glob.glob(os.path.join(HERE, "4_Other_Methods_and_C4_Data/E09-10_*", "results_*-x2.json"))):
        model = os.path.basename(fx)[8:-8]
        files = [fx] + glob.glob(fx.replace("-x2.json", "-x3c4.json")) + glob.glob(os.path.join(HERE, "4_Other_Methods_and_C4_Data/E11_*", "results_%s-x2s.json" % model))             + glob.glob(os.path.join(HERE, "1_Main_Result_GPTQ_vs_RTN_10_models/E01*", "results_%s-c4.json" % model))
        d = load_one(files)
        o = out[model] = {"mean_D": {}, "n_langs_point_above_rtn": {}, "contrasts": {}, "borderline": {}}
        print("==", model, "" if any(v.startswith("sgpt|") for v in d["nll"]) else "(SparseGPT: per-matrix re-run not available yet)")
        for v in d["nll"]:
            if v == "base":
                continue
            o["mean_D"][v] = mean_D(d, v)
            o["n_langs_point_above_rtn"][v] = int(sum(D_lang(d, v, l) > D_lang(d, "rtn", l) for l in d["langs"]))
            print("  %-26s mean D %7.2f   langs above RTN (point, untested) %2d/21" % (v, o["mean_D"][v], o["n_langs_point_above_rtn"][v]))
        for name, a, b in CON:
            if a in d["nll"] and b in d["nll"]:
                p, lo, hi = two_level(d, a, b, key=model)
                o["contrasts"][name] = [p, lo, hi]
                bl = borderline(d, a, b, model, lo, hi)
                if bl:
                    o["borderline"][name] = bl
                print("  %-36s %+8.2f [%+8.2f, %+8.2f] %s %s" % (name, p, lo, hi, "*" if lo > 0 or hi < 0 else "", "(borderline: %s)" % bl if bl else ""))
    json.dump(out, open(os.path.join(HERE, "x2x3_analysis.json"), "w"), indent=1, default=float)
