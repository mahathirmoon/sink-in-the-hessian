# Robustness of the headline CIs to the FLORES dependence structure. FLORES passages are translations of the same source
# passages (index k = the same source in every language; checked: Spearman of byte lengths vs en 0.93-0.97, ~0 when shifted).
# The standard two-level bootstrap resamples passages independently per language; here passages are resampled as source
# clusters shared by all languages (analyze_stats.two_level_lin(cluster=True)). Run: python -I analyze_robust.py
# -> robust_cluster.json: per contrast [point, lo, hi] standard and cluster, and whether the significance call changes.
import json, glob, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_stats as A


def load_files(files):
    d = {"nll": {}}
    for f in files:
        R = json.load(open(f)); d["langs"] = R["langs"]
        for v, per in R["nll_bits"].items():
            if not A.superseded(f, v):
                d["nll"][v] = {l: np.array(x) for l, x in per.items()}
    return d


K, out, changed = A.K, {}, []
def run(group, model, d, name, w):
    std = A.two_level_lin(d, w, key=model)
    clu = A.two_level_lin(d, w, key=model, cluster=True)
    sig = lambda c: bool(c[1] > 0 or c[2] < 0)
    out.setdefault(group, {}).setdefault(model, {})[name] = dict(standard=std, cluster=clu, call_changes=sig(std) != sig(clu))
    if sig(std) != sig(clu):
        changed.append((group, model, name))
    print("  %-10s %-22s %-34s %+7.2f  std [%+6.2f, %+6.2f]%s  cluster [%+6.2f, %+6.2f]%s" % (
        group, model, name, std[0], std[1], std[2], "*" if sig(std) else " ", clu[1], clu[2], "*" if sig(clu) else " "))


runs = A.load()
for m, d in runs.items():
    for name, a, b in A.CONTRASTS:
        if a in d["nll"] and b in d["nll"]:
            run("main", m, d, name, {a: 1, b: -1})
for f in sorted(glob.glob(os.path.join(HERE, "2_Cause_Start_Token_Row/E05-06_*", "results_*-x1.json"))):
    m = os.path.basename(f)[8:-8]; d = load_files([f]); k = lambda x: K("EN", .01, x)
    for name, w in [("midB - mid", {k("midB"): 1, k("mid"): -1}), ("bos-1 - bos", {k("bos-1"): 1, k("bos"): -1}),
                    ("bos - midB", {k("bos"): 1, k("midB"): -1}), ("bos-1 - mid-1", {k("bos-1"): 1, k("mid-1"): -1})]:
        run("x1", m, d, name, w)
MAIN = {"Llama-3.2-3B": "1_Main_Result_GPTQ_vs_RTN_10_models/E01d_Main_grid_Llama-3.2-3B/results_Llama-3.2-3B-A.json", "Llama-3.1-8B": "1_Main_Result_GPTQ_vs_RTN_10_models/E02a_Big_model_Llama-3.1-8B_English_calibration/results_Llama-3.1-8B-A.json"}
for f in sorted(glob.glob(os.path.join(HERE, "2_Cause_Start_Token_Row/E08_*", "results_*-x1.json"))):
    m = os.path.basename(f)[8:-8]; d = load_files([os.path.join(HERE, MAIN[m]), f]); k = lambda x: K("EN", .01, x)
    for name, w in [("midB - bos", {k("midB"): 1, k("bos"): -1}), ("midB - mid", {k("midB"): 1, k("mid"): -1}),
                    ("bos-1 - bos", {k("bos-1"): 1, k("bos"): -1}), ("midB - RTN", {k("midB"): 1, "rtn": -1})]:
        run("midB", m, d, name, w)
for fx in sorted(glob.glob(os.path.join(HERE, "4_Other_Methods_and_C4_Data/E09-10_*", "results_*-x2.json"))):
    m = os.path.basename(fx)[8:-8]
    d = load_files([fx] + glob.glob(fx.replace("-x2.json", "-x3c4.json")) + glob.glob(os.path.join(HERE, "4_Other_Methods_and_C4_Data/E11_*", "results_%s-x2s.json" % m)))
    for name, w in [("ENC4-mid - RTN", {"gptq|ENC4|0.01|mid|d0": 1, "rtn": -1}), ("awq EN-mid - RTN", {"awq|EN|mid|d0": 1, "rtn": -1}),
                    ("wanda mid: EN - BAL", {"wanda|EN|mid|d0": 1, "wanda|BAL21|mid|d0": -1}),
                    ("sgpt mid: EN - BAL", {"sgpt|EN|0.01|mid|d0": 1, "sgpt|BAL21|0.01|mid|d0": -1})]:
        if all(v in d["nll"] for v in w):
            run("x2x3", m, d, name, w)
out["significance_changes"] = changed
print("\nsignificance calls that change under the source-cluster bootstrap:", changed or "none")
json.dump(out, open(os.path.join(HERE, "robust_cluster.json"), "w"), indent=1, default=float)
