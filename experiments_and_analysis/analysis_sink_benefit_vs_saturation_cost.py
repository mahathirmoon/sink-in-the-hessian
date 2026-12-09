# Why is Llama-3.2-1B-Instruct the exception?  Benefit of the sink row vs its cost  (written 25 Nov 2026; local, no new runs)
# Keeping the sink row has a BENEFIT (the start-token row W s is protected: small start-row weight error) and a COST
# (GPTQ compensates by blowing up a few weight columns of down_proj: "column saturation", the GPTQModel users' argument).
# For every model whose results carry the X7 diagnostics, correlate the harm D (mean over 21 FLORES languages) with
#   start-row error  = mean over layers and sites of ||dW s|| / ||W s||   (d3_start_err)
#   saturation       = max over layers of the largest column-norm ratio quantized/original in down_proj   (d5_sat)
# across all variants of that model (all calibration formats x quantisation settings, plus RTN).
# Run: python -I analysis_sink_benefit_vs_saturation_cost.py
import glob, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
out = []
def say(s=""):
    print(s); out.append(s)

FILES = {
    "Llama-3.2-1B": "3_*/E13_*/results_Llama-3.2-1B-x7*.json",
    "Llama-3.2-3B": "6_*/E13a_*Llama-3.2-3B/results_*-x7*.json",
    "Qwen3-1.7B": "6_*/E13a_*Qwen3-1.7B/results_*-x7*.json",
    "Llama-3.2-1B-Instruct": "6_*/E14_*Llama-3.2-1B-Instruct/results_*-x8*.json",
    "Qwen2.5-1.5B-Instruct": "6_*/E14_*Qwen2.5-1.5B-Instruct/results_*-x8*.json",
}
FMT = {"mid": "no start token", "bos": "start token, sink row kept", "bos-1": "sink row removed", "midB": "body + sink row",
       "midA0.25": "body + sink row x 1/4"}
SET = {"gptq": "asym", "gptq_act": "asym+act", "gptq_sym": "sym", "gptq_sym_act": "sym+act"}

def rank(a):
    return np.argsort(np.argsort(np.asarray(a, float)))
def spearman(a, b):
    return float(np.corrcoef(rank(a), rank(b))[0, 1])
def boot_ci(a, b, B=4000, seed=3):
    rng = np.random.default_rng(seed); a, b = np.asarray(a, float), np.asarray(b, float); v = []
    for _ in range(B):
        i = rng.integers(0, len(a), len(a))
        if len(set(a[i])) > 2 and len(set(b[i])) > 2:
            v.append(spearman(a[i], b[i]))
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

summary = {}
say("== Spearman correlation of harm D with the benefit side (start-row error) and the cost side (saturation)")
say("   bootstrap 95%% CI over variants (variants are not independent: read the CI as rough)")
say("   %-24s %3s  %-26s %-26s %s" % ("model", "n", "rho(start-row error, D)", "rho(saturation, D)", "sink row kept or dropped?"))
rows = {}
for m, pat in FILES.items():
    V = {}
    for f in sorted(glob.glob(os.path.join(HERE, pat))):
        R = json.load(open(f)); X = R["x7"]; N = R["nll_bits"]; L = R["langs"]
        for v in X["d5_sat"]:
            if v == "base" or v not in N or v in V:
                continue
            D = float(np.mean([100 * (sum(N[v][l]) / sum(N["base"][l]) - 1) for l in L]))
            sat = max(x["max_ratio"] for x in X["d5_sat"][v]["down"])
            err = float(np.mean([np.mean(X["d3_start_err"][v][k]) for k in X["d3_start_err"][v]]))
            V[v] = (D, err, sat)
    rows[m] = V
    D = [x[0] for x in V.values()]; E = [x[1] for x in V.values()]; S = [x[2] for x in V.values()]
    re_, rs = spearman(E, D), spearman(S, D)
    (e_lo, e_hi), (s_lo, s_hi) = boot_ci(E, D), boot_ci(S, D)
    keep = [V[k][0] for k in V if k.endswith("|bos|d0")]; drop = [V[k][0] for k in V if k.endswith("|bos-1|d0")]
    verdict = "kept better" if np.mean(keep) < np.mean(drop) else "DROPPED better"
    summary[m] = dict(n=len(V), rho_start_err=re_, ci_start_err=[e_lo, e_hi], rho_saturation=rs, ci_saturation=[s_lo, s_hi],
                      verdict=verdict,
                      max_sat_sink_kept=float(max(V[k][2] for k in V if k.endswith("|bos|d0") or "|midB|" in k)),
                      start_err_kept=float(np.mean([V[k][1] for k in V if k.endswith("|bos|d0")])),
                      start_err_dropped=float(np.mean([V[k][1] for k in V if k.endswith("|bos-1|d0")])))
    say("   %-24s %3d  %+.2f [%+.2f,%+.2f]        %+.2f [%+.2f,%+.2f]        %s" % (m, len(V), re_, e_lo, e_hi, rs, s_lo, s_hi, verdict))

say("\n== Does keeping the sink row still protect the start-token row?  And how large does saturation get?")
say("   %-24s %-34s %-34s %s" % ("model", "start-row error: kept / dropped", "max saturation with sink row", "verdict"))
for m, s in summary.items():
    say("   %-24s %.3f / %.3f %-20s %5.1fx %27s %s" % (m, s["start_err_kept"], s["start_err_dropped"], "", s["max_sat_sink_kept"], "", s["verdict"]))

say("\n== Per-variant table (sorted by harm)")
for m, V in rows.items():
    say("-- " + m)
    for k, (D, e, s) in sorted(V.items(), key=lambda t: t[1][0]):
        meth, f = (k.split("|")[0], k.split("|")[3]) if "|" in k else (k, "")
        name = "%s, %s" % (SET.get(meth, meth), FMT.get(f, f)) if f else k
        say("   %-44s D %6.2f   start-row error %.3f   saturation %5.2fx" % (name, D, e, s))

json.dump(summary, open(os.path.join(HERE, "analysis_sink_benefit_vs_saturation_cost.json"), "w"), indent=1)
open(os.path.join(HERE, "analysis_sink_benefit_vs_saturation_cost.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")
