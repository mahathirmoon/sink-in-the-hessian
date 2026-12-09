# X6 mechanism analysis (Llama-3.2-1B, GPTQ EN .01 d0). Run: python -I analyze_x6.py -> x6_analysis.json
#  (a) dose-response H = H_mid-1 + alpha n s s^T (alpha 0 = mid-1, 1 = midB) and the random rank-one control midR, with
#      two-level bootstrap CIs (same bootstrap as the main grid);
#  (b) premise: start-token rows identical across windows at every layer input (through the job's quantised layers);
#  (c) where the start row matters in the Hessian: share of tr(H) carried by the start rows per layer and site;
#  (d) behaviour: attention mass on key 0 (sink) and ||(W_q - W) s|| / ||W s||, and their rank correlation with mean D.
import json, os, sys
import numpy as np
from scipy.stats import spearmanr
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_stats as A

R = json.load(open(os.path.join(HERE, "3_Mechanism_and_Toolkit_Settings/E12_Mechanism_dose_response_random_control_Llama-3.2-1B", "results_Llama-3.2-1B-x6.json")))
x, L = R["x6"], R["langs"]
d = {"langs": L, "nll": {v: {l: np.array(p[l]) for l in L} for v, p in R["nll_bits"].items()}}
K = lambda f: "gptq|EN|0.01|%s|d0" % f
mD = lambda v: float(np.mean([A.D_lang(d, v, l) for l in L]))
out = {"mean_D": {v: mD(v) for v in d["nll"] if v != "base"}, "contrasts": {}, "borderline": {}}

alphas = [("mid-1", 0.0), ("midA0.25", 0.25), ("midA0.5", 0.5), ("midB", 1.0), ("midA2", 2.0), ("midA4", 4.0)]
out["dose_response"] = [dict(fmt=f, alpha=a, mean_D=mD(K(f))) for f, a in alphas]
out["recovered_share"] = {f: (mD(K("mid-1")) - mD(K(f))) / (mD(K("mid-1")) - mD(K("bos"))) for f, _ in alphas[1:] + [("midR", 1)]}
CON = [("midA%s - mid-1" % a, K("midA%s" % a), K("mid-1")) for a in ["0.25", "0.5", "2", "4"]] + \
      [("midA%s - bos" % a, K("midA%s" % a), K("bos")) for a in ["0.25", "0.5", "2", "4"]] + \
      [("midR - mid-1", K("midR"), K("mid-1")), ("midR - midB", K("midR"), K("midB")), ("midR - RTN", K("midR"), "rtn")]
print("== X6 Llama-3.2-1B: mean D")
for f, a in alphas:
    print("  alpha %-5s %-9s %6.2f" % (a, f, mD(K(f))))
print("  bos %.2f | midR (random rank-one, weight n) %.2f | mid %.2f | RTN %.2f" % (mD(K("bos")), mD(K("midR")), mD(K("mid")), mD("rtn")))
for name, a, b in CON:
    p, lo, hi = A.two_level(d, a, b, key="Llama-3.2-1B-x6")
    out["contrasts"][name] = [p, lo, hi]
    bl = A.borderline(d, a, b, "Llama-3.2-1B-x6", lo, hi)
    if bl:
        out["borderline"][name] = bl
    print("  %-18s %+6.2f [%+6.2f, %+6.2f] %s %s" % (name, p, lo, hi, "*" if lo > 0 or hi < 0 else "", bl or ""))

# (b) premise
d2 = x["d2_layer_input"]
out["premise"] = dict(bos_start_rows_max_abs_diff_any_layer=max(r["bos_p0_maxabs"] for r in d2),
                      start_norm_per_layer_input=[r["norm_s"] for r in d2],
                      midB_extra_row_vs_bos_rel_per_layer=[r["extra_vs_bos"]["midB"]["rel"] for r in d2],
                      within_fro_over_trace_min=min(x["d1_hessian"][li][s]["within_fro_over_trace_bos"] for li in range(len(d2)) for s in x["d1_hessian"][li]))
print("\n== premise: max |diff| of the start rows across the 160 bos windows, any layer: %g; rank-one (fro/trace) min %.6f"
      % (out["premise"]["bos_start_rows_max_abs_diff_any_layer"], out["premise"]["within_fro_over_trace_min"]))
print("   start-token norm at layer inputs:", " ".join("%.0f" % v for v in out["premise"]["start_norm_per_layer_input"]))

# (c) share of tr(H_bos) carried by the start rows
out["start_row_trace_share"] = {s: [x["d1_hessian"][li][s]["within_trace_share_bos"] for li in range(len(d2))] for s in ["attn", "o", "mlp", "down"]}
out["cross_job_eps_tr"] = {p: {s: float(np.median([x["d1_hessian"][li][s]["eps_tr|%s" % p] for li in range(1, len(d2))])) for s in ["attn", "o", "mlp", "down"]}
                           for p in ["bos|midB", "bos-1|mid-1", "mid|mid-1", "bos|mid"]}
print("\n== share of tr(H_bos) carried by the start rows, down_proj input per layer:",
      " ".join("%.3f" % v for v in out["start_row_trace_share"]["down"]))
print("   median over layers 1-15 of eps_tr (relative Frobenius distance of trace-normalised Hessians):", out["cross_job_eps_tr"])

# (d) behaviour
vs = [v for v in out["mean_D"]]
base = np.array(x["d4_sink"]["base"]["mean"])
loss = {v: base - np.array(x["d4_sink"][v]["mean"]) for v in vs}
d3 = x["d3_start_err"]
out["sink"] = {v: dict(mean_loss=float(loss[v].mean()), max_loss=float(loss[v].max()), max_layer=int(loss[v].argmax())) for v in vs}
out["sink_base_per_layer"] = base.tolist()
out["start_err_down_layer1"] = {v: d3[v]["down"][1] for v in vs}
y = [out["mean_D"][v] for v in vs]
gq = [v for v in vs if v.startswith("gptq")]
out["spearman"] = dict(n_all=len(vs), D_vs_sink_loss=spearmanr(y, [loss[v].mean() for v in vs])[0],
                       D_vs_err_down_l1=spearmanr(y, [d3[v]["down"][1] for v in vs])[0],
                       n_gptq=len(gq), D_vs_sink_loss_gptq=spearmanr([out["mean_D"][v] for v in gq], [loss[v].mean() for v in gq])[0],
                       D_vs_err_down_l1_gptq=spearmanr([out["mean_D"][v] for v in gq], [d3[v]["down"][1] for v in gq])[0])
print("\n== behaviour: variant, mean D, sink-mass loss (mean over layers; max layer), ||(Wq-W)s||/||Ws|| at layer-1 down_proj")
for v in sorted(vs, key=lambda v: out["mean_D"][v]):
    print("  %-26s %6.2f | sink loss %.4f (max %.3f at layer %d) | err down L1 %.4f" % (
        v, out["mean_D"][v], out["sink"][v]["mean_loss"], out["sink"][v]["max_loss"], out["sink"][v]["max_layer"], d3[v]["down"][1]))
print("  Spearman (all %d variants): D vs sink loss %.2f, D vs err down L1 %.2f | GPTQ only (%d): %.2f, %.2f" % (
    len(vs), out["spearman"]["D_vs_sink_loss"], out["spearman"]["D_vs_err_down_l1"], len(gq),
    out["spearman"]["D_vs_sink_loss_gptq"], out["spearman"]["D_vs_err_down_l1_gptq"]))
json.dump(out, open(os.path.join(HERE, "x6_analysis.json"), "w"), indent=1, default=float)
