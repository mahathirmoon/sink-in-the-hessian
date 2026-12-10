# Validate a downloaded X6 (mechanism) run on Llama-3.2-1B before it enters the final folder.
# Usage: python -I validate_x6.py <download_dir> [X1 results file, default 2_Cause_Start_Token_Row/E05-06_Start_token_row_surgery_and_extra_samples_Qwen3-0.6B_Llama-3.2-1B/results_Llama-3.2-1B-x1.json]
# Checks: (1) kernel log (*.log or *.log.txt): no Traceback / MODEL FAILED, SMOKE OK, the X6 smoke and full checks,
#             the smoke check that the eager sink pass leaves the evaluation unchanged (every variant), DONE, ALL DONE;
#         (2) every variant that also exists in X1 (base, rtn, mid, mid-1, midB, bos, bos-1) bit-identical to X1
#             (nll_bits and nll_bits_nostart: max abs diff 0; WikiText-2 ppl identical), bytes identical;
#         (3) all expected variants present, partial=False, no NaN/inf (start and no-start);
#         (4) the 'x6' block is complete: d1 (16 layers x 4 sites), d2 (layer and site inputs), d3 and d4 for every
#             variant incl. base and rtn, midR rows, extra-row weights = alpha * n.
import json, sys, os, glob, math
import numpy as np

d = sys.argv[1]
ref = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "experiments_and_analysis", "2_Cause_Start_Token_Row",
                                                         "E05-06_Start_token_row_surgery_and_extra_samples_Qwen3-0.6B_Llama-3.2-1B", "results_Llama-3.2-1B-x1.json")
TAG = "Llama-3.2-1B-x6"
FMTS = ["mid", "bos", "mid-1", "bos-1", "midB", "midA0.25", "midA0.5", "midA2", "midA4", "midR"]
ANCH = ["base", "rtn"] + ["gptq|EN|0.01|%s|d0" % f for f in ["mid", "mid-1", "midB", "bos", "bos-1"]]
EXP = ["base", "rtn"] + ["gptq|EN|0.01|%s|d0" % f for f in FMTS]
SITES = ["down", "mlp", "attn", "o"]
LIN = ["q", "k", "v", "o", "gate", "up", "down"]
CORE = ["en", "ru", "hi", "bn", "sw"]
ok = True


def check(cond, msg):
    global ok
    print(("OK   " if cond else "FAIL ") + msg)
    ok &= bool(cond)


fin = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)

# ---------------------------------------------------------------- (1) log
logf = sorted(set(glob.glob(os.path.join(d, "*.log")) + glob.glob(os.path.join(d, "*.log.txt"))) - {os.path.join(d, "log.txt")})
check(len(logf) == 1, "one kernel log (%s)" % [os.path.basename(f) for f in logf])
if not logf:
    print("\nVALIDATION FAILED"); sys.exit(1)
raw = open(logf[0], encoding="utf8").read()
try:
    txt = "".join(e["data"] for e in json.loads(raw))
except Exception:
    txt = raw
open(os.path.join(d, "log.txt"), "w", encoding="utf8").write(txt)
check("Traceback" not in txt and "MODEL FAILED" not in txt, "no Traceback / MODEL FAILED")
check("%s SMOKE OK" % TAG in txt, "smoke pass OK")
check("%s smoke X6 smoke checks OK" % TAG in txt, "X6 smoke checks OK (asserts on alpha, midR, d1-d4)")
n_unch = txt.count("X6 check: evaluation unchanged by the eager sink pass")
check(n_unch == len(EXP) - 1, "smoke: eager sink pass left the evaluation unchanged for every variant (%d lines)" % n_unch)
n_rep = txt.count("repeat equals main eval: True")
print("INFO smoke: repeated evaluation bit-equal to the main evaluation in %d of %d variants (determinism, informative)" % (n_rep, n_unch))
check("%s full X6 full checks OK" % TAG in txt, "X6 full checks OK")
check("%s DONE" % TAG in txt and "ALL DONE" in txt, "DONE and ALL DONE")

# ---------------------------------------------------------------- (2)-(3) results
M = json.load(open(ref))
X = json.load(open(os.path.join(d, "results_%s.json" % TAG)))
check(sorted(X["nll_bits"]) == sorted(EXP), "variants complete (%d): %s" % (len(X["nll_bits"]), sorted(set(EXP) ^ set(X["nll_bits"])) or ""))
check(sorted(X.get("nll_bits_nostart") or {}) == sorted(EXP), "no-start variants complete")
check(X.get("partial") is False, "partial=False")
check(X["bytes"] == M["bytes"], "bytes identical to X1")
check(X["langs"] == M["langs"], "languages identical to X1 (%d)" % len(X["langs"]))
for v in ANCH:
    if v not in X["nll_bits"] or v not in M["nll_bits"]:
        check(False, "%s present in both files" % v)
        continue
    md = max(np.abs(np.array(M["nll_bits"][v][l]) - np.array(X["nll_bits"][v][l])).max() for l in M["langs"])
    mn = max(np.abs(np.array(M["nll_bits_nostart"][v][l]) - np.array(X["nll_bits_nostart"][v][l])).max() for l in M["langs"])
    check(md == 0.0 and mn == 0.0, "%-24s identical to X1: start max abs diff %g, no-start %g" % (v, md, mn))
    if v in (M.get("wikitext_ppl") or {}) and v in (X.get("wikitext_ppl") or {}):
        check(list(M["wikitext_ppl"][v]) == list(X["wikitext_ppl"][v]), "%-24s WikiText-2 ppl identical" % v)
for t in ["nll_bits", "nll_bits_nostart"]:
    nan = [v for v, per in (X.get(t) or {}).items() if any(not np.all(np.isfinite(per[l])) for l in per)]
    check(not nan, "%s no NaN/inf %s" % (t, nan or ""))

# ---------------------------------------------------------------- (4) x6 block
x6 = X.get("x6")
check(isinstance(x6, dict), "x6 block present")
if isinstance(x6, dict):
    nL = X["n_layers"]
    check(nL == 16, "n_layers 16")
    need = ["notes", "extra_weight", "alpha", "d1_hessian", "d2_layer_input", "d2_site_input", "d3_start_err", "d4_sink",
            "midR", "attn_impl", "time_d1", "time_d3d4"]
    check(all(k in x6 for k in need), "x6 keys %s" % [k for k in need if k not in x6])
    # alpha / extra-row weights
    ew = x6.get("extra_weight", {})
    nB = ew.get("EN|0.01|midB|d0")
    al = {"midB": 1.0, "midA0.25": 0.25, "midA0.5": 0.5, "midA2": 2.0, "midA4": 4.0, "midR": 1.0}
    check(nB is not None and abs(nB - 160) < 1e-3, "midB extra-row weight = n = 160 (%s)" % nB)
    for f, a in al.items():
        w = ew.get("EN|0.01|%s|d0" % f)
        check(w is not None and abs(w / (a * 160) - 1) < 1e-6, "  %-9s extra-row weight %s = %g x 160" % (f, w, a))
    # d1
    g = x6.get("d1_hessian", [])
    keys1 = ["eps_tr|bos|midB", "eps_tr|bos-1|mid-1", "eps_tr|mid|mid-1", "eps_tr|bos|bos-1", "eps_raw|bos|midB",
             "eps_raw|bos-1|mid-1", "eps_raw|mid|mid-1", "eps_raw|bos|bos-1", "share_rank1_bos", "trace_share_bos",
             "share_rank1_midB", "eps_rank1|bos|midB", "within_share_rank1_bos", "within_fro_over_trace_bos",
             "drift_body|bos-P|bos-1", "within_share_rank1_midB", "drift_body|midB-nee|mid-1"]
    bad = [(li, s, k) for li, gl in enumerate(g) for s in SITES for k in keys1 if not (gl and s in gl and fin(gl[s].get(k)))]
    check(len(g) == nL and not bad, "d1 Hessian geometry: %d layers x %d sites x %d quantities complete and finite %s" % (
        len(g), len(SITES), len(keys1), bad[:5] or ""))
    # d2
    dl, dsi = x6.get("d2_layer_input", []), x6.get("d2_site_input", [])
    exf = sorted(["midB", "midA0.25", "midA0.5", "midA2", "midA4", "midR"])
    okl = len(dl) == nL and all(fin(r.get("bos_p0_maxabs")) and fin(r.get("bos_p0_maxrel")) and sorted(r.get("extra_vs_bos", {})) == exf
                                and fin(r.get("bos_p0_vs_unquant", {}).get("rel")) for r in dl)
    check(okl, "d2 layer inputs: %d layers, bos row-0 spread, extra rows of %d jobs, vs unquantised" % (len(dl), len(exf)))
    oks = len(dsi) == nL and all(sorted(r) == sorted(SITES) and all(fin(r[s]["bos_p0_maxrel"]) and sorted(r[s]["extra_vs_bos"]) == exf
                                                                    for s in SITES) for r in dsi)
    check(oks, "d2 linear-site inputs: %d layers x %d sites" % (len(dsi), len(SITES)))
    if dl:
        check(dl[0].get("bos_p0_maxabs") == 0.0 and all(v["maxabs"] == 0.0 for v in dl[0].get("extra_vs_bos", {}).values()),
              "d2 layer 0 (embeddings): start rows identical across windows and jobs")
    # d3 / d4
    d3, d4 = x6.get("d3_start_err", {}), x6.get("d4_sink", {})
    check(sorted(d3) == sorted(EXP), "d3 variants complete (%d)" % len(d3))
    bad3 = [v for v, r in d3.items() if sorted(r) != sorted(LIN) or any(len(r[k]) != nL or not all(fin(x) for x in r[k]) for k in LIN)]
    check(not bad3, "d3 %d linears x %d layers finite %s" % (len(LIN), nL, bad3 or ""))
    check("base" in d3 and all(x == 0.0 for k in LIN for x in d3["base"][k]), "d3 base = 0")
    check(sorted(d4) == sorted(EXP), "d4 variants complete (%d)" % len(d4))
    bad4 = [v for v, r in d4.items() if sorted(r.get("per_lang", {})) != sorted(CORE) or len(r.get("mean", [])) != nL
            or any(len(r["per_lang"][l]) != nL or not all(fin(x) and 0 <= x <= 1.001 for x in r["per_lang"][l]) for l in CORE)
            or any(r.get("n_passages", {}).get(l) != 20 for l in CORE)]
    check(not bad4, "d4 sink mass: 5 languages x %d layers in [0, 1], 20 passages each %s" % (nL, bad4 or ""))
    check(all(r.get("attn_impl_restored") == x6.get("attn_impl") for r in d4.values()),
          "d4 attention implementation restored after every pass (%s; switch %s)" % (
              x6.get("attn_impl"), sorted(set(r.get("switch") for r in d4.values()))))
    mr = x6.get("midR", [])
    check(len(mr) == nL * len(SITES) and all(abs(r["norm_r"] / r["norm_s"] - 1) < 1e-4 for r in mr),
          "midR: %d replaced rows, ||r|| = ||s|| (max |cos(r, s)| %.3f)" % (len(mr), max([abs(r["cos"]) for r in mr] or [0])))

    # ------------------------------------------------------------ informative summary
    print("\nINFO variant                      mean D   sink mean   d3 mean")
    base = X["nll_bits"]["base"]
    for v in EXP:
        D = np.mean([100 * (np.sum(X["nll_bits"][v][l]) - np.sum(base[l])) / np.sum(base[l]) for l in X["langs"]])
        print("INFO %-26s %7.2f   %.4f     %.4f" % (v, D, np.mean(d4[v]["mean"]) if v in d4 else float("nan"),
                                                  np.mean([x for k in LIN for x in d3[v][k]]) if v in d3 else float("nan")))
    if g and dl:
        print("INFO d1 (attn site) eps_tr(bos,midB) / eps_tr(bos-1,mid-1) / share_rank1_bos / within_share_rank1_bos, layers 0, 1, 8, 15:")
        for li in [0, 1, 8, nL - 1]:
            r = g[li]["attn"]
            print("INFO   layer %2d  %.4g  %.4g  %.4g  %.4g | d2 extra(midB) vs bos rel %.4g" % (
                li, r["eps_tr|bos|midB"], r["eps_tr|bos-1|mid-1"], r["share_rank1_bos"], r["within_share_rank1_bos"],
                dl[li]["extra_vs_bos"]["midB"]["rel"]))
print("\nVALIDATION", "PASSED" if ok else "FAILED")
sys.exit(0 if ok else 1)
