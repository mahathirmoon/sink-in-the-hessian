# Validate a downloaded X7 (toolkit settings: symmetric grid / act-order) run on Llama-3.2-1B before it enters the final folder.
# Usage: python -I validate_x7.py <download_dir> x7a|x7b
#   x7a = qc asym + asym_act (baselines base, rtn); x7b = qc sym + sym_act (baselines base, rtn, rtn_sym).
# Checks: (1) kernel log (*.log or *.log.txt): no Traceback / MODEL FAILED, the X7 unit check (act-order path with the
#             identity permutation == non-act path bitwise), the IST-DASLab reference checks (layers 0-1 x 4 sites for every
#             qc of the kernel, loss ratio within 2%), SMOKE OK, X7 smoke / full checks, the eager-sink-pass check for every
#             variant, DONE, ALL DONE;
#         (2) anchors bit-identical (nll_bits and nll_bits_nostart max abs diff 0, WikiText-2 ppl identical):
#             x7a: base, rtn, gptq|EN|0.01|{mid,bos,bos-1,midB}|d0 vs X1 (2_Cause_Start_Token_Row/E05-06_Start_token_row_surgery_and_extra_samples_Qwen3-0.6B_Llama-3.2-1B/results_Llama-3.2-1B-x1.json),
#                  gptq|EN|0.01|midA0.25|d0 (and the X1 anchors) vs X6 (3_Mechanism_and_Toolkit_Settings/E12_Mechanism_dose_response_random_control_Llama-3.2-1B/results_Llama-3.2-1B-x6.json);
#             x7b: base, rtn vs X1 (and X6); bytes and languages identical;
#         (3) all expected variants present, partial=False, no NaN/inf (start and no-start);
#         (4) the 'x7' block: qc per variant, unit check, smoke reference checks, act-order permutation stats, extra-row
#             weights (midB = n = 160, midA0.25 = 40), d3 (7 linears x 16 layers), d4 (5 languages x 16 layers, 20 passages),
#             d5 (down_proj x 16 layers, 7 linears of layer 1) for every variant incl. base and the RTN baselines.
import json, sys, os, re, glob, math
import numpy as np

if len(sys.argv) < 3 or sys.argv[2] not in ("x7a", "x7b"):
    print(__doc__ if __doc__ else "usage: python -I validate_x7.py <download_dir> x7a|x7b")
    sys.exit(2)
d, kern = sys.argv[1], sys.argv[2]
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "experiments_and_analysis")   # result folders
X1F = os.path.join(HERE, "2_Cause_Start_Token_Row/E05-06_Start_token_row_surgery_and_extra_samples_Qwen3-0.6B_Llama-3.2-1B", "results_Llama-3.2-1B-x1.json")
X6F = os.path.join(HERE, "3_Mechanism_and_Toolkit_Settings/E12_Mechanism_dose_response_random_control_Llama-3.2-1B", "results_Llama-3.2-1B-x6.json")
TAG = "Llama-3.2-1B-" + kern
FM = ["mid", "bos", "bos-1", "midB", "midA0.25"]
METH = {"asym": "gptq", "asym_act": "gptq_act", "sym": "gptq_sym", "sym_act": "gptq_sym_act"}
QCS = ["asym", "asym_act"] if kern == "x7a" else ["sym", "sym_act"]
BASEL = ["base", "rtn"] + (["rtn_sym"] if kern == "x7b" else [])
JOBK = ["%s|EN|0.01|%s|d0" % (METH[q], f) for q in QCS for f in FM]
EXP = BASEL + JOBK
if kern == "x7a":
    ANCH_X1 = ["base", "rtn"] + ["gptq|EN|0.01|%s|d0" % f for f in ["mid", "bos", "bos-1", "midB"]]
    ANCH_X6 = ANCH_X1 + ["gptq|EN|0.01|midA0.25|d0"]
else:
    ANCH_X1 = ["base", "rtn"]
    ANCH_X6 = ["base", "rtn"]
SITES = ["down", "mlp", "attn", "o"]
LIN = ["q", "k", "v", "o", "gate", "up", "down"]
CORE = ["en", "ru", "hi", "bn", "sw"]
NL = 16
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
    print("\nVALIDATION FAILED")
    sys.exit(1)
raw = open(logf[0], encoding="utf8").read()
try:
    txt = "".join(e["data"] for e in json.loads(raw))
except Exception:
    txt = raw
open(os.path.join(d, "log.txt"), "w", encoding="utf8").write(txt)
check("Traceback" not in txt and "MODEL FAILED" not in txt, "no Traceback / MODEL FAILED")
check("%s X7 unit check OK" % TAG in txt, "X7 unit check: act-order path with the identity permutation == non-act path bitwise")
refl = re.findall(r"%s smoke X7 reference check layer (\d+) site (\w+) qc (\w+) relative difference (\S+) identical (\S+) "
                  r"loss ratio ours/reference (\S+) perm agreement (\S+)" % re.escape(TAG), txt)
for q in QCS:
    rq = [r for r in refl if r[2] == q]
    cover = sorted((int(r[0]), r[1]) for r in rq) == sorted((li, s) for li in (0, 1) for s in SITES)
    check(len(rq) == 8 and cover, "IST-DASLab reference check lines for qc %-8s: %d (layers 0-1 x 4 sites)" % (q, len(rq)))
    for li, s, _, rel, ide, lr, pa in rq:
        check(abs(float(lr) - 1) < 0.02, "  %-8s layer %s %-4s loss ratio ours/ref %.6f | rel diff %.2e | identical %.4f | perm agreement %s" % (
            q, li, s, float(lr), float(rel), float(ide), pa))
check("%s SMOKE OK" % TAG in txt, "smoke pass OK")
check("%s smoke X7 smoke checks OK" % TAG in txt, "X7 smoke checks OK (d3/d4/d5, reference checks, act-order perms, extra weights)")
n_unch = len(re.findall(r"%s smoke X7 check: evaluation unchanged by the eager sink pass" % re.escape(TAG), txt))
check(n_unch == len(EXP) - 1, "smoke: eager sink pass left the evaluation unchanged for every variant (%d lines, expected %d)" % (
    n_unch, len(EXP) - 1))
n_rep = txt.count("repeat equals main eval: True")
print("INFO smoke: repeated evaluation bit-equal to the main evaluation in %d of %d variants (determinism, informative)" % (n_rep, n_unch))
check("%s full X7 full checks OK" % TAG in txt, "X7 full checks OK")
check("%s DONE" % TAG in txt and "ALL DONE" in txt, "DONE and ALL DONE")

# ---------------------------------------------------------------- (2)-(3) results
M1 = json.load(open(X1F))
M6 = json.load(open(X6F))
X = json.load(open(os.path.join(d, "results_%s.json" % TAG)))
check(sorted(X["nll_bits"]) == sorted(EXP), "variants complete (%d): %s" % (len(X["nll_bits"]), sorted(set(EXP) ^ set(X["nll_bits"])) or ""))
check(sorted(X.get("nll_bits_nostart") or {}) == sorted(EXP), "no-start variants complete")
check(X.get("partial") is False, "partial=False")
check(X["bytes"] == M1["bytes"], "bytes identical to X1")
check(X["langs"] == M1["langs"], "languages identical to X1 (%d)" % len(X["langs"]))
check(X.get("n_layers") == NL, "n_layers %s" % X.get("n_layers"))
check([list(j) for j in X.get("jobs", [])] == [["EN", 0.01, f, 0, q] for q in QCS for f in FM], "job list = 5 formats x %s" % QCS)


def same(M, name, v):
    if v not in X["nll_bits"] or v not in M["nll_bits"]:
        check(False, "%s present in X7 and %s" % (v, name))
        return
    md = max(np.abs(np.array(M["nll_bits"][v][l]) - np.array(X["nll_bits"][v][l])).max() for l in M["langs"])
    mn = max(np.abs(np.array(M["nll_bits_nostart"][v][l]) - np.array(X["nll_bits_nostart"][v][l])).max() for l in M["langs"])
    check(md == 0.0 and mn == 0.0, "%-26s identical to %s: start max abs diff %g, no-start %g" % (v, name, md, mn))
    if v in (M.get("wikitext_ppl") or {}) and v in (X.get("wikitext_ppl") or {}):
        check(list(M["wikitext_ppl"][v]) == list(X["wikitext_ppl"][v]), "%-26s WikiText-2 ppl identical to %s" % (v, name))
    else:
        check(False, "%-26s WikiText-2 ppl present in X7 and %s" % (v, name))


for v in ANCH_X1:
    same(M1, "X1", v)
for v in ANCH_X6:
    same(M6, "X6", v)
for t in ["nll_bits", "nll_bits_nostart"]:
    nan = [v for v, per in (X.get(t) or {}).items() if any(not np.all(np.isfinite(per[l])) for l in per)]
    check(not nan, "%s no NaN/inf %s" % (t, nan or ""))
nanw = [v for v, w in (X.get("wikitext_ppl") or {}).items() if not all(fin(x) for x in w)]
check(sorted(X.get("wikitext_ppl") or {}) == sorted(EXP) and not nanw, "WikiText-2 ppl for every variant, finite %s" % (nanw or ""))

# ---------------------------------------------------------------- (4) x7 block
x7 = X.get("x7")
check(isinstance(x7, dict), "x7 block present")
if isinstance(x7, dict):
    need = ["notes", "qc", "extra_weight", "alpha", "unit_check", "ref_check_smoke", "perm_stats", "d3_start_err", "d4_sink",
            "d5_sat", "attn_impl", "time_ref", "time_diag"]
    check(all(k in x7 for k in need), "x7 keys %s" % ([k for k in need if k not in x7] or ""))
    check(x7.get("qc") == {"%s|EN|0.01|%s|d0" % (METH[q], f): q for q in QCS for f in FM}, "qc per variant")
    uc = x7.get("unit_check", {})
    check(uc.get("ok") is True and all(uc.get(g, {}).get("identity_bitwise") is True for g in ("asym", "sym")),
          "unit check stored: identity-permutation act path == non-act path (asym, sym); random-perm loss / RTN %s" % (
              {g: round(uc.get(g, {}).get("randperm_loss_vs_rtn", float("nan")), 4) for g in ("asym", "sym")}))
    rc = x7.get("ref_check_smoke", [])
    okr = len(rc) == 8 * len(QCS) and sorted(set(r["qc"] for r in rc)) == sorted(QCS) and all(
        abs(r["loss_ratio"] - 1) < 0.02 and fin(r["rel_diff"]) for r in rc)
    check(okr, "smoke reference checks stored: %d records, max |loss ratio - 1| %.2e, max rel diff %.2e" % (
        len(rc), max([abs(r["loss_ratio"] - 1) for r in rc] or [float("nan")]), max([r["rel_diff"] for r in rc] or [float("nan")])))
    pa = [r["perm_agree"] for r in rc if "perm_agree" in r]
    print("INFO act-order permutation vs reference argsort(diag C): min agreement %s over %d checks" % (min(pa) if pa else "-", len(pa)))
    ps = x7.get("perm_stats", [])
    nact = sum(1 for q in QCS if q.endswith("_act")) * len(FM)
    check(len(ps) == NL * len(SITES) * nact, "act-order permutation stats: %d (= %d layers x %d sites x %d jobs)" % (len(ps), NL, len(SITES), nact))
    ew = x7.get("extra_weight", {})
    for q in QCS:
        for f, a in (("midB", 1.0), ("midA0.25", 0.25)):
            w = ew.get("%s|EN|0.01|%s|d0" % (METH[q], f))
            check(w is not None and abs(w / (a * 160) - 1) < 1e-6, "extra-row weight %s %s = %s (= %g x 160)" % (q, f, w, a))
    d3, d4, d5 = x7.get("d3_start_err", {}), x7.get("d4_sink", {}), x7.get("d5_sat", {})
    check(sorted(d3) == sorted(EXP), "d3 variants complete (%d)" % len(d3))
    bad3 = [v for v, r in d3.items() if sorted(r) != sorted(LIN) or any(len(r[k]) != NL or not all(fin(x) for x in r[k]) for k in LIN)]
    check(not bad3, "d3 %d linears x %d layers finite %s" % (len(LIN), NL, bad3 or ""))
    check("base" in d3 and all(x == 0.0 for k in LIN for x in d3["base"][k]), "d3 base = 0")
    check(all(x > 0 for v in d3 if v != "base" for k in LIN for x in d3[v][k]), "d3 > 0 for every quantised variant")
    check(sorted(d4) == sorted(EXP), "d4 variants complete (%d)" % len(d4))
    bad4 = [v for v, r in d4.items() if sorted(r.get("per_lang", {})) != sorted(CORE) or len(r.get("mean", [])) != NL
            or any(len(r["per_lang"][l]) != NL or not all(fin(x) and 0 <= x <= 1.001 for x in r["per_lang"][l]) for l in CORE)
            or any(r.get("n_passages", {}).get(l) != 20 for l in CORE)]
    check(not bad4, "d4 sink mass: 5 languages x %d layers in [0, 1], 20 passages each %s" % (NL, bad4 or ""))
    check(all(r.get("attn_impl_restored") == x7.get("attn_impl") for r in d4.values()),
          "d4 attention implementation restored after every pass (%s; switch %s)" % (
              x7.get("attn_impl"), sorted(set(r.get("switch") for r in d4.values()))))
    check(sorted(d5) == sorted(EXP), "d5 variants complete (%d)" % len(d5))
    rk = ["max_ratio", "argmax_col", "n_gt2", "n_gt1_5", "mean_ratio", "top5", "sink_col", "ratio_sink_col"]
    okrec = lambda r: all(k in r for k in rk) and fin(r["max_ratio"]) and fin(r["mean_ratio"]) and fin(r["ratio_sink_col"]) \
        and isinstance(r["n_gt2"], int) and len(r["top5"]) == 5
    bad5 = [v for v, r in d5.items() if len(r.get("down", [])) != NL or sorted(r.get("layer1", {})) != sorted(LIN)
            or not all(okrec(x) for x in list(r["down"]) + list(r["layer1"].values()))]
    check(not bad5, "d5 column saturation: down_proj x %d layers + 7 linears of layer 1, complete and finite %s" % (NL, bad5 or ""))
    if "base" in d5 and not bad5:
        check(all(abs(x["max_ratio"] - 1) < 1e-6 and x["n_gt2"] == 0 for x in list(d5["base"]["down"]) + list(d5["base"]["layer1"].values())),
              "d5 base = 1 (no saturation)")

    # ------------------------------------------------------------ informative summary
    base, bnb = X["nll_bits"]["base"], X["nll_bits_nostart"]["base"]
    Dm = lambda v, t, b: np.mean([100 * (np.sum(X[t][v][l]) - np.sum(b[l])) / np.sum(b[l]) for l in X["langs"]])
    print("\nINFO variant                         mean D  D nostart  sink mean  d3 mean | d5: L1 down max (n>2)  sink col  all-layer down max  L1 any-linear max")
    for v in EXP:
        r5 = d5.get(v, {})
        l1d = r5.get("layer1", {}).get("down", {})
        print("INFO %-32s %7.2f  %8.2f   %.4f    %.4f | %6.2f (%3d)         %5.2f     %6.2f              %6.2f" % (
            v, Dm(v, "nll_bits", base), Dm(v, "nll_bits_nostart", bnb),
            np.mean(d4[v]["mean"]) if v in d4 else float("nan"),
            np.mean([x for k in LIN for x in d3[v][k]]) if v in d3 else float("nan"),
            l1d.get("max_ratio", float("nan")), l1d.get("n_gt2", -1), l1d.get("ratio_sink_col", float("nan")),
            max([x["max_ratio"] for x in r5.get("down", [])] or [float("nan")]),
            max([x["max_ratio"] for x in r5.get("layer1", {}).values()] or [float("nan")])))
    print("INFO contrasts (mean D, start token; positive = first is worse):")
    for q in QCS:
        k = lambda f: "%s|EN|0.01|%s|d0" % (METH[q], f)
        print("INFO   %-8s bos-1 - bos %+6.2f | bos-1 - mid %+6.2f | midB - bos %+6.2f | midA0.25 - midB %+6.2f" % (
            q, Dm(k("bos-1"), "nll_bits", base) - Dm(k("bos"), "nll_bits", base),
            Dm(k("bos-1"), "nll_bits", base) - Dm(k("mid"), "nll_bits", base),
            Dm(k("midB"), "nll_bits", base) - Dm(k("bos"), "nll_bits", base),
            Dm(k("midA0.25"), "nll_bits", base) - Dm(k("midB"), "nll_bits", base)))
print("\nVALIDATION", "PASSED" if ok else "FAILED")
sys.exit(0 if ok else 1)
