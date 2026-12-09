# Validate a downloaded X2/X3 run (or the SparseGPT per-matrix re-run) before it enters the final folder.
# Usage: python -I validate_x2.py <download_dir> <Model> <main-grid results file with rtn + gptq|EN|0.01|mid|d0> [x2|x2s]
#   e.g. python -I validate_x2.py <scratch>/dl_x2_qwen Qwen3-1.7B 1_Main_Result_GPTQ_vs_RTN_10_models/E01b_Main_grid_Qwen3-1.7B/results_Qwen3-1.7B-A.json
#        python -I validate_x2.py <scratch>/dl_x2s_qwen Qwen3-1.7B 1_Main_Result_GPTQ_vs_RTN_10_models/E01b_Main_grid_Qwen3-1.7B/results_Qwen3-1.7B-A.json x2s
# Checks: (1) kernel log (*.log or *.log.txt): SMOKE OK, the SparseGPT reference-check lines (layers 0-1, all sites), DONE,
#             ALL DONE, no Traceback / MODEL FAILED; x2s also: per-matrix sparsity of every pruned matrix in [0.499, 0.51];
#         (2) base / rtn / GPTQ EN-mid anchor identical to the main grid (with and without start token, WikiText-2), bytes identical;
#         (3) all expected variants present, partial=False, no NaN/inf (start and no-start) in every results file.
import json, sys, os, re, glob
import numpy as np

d, model, ref = sys.argv[1], sys.argv[2], sys.argv[3]
mode = sys.argv[4] if len(sys.argv) > 4 else "x2"
assert mode in ("x2", "x2s")
ok = True
def check(cond, msg):
    global ok
    print(("OK   " if cond else "FAIL ") + msg); ok &= bool(cond)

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
parts = ["x2", "x3c4"] if mode == "x2" else ["x2s"]
check(all("%s-%s SMOKE OK" % (model, p) in txt for p in parts), "smoke passes OK (%s)" % parts)
refl = re.findall(r"reference check layer (\d) site (\w+) mask disagreement ([\d.e-]+) relative difference ([\d.e-]+) loss ratio ours/reference ([\d.]+)", txt)
check(len(refl) >= 8, "SparseGPT reference check lines: %d" % len(refl))
for li, site, flip, rel, lr in refl:
    check(float(flip) < 5e-3 and abs(float(lr) - 1) < 0.02, "  layer %s %-5s flip %.2e loss ratio %.5f" % (li, site, float(flip), float(lr)))
if mode == "x2s":
    sp = [float(x) for x in re.findall(r"per-matrix sparsity [^\n]*", txt) for x in re.findall(r"=([\d.]+)", x)]
    check(len(sp) > 0 and all(0.499 <= z <= 0.51 for z in sp), "per-matrix sparsity: %d matrices, range [%s, %s]" % (
        len(sp), min(sp) if sp else "-", max(sp) if sp else "-"))
check(all("%s-%s DONE" % (model, p) in txt for p in parts) and "ALL DONE" in txt, "all parts DONE")

M = json.load(open(ref))
files = {p: json.load(open(os.path.join(d, "results_%s-%s.json" % (model, p)))) for p in parts}
if mode == "x2":
    exp = ["base", "rtn", "mag", "gptq|EN|0.01|mid|d0", "gptq|C4S|0.01|mid|d0", "gptq|C4S|0.01|bos|d0"] + [
        "%s|%s|%s%s|d0" % (m, c, "0.01|" if m == "sgpt" else "", f) for c in ["EN", "BAL21"] for f in ["mid", "bos"] for m in ["sgpt", "awq", "wanda"]]
    check(sorted(files["x2"]["nll_bits"]) == sorted(exp), "x2 variants complete (%d)" % len(files["x2"]["nll_bits"]))
    check(sorted(files["x3c4"]["nll_bits"]) == ["base", "gptq|ENC4|0.01|mid|d0"], "x3c4 variants complete")
else:
    exp = ["base", "gptq|EN|0.01|mid|d0"] + ["sgpt|%s|0.01|%s|d0" % (c, f) for c in ["EN", "BAL21"] for f in ["mid", "bos"]]
    check(sorted(files["x2s"]["nll_bits"]) == sorted(exp), "x2s variants complete (%d)" % len(files["x2s"]["nll_bits"]))
for p, X in files.items():
    check(X["bytes"] == M["bytes"], "%s bytes identical to main grid" % p)
    check(X.get("partial") is False, "%s partial=False" % p)
    for v in ["base", "rtn", "gptq|EN|0.01|mid|d0"]:
        if v in X["nll_bits"]:
            md = max(np.abs(np.array(M["nll_bits"][v][l]) - np.array(X["nll_bits"][v][l])).max() for l in M["langs"])
            check(md == 0.0, "%s %s identical to main grid, start token (max abs diff %g)" % (p, v, md))
            if v in (M.get("nll_bits_nostart") or {}) and v in (X.get("nll_bits_nostart") or {}):
                mn = max(np.abs(np.array(M["nll_bits_nostart"][v][l]) - np.array(X["nll_bits_nostart"][v][l])).max() for l in M["langs"])
                check(mn == 0.0, "%s %s identical to main grid, no start token (max abs diff %g)" % (p, v, mn))
            if v in (M.get("wikitext_ppl") or {}) and v in (X.get("wikitext_ppl") or {}):
                check(list(M["wikitext_ppl"][v]) == list(X["wikitext_ppl"][v]), "%s %s WikiText-2 ppl identical" % (p, v))
    for t in ["nll_bits", "nll_bits_nostart"]:
        nan = [v for v, per in (X.get(t) or {}).items() if any(not np.all(np.isfinite(per[l])) for l in per)]
        check(not nan, "%s %s no NaN/inf %s" % (p, t, nan or ""))
print("\nVALIDATION", "PASSED" if ok else "FAILED")
sys.exit(0 if ok else 1)
