# One flat table of every evaluated (model, variant): python -I make_master_csv.py -> master_results.csv
# Columns: experiment, model, method, calib, damp, format, draw, mean_D (start token), worst_D, worst_lang, D_bn, D_en,
#          D_nostart (mean, no start token), wikitext_ppl_nostart, wikitext_ppl_start, belebele_acc, quant, source_file
# WikiText-2 ppl: resident engine (<= 4B) uses all 2048-token windows of the test set, streaming engine (7-8B) the first 60.
# Superseded SparseGPT keys of -x2.json files are skipped (see analyze_stats.superseded).
import json, glob, os, csv, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze_stats import skip_folder, superseded
SYMMETRIC = {"Llama-3.1-8B-Instruct", "Qwen2.5-7B-Instruct"}   # own GPTQ / RTN symmetric there, to match the released checkpoint
rows = []


def parse(v):
    p = v.split("|")
    if p[0] in ("gptq", "sgpt", "gptq_act", "gptq_sym", "gptq_sym_act"):
        return p[0], p[1], p[2], p[3], p[4]
    if p[0] in ("awq", "wanda"):
        return p[0], p[1], "", p[2], p[3]
    return v, "", "", "", ""


def bele_acc(R, v):
    lp = (R.get("bele") or {}).get(v); gold = R.get("bele_gold") or {}
    if not lp:
        return ""
    accs = [np.mean(np.argmax(np.array(lp[l]), 1) == np.array(gold[l])) for l in lp if len(lp[l])]
    return round(float(np.mean(accs)), 4) if accs else ""


files = sorted(glob.glob(os.path.join(HERE, "*", "*", "results_*.json")))
for f in files:
    folder = os.path.basename(os.path.dirname(f))
    if skip_folder(f) or os.path.basename(os.path.dirname(os.path.dirname(f))).startswith(("6_", "7_", "8_", "9_", "10_", "11_")):   # groups added after this script (20 Nov)
        continue
    R = json.load(open(f)); L = R["langs"]
    model = os.path.basename(f)[8:-5].rsplit("-", 1)[0]
    exp = {"x1": "X1 surgery", "x4": "X4 draws", "x2": "X2 methods + X3 C4S", "x2s": "X2 SparseGPT (per-matrix)", "x6": "X6 mechanism", "x7a": "X7 toolkit settings (asym grid)", "x7b": "X7 toolkit settings (sym grid)",
           "x3c4": "X3 C4 128x2048"}.get(
        os.path.basename(f)[8:-5].rsplit("-", 1)[1], "main grid") 
    nb, ns, wt = R["nll_bits"], R.get("nll_bits_nostart") or {}, R.get("wikitext_ppl") or {}
    for v in nb:
        if v == "base" or superseded(f, v):
            continue
        Ds = np.array([100 * (np.sum(nb[v][l]) / np.sum(nb["base"][l]) - 1) for l in L])
        dns = np.mean([100 * (np.sum(ns[v][l]) / np.sum(ns["base"][l]) - 1) for l in L]) if v in ns and "base" in ns else np.nan
        meth, cal, dmp, fmt, dr = parse(v)
        rows.append(dict(experiment=exp, model=model, method=meth, calib=cal, damp=dmp, format=fmt, draw=dr,
                         mean_D=round(Ds.mean(), 3), worst_D=round(Ds.max(), 3), worst_lang=L[int(Ds.argmax())],
                         D_bn=round(Ds[L.index("bn")], 3), D_en=round(Ds[L.index("en")], 3),
                         D_nostart=round(float(dns), 3), wikitext_ppl_nostart=round(wt[v][0], 2) if v in wt else "",
                         wikitext_ppl_start=round(wt[v][1], 2) if v in wt else "", belebele_acc=bele_acc(R, v),
                         quant={"gptq_act": "4-bit g128 asymmetric, act-order", "gptq_sym": "4-bit g128 symmetric", "gptq_sym_act": "4-bit g128 symmetric, act-order", "rtn_sym": "4-bit g128 symmetric"}.get(meth) or (("4-bit g128 symmetric" if model in SYMMETRIC else "4-bit g128 asymmetric") if meth in ("gptq", "rtn")
                         else ("vendor checkpoint" if meth == "released" else "")),
                         source_file=os.path.relpath(f, HERE).replace("\\", "/")))
# drop duplicates (base / rtn / anchors re-evaluated in several files): keep the first; a duplicate whose values differ
# in any metric column is an error, not something to drop silently
VALS = ["mean_D", "worst_D", "D_bn", "D_en", "D_nostart", "wikitext_ppl_nostart", "wikitext_ppl_start", "belebele_acc"]
seen = {}
out = []
for r in rows:
    k = (r["model"], r["method"], r["calib"], r["damp"], r["format"], r["draw"])
    if k in seen:
        a = seen[k]
        for c in VALS:   # a column missing in one copy (e.g. no Belebele) is fine; differing values are not
            if a[c] != "" and r[c] != "" and not (a[c] != a[c] and r[c] != r[c]):
                assert a[c] == r[c], ("conflicting duplicate", k, c, a[c], r[c], a["source_file"], r["source_file"])
            if a[c] == "" and r[c] != "":
                a[c] = r[c]
        continue
    seen[k] = r; out.append(r)
with open(os.path.join(HERE, "master_results.csv"), "w", newline="", encoding="utf8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
print("rows", len(out), "(from", len(rows), "incl. duplicates)")
