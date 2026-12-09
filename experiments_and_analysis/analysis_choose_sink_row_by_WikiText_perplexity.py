# Can a cheap English check decide "keep or drop the sink row"?  (written 25 Nov 2026; local analysis, no new runs)
# For every model x quantisation setting that has both calibration formats
#   "start token kept, sink row kept"  (bos)   and   "start token kept, sink row removed"  (bos-1),
# compare the choice made by English WikiText-2 perplexity (one number, cheap) with the truth on 21-language FLORES (mean D)
# and on Bangla alone. Also: if WikiText picks the calibration format among all formats tried, how much worse is it than the best?
# Reads only raw results_*.json (groups 1-4 and 6; group 5 and the GPTQModel-toolkit files have no WikiText numbers).
# Run: python -I analysis_choose_sink_row_by_WikiText_perplexity.py
import glob, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
out = []
def say(s=""):
    print(s); out.append(s)

NLL, WT, LANGS, SRC = {}, {}, {}, {}
for f in sorted(glob.glob(os.path.join(HERE, "*", "*", "results_*.json"))):
    group, folder = f.split(os.sep)[-3], os.path.basename(os.path.dirname(f))
    if group.startswith(("5_", "7_", "9_", "10_", "11_")) or "PARTIAL" in folder or "FAILED" in folder or folder.startswith("_") or f.endswith("-x9.json"):
        continue
    R = json.load(open(f))
    m = os.path.basename(f)[8:-5].rsplit("-", 1)[0]
    L = R["langs"]; LANGS.setdefault(m, L); assert LANGS[m] == L, f
    wt = R.get("wikitext_ppl") or {}
    for v, p in R["nll_bits"].items():
        if f.endswith("-x2.json") and v.startswith("sgpt|"):
            continue
        arr = {l: np.asarray(p[l], float) for l in L}
        if v in NLL.setdefault(m, {}):
            if v == "base":
                assert all(np.allclose(NLL[m][v][l], arr[l], rtol=0, atol=1e-6) for l in L), ("base differs", f)
            continue
        NLL[m][v] = arr; SRC.setdefault(m, {})[v] = folder
        if v in wt:
            WT.setdefault(m, {})[v] = wt[v]

def D(m, v, langs=None):
    langs = langs or LANGS[m]
    return float(np.mean([100.0 * (NLL[m][v][l].sum() / NLL[m]["base"][l].sum() - 1.0) for l in langs]))

def boot_diff(m, a, b, B=2000, seed=7):
    """two-level paired bootstrap (languages, passages) of D(a) - D(b)"""
    rng = np.random.default_rng(seed); L = LANGS[m]; vals = np.empty(B)
    for i in range(B):
        acc = 0.0
        for j in rng.choice(len(L), len(L)):
            l = L[j]; n = len(NLL[m]["base"][l]); idx = rng.integers(0, n, n)
            acc += 100 * (NLL[m][a][l][idx].sum() - NLL[m][b][l][idx].sum()) / NLL[m]["base"][l][idx].sum()
        vals[i] = acc / len(L)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

SET = {"gptq": "asymmetric", "gptq_act": "asymmetric + act-order", "gptq_sym": "symmetric", "gptq_sym_act": "symmetric + act-order"}
FMT = {"mid": "no start token", "bos": "start token, sink row kept", "bos-1": "start token, sink row removed",
       "mid-1": "no start token, first row removed", "midB": "body + sink row", "midA0.25": "body + sink row x 1/4",
       "midR": "body + random row"}
key = lambda meth, f: "%s|EN|0.01|%s|d0" % (meth, f)

say("== Part 1. Keep or drop the sink row: does English WikiText-2 perplexity (with start token) pick the same as FLORES?")
say("   dFLORES = D(sink removed) - D(sink kept) over 21 languages; >0 means keeping is better.  [95% CI]  * = CI excludes 0")
say("   %-24s %-24s %8s %18s %8s %8s %8s  %s" % ("model", "setting", "dFLORES", "CI", "dBangla", "dWT", "dWT-nb", "WikiText agrees?"))
rows = []
for m in sorted(NLL):
    for meth in SET:
        a, b = key(meth, "bos-1"), key(meth, "bos")
        if a in NLL[m] and b in NLL[m] and a in WT.get(m, {}) and b in WT.get(m, {}):
            dF, dB = D(m, a) - D(m, b), D(m, a, ["bn"]) - D(m, b, ["bn"])
            lo, hi = boot_diff(m, a, b)
            dW, dWn = WT[m][a][1] - WT[m][b][1], WT[m][a][0] - WT[m][b][0]
            sig = lo > 0 or hi < 0
            agree, agree_bn = np.sign(dW) == np.sign(dF), np.sign(dW) == np.sign(dB)
            rows.append(dict(model=m, setting=SET[meth], dF=dF, lo=lo, hi=hi, sig=bool(sig), dB=dB, dW=dW, dWn=dWn,
                             agree=bool(agree), agree_bn=bool(agree_bn)))
            say("   %-24s %-24s %+8.2f [%+6.2f,%+6.2f]%s %+8.2f %+8.3f %+8.3f  %s" % (
                m, SET[meth], dF, lo, hi, "*" if sig else " ", dB, dW, dWn, "yes" if agree else "NO"))
n, ag = len(rows), sum(r["agree"] for r in rows)
ns = [r for r in rows if r["sig"]]
say("\n   WikiText picks the FLORES-better option in %d / %d cases; in %d / %d cases where FLORES difference is significant."
    % (ag, n, sum(r["agree"] for r in ns), len(ns)))
say("   WikiText picks the Bangla-better option in %d / %d cases." % (sum(r["agree_bn"] for r in rows), n))
say("   Keeping the sink row is FLORES-better in %d / %d cases (significant in %d)." % (
    sum(r["dF"] > 0 for r in rows), n, sum(r["dF"] > 0 and r["sig"] for r in rows)))
dis = [r for r in rows if not r["agree"]]
if dis:
    say("   Disagreements: " + "; ".join("%s %s (dFLORES %+.2f%s)" % (r["model"], r["setting"], r["dF"], "*" if r["sig"] else ", not significant") for r in dis))

say("\n== Part 2. Pick the calibration format by WikiText among ALL formats tried for that model x setting")
say("   regret = D(format WikiText picks) - D(best format on FLORES); compared with always using 'start token, sink row kept'")
say("   %-24s %-24s %-34s %-34s %7s %10s" % ("model", "setting", "WikiText picks", "FLORES best", "regret", "keep-regret"))
reg, regk = [], []
for m in sorted(NLL):
    for meth in SET:
        fs = [f for f in FMT if key(meth, f) in NLL[m] and key(meth, f) in WT.get(m, {})]
        if len(fs) < 3 or "bos" not in fs:
            continue
        pick = min(fs, key=lambda f: WT[m][key(meth, f)][1]); best = min(fs, key=lambda f: D(m, key(meth, f)))
        r, rk = D(m, key(meth, pick)) - D(m, key(meth, best)), D(m, key(meth, "bos")) - D(m, key(meth, best))
        reg.append(r); regk.append(rk)
        say("   %-24s %-24s %-34s %-34s %7.2f %10.2f" % (m, SET[meth], FMT[pick], FMT[best], r, rk))
say("\n   mean regret: WikiText choice %.2f | always keep sink row %.2f  (D points, %d model x setting cells)" % (
    np.mean(reg), np.mean(regk), len(reg)))
json.dump(dict(part1=rows, part2_mean_regret_wikitext=float(np.mean(reg)), part2_mean_regret_keep=float(np.mean(regk))),
          open(os.path.join(HERE, "analysis_choose_sink_row_by_WikiText_perplexity.json"), "w"), indent=1)
open(os.path.join(HERE, "analysis_choose_sink_row_by_WikiText_perplexity.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")
