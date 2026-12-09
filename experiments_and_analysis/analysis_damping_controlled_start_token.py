# Reviewer concern: the headline table changes the calibration format AND the damping at the same time.
# This analysis holds damping (and calibration language) fixed and measures the start-token effect alone,
# using results that already exist for the 8 base models (2 calibration languages x 2 damping values x 2 formats).
# Written 27 Nov 2026; local only, no new runs.   Run: python -I analysis_damping_controlled_start_token.py
import glob, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
NLL, LANGS = {}, {}
for f in sorted(glob.glob(os.path.join(HERE, "*", "*", "results_*.json"))):
    group, folder = f.split(os.sep)[-3], os.path.basename(os.path.dirname(f))
    if group.startswith(("5_", "6_", "7_", "9_", "10_", "11_")) or "PARTIAL" in folder or "FAILED" in folder or folder.startswith("_"):
        continue
    R = json.load(open(f)); m = os.path.basename(f)[8:-5].rsplit("-", 1)[0]; L = R["langs"]
    LANGS.setdefault(m, L); assert LANGS[m] == L, f
    for v, p in R["nll_bits"].items():
        if f.endswith("-x2.json") and v.startswith("sgpt|"):
            continue
        arr = {l: np.asarray(p[l], float) for l in L}
        if v in NLL.setdefault(m, {}):
            if v == "base":
                assert all(np.allclose(NLL[m][v][l], arr[l], rtol=0, atol=1e-6) for l in L), f
            continue
        NLL[m][v] = arr

def mD(m, v):
    return float(np.mean([100 * (NLL[m][v][l].sum() / NLL[m]["base"][l].sum() - 1) for l in LANGS[m]]))

def boot(m, a, b, B=4000, seed=2027):
    """two-level paired bootstrap of D(a) - D(b): resample languages, then passages within each language"""
    rng = np.random.default_rng(seed); L = LANGS[m]; vals = np.empty(B)
    for i in range(B):
        acc = 0.0
        for j in rng.choice(len(L), len(L)):
            l = L[j]; n = len(NLL[m]["base"][l]); idx = rng.integers(0, n, n)
            acc += 100 * (NLL[m][a][l][idx].sum() - NLL[m][b][l][idx].sum()) / NLL[m]["base"][l][idx].sum()
        vals[i] = acc / len(L)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

MODELS = ["Qwen3-0.6B", "Llama-3.2-1B", "Qwen3-1.7B", "Gemma-2-2B", "Llama-3.2-3B", "Qwen3-4B", "Mistral-7B", "Llama-3.1-8B"]
CAL = {"EN": "English", "BAL21": "21-language"}
out, rows = [], []
def say(s=""):
    print(s); out.append(s)

say("== Start-token effect with calibration language AND damping held fixed (mean D over 21 languages; lower is better)")
say("   effect = D(start token) - D(no start token); negative = the start token helps; [95% two-level bootstrap CI]; * = CI excludes 0")
say("   %-14s %-12s %7s %7s %9s %-18s" % ("model", "cell", "no-start", "start", "effect", "CI"))
for m in MODELS:
    for c in ["EN", "BAL21"]:
        for d in ["0.01", "0.1"]:
            a, b = "gptq|%s|%s|bos|d0" % (c, d), "gptq|%s|%s|mid|d0" % (c, d)
            if a not in NLL[m] or b not in NLL[m]:
                continue
            lo, hi = boot(m, a, b); eff = mD(m, a) - mD(m, b); sig = hi < 0 or lo > 0
            rows.append(dict(model=m, cal=c, damp=d, nostart=mD(m, b), start=mD(m, a), effect=eff, lo=lo, hi=hi, sig=sig))
            say("   %-14s %-12s %7.2f %7.2f %+9.2f [%+6.2f,%+6.2f]%s" % (m, "%s %s" % (CAL[c], d), mD(m, b), mD(m, a), eff, lo, hi, "*" if sig else ""))
helps = sum(r["effect"] < 0 for r in rows); sig_helps = sum(r["effect"] < 0 and r["sig"] for r in rows); sig_hurts = sum(r["effect"] > 0 and r["sig"] for r in rows)
say("\n   start token lowers damage in %d / %d cells; significantly in %d; significantly raises it in %d" % (helps, len(rows), sig_helps, sig_hurts))

say("\n== Damping effect with format fixed: D(0.1) - D(0.01)")
for m in MODELS:
    for c in ["EN", "BAL21"]:
        e_mid = mD(m, "gptq|%s|0.1|mid|d0" % c) - mD(m, "gptq|%s|0.01|mid|d0" % c)
        e_bos = mD(m, "gptq|%s|0.1|bos|d0" % c) - mD(m, "gptq|%s|0.01|bos|d0" % c)
        say("   %-14s %-12s no-start %+6.2f | start token %+6.2f" % (m, CAL[c], e_mid, e_bos))

say("\n== Single-damping headline (damping 0.01 everywhere): RTN vs standard vs English+start vs 21-language+start")
for m in MODELS:
    say("   %-14s RTN %6.2f | standard %6.2f | English+start %6.2f | 21-language+start %6.2f" % (
        m, mD(m, "rtn"), mD(m, "gptq|EN|0.01|mid|d0"), mD(m, "gptq|EN|0.01|bos|d0"), mD(m, "gptq|BAL21|0.01|bos|d0")))
json.dump(rows, open(os.path.join(HERE, "analysis_damping_controlled_start_token.json"), "w"), indent=1)
open(os.path.join(HERE, "analysis_damping_controlled_start_token.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")
