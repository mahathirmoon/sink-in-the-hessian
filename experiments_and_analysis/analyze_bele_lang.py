# Belebele per language: accuracy per (model, variant, language) and paired per-language differences with a question
# bootstrap (B = 10000, seed per model/contrast/language) and Holm over the 21 languages (two-sided).
# Also Latin vs non-Latin mean of each difference. Run: python -I analyze_bele_lang.py -> bele_lang.json
import json, glob, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze_stats import seed_for, skip_folder
from analyze_final import holm

B = 10000
LATIN = {"en", "es", "fr", "de", "tr", "vi", "id", "sw", "yo"}
KEYS = {"base": "base", "rtn": "rtn", "EN-mid .01": "gptq|EN|0.01|mid|d0", "EN-bos .1": "gptq|EN|0.1|bos|d0",
        "BAL-bos .1": "gptq|BAL21|0.1|bos|d0", "released": "released"}
PAIRS = [("BAL-bos .1", "EN-mid .01"), ("EN-mid .01", "rtn"), ("BAL-bos .1", "rtn"), ("released", "BAL-bos .1")]

models = {}
for f in sorted(glob.glob(os.path.join(HERE, "*", "*", "results_*.json"))):
    if skip_folder(f) or os.path.basename(os.path.dirname(f)).startswith("x"):
        continue
    R = json.load(open(f)); name = os.path.basename(f)[8:-5].rsplit("-", 1)[0]; gold = R.get("bele_gold") or {}
    for v, lp in (R.get("bele") or {}).items():
        ls = [l for l in R["langs"] if len(lp.get(l, []))]
        if ls:
            models.setdefault(name, {})[v] = {l: (np.argmax(np.array(lp[l]), 1) == np.array(gold[l][:len(lp[l])])).astype(float) for l in ls}
out = {}
for m, V in models.items():
    S = {k: V[v] for k, v in KEYS.items() if v in V}
    langs = list(next(iter(S.values())))
    o = out[m] = {"acc": {k: {l: float(c[l].mean()) for l in langs} for k, c in S.items()}, "diff": {}}
    print("\n== %s  (Belebele accuracy, %d questions x %d languages)" % (m, len(S["base"][langs[0]]), len(langs)))
    print("  %-11s %s" % ("", " ".join("%5s" % l for l in langs)))
    for k in S:
        print("  %-11s %s" % (k, " ".join("%5.1f" % (100 * o["acc"][k][l]) for l in langs)))
    for a, b in PAIRS:
        if a not in S or b not in S:
            continue
        rows, pw = {}, []
        for l in langs:
            dq = S[a][l] - S[b][l]; n = len(dq)
            bs = dq[np.random.default_rng(seed_for("bele-lang", m, a, b, l)).integers(0, n, (B, n))].mean(1)
            p = min(1.0, 2 * min((np.sum(bs <= 0) + 1) / (B + 1), (np.sum(bs >= 0) + 1) / (B + 1)))
            rows[l] = dict(diff=float(dq.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), p=p); pw.append(p)
        adj = holm(pw)
        for l, q in zip(langs, adj):
            rows[l]["p_holm"] = float(q)
        lat = [rows[l]["diff"] for l in langs if l in LATIN]; non = [rows[l]["diff"] for l in langs if l not in LATIN]
        o["diff"]["%s - %s" % (a, b)] = dict(per_lang=rows, latin_mean=float(np.mean(lat)), nonlatin_mean=float(np.mean(non)),
                                              n_sig_pos=int(sum(rows[l]["p_holm"] < .05 and rows[l]["diff"] > 0 for l in langs)),
                                              n_sig_neg=int(sum(rows[l]["p_holm"] < .05 and rows[l]["diff"] < 0 for l in langs)))
        x = o["diff"]["%s - %s" % (a, b)]
        print("  %-24s pp: %s | Latin %+.1f non-Latin %+.1f | Holm sig +%d / -%d" % (
            "%s - %s" % (a, b), " ".join("%+5.1f" % (100 * rows[l]["diff"]) for l in langs), 100 * x["latin_mean"],
            100 * x["nonlatin_mean"], x["n_sig_pos"], x["n_sig_neg"]))
json.dump(out, open(os.path.join(HERE, "bele_lang.json"), "w"), indent=1)
