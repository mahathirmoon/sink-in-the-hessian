# Belebele accuracy with 95% CIs: paired cluster bootstrap over the 300 questions (the same questions in all 21
# languages, so a question is resampled jointly across languages). Reports mean accuracy per variant and paired
# differences between the key variants. Run: python -I analyze_bele.py
# Labels carry the GPTQ damping: Belebele was only run for EN-mid at .01 and for EN-bos / BAL-bos at .1, so
# "EN-bos .1 - EN-mid .01" mixes the format effect with the damping effect.
import json, glob, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze_stats import seed_for, skip_folder

B = 10000
KEYS = {"base": "base", "rtn": "rtn", "EN-mid .01": "gptq|EN|0.01|mid|d0", "EN-bos .1": "gptq|EN|0.1|bos|d0",
        "BAL-bos .1": "gptq|BAL21|0.1|bos|d0", "released": "released"}
PAIRS = [("BAL-bos .1", "EN-mid .01"), ("EN-bos .1", "EN-mid .01"), ("BAL-bos .1", "EN-bos .1"), ("EN-mid .01", "rtn"),
         ("BAL-bos .1", "rtn"), ("EN-bos .1", "rtn"), ("released", "EN-mid .01"), ("released", "BAL-bos .1")]


def load():
    models = {}
    for f in sorted(glob.glob(os.path.join(HERE, "*", "*", "results_*.json"))):
        if skip_folder(f) or os.path.basename(os.path.dirname(f)).startswith("x"):
            continue
        R = json.load(open(f))
        name = os.path.basename(f)[8:-5].rsplit("-", 1)[0]
        gold = R.get("bele_gold") or {}
        for v, lp in (R.get("bele") or {}).items():
            langs = [l for l in R["langs"] if len(lp.get(l, []))]
            if not langs:
                continue
            # correct[q, lang]
            corr = np.stack([np.argmax(np.array(lp[l]), 1) == np.array(gold[l][:len(lp[l])]) for l in langs], 1)
            models.setdefault(name, {})[v] = (corr.astype(float), langs)
    return models


if __name__ == "__main__":
    out = {}
    for m, V in load().items():
        rng = np.random.default_rng(seed_for("bele", m))       # per-model seed: independent of the other models
        nq = next(iter(V.values()))[0].shape[0]
        idx = rng.integers(0, nq, (B, nq))
        short = {k: V[v][0] for k, v in KEYS.items() if v in V}
        print("\n==", m, "| questions", nq, "| languages", len(next(iter(V.values()))[1]))
        res = {}
        for k, c in short.items():
            a = c.mean(1)                                     # per-question accuracy over languages
            bs = a[idx].mean(1)
            res[k] = dict(acc=float(a.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
            print("  %-9s %.3f  [%.3f, %.3f]" % (k, a.mean(), res[k]["lo"], res[k]["hi"]))
        for x, y in PAIRS:
            if x in short and y in short:
                d = short[x].mean(1) - short[y].mean(1)
                bs = d[idx].mean(1)
                lo, hi = np.percentile(bs, [2.5, 97.5])
                p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
                res[x + " - " + y] = dict(diff=float(d.mean()), lo=float(lo), hi=float(hi), p=float(p))
                print("  %-26s %+6.3f  [%+.3f, %+.3f]  p=%.4f %s" % (x + " - " + y, d.mean(), lo, hi, p,
                                                                     "*" if lo > 0 or hi < 0 else ""))
        out[m] = res
    json.dump(out, open(os.path.join(HERE, "bele_ci.json"), "w"), indent=1)
