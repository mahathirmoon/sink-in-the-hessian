# Consolidated analysis of the final runs: per model x variant, mean/worst D (% BPB increase over the 16-bit base, 21 FLORES
# languages, start-token evaluation), number of languages where the variant is significantly WORSE / BETTER than RTN
# (paired passage bootstrap within each language, one-sided in each direction, Holm over the 21 languages at alpha 0.05),
# and Belebele accuracy where measured.
# Reproducibility: every (model, variant, language) test has its own seed and B = 20000, so a count never depends on
# which other results files exist or in which order they are read.
import json, glob, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze_stats import seed_for, skip_folder, superseded

B = 20000


def load_model_runs():
    runs = {}
    for f in sorted(glob.glob(os.path.join(HERE, "*", "*", "results_*.json"))):
        if skip_folder(f) or os.path.basename(os.path.dirname(os.path.dirname(f))).startswith(("6_", "7_", "8_", "9_", "10_", "11_")):   # groups added after this script (20 Nov)
            continue
        R = json.load(open(f))
        name = os.path.basename(f)[8:-5].rsplit("-", 1)[0]  # results_<Model>-<part>.json
        d = runs.setdefault(name, {"nll": {}, "bytes": None, "bele": {}, "langs": R["langs"]})
        d["bytes"] = R["bytes"]
        for v, per in R["nll_bits"].items():
            if superseded(f, v):
                continue
            if v in d["nll"]:   # the same variant re-evaluated in another file must be bit-identical
                assert all(d["nll"][v][l] == per[l] for l in per), (name, v, f)
            d["nll"][v] = per
        gold = R.get("bele_gold") or {}
        for v, lp in (R.get("bele") or {}).items():
            accs = {l: float(np.mean(np.argmax(np.array(lp[l]), 1) == np.array(gold[l]))) for l in lp if len(lp[l])}
            if accs:
                d["bele"][v] = accs
    return runs


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, k in enumerate(o):
        run = max(run, (m - i) * p[k]); adj[k] = min(1, run)
    return adj


def analyse(name, d):
    langs = d["langs"]; nll = d["nll"]; by = d["bytes"]
    base = {l: np.array(nll["base"][l]) for l in langs}
    bt = {l: np.array(by[l], dtype=float) for l in langs}
    def D(v, l):
        x = np.array(nll[v][l])
        return 100 * (x.sum() / bt[l].sum()) / (base[l].sum() / bt[l].sum()) - 100
    out = {}
    for v in nll:
        if v == "base":
            continue
        Ds = np.array([D(v, l) for l in langs])
        row = dict(mean=Ds.mean(), worst=Ds.max(), worst_lang=langs[int(Ds.argmax())], bn=Ds[langs.index("bn")] if "bn" in langs else np.nan)
        if v != "rtn" and "rtn" in nll:
            pw, pb = [], []
            for l in langs:
                rng = np.random.default_rng(seed_for(name, v, l))
                n = len(base[l]); idx = rng.integers(0, n, (B, n))
                x = np.array(nll[v][l]); r = np.array(nll["rtn"][l])
                diff = (x - r)[idx].sum(1)                      # >0: variant worse than RTN
                pw.append((np.sum(diff <= 0) + 1) / (B + 1)); pb.append((np.sum(diff >= 0) + 1) / (B + 1))
            row["worse"] = int((holm(pw) < 0.05).sum()); row["better"] = int((holm(pb) < 0.05).sum())
        acc = d["bele"].get(v)
        if acc is not None:
            row["bele"] = float(np.mean(list(acc.values())))
        out[v] = row
    if "base" in d["bele"]:
        out["base"] = dict(bele=float(np.mean(list(d["bele"]["base"].values()))))
    return out


if __name__ == "__main__":
    runs = load_model_runs()
    res = {m: analyse(m, d) for m, d in runs.items()}
    json.dump(res, open(os.path.join(HERE, "final_summary.json"), "w"), indent=1, default=float)
    for m, rows in res.items():
        print("\n==", m)
        for v, r in rows.items():
            print("  %-26s mean %6.2f  worst %6.2f (%s)  bn %6.2f  worse %3s better %3s  bele %s" % (
                v, r.get("mean", np.nan), r.get("worst", np.nan), r.get("worst_lang", "-"), r.get("bn", np.nan),
                r.get("worse", "-"), r.get("better", "-"), ("%.3f" % r["bele"]) if "bele" in r and r["bele"] == r["bele"] else "-"))
