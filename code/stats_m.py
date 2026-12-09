# Statistics the reviewers asked for:
# (1) per-language GPTQ-vs-RTN tests with Holm correction over 21 languages, for every model;
# (2) a hierarchical bootstrap over calibration draws and passages (models with three draws);
# (3) a regression of the per-language harm on simple covariates and log kappa-free features, with model fixed effects.
import json, os, sys
import numpy as np

R = "<LOCAL>"
SCRIPT_LATIN = {"en", "es", "fr", "de", "sw", "tr", "vi", "id", "yo"}
NB = 4000
rng = np.random.default_rng(0)

MODELS = [("Qwen-0.6B", "e3_damping/results_Qwen-0.6B.json"), ("Llama-1B", "e3_damping/results_Llama-1B.json"),
          ("Qwen-1.7B", "e3_damping/results_Qwen-1.7B.json"), ("Llama-3B", "e4b_scale/results_Llama-3B.json"),
          ("Qwen-4B", "e4b_scale/results_Qwen-4B.json"), ("Qwen-8B", "e5_8b/results_Qwen-8B.json"),
          ("Llama-8B", "e8_llama8b/results_Llama-8B.json")]


def load(p):
    r = json.load(open(os.path.join(R, p)))
    nll = {k: {l: np.array(v[l]) for l in v} for k, v in r["nll_bits"].items()}
    return r, nll


def holm(p):
    p = np.asarray(p)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(o):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def diff_boot(nll, key, ref, l, idx):
    b = nll["base"][l][idx].sum(-1)
    return 100 * (nll[key][l][idx].sum(-1) - nll[ref][l][idx].sum(-1)) / b


out = {"holm": {}, "draws": {}, "regression": {}}
print("(1) languages where English-calibrated GPTQ (damp 0.01) differs from RTN: raw 95% CI vs Holm-adjusted p < 0.05")
rows = []
for tag, p in MODELS:
    if not os.path.exists(os.path.join(R, p)):
        print("  %-10s (not available yet)" % tag)
        continue
    r, nll = load(p)
    key = "gptq|EN|0.01"
    langs = r["langs"]
    pv, worse_raw, sign = [], 0, {}
    for l in langs:
        n = len(nll["base"][l])
        idx = rng.integers(0, n, (NB, n))
        d = diff_boot(nll, key, "rtn", l, idx)
        pt = 100 * (nll[key][l].sum() - nll["rtn"][l].sum()) / nll["base"][l].sum()
        sign[l] = pt
        pv.append(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1.0 / NB))
        worse_raw += np.percentile(d, 2.5) > 0
    adj = holm(pv)
    worse_h = [l for l, a in zip(langs, adj) if a < 0.05 and sign[l] > 0]
    better_h = [l for l, a in zip(langs, adj) if a < 0.05 and sign[l] < 0]
    out["holm"][tag] = dict(worse_raw=int(worse_raw), worse_holm=worse_h, better_holm=better_h)
    print("  %-10s worse: raw %2d, Holm %2d | better (Holm) %2d | Holm-worse: %s" % (tag, worse_raw, len(worse_h), len(better_h), " ".join(worse_h)))
    base_bpb = {l: nll["base"][l].sum() / np.sum(r["bytes"][l]) for l in langs}
    tpb = {l: r["tokens_per_passage"][l] / np.mean(r["bytes"][l]) for l in langs}
    for l in langs:
        rows.append((tag, l, sign[l], 0.0 if l in SCRIPT_LATIN else 1.0, np.log(tpb[l]), base_bpb[l], 1.0 if l == "en" else 0.0))

print("\n(2) hierarchical bootstrap over 3 calibration draws x passages: languages worse than RTN (95% CI), Holm count")
DRAWS = {"Llama-1B": ["e3_damping/results_Llama-1B.json", "e7_calibration_draws/results_Llama-1B-d1.json",
                      "e7_calibration_draws/results_Llama-1B-d2.json"],
         "Qwen-1.7B": ["e3_damping/results_Qwen-1.7B.json", "e7_calibration_draws/results_Qwen-1.7B-d1.json",
                       "e7_calibration_draws/results_Qwen-1.7B-d2.json"]}
for tag, files in DRAWS.items():
    rs = [load(f) for f in files]
    langs = rs[0][0]["langs"]
    for key in ("gptq|EN|0.01", "gptq|EN|0.1", "gptq|BAL21|0.01", "gptq|BAL21|0.1"):
        pv, lo, hi, pt = [], [], [], []
        for l in langs:
            n = len(rs[0][1]["base"][l])
            idx = rng.integers(0, n, (NB, n))
            dsel = rng.integers(0, len(rs), (NB, len(rs)))
            per = np.stack([diff_boot(nll, key, "rtn", l, idx) for _, nll in rs])      # (draws, NB)
            d = per[dsel, np.arange(NB)[:, None]].mean(1)
            point = np.mean([100 * (nll[key][l].sum() - nll["rtn"][l].sum()) / nll["base"][l].sum() for _, nll in rs])
            pt.append(point)
            lo.append(np.percentile(d, 2.5))
            hi.append(np.percentile(d, 97.5))
            pv.append(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()) + 1.0 / NB))
        adj = holm(pv)
        w_ci = [l for l, a in zip(langs, lo) if a > 0]
        w_h = [l for l, a, p_ in zip(langs, adj, pt) if a < 0.05 and p_ > 0]
        b_h = [l for l, a, p_ in zip(langs, adj, pt) if a < 0.05 and p_ < 0]
        out["draws"]["%s %s" % (tag, key)] = dict(worse_ci=w_ci, worse_holm=w_h, better_holm=b_h, mean_diff=float(np.mean(pt)))
        print("  %-10s %-16s mean diff %+5.2f pp | worse: CI %2d, Holm %2d | better (Holm) %2d" % (tag, key, np.mean(pt), len(w_ci), len(w_h), len(b_h)))

print("\n(3) regression of D(GPTQ-EN) - D(RTN) on language covariates with model fixed effects (bootstrap over languages)")
tags = sorted(set(r[0] for r in rows))
y = np.array([r[2] for r in rows])
Xc = np.array([[r[3], r[4], r[5], r[6]] for r in rows])
names = ["non-Latin script", "log tokens per byte", "baseline BPB", "English"]
FE = np.array([[1.0 if r[0] == t else 0.0 for t in tags] for r in rows])
X = np.hstack([Xc, FE])
coef = np.linalg.lstsq(X, y, rcond=None)[0]
langs_all = sorted(set(r[1] for r in rows))
bs = []
for _ in range(2000):
    pick = rng.choice(langs_all, len(langs_all))
    ii = np.concatenate([[i for i, r in enumerate(rows) if r[1] == l] for l in pick])
    bs.append(np.linalg.lstsq(X[ii], y[ii], rcond=None)[0][:4])
bs = np.array(bs)
res = 1 - np.sum((y - X @ coef) ** 2) / np.sum((y - y.mean()) ** 2)
fe_only = np.linalg.lstsq(FE, y, rcond=None)[0]
res0 = 1 - np.sum((y - FE @ fe_only) ** 2) / np.sum((y - y.mean()) ** 2)
for i, nm in enumerate(names):
    print("  %-20s %+6.2f pp  [%+6.2f, %+6.2f]" % (nm, coef[i], np.percentile(bs[:, i], 2.5), np.percentile(bs[:, i], 97.5)))
    out["regression"][nm] = [float(coef[i]), float(np.percentile(bs[:, i], 2.5)), float(np.percentile(bs[:, i], 97.5))]
print("  R2 with covariates %.2f; model fixed effects alone %.2f; n = %d (models: %s)" % (res, res0, len(y), ", ".join(tags)))
out["regression"]["R2"] = [float(res), float(res0), len(y)]
json.dump(out, open(os.path.join(R, "stats_summary.json"), "w"), indent=1)
