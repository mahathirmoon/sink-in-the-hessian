# Devil's-advocate check (8 Dec 2026): does the STRUCTURAL fix (start token) reduce the non-Latin vs Latin
# disparity, or is the disparity only a calibration-LANGUAGE effect (Chimoto / Marchisio)?
# Uses only results that already exist (same 32 cells as analysis_damping_controlled_start_token.py). No new runs.
#
# Questions fixed before looking at the numbers:
#  Q1  Per cell: is the start token's damage reduction larger for non-Latin than for Latin languages?
#      gap = mean_nonLatin(effect_l) - mean_Latin(effect_l), effect_l = D_l(start) - D_l(no start);
#      negative gap = the start token helps non-Latin languages MORE. Absolute and relative (effect_l / D_l(no start)).
#  Q2  English calibration, damping 0.01 (the Table-9 setting): script disparity of extra damage over RTN,
#      disp(v) = mean_nonLatin(D_l(v) - D_l(rtn)) - mean_Latin(D_l(v) - D_l(rtn)),
#      for v = standard (no start), start token, 21-language (no start). Which fix removes more of the disparity?
#  Q3  Bangla: its start-token effect and its rank among the 21 languages.
# CI: two-level bootstrap within model (resample languages within each script group, then passages), B=2000.
# Run: python -I analysis_start_token_effect_by_script.py
import glob, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LATIN = {"en", "es", "fr", "de", "tr", "vi", "id", "sw", "yo"}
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
            continue
        NLL[m][v] = arr

def Dl(m, v, l, idx=None):
    a, b = NLL[m][v][l], NLL[m]["base"][l]
    if idx is not None:
        a, b = a[idx], b[idx]
    return 100 * (a.sum() / b.sum() - 1)

def gap_stat(m, a, b, rel=False, idxs=None, langs=None):
    """mean_nonLatin - mean_Latin of [D_l(a) - D_l(b)] (rel: divided by D_l(b))"""
    langs = langs or LANGS[m]; nl, la = [], []
    for k, l in enumerate(langs):
        idx = None if idxs is None else idxs[k]
        e = Dl(m, a, l, idx) - Dl(m, b, l, idx)
        if rel:
            e = e / Dl(m, b, l, idx)
        (la if l in LATIN else nl).append(e)
    return float(np.mean(nl) - np.mean(la)), float(np.mean(nl)), float(np.mean(la))

def boot_gap(m, a, b, rel=False, B=2000, seed=2027):
    rng = np.random.default_rng(seed); L = LANGS[m]
    lat = [l for l in L if l in LATIN]; non = [l for l in L if l not in LATIN]; vals = np.empty(B)
    for i in range(B):
        langs = list(rng.choice(non, len(non))) + list(rng.choice(lat, len(lat)))
        idxs = [rng.integers(0, len(NLL[m]["base"][l]), len(NLL[m]["base"][l])) for l in langs]
        vals[i] = gap_stat(m, a, b, rel, idxs, langs)[0]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

NATIVE = ["Llama-3.2-1B", "Gemma-2-2B", "Llama-3.2-3B", "Mistral-7B", "Llama-3.1-8B"]
QWEN = ["Qwen3-0.6B", "Qwen3-1.7B", "Qwen3-4B"]
CAL = {"EN": "English", "BAL21": "21-language"}
out, res = [], {"Q1": [], "Q2": [], "Q3": []}
def say(s=""):
    print(s); out.append(s)

say("== Q1. Start-token effect by script, language and damping fixed")
say("   effect = D(start) - D(no start) per language; gap = non-Latin mean - Latin mean; negative gap = helps non-Latin MORE")
say("   %-13s %-16s %9s %9s %9s %-17s %9s %-17s" % ("model", "cell", "nonLatin", "Latin", "gap", "95% CI", "rel.gap", "95% CI (rel)"))
for grp, models in (("native", NATIVE), ("qwen", QWEN)):
    for m in models:
        for c in ["EN", "BAL21"]:
            for d in ["0.01", "0.1"]:
                a, b = "gptq|%s|%s|bos|d0" % (c, d), "gptq|%s|%s|mid|d0" % (c, d)
                g, nl, la = gap_stat(m, a, b); lo, hi = boot_gap(m, a, b)
                gr, _, _ = gap_stat(m, a, b, rel=True); lor, hir = boot_gap(m, a, b, rel=True)
                res["Q1"].append(dict(group=grp, model=m, cal=c, damp=d, nonlatin=nl, latin=la, gap=g, lo=lo, hi=hi,
                                      rel_gap=gr, rel_lo=lor, rel_hi=hir))
                say("   %-13s %-16s %+9.2f %+9.2f %+9.2f [%+6.2f,%+6.2f]%s %+8.1f%% [%+5.1f,%+5.1f]%s" % (
                    m, "%s %s" % (CAL[c], d), nl, la, g, lo, hi, "*" if (hi < 0 or lo > 0) else " ",
                    100 * gr, 100 * lor, 100 * hir, "*" if (hir < 0 or lor > 0) else ""))
for grp in ("native", "qwen"):
    R = [r for r in res["Q1"] if r["group"] == grp]
    say("   %s: helps non-Latin more (gap<0) in %d/%d cells (sig %d; sig opposite %d); mean gap %+.2f; "
        "relative: more in %d/%d (sig %d; sig opposite %d), mean rel gap %+.1f%%" % (
            grp, sum(r["gap"] < 0 for r in R), len(R), sum(r["hi"] < 0 for r in R), sum(r["lo"] > 0 for r in R),
            np.mean([r["gap"] for r in R]), sum(r["rel_gap"] < 0 for r in R), len(R), sum(r["rel_hi"] < 0 for r in R),
            sum(r["rel_lo"] > 0 for r in R), 100 * np.mean([r["rel_gap"] for r in R])))

say("\n== Q2. Script disparity of extra damage over RTN (English or 21-language calibration, damping 0.01)")
say("   disp = [non-Latin mean - Latin mean] of D_l(v) - D_l(RTN); share removed relative to standard")
say("   %-13s %10s %10s %10s %14s %14s" % ("model", "standard", "+start", "21-lang", "removed:start", "removed:21lang"))
for grp, models in (("native", NATIVE), ("qwen", QWEN)):
    for m in models:
        ds = gap_stat(m, "gptq|EN|0.01|mid|d0", "rtn")[0]; db = gap_stat(m, "gptq|EN|0.01|bos|d0", "rtn")[0]
        dl = gap_stat(m, "gptq|BAL21|0.01|mid|d0", "rtn")[0]
        lo, hi = boot_gap(m, "gptq|EN|0.01|bos|d0", "gptq|EN|0.01|mid|d0")
        res["Q2"].append(dict(group=grp, model=m, standard=ds, start=db, lang21=dl, start_minus_standard_CI=[lo, hi]))
        say("   %-13s %+10.2f %+10.2f %+10.2f %13.0f%% %13.0f%%" % (m, ds, db, dl, 100 * (ds - db) / ds if ds else np.nan,
                                                                  100 * (ds - dl) / ds if ds else np.nan))
    R = [r for r in res["Q2"] if r["group"] == grp]
    say("   %-13s %+10.2f %+10.2f %+10.2f   (mean over %s models)" % ("MEAN " + grp, np.mean([r["standard"] for r in R]),
        np.mean([r["start"] for r in R]), np.mean([r["lang21"] for r in R]), grp))

say("\n== Q3. Bangla: start-token effect (English, damping 0.01) and its rank (1 = largest benefit of 21)")
for m in NATIVE + QWEN:
    a, b = "gptq|EN|0.01|bos|d0", "gptq|EN|0.01|mid|d0"
    eff = {l: Dl(m, a, l) - Dl(m, b, l) for l in LANGS[m]}
    rank = sorted(eff, key=lambda l: eff[l]).index("bn") + 1
    res["Q3"].append(dict(model=m, bn_effect=eff["bn"], bn_rank=rank, mean_effect=float(np.mean(list(eff.values())))))
    say("   %-13s Bangla %+7.2f (rank %2d/21) | all-language mean %+6.2f" % (m, eff["bn"], rank, np.mean(list(eff.values()))))

# Q4 (added 8 Dec 2026 for the paper figure; descriptive only, no test): per language, the start-token effect
# (English, damping 0.01) divided by the model's all-language mean effect, averaged over the 5 native models.
# 1.0 = the language gains as much as the average language. Qwen omitted: its mean effects are near 0, so ratios blow up.
say("\n== Q4. Native models: start-token benefit per language relative to the model's mean benefit (English, 0.01)")
res["Q4"] = []
a, b = "gptq|EN|0.01|bos|d0", "gptq|EN|0.01|mid|d0"
ratios = {l: [] for l in LANGS[NATIVE[0]]}
for m in NATIVE:
    eff = {l: Dl(m, a, l) - Dl(m, b, l) for l in LANGS[m]}; mu = float(np.mean(list(eff.values())))
    for l in eff:
        ratios[l].append(eff[l] / mu)
for l in sorted(ratios, key=lambda l: -np.mean(ratios[l])):
    r = ratios[l]
    res["Q4"].append(dict(lang=l, latin=l in LATIN, mean_ratio=float(np.mean(r)), min_ratio=float(np.min(r)),
                          max_ratio=float(np.max(r)), per_model=dict(zip(NATIVE, map(float, r)))))
    say("   %-3s %-9s mean %5.2fx  (range %5.2f to %5.2f)" % (l, "Latin" if l in LATIN else "non-Latin", np.mean(r),
                                                            np.min(r), np.max(r)))

# Q5 (added 9 Dec 2026, reviewer question "script or tokenization?"): tokenizer fertility = tokens per UTF-8 byte of
# the same FLORES passages for each model's own tokenizer (tokens_per_passage / mean bytes, from the main-grid file).
# Pooled over the 5 native models (21 languages each): regress the benefit ratio of Q4 on within-model-centred
# log fertility and a non-Latin indicator. CI: bootstrap over the 21 languages (all models of a language together),
# B = 10000, seed 2027. Also absolute benefit (points) with model fixed effects.
say("\n== Q5. Native models: does tokenizer fertility explain the per-language start-token benefit? (English, 0.01)")
FERT = {}
for m in NATIVE:
    f = [x for x in glob.glob(os.path.join(HERE, "1_*", "*", "results_%s-A.json" % m)) if "PARTIAL" not in x][0]
    R = json.load(open(f))
    FERT[m] = {l: R["tokens_per_passage"][l] / float(np.mean(R["bytes"][l])) for l in LANGS[m]}
L21 = LANGS[NATIVE[0]]
rows = []
for m in NATIVE:
    eff = {l: Dl(m, b, l) - Dl(m, a, l) for l in L21}          # benefit = D(no start) - D(start), positive = helps
    mu = float(np.mean(list(eff.values())))
    lf = {l: np.log(FERT[m][l]) for l in L21}; lf_mu = float(np.mean(list(lf.values())))
    for l in L21:
        rows.append((m, l, eff[l] / mu, eff[l], lf[l] - lf_mu, 0.0 if l in LATIN else 1.0))


def fit(rs, y_col):
    ms = sorted({r[0] for r in rs})
    X = np.array([[r[4], r[5]] + [1.0 if r[0] == mm else 0.0 for mm in ms] for r in rs])
    y = np.array([r[y_col] for r in rs])
    return np.linalg.lstsq(X, y, rcond=None)[0][:2]


q5 = {}
for name, col in (("benefit ratio", 2), ("benefit, points", 3)):
    coef = fit(rows, col)
    rng = np.random.default_rng(2027); bs = np.empty((10000, 2))
    by_l = {l: [r for r in rows if r[1] == l] for l in L21}
    for i in range(10000):
        pick = rng.choice(L21, len(L21))
        bs[i] = fit([r for l in pick for r in by_l[l]], col)
    lo, hi = np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0)
    q5[name] = dict(log_fertility=[float(coef[0]), float(lo[0]), float(hi[0])],
                    non_latin=[float(coef[1]), float(lo[1]), float(hi[1])])
    say("   %-16s log fertility %+6.2f [%+6.2f, %+6.2f] | non-Latin (given fertility) %+6.2f [%+6.2f, %+6.2f]" % (
        name, coef[0], lo[0], hi[0], coef[1], lo[1], hi[1]))
mr = {l: float(np.mean([r[2] for r in rows if r[1] == l])) for l in L21}
mf = {l: float(np.mean([np.log(FERT[m][l]) for m in NATIVE])) for l in L21}
rk = lambda v: np.argsort(np.argsort(v))
rho = float(np.corrcoef(rk([mr[l] for l in L21]), rk([mf[l] for l in L21]))[0, 1])
non = [l for l in L21 if l not in LATIN]
rho_non = float(np.corrcoef(rk([mr[l] for l in non]), rk([mf[l] for l in non]))[0, 1])
say("   Spearman over languages (mean ratio vs mean log fertility): all 21 %.2f | non-Latin only (%d) %.2f" % (
    rho, len(non), rho_non))
for l in ("ta", "bn", "te", "th", "en"):
    if l in FERT[NATIVE[0]]:
        say("   %s tokens/byte by model: %s | ratio by model: %s" % (
            l, " ".join("%.3f" % FERT[m][l] for m in NATIVE), " ".join("%.2f" % r[2] for r in rows if r[1] == l)))
q5.update(spearman_all=rho, spearman_nonlatin=rho_non, fertility=FERT)
res["Q5"] = q5

json.dump(res, open(os.path.join(HERE, "analysis_start_token_effect_by_script.json"), "w"), indent=1)
open(os.path.join(HERE, "analysis_start_token_effect_by_script.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")
