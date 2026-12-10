# Robustness statistics for the final grid. Run: python -I analyze_stats.py
#  (1) two-level bootstrap (languages, then passages within language) of the mean-over-languages difference in D
#      for the headline contrasts, per model;
#  (2) kappa-bar (G3 geometry) vs measured harm (GPTQ minus RTN, per language): pooled / per-model Spearman and
#      leave-one-model-out prediction of each model's mean EN-mid harm from its kappa-bar;
#  (3) check of the four pre-registered predictions (5_Not_in_Paper_Failed_Ideas/E04_NotInPaper_Hessian_geometry_kbar_prediction/predictions_preregistered.json).
import json, glob, os, zlib
import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
B = 10000


def seed_for(*parts):
    """Deterministic seed per (model, contrast): a CI does not depend on which other files or contrasts exist."""
    return zlib.crc32("|".join(map(str, parts)).encode())


def skip_folder(f):
    """Superseded (PARTIAL / FAILED) runs and helper folders (_code_backup) never enter an analysis."""
    folder = os.path.basename(os.path.dirname(f))
    group = os.path.basename(os.path.dirname(os.path.dirname(f)))
    # 9_ (Dec 2026 conflict check + Belebele isolation) is analysed only by its own script
    return "PARTIAL" in folder or "FAILED" in folder or folder.startswith("_") or group.startswith(("9_", "10_", "11_"))


def superseded(f, v):
    """SparseGPT keys of the first X2 runs (-x2.json) pruned q|k|v and gate|up as ONE stacked matrix (threshold shared across
    matrices, so per-matrix sparsity was not 50%). They are replaced by the per-matrix re-run (-x2s.json) and never used."""
    return v.startswith("sgpt|") and os.path.basename(f).endswith("-x2.json")


def load():
    runs = {}
    for f in sorted(glob.glob(os.path.join(HERE, "*", "*", "results_*.json"))):
        if skip_folder(f) or os.path.basename(os.path.dirname(f)).startswith("x"):
            continue
        R = json.load(open(f))
        if "nll_bits" not in R:          # diagnostics-only files (no FLORES grid)
            continue
        if os.path.basename(os.path.dirname(os.path.dirname(f))).startswith(("6_", "7_", "8_", "9_", "10_", "11_")):
            continue                     # this analysis was frozen on 20 Nov 2026, before groups 6_-11_ existed
        name = os.path.basename(f)[8:-5].rsplit("-", 1)[0]
        d = runs.setdefault(name, {"nll": {}, "langs": R["langs"]})
        d["bytes"] = {l: np.array(v, float) for l, v in R["bytes"].items()}
        for v, per in R["nll_bits"].items():
            d["nll"][v] = {l: np.array(x) for l, x in per.items()}
    return runs


def D_lang(d, v, l, idx=None):
    x, b = d["nll"][v][l], d["nll"]["base"][l]
    if idx is not None:
        x, b = x[idx], b[idx]
    return 100 * (x.sum() / b.sum() - 1)


def two_level(d, v1, v2, key=""):
    """mean over languages of D(v1) - D(v2); 95% percentile CI from resampling languages, then passages within each
    resampled language (paired: both arms and the base use the same passage indices). B resamples, seed from (key, v1, v2)."""
    langs = d["langs"]; L = len(langs)
    point = np.mean([D_lang(d, v1, l) - D_lang(d, v2, l) for l in langs])
    rng = np.random.default_rng(seed_for(key, v1, v2))
    pick = rng.choice(L, (B, L))                      # resampled languages, one row per bootstrap replicate
    vals = np.empty((B, L))
    for li, l in enumerate(langs):
        sel = pick == li; k = int(sel.sum())
        if not k:
            continue
        b0 = d["nll"]["base"][l]; n = len(b0)
        idx = rng.integers(0, n, (k, n))              # a fresh passage resample for every time the language is drawn
        vals[sel] = 100 * (d["nll"][v1][l][idx].sum(1) - d["nll"][v2][l][idx].sum(1)) / b0[idx].sum(1)
    bs = vals.mean(1)
    return point, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def two_level_lin(d, w, key="", cluster=False):
    """Linear contrast sum_v w[v] * D(v), averaged over languages (e.g. an interaction (a-b)-(c-d)); 95% percentile CI.
    cluster=False: the same scheme as two_level (languages, then passages independently within each resampled language).
    cluster=True: FLORES passages are translations of the same source passages, so passages are resampled as SOURCE
    clusters shared by all languages in a replicate (stratified: ids below the smallest per-language count are shared by
    all 21 languages, the remaining ids only by the languages that have them); languages are resampled as before."""
    langs = d["langs"]; L = len(langs)
    base = {l: d["nll"]["base"][l] for l in langs}
    def Dw(l, idx=None):                      # idx: None (point) or (k, n) passage indices -> k replicate values
        take = (lambda a: a) if idx is None else (lambda a: a[idx])
        bs = take(base[l]).sum(-1)
        return sum(wv * 100 * (take(d["nll"][v][l]).sum(-1) / bs - 1) for v, wv in w.items())
    point = float(np.mean([Dw(l) for l in langs]))
    rng = np.random.default_rng(seed_for(key, *sorted(w.items()), "cluster" if cluster else "lang-passage"))
    pick = rng.choice(L, (B, L))
    if not cluster:
        vals = np.empty((B, L))
        for li, l in enumerate(langs):
            sel = pick == li; k = int(sel.sum())
            if k:
                vals[sel] = Dw(l, rng.integers(0, len(base[l]), (k, len(base[l]))))
        bs = vals.mean(1)
    else:
        ns = sorted(set(len(base[l]) for l in langs)); edges = [0] + ns
        strata = [rng.integers(lo, hi, (B, hi - lo)) for lo, hi in zip(edges[:-1], edges[1:])]
        V = np.empty((B, L))
        for li, l in enumerate(langs):
            n = len(base[l]); idx = np.concatenate([s for s, hi in zip(strata, edges[1:]) if hi <= n], 1)
            assert idx.shape[1] == n
            V[:, li] = Dw(l, idx)
        bs = np.take_along_axis(V, pick, 1).mean(1)
    return point, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def borderline(d, v1, v2, key, lo, hi, n=10):
    """CIs with a bound within 15% of the half-width of 0 are re-run with n other seeds: returns e.g. '7/10 seeds
    significant' (report such a contrast as borderline), or None when the CI is clearly away from 0."""
    if min(abs(lo), abs(hi)) > 0.15 * (hi - lo) / 2:
        return None
    k = 0
    for s in range(1, n + 1):
        _, l2, h2 = two_level(d, v1, v2, key="%s#%d" % (key, s))
        k += bool(l2 > 0 or h2 < 0)
    return "%d/%d seeds significant" % (k, n)


K = lambda c, dmp, f, dr=0: "gptq|%s|%g|%s|d%d" % (c, dmp, f, dr)
CONTRASTS = [("EN-mid .01 - RTN", K("EN", .01, "mid"), "rtn"), ("EN-bos .01 - RTN", K("EN", .01, "bos"), "rtn"),
             ("EN-mid - EN-bos (.01)", K("EN", .01, "mid"), K("EN", .01, "bos")),
             ("BAL-mid - BAL-bos (.1)", K("BAL21", .1, "mid"), K("BAL21", .1, "bos")),
             ("EN-mid - BAL-mid (.01)", K("EN", .01, "mid"), K("BAL21", .01, "mid")),
             ("EN-bos - BAL-bos (.1)", K("EN", .1, "bos"), K("BAL21", .1, "bos")),
             ("BAL-bos .1 - RTN", K("BAL21", .1, "bos"), "rtn"),
             ("released - RTN", "released", "rtn"), ("released - BAL-bos .1", "released", K("BAL21", .1, "bos")),
             ("released - EN-mid .01", "released", K("EN", .01, "mid"))]

if __name__ == "__main__":
    runs = load()
    out = {"two_level": {}, "borderline": {}, "kappa": {}, "prereg": {}}
    print("== (1) two-level bootstrap: mean over languages of the D difference (pp), 95% CI")
    for m, d in runs.items():
        out["two_level"][m] = {}
        for name, a, b in CONTRASTS:
            if a in d["nll"] and b in d["nll"]:
                p, lo, hi = two_level(d, a, b, key=m)
                out["two_level"][m][name] = [p, lo, hi]
                bl = borderline(d, a, b, m, lo, hi)
                if bl:
                    out["borderline"].setdefault(m, {})[name] = bl
                print("  %-14s %-24s %+7.2f [%+7.2f, %+7.2f] %s %s" % (m, name, p, lo, hi, "*" if lo > 0 or hi < 0 else "",
                                                                     "(borderline: %s)" % bl if bl else ""))

    print("\n== (2) kappa-bar vs harm (GPTQ - RTN, per language, start-token deployment)")
    pts = []
    for m, d in runs.items():
        gf = os.path.join(HERE, "5_Not_in_Paper_Failed_Ideas/E04_NotInPaper_Hessian_geometry_kbar_prediction", "g3_%s.json" % m)
        if not os.path.exists(gf) or "rtn" not in d["nll"]:
            continue
        rows = {(r["lang"], r["cal"], r["cal_format"], r["damp"], r["dep_format"]): r for r in json.load(open(gf))["rows"]}
        for v in d["nll"]:
            if not v.startswith("gptq|") or v.endswith(("d1", "d2")) or "ENC4" in v:
                continue
            _, c, dmp, f, _ = v.split("|")
            for l in d["langs"]:
                r = rows.get((l, c, f, float(dmp), "bos"))
                if r:
                    pts.append((m, v, l, r["kbar"], r["riem"], D_lang(d, v, l) - D_lang(d, "rtn", l)))
    ms = sorted(set(p[0] for p in pts))
    x = np.array([p[3] for p in pts]); y = np.array([p[5] for p in pts])
    print("  pooled n=%d  Spearman(kbar, harm)=%.3f  Spearman(riem, harm)=%.3f" % (len(pts), spearmanr(x, y)[0],
                                                                                   spearmanr([p[4] for p in pts], y)[0]))
    out["kappa"]["pooled"] = dict(n=len(pts), rho_kbar=spearmanr(x, y)[0], rho_riem=spearmanr([p[4] for p in pts], y)[0])
    for m in ms:
        sel = [p for p in pts if p[0] == m]
        r = spearmanr([p[3] for p in sel], [p[5] for p in sel])[0]
        out["kappa"][m] = dict(n=len(sel), rho_kbar=r)
        print("  %-14s n=%3d  Spearman(kbar, harm)=%.3f" % (m, len(sel), r))
    # leave-one-model-out: model-level mean EN-mid-0.01 harm predicted from model-level mean kappa-bar
    lvl = {}
    for m in ms:
        sel = [p for p in pts if p[0] == m and p[1] == K("EN", .01, "mid")]
        if sel:
            lvl[m] = (np.log(np.mean([p[3] for p in sel])), np.mean([p[5] for p in sel]))
    print("  leave-one-model-out (EN-mid .01, model mean harm ~ log mean kbar):")
    preds = {}
    for m in lvl:
        tr = [lvl[k] for k in lvl if k != m]
        a, b0 = np.polyfit([t[0] for t in tr], [t[1] for t in tr], 1)
        preds[m] = a * lvl[m][0] + b0
        print("    %-14s kbar %.2f  harm %+6.2f  predicted %+6.2f" % (m, np.exp(lvl[m][0]), lvl[m][1], preds[m]))
    if len(lvl) > 2:
        r = spearmanr([lvl[m][1] for m in lvl], [preds[m] for m in lvl])[0]
        print("    Spearman(observed, held-out prediction) over %d models = %.3f" % (len(lvl), r))
        out["kappa"]["lomo"] = dict(models={m: [float(np.exp(lvl[m][0])), lvl[m][1], preds[m]] for m in lvl}, rho=r)

    print("\n== (3) pre-registered predictions")
    def mean_harm(m, v):
        d = runs.get(m)
        if not d or v not in d["nll"] or "rtn" not in d["nll"]:
            return None
        return float(np.mean([D_lang(d, v, l) - D_lang(d, "rtn", l) for l in d["langs"]]))
    sm = json.load(open(os.path.join(HERE, "final_summary.json")))
    def worse(m, v):
        return sm.get(m, {}).get(v, {}).get("worse")
    h_mis, h_lla = mean_harm("Mistral-7B", K("EN", .01, "mid")), mean_harm("Llama-3.1-8B", K("EN", .01, "mid"))
    ci = None
    if h_mis is not None and h_lla is not None:
        # paired two-level bootstrap of (Mistral harm - Llama-8B harm): same FLORES passages and bytes in both models
        d1, d2 = runs["Mistral-7B"], runs["Llama-3.1-8B"]; langs = d1["langs"]; v = K("EN", .01, "mid")
        assert langs == d2["langs"] and all(len(d1["nll"]["base"][l]) == len(d2["nll"]["base"][l]) for l in langs)
        r = np.random.default_rng(seed_for("P1", v)); pick = r.choice(len(langs), (B, len(langs))); vals = np.empty(pick.shape)
        for li, l in enumerate(langs):
            sel = pick == li; k = int(sel.sum()); n = len(d1["nll"]["base"][l]); idx = r.integers(0, n, (k, n))
            h = lambda d: 100 * (d["nll"][v][l][idx].sum(1) - d["nll"]["rtn"][l][idx].sum(1)) / d["nll"]["base"][l][idx].sum(1)
            vals[sel] = h(d1) - h(d2)
        ci = [float(np.percentile(vals.mean(1), 2.5)), float(np.percentile(vals.mean(1), 97.5))]
    out["prereg"]["P1"] = dict(mistral=h_mis, llama8b=h_lla, diff=None if ci is None else h_mis - h_lla, diff_ci=ci,
                               holds=None if h_mis is None else h_mis < h_lla)
    print("  P1 Mistral EN-mid harm < Llama-8B:", h_mis, h_lla, "diff CI", ci, out["prereg"]["P1"]["holds"])
    w = worse("Gemma-2-2B", K("EN", .01, "mid"))
    out["prereg"]["P2"] = dict(worse_langs=w, holds=None if w is None else w >= 11,
                               note="pre-registration says 'many languages'; the >= 11 of 21 threshold was fixed at analysis time")
    print("  P2 Gemma EN-mid worse than RTN in many languages (>= 11 of 21):", w, out["prereg"]["P2"]["holds"])
    gain = lambda m, c, dmp: (mean_harm(m, K(c, dmp, "mid")) or 0) - (mean_harm(m, K(c, dmp, "bos")) or 0)
    p3 = {}
    for c in ["EN", "BAL21"]:
        for dmp in [.01, .1]:
            g = {m: gain(m, c, dmp) for m in ["Gemma-2-2B", "Qwen3-0.6B", "Qwen3-1.7B", "Qwen3-4B"]}
            p3["%s %g" % (c, dmp)] = dict(bos_gain=g, holds=g["Gemma-2-2B"] > max(g[k] for k in g if k != "Gemma-2-2B"))
    out["prereg"]["P3"] = dict(cells=p3, holds=p3["BAL21 0.1"]["holds"], holds_all_cells=all(x["holds"] for x in p3.values()),
                               note="headline cell BAL21, damping 0.1; all four calibration x damping cells reported")
    for cell, x in p3.items():
        print("  P3 bos gain (%s, mid - bos harm) Gemma vs Qwen:" % cell, {k: round(v, 2) for k, v in x["bos_gain"].items()}, x["holds"])
    gm = {c: mean_harm("Gemma-2-2B", K(*c)) for c in [("EN", .01, "mid"), ("BAL21", .01, "mid"), ("EN", .01, "bos"), ("BAL21", .01, "bos"),
                                                       ("EN", .1, "mid"), ("BAL21", .1, "mid"), ("EN", .1, "bos"), ("BAL21", .1, "bos")]}
    best = min(gm, key=lambda c: gm[c])
    out["prereg"]["P4"] = dict(harm={"|".join(map(str, c)): v for c, v in gm.items()},
                               bal_mid_not_better=gm[("BAL21", .01, "mid")] >= gm[("EN", .01, "mid")], best="|".join(map(str, best)))
    print("  P4 Gemma harm by cell:", {"|".join(map(str, c)): round(v, 2) for c, v in gm.items()})
    print("     BAL21-mid not better than EN-mid:", out["prereg"]["P4"]["bal_mid_not_better"], "| best cell:", best)
    json.dump(out, open(os.path.join(HERE, "stats_final.json"), "w"), indent=1, default=float)
