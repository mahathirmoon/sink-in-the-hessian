# E2 analysis: does gamma x kappa-bar predict the GPTQ-to-RTN error ratio per layer, per language, and per model?
import json, sys, math, collections
import numpy as np

out_json = sys.argv[1]
SCRIPT = {"en": "Latin", "es": "Latin", "fr": "Latin", "de": "Latin", "sw": "Latin", "tr": "Latin", "vi": "Latin", "id": "Latin",
          "yo": "Latin", "ru": "Cyrillic", "hi": "Devanagari", "bn": "Bengali", "zh": "Han", "ja": "Japanese", "ar": "Arabic",
          "fa": "Arabic", "ur": "Arabic", "ko": "Hangul", "th": "Thai", "ta": "Tamil", "te": "Telugu"}
Sm = {}


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


for path in sys.argv[2:]:
    r = json.load(open(path))
    tag, langs, core, jobs = r["model"]["tag"], r["langs"], r["core"], [tuple(j) for j in r["jobs"]]
    J = len(jobs)
    jname = ["%s/%g" % j for j in jobs]
    rows = r["rows"]
    ec = {(e["layer"], e["site"], e["job"]): e for e in r["ecal"]}
    M = {"jobs": jname, "layer": {}, "model": {}, "damping": {}}
    Sm[tag] = M
    print("=" * 26, tag, "| layers", r["n_layers"], "| partial:", r["partial"], "| timing:", {k: round(v) for k, v in r["timing"].items()})

    # ---------------- layer level
    print("\n--- layer level: measured ratio GPTQ/RTN on held-out half B versus prediction gamma x kappa-bar ---")
    print("%-11s %6s %7s %7s %8s %9s %9s %8s %8s" % ("job", "n", "slope", "R2", "sign ok", "A1 med", "A2 slope", "frac>1", "pred>1"))
    for j in range(J):
        lp, lm, a1, x2, y2, sg = [], [], [], [], [], []
        for x in rows:
            e = ec[(x["layer"], x["site"], j)]
            gamma = e["e_gptq"] / e["e_rtn"]
            pred = gamma * x["kbar"][j]
            meas = x["eB"][j] / x["eB"][J]
            lp.append(math.log(pred)); lm.append(math.log(meas))
            a1.append(x["eB"][J] / e["e_rtn"])                      # r_g(E0): about 1 under (A1)
            x2.append(math.log(x["kbar"][j])); y2.append(math.log(x["eB"][j] / e["e_gptq"]))   # r_g(Ec) vs kappa-bar (A2)
            sg.append((pred > 1) == (meas > 1))
        lp, lm, x2, y2 = map(np.array, (lp, lm, x2, y2))
        slope = float(np.polyfit(lp, lm, 1)[0])
        r2 = float(np.corrcoef(lp, lm)[0, 1] ** 2)
        s2 = float(np.polyfit(x2, y2, 1)[0])
        res = dict(n=len(lp), slope=slope, r2=r2, sign_agree=float(np.mean(sg)), a1_median=float(np.median(a1)),
                   a1_iqr=[float(np.percentile(a1, 25)), float(np.percentile(a1, 75))], a2_slope=s2,
                   frac_meas_gt1=float(np.mean(lm > 0)), frac_pred_gt1=float(np.mean(lp > 0)))
        M["layer"][jname[j]] = res
        print("%-11s %6d %7.3f %7.3f %8.3f %9.3f %9.3f %8.3f %8.3f" % (jname[j], res["n"], slope, r2, res["sign_agree"],
                                                                        res["a1_median"], s2, res["frac_meas_gt1"], res["frac_pred_gt1"]))

    # ---------------- model level
    nll = {k: {l: np.array(v[l]) for l in v} for k, v in r["nll_bits"].items()}
    nb = {l: np.array(r["bytes"][l]) for l in langs}
    rng = np.random.default_rng(0)
    ic = rng.integers(0, len(nb[core[0]]), (4000, len(nb[core[0]])))
    ex = [l for l in langs if l not in core]
    ie = rng.integers(0, len(nb[ex[0]]), (4000, len(nb[ex[0]]))) if ex else None
    idx = {l: (ic if l in core else ie) for l in langs}

    def D(key, l):
        return 100 * (nll[key][l].sum() - nll["base"][l].sum()) / nll["base"][l].sum()

    def Db(key, l):
        return 100 * (nll[key][l][idx[l]].sum(1) - nll["base"][l][idx[l]].sum(1)) / nll["base"][l][idx[l]].sum(1)

    base_bpb = {l: float(nll["base"][l].sum() / nb[l].sum()) for l in langs}
    tpb = {l: r["tokens_per_passage"][l] / float(nb[l].mean()) for l in langs}
    print("\n--- model level: does the aggregated prediction say which languages end up worse than RTN? ---")
    for j in range(J):
        key = "gptq|%s|%g" % jobs[j]
        if key not in nll:
            continue
        # aggregate: energy-weighted mean over (layer, site) of log(gamma x kappa-bar), weight = RTN error on that language
        agg = collections.defaultdict(lambda: [0.0, 0.0])
        meas_l = collections.defaultdict(lambda: [0.0, 0.0])
        for x in rows:
            e = ec[(x["layer"], x["site"], j)]
            w = x["eB"][J] * x["energy"]
            agg[x["lang"]][0] += w * math.log(e["e_gptq"] / e["e_rtn"] * x["kbar"][j])
            agg[x["lang"]][1] += w
            meas_l[x["lang"]][0] += x["eB"][j] * x["energy"]
            meas_l[x["lang"]][1] += x["eB"][J] * x["energy"]
        pred = {l: agg[l][0] / agg[l][1] for l in langs}
        layer_ratio = {l: math.log(meas_l[l][0] / meas_l[l][1]) for l in langs}
        diff = {l: D(key, l) - D("rtn", l) for l in langs}
        dci = {l: ci(Db(key, l) - Db("rtn", l)) for l in langs}
        worse = [l for l in langs if dci[l][0] > 0]
        better = [l for l in langs if dci[l][1] < 0]
        lst = sorted(langs, key=lambda l: pred[l])
        from scipy.stats import spearmanr
        rho = float(spearmanr([pred[l] for l in langs], [diff[l] for l in langs])[0])
        rho_lr = float(spearmanr([layer_ratio[l] for l in langs], [diff[l] for l in langs])[0])
        covs = {"tokens per byte": tpb, "baseline BPB": base_bpb}
        rho_cov = {k: float(spearmanr([v[l] for l in langs], [diff[l] for l in langs])[0]) for k, v in covs.items()}
        nonlatin = {l: 0.0 if SCRIPT.get(l) == "Latin" else 1.0 for l in langs}
        rho_cov["non-Latin script"] = float(spearmanr([nonlatin[l] for l in langs], [diff[l] for l in langs])[0])
        # classification: predicted harm (pred > 0) versus measured significant harm
        sig = [l for l in langs if dci[l][0] > 0 or dci[l][1] < 0]
        acc = float(np.mean([(pred[l] > 0) == (diff[l] > 0) for l in sig])) if sig else float("nan")
        M["model"][jname[j]] = dict(pred=pred, layer_ratio=layer_ratio, diff=diff, diff_ci=dci, worse=worse, better=better,
                                    spearman_pred=rho, spearman_layer_ratio=rho_lr, spearman_covariates=rho_cov,
                                    sign_accuracy_on_significant=acc, n_significant=len(sig))
        print("%-11s worse than RTN on %2d, better on %2d | Spearman(pred, D-D_rtn) %.2f | covariates: %s | sign accuracy %.2f on %d languages"
              % (jname[j], len(worse), len(better), rho, ", ".join("%s %.2f" % kv for kv in rho_cov.items()), acc, len(sig)))
        print("   predicted log-ratio (low to high): " + " ".join("%s=%+.2f(%+.1f)" % (l, pred[l], diff[l]) for l in lst))

    # ---------------- damping sweep (English calibration)
    print("\n--- damping sweep, English calibration: worst and mean D over 21 languages, languages worse than RTN ---")
    for j in range(J):
        if jobs[j][0] != "EN":
            continue
        key = "gptq|%s|%g" % jobs[j]
        if key not in nll:
            continue
        Ds = {l: D(key, l) for l in langs}
        res = dict(worst=max(Ds.values()), mean=float(np.mean(list(Ds.values()))), en=Ds["en"],
                   n_worse=len(M["model"][jname[j]]["worse"]), n_better=len(M["model"][jname[j]]["better"]))
        M["damping"][jname[j]] = res
        print("%-11s worst %6.2f  mean %6.2f  English %5.2f  worse than RTN on %2d, better on %2d"
              % (jname[j], res["worst"], res["mean"], res["en"], res["n_worse"], res["n_better"]))
    Dr = {l: D("rtn", l) for l in langs}
    print("%-11s worst %6.2f  mean %6.2f  English %5.2f" % ("RTN", max(Dr.values()), float(np.mean(list(Dr.values()))), Dr["en"]))
    M["rtn"] = dict(worst=max(Dr.values()), mean=float(np.mean(list(Dr.values()))), en=Dr["en"], D=Dr)
    print()
json.dump(Sm, open(out_json, "w"), indent=1)
