# E3 / E4b analysis: GPTQ damping sweep, sequential GPTQ, BPB and Belebele, per model.
import json, sys
import numpy as np

out_json = sys.argv[1]
S = {}
NB = 4000


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


for path in sys.argv[2:]:
    r = json.load(open(path))
    tag, langs, core = r["model"]["tag"], r["langs"], r["core"]
    nll = {k: {l: np.array(v[l]) for l in v} for k, v in r["nll_bits"].items()}
    rng = np.random.default_rng(0)
    nb = {l: len(r["bytes"][l]) for l in langs}
    idx = {}
    for n in set(nb.values()):
        idx[n] = rng.integers(0, n, (NB, n))

    def D(key, l):
        return 100 * (nll[key][l].sum() - nll["base"][l].sum()) / nll["base"][l].sum()

    def Db(key, l):
        ii = idx[nb[l]]
        b = nll["base"][l][ii].sum(1)
        return 100 * (nll[key][l][ii].sum(1) - b) / b

    keys = [k for k in nll if k != "base"]
    M = {"partial": r["partial"], "variants": {}, "bele": {}}
    S[tag] = M
    print("=" * 30, tag, "| partial:", r["partial"], "| layers", r["n_layers"], "| timing min:",
          {k: round(v / 60, 1) for k, v in r["timing"].items() if k in ("total", "eval", "layer_pass1", "layer_chol", "layer_gptq", "layer_pass2")})
    RQ = "rtn_sym" if "rtn_sym" in nll else "rtn"
    REF = lambda k: "mag" if k.split("|")[0] in ("wanda", "sgpt") else RQ     # uncalibrated reference of the same family
    refb = {ref: {l: Db(ref, l) for l in langs} for ref in (RQ, "mag") if ref in nll}
    print("%-17s %6s %6s %6s %6s | %5s %5s | %s" % ("variant", "en", "mean", "worst", "bn", "worse", "bettr",
                                                   "languages worse than the uncalibrated reference (RTN or magnitude), 95% CI"))
    for k in keys:
        Ds = {l: D(k, l) for l in langs}
        res = dict(D=Ds, mean=float(np.mean(list(Ds.values()))), worst=float(max(Ds.values())), worst_lang=max(Ds, key=Ds.get),
                   en=Ds["en"])
        if k not in ("rtn", "rtn_sym", "mag"):
            ref = REF(k)
            diff = {l: Ds[l] - D(ref, l) for l in langs}
            dci = {l: ci(Db(k, l) - refb[ref][l]) for l in langs}
            res.update(ref=ref, diff=diff, diff_ci=dci, worse=[l for l in langs if dci[l][0] > 0], better=[l for l in langs if dci[l][1] < 0])
        M["variants"][k] = res
        print("%-17s %6.2f %6.2f %6.2f %6.2f | %5s %5s | %s" % (k, res["en"], res["mean"], res["worst"], Ds["bn"],
                                                              len(res["worse"]) if "worse" in res else "-",
                                                              len(res["better"]) if "better" in res else "-",
                                                              " ".join(res.get("worse", []))))
    # Belebele
    if r.get("bele") and len(r["bele_gold"][langs[0]]) > 0:
        gold = {l: np.array(r["bele_gold"][l]) for l in langs}
        nq = len(gold[langs[0]])
        qi = rng.integers(0, nq, (NB, nq))                   # the same questions in every language: resample jointly
        lp = {k: {l: np.array(v[l]) for l in v} for k, v in r["bele"].items()}

        def acc(k, l):
            return (lp[k][l].argmax(1) == gold[l]).astype(float)

        def lpc(k, l):
            return lp[k][l][np.arange(nq), gold[l]]

        print("\n  Belebele (%d questions per language, 0-shot, letter scoring): mean accuracy over languages; "
              "mean log p(correct); difference from RTN with 95%% CI" % nq)
        for k in lp:
            A = np.array([acc(k, l) for l in langs])           # (L, nq)
            P = np.array([lpc(k, l) for l in langs])
            res = dict(acc={l: float(A[i].mean()) for i, l in enumerate(langs)}, mean_acc=float(A.mean()),
                       mean_lp=float(P.mean()), en_acc=float(A[0].mean()))
            if k != "rtn" and "rtn" in lp:
                A0 = np.array([acc("rtn", l) for l in langs])
                P0 = np.array([lpc("rtn", l) for l in langs])
                dA = (A - A0)[:, qi].mean(2)                   # (L, NB)
                dP = (P - P0)[:, qi].mean(2)
                res.update(d_acc_vs_rtn=float((A - A0).mean()), d_acc_ci=ci(dA.mean(0)),
                           d_lp_vs_rtn=float((P - P0).mean()), d_lp_ci=ci(dP.mean(0)),
                           lp_worse=[l for i, l in enumerate(langs) if np.percentile(dP[i], 97.5) < 0],
                           lp_better=[l for i, l in enumerate(langs) if np.percentile(dP[i], 2.5) > 0])
            M["bele"][k] = res
            extra = ""
            if "d_acc_vs_rtn" in res:
                extra = "| vs RTN: acc %+.2f pp [%+.2f, %+.2f], log p %+.3f [%+.3f, %+.3f], log p worse on %d, better on %d" % (
                    100 * res["d_acc_vs_rtn"], 100 * res["d_acc_ci"][0], 100 * res["d_acc_ci"][1], res["d_lp_vs_rtn"],
                    res["d_lp_ci"][0], res["d_lp_ci"][1], len(res["lp_worse"]), len(res["lp_better"]))
            print("  %-17s acc %.3f (en %.3f) log p %.3f %s" % (k, res["mean_acc"], res["en_acc"], res["mean_lp"], extra))
    print()
json.dump(S, open(out_json, "w"), indent=1)
