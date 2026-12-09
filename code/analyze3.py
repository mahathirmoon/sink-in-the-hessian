# Analysis of experiment 3: sequential GPTQ and a larger model.
import json, sys, os
import numpy as np

out_json = sys.argv[1]
Sm = {}
for path in sys.argv[2:]:
    r = json.load(open(path))
    tag, core, extra, langs = r["model"]["tag"], r["core"], r["extra"], r["langs"]
    nll = {k: {l: np.array(v[l]) for l in v} for k, v in r["nll_bits"].items()}
    nb = {l: np.array(r["bytes"][l]) for l in langs}
    rng = np.random.default_rng(0)
    ic = rng.integers(0, len(nb[core[0]]), (4000, len(nb[core[0]])))
    ie = rng.integers(0, len(nb[extra[0]]), (4000, len(nb[extra[0]]))) if extra else None
    idx = {l: (ic if l in core else ie) for l in langs}

    def D_of(key, ls):
        return {l: 100 * (nll[key][l].sum() - nll["base"][l].sum()) / nll["base"][l].sum() for l in ls}

    def Db_of(key, ls):
        return {l: 100 * (nll[key][l][idx[l]].sum(1) - nll["base"][l][idx[l]].sum(1)) / nll["base"][l][idx[l]].sum(1) for l in ls}

    def ci(x):
        return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]

    M = {"baseline_bpb": {l: float(nll["base"][l].sum() / nb[l].sum()) for l in langs}, "langs": langs, "core": core, "extra": extra,
         "timing": r["timing"], "partial": r["partial"], "tokens_per_passage": r["tokens_per_passage"], "D": {}, "vs_rtn": {}, "tests": {}}
    Sm[tag] = M
    print("=" * 30, tag, "| layers", r["n_layers"], "| partial:", r["partial"], "| timing (s):", {k: round(v) for k, v in r["timing"].items()})
    print("baseline BPB:", " ".join("%s=%.3f" % (l, M["baseline_bpb"][l]) for l in langs))
    print()
    print("%-18s" % "variant", " ".join("%6s" % l for l in langs), "| worst5 mean5 | worst21 mean21")
    for key in [k for k in nll if k != "base"]:
        ls = [l for l in langs if l in nll[key]]
        D = D_of(key, ls)
        M["D"][key] = D
        w5, m5 = max(D[l] for l in core), float(np.mean([D[l] for l in core]))
        tail = "| %6.1f %5.1f |" % (w5, m5) + ((" %6.1f %6.1f" % (max(D.values()), np.mean(list(D.values())))) if len(ls) == len(langs) else "")
        print("%-18s" % key, " ".join(("%6.1f" % D[l]) if l in D else "     ." for l in langs), tail)

    print()
    print("--- calibrated GPTQ minus RTN (percentage points; positive = calibration made it worse) ---")
    for key in ("gptq|non:EN", "gptq|seq:EN", "gptq|seq:BAL", "gptq|seq:BAL21"):
        if key not in nll:
            continue
        ls = [l for l in langs if l in nll[key]]
        Da, Dr, Ba, Br = D_of(key, ls), D_of("rtn|rtn", ls), Db_of(key, ls), Db_of("rtn|rtn", ls)
        res = {l: dict(diff=Da[l] - Dr[l], ci=ci(Ba[l] - Br[l])) for l in ls}
        M["vs_rtn"][key] = res
        worse = [l for l in ls if res[l]["ci"][0] > 0]
        better = [l for l in ls if res[l]["ci"][1] < 0]
        md = np.mean(np.stack([Ba[l] - Br[l] for l in ls]), 0)
        print("%-16s worse on %2d, better on %2d of %d | mean difference %6.2f [%6.2f, %6.2f]" % (key, len(worse), len(better), len(ls), float(np.mean([res[l]["diff"] for l in ls])), *ci(md)))
        print("   " + " ".join("%s=%+.1f" % (l, res[l]["diff"]) for l in sorted(ls, key=lambda x: res[x]["diff"])))
        print("   worse:", " ".join(worse))

    print()
    print("--- paired comparisons on the core five (positive gain = second is better) ---")

    def pair(a, b, ls, name):
        if a not in nll or b not in nll:
            return
        ls = [l for l in ls if l in nll[a] and l in nll[b]]
        Da, Db_, Ba, Bb = D_of(a, ls), D_of(b, ls), Db_of(a, ls), Db_of(b, ls)
        wd = np.max(np.stack([Ba[l] for l in ls]), 0) - np.max(np.stack([Bb[l] for l in ls]), 0)
        md = np.mean(np.stack([Ba[l] for l in ls]), 0) - np.mean(np.stack([Bb[l] for l in ls]), 0)
        res = dict(worst_a=max(Da.values()), worst_b=max(Db_.values()), worst_gain_ci=ci(wd),
                   mean_a=float(np.mean(list(Da.values()))), mean_b=float(np.mean(list(Db_.values()))), mean_gain_ci=ci(md),
                   en_a=Da.get("en", float("nan")), en_b=Db_.get("en", float("nan")))
        M["tests"]["%s_vs_%s|%s" % (a, b, name)] = res
        print("%-16s -> %-18s (%s) worst %6.2f -> %6.2f, gain %6.2f [%6.2f, %6.2f] | mean %6.2f -> %6.2f, gain [%6.2f, %6.2f] | English %5.2f -> %5.2f"
              % (a, b, name, res["worst_a"], res["worst_b"], res["worst_a"] - res["worst_b"], *res["worst_gain_ci"], res["mean_a"], res["mean_b"],
                 *res["mean_gain_ci"], res["en_a"], res["en_b"]))

    pair("gptq|non:EN", "gptq|seq:EN", core, "core")
    pair("gptq|non:BAL", "gptq|seq:BAL", core, "core")
    pair("gptq|seq:EN", "gptq|seq:BAL", core, "core")
    pair("gptq|seq:EN", "gptq|seq:BAL", extra, "unseen16")
    pair("gptq|seq:BAL", "gptq|seq:BAL21", extra, "unseen16")
    pair("gptq|seq:BAL", "gptq|seq:BAL21", core, "core")
    pair("gptq|seq:MIX", "gptq|seq:BAL", core, "core")
    pair("gptq|seq:MIXskew1", "gptq|seq:BALskew1", core, "core")
    pair("gptq|seq:MIXdown1", "gptq|seq:BALskew1", core, "core")
    pair("gptq|seq:BALskew1", "gptq|seq:BAL", core, "core")
    pair("prune|non:EN", "prune|non:BAL", core, "core")
    print()
json.dump(Sm, open(out_json, "w"), indent=1)
