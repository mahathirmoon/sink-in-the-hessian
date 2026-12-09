# Analysis of experiment 2 (extreme skew + 21 languages): degradation tables and paired comparisons.
import json, sys
import numpy as np

r = json.load(open(sys.argv[1]))
out_json = sys.argv[2] if len(sys.argv) > 2 else None
core, extra, langs = r["core"], r["extra"], r["langs"]
cfg = r["cfg"]
K, S = cfg["K"], cfg["seeds"]
PL, BITS = cfg["prune_level"], cfg["bits"]
nb = {l: np.array(r["bytes"][l]) for l in langs}
nll = {k: {l: np.array(v[l]) for l in v} for k, v in r["nll_bits"].items()}
rng = np.random.default_rng(0)
NB = 4000
idx = {l: rng.integers(0, len(nb[l]), (NB, len(nb[l]))) for l in langs}
# passages are parallel: core languages share one resampling, extra languages another
for l in core:
    idx[l] = idx[core[0]]
for l in extra:
    idx[l] = idx[extra[0]]


def D_of(key, ls):
    return {l: 100 * (nll[key][l].sum() - nll["base"][l].sum()) / nll["base"][l].sum() for l in ls}


def Db_of(key, ls):
    o = {}
    for l in ls:
        num = nll[key][l][idx[l]].sum(1)
        den = nll["base"][l][idx[l]].sum(1)
        o[l] = 100 * (num - den) / den
    return o


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


Sm = {"baseline_bpb": {l: float(nll["base"][l].sum() / nb[l].sum()) for l in langs}, "langs": langs, "core": core,
      "extra": extra, "timing": r["timing"], "partial": r.get("partial"), "ref": {}, "skew": {}, "svd": {}, "tests": {}}
print("languages:", len(langs), "| extra:", " ".join(extra), "| partial:", r.get("partial"))
print("baseline BPB:", " ".join("%s=%.3f" % (l, Sm["baseline_bpb"][l]) for l in langs))
print("timing (s):", {k: round(v) for k, v in r["timing"].items()})

# ------------------------------------------------------------------ reference and 21-language conditions
REF = ["NONE", "EN", "MIX", "BAL"] + r["b_conds"]
LABEL = {"NONE": "no calibration", "EN": "EN (160 en)", "MIX": "MIX5 (5x32)", "BAL": "BAL5 (5x32)", "MIX21": "MIX21 (21x8)",
         "BAL21": "BAL21 (21x8)", "MIXskew21": "MIXskew21 (128+20x2)", "BALskew21": "BALskew21 (128+20x2)",
         "MIXdown21": "MIXdown21 (21x2)"}
for method, kinds in (("prune", {"NONE": "magprune|NONE|%s" % PL}), ("gptq", {"NONE": "rtn|NONE|%s" % BITS})):
    lv = PL if method == "prune" else BITS
    print()
    print("=== %s: degradation D (%%) on all %d languages ===" % (method, len(langs)))
    print("%-22s" % "calibration", " ".join("%6s" % l for l in langs), "| worst5 mean5 | worst16 mean16 | worst21 mean21")
    for c in REF:
        key = kinds.get(c, "%s|%s|%s" % (method, c, lv))
        if key not in nll:
            continue
        D = D_of(key, langs)
        Db = Db_of(key, langs)
        row = {"D": D, "D_ci": {l: ci(Db[l]) for l in langs}}
        for name, ls in (("core", core), ("extra", extra), ("all", langs)):
            if not ls:
                continue
            row["worst_" + name] = max(D[l] for l in ls)
            row["mean_" + name] = float(np.mean([D[l] for l in ls]))
            row["worst_%s_ci" % name] = ci(np.max(np.stack([Db[l] for l in ls]), 0))
            row["mean_%s_ci" % name] = ci(np.mean(np.stack([Db[l] for l in ls]), 0))
        Sm["ref"]["%s|%s" % (method, c)] = row
        print("%-22s" % LABEL.get(c, c), " ".join("%6.1f" % D[l] for l in langs),
              "| %6.1f %5.1f | %7.1f %6.1f | %7.1f %6.1f" % (row["worst_core"], row["mean_core"], row.get("worst_extra", float("nan")),
                                                             row.get("mean_extra", float("nan")), row["worst_all"], row["mean_all"]))

    def pair(a, b, ls, tag):
        ka, kb = ("%s|%s|%s" % (method, a, lv)), ("%s|%s|%s" % (method, b, lv))
        if ka not in nll or kb not in nll or not ls:
            return
        Da, Db_, Ba, Bb = D_of(ka, ls), D_of(kb, ls), Db_of(ka, ls), Db_of(kb, ls)
        wa, wb = max(Da.values()), max(Db_.values())
        wd = np.max(np.stack([Ba[l] for l in ls]), 0) - np.max(np.stack([Bb[l] for l in ls]), 0)
        md = np.mean(np.stack([Ba[l] for l in ls]), 0) - np.mean(np.stack([Bb[l] for l in ls]), 0)
        res = dict(worst_a=wa, worst_b=wb, worst_gain=wa - wb, worst_gain_ci=ci(wd),
                   mean_gain=float(np.mean(list(Da.values())) - np.mean(list(Db_.values()))), mean_gain_ci=ci(md))
        Sm["tests"]["%s|%s_vs_%s|%s" % (method, a, b, tag)] = res
        print("  %-10s -> %-10s on %-6s: worst %6.2f -> %6.2f, gain %6.2f [%6.2f, %6.2f] | mean gain %6.2f [%6.2f, %6.2f]"
              % (a, b, tag, wa, wb, res["worst_gain"], *res["worst_gain_ci"], res["mean_gain"], *res["mean_gain_ci"]))

    print("paired comparisons (positive gain = second condition is better):")
    pair("EN", "BAL", core, "core")
    pair("EN", "BAL", extra, "extra")          # do 5 calibration languages protect 16 unseen ones?
    pair("BAL", "BAL21", extra, "extra")       # what does adding the 16 languages buy them?
    pair("BAL", "BAL21", core, "core")         # and what does it cost the original five?
    pair("MIX21", "BAL21", langs, "all")
    pair("MIXskew21", "BALskew21", langs, "all")
    pair("MIXdown21", "BALskew21", langs, "all")
    pair("BALskew21", "BAL21", langs, "all")

# ------------------------------------------------------------------ extreme skew, five languages, S draws
for method in ("prune", "gptq"):
    lv = PL if method == "prune" else BITS
    print()
    print("=== %s: extreme skew, 5 languages, %d draws (worst-language D / mean D / English D, %%) ===" % (method, S))
    for k in K:
        stat = {}
        for name in ("MIXskew", "BALskew", "MIXdown"):
            W, M, E, per = [], [], [], []
            for s in range(S):
                key = "%s|%s_k%d_s%d|%s" % (method, name, k, s, lv)
                if key not in nll:
                    continue
                D = D_of(key, core)
                W.append(max(D.values())); M.append(float(np.mean(list(D.values())))); E.append(D["en"]); per.append(D)
            if not W:
                continue
            stat[name] = dict(worst=W, mean=M, en=E, per_lang=per)
            print("k=%d %-8s worst %s (avg %6.2f) | mean %s (avg %6.2f) | English %s (avg %5.2f)"
                  % (k, name, " ".join("%6.2f" % x for x in W), np.mean(W), " ".join("%6.2f" % x for x in M), np.mean(M),
                     " ".join("%5.2f" % x for x in E), np.mean(E)))
        # seed-averaged paired differences with a passage bootstrap
        for a, b in (("MIXskew", "BALskew"), ("MIXdown", "BALskew")):
            if a not in stat or b not in stat or len(stat[a]["worst"]) != len(stat[b]["worst"]):
                continue
            wd, md = 0, 0
            n = len(stat[a]["worst"])
            for s in range(n):
                Ba = Db_of("%s|%s_k%d_s%d|%s" % (method, a, k, s, lv), core)
                Bb = Db_of("%s|%s_k%d_s%d|%s" % (method, b, k, s, lv), core)
                wd = wd + (np.max(np.stack([Ba[l] for l in core]), 0) - np.max(np.stack([Bb[l] for l in core]), 0)) / n
                md = md + (np.mean(np.stack([Ba[l] for l in core]), 0) - np.mean(np.stack([Bb[l] for l in core]), 0)) / n
            pw = [x - y for x, y in zip(stat[a]["worst"], stat[b]["worst"])]
            pm = [x - y for x, y in zip(stat[a]["mean"], stat[b]["mean"])]
            stat["%s_minus_%s" % (a, b)] = dict(worst=pw, worst_avg=float(np.mean(pw)), worst_ci=ci(wd),
                                                mean=pm, mean_avg=float(np.mean(pm)), mean_ci=ci(md))
            print("     %s - %s: worst per draw %s, avg %6.2f [%6.2f, %6.2f] | mean per draw %s, avg %6.2f [%6.2f, %6.2f]"
                  % (a, b, " ".join("%6.2f" % x for x in pw), np.mean(pw), *ci(wd), " ".join("%6.2f" % x for x in pm), np.mean(pm), *ci(md)))
        Sm["skew"]["%s|k%d" % (method, k)] = stat

# ------------------------------------------------------------------ whitened SVD at parameter parity
print()
print("=== whitened SVD (reduction = share of parameters removed; 0.0 = same parameter count as the original) ===")
for c in cfg["svd_conds"]:
    for lv in cfg["svd_levels"]:
        key = "svd|%s|%s" % (c, lv)
        if key in nll:
            D = D_of(key, core)
            Sm["svd"]["%s|%s" % (c, lv)] = D
            print("%-4s reduction %.2f:" % (c, lv), " ".join("%s=%7.1f" % (l, D[l]) for l in core))

# ------------------------------------------------------------------ is English-only calibration better than none?
print()
print("=== English-only GPTQ versus no calibration at all (RTN, same grid): D_GPTQ-EN minus D_RTN, percentage points ===")
ka, kb = "gptq|EN|%s" % BITS, "rtn|NONE|%s" % BITS
if ka in nll and kb in nll:
    Da, Dr, Ba, Br = D_of(ka, langs), D_of(kb, langs), Db_of(ka, langs), Db_of(kb, langs)
    Sm["en_vs_rtn"] = {l: dict(diff=Da[l] - Dr[l], ci=ci(Ba[l] - Br[l])) for l in langs}
    for l in sorted(langs, key=lambda x: Da[x] - Dr[x]):
        c = Sm["en_vs_rtn"][l]["ci"]
        print("%-3s %6.2f [%6.2f, %6.2f] %s" % (l, Da[l] - Dr[l], c[0], c[1], "worse than no calibration" if c[0] > 0 else ("better" if c[1] < 0 else "no clear difference")))
    print("languages clearly worse:", sum(1 for l in langs if Sm["en_vs_rtn"][l]["ci"][0] > 0), "| clearly better:",
          sum(1 for l in langs if Sm["en_vs_rtn"][l]["ci"][1] < 0), "of", len(langs))
if out_json:
    json.dump(Sm, open(out_json, "w"), indent=1)
