# Analysis of the sanity-check results: degradation tables, bootstrap intervals, mismatch regression.
import json, sys, math, collections
import numpy as np
from scipy.stats import spearmanr

path = sys.argv[1]
out_json = sys.argv[2] if len(sys.argv) > 2 else None
r = json.load(open(path))
langs = r["cfg"]["langs"]
nb = {l: np.array(r["bytes"][l]) for l in langs}
N = len(nb[langs[0]])
nll = {k: {l: np.array(v[l]) for l in langs} for k, v in r["nll_bits"].items()}
rng = np.random.default_rng(0)
NB = 4000
idx = rng.integers(0, N, (NB, N))


def bpb(key):
    return {l: nll[key][l].sum() / nb[l].sum() for l in langs}


def bpb_boot(key):
    return {l: nll[key][l][idx].sum(1) / nb[l][idx].sum(1) for l in langs}


base, base_b = bpb("base"), bpb_boot("base")
D, Db = {}, {}
for k in nll:
    if k == "base":
        continue
    b, bb = bpb(k), bpb_boot(k)
    D[k] = {l: 100 * (b[l] - base[l]) / base[l] for l in langs}
    Db[k] = {l: 100 * (bb[l] - base_b[l]) / base_b[l] for l in langs}


def ci(x):
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def worst(k):
    return max(D[k].values()), np.max(np.stack([Db[k][l] for l in langs]), 0)


def mean(k):
    return float(np.mean(list(D[k].values()))), np.mean(np.stack([Db[k][l] for l in langs]), 0)


S = {"baseline_bpb": base, "n_items": N, "eval_source": r["eval_source"], "timing": r["timing"],
     "layers": [r["n_layers_processed"], r["n_layers_total"]], "variants": {}, "tests": {}, "h2": {}, "energy": {}}

print("eval:", r["eval_source"], "| items per language:", N, "| layers compressed:", r["n_layers_processed"], "/", r["n_layers_total"])
print("baseline BPB:", {l: round(v, 4) for l, v in base.items()})
print()
print("%-22s" % "variant", " ".join("%8s" % l for l in langs), "|  worst [95% CI]          mean")
for k in sorted(D, key=lambda s: (s.split("|")[0], float(s.split("|")[2]), s.split("|")[1])):
    w, wb = worst(k)
    m, mb = mean(k)
    lo, hi = ci(wb)
    S["variants"][k] = dict(D=D[k], D_ci={l: ci(Db[k][l]) for l in langs}, worst=w, worst_ci=[lo, hi], mean=m, mean_ci=list(ci(mb)))
    print("%-22s" % k, " ".join("%8.2f" % D[k][l] for l in langs), "| %7.2f [%7.2f, %7.2f] %7.2f" % (w, lo, hi, m))

print()
print("--- paired comparisons at each setting (positive = second condition is better) ---")


def compare(kind, lv, a, b, tag):
    ka, kb = "%s|%s|%s" % (kind, a, lv), "%s|%s|%s" % (kind, b, lv)
    if ka not in D or kb not in D:
        return
    wa, wab = worst(ka)
    wb_, wbb = worst(kb)
    ma, mab = mean(ka)
    mb_, mbb = mean(kb)
    dlo, dhi = ci(wab - wbb)
    mlo, mhi = ci(mbb - mab)
    elo, ehi = ci(Db[kb]["en"] - Db[ka]["en"])
    blo, bhi = ci(Db[ka]["bn"] - Db[kb]["bn"])
    S["tests"]["%s|%s|%s_vs_%s" % (kind, lv, a, b)] = dict(
        worst_a=wa, worst_b=wb_, worst_gain=wa - wb_, worst_gain_ci=[dlo, dhi],
        mean_change=mb_ - ma, mean_change_ci=[mlo, mhi],
        english_cost=D[kb]["en"] - D[ka]["en"], english_cost_ci=[elo, ehi],
        bangla_gain=D[ka]["bn"] - D[kb]["bn"], bangla_gain_ci=[blo, bhi])
    print("%-6s %-4s %-8s->%-8s worst %7.2f -> %6.2f  gain %7.2f [%7.2f,%7.2f] | mean change %6.2f [%6.2f,%6.2f] | English cost %5.2f [%5.2f,%5.2f] | Bangla gain %7.2f [%7.2f,%7.2f]"
          % (kind, lv, a, b, wa, wb_, wa - wb_, dlo, dhi, mb_ - ma, mlo, mhi, D[kb]["en"] - D[ka]["en"], elo, ehi, D[ka]["bn"] - D[kb]["bn"], blo, bhi))


settings = [("svd", "0.1"), ("svd", "0.2"), ("svd", "0.3"), ("prune", "0.1"), ("prune", "0.2"), ("prune", "0.3"), ("gptq", "4"), ("gptq", "3")]
for kind, lv in settings:
    compare(kind, lv, "EN", "BAL", "H3")
print()
for kind, lv in settings:
    compare(kind, lv, "MIX", "BAL", "MIXvsBAL")
print()
for kind, lv in [("svd", "0.2"), ("prune", "0.2"), ("gptq", "3")]:
    compare(kind, lv, "MIXskew", "BALskew", "H4")
    compare(kind, lv, "MIXdown", "BALskew", "H4down")
    compare(kind, lv, "BALskew", "BAL", "skew-cost")

print()
print("--- H1: Bangla minus English degradation under EN calibration ---")
for kind, lv in settings:
    k = "%s|EN|%s" % (kind, lv)
    if k in D:
        d = D[k]["bn"] - D[k]["en"]
        lo, hi = ci(Db[k]["bn"] - Db[k]["en"])
        S["tests"]["H1|%s|%s" % (kind, lv)] = dict(diff=d, ci=[lo, hi])
        print("%-6s %-4s D_bn - D_en = %8.2f [%8.2f, %8.2f]" % (kind, lv, d, lo, hi))

# ---------------- mismatch statistics
rows = r["layer_stats"]
print()
print("--- H2: does the mismatch predict the layer-level error ratio? ---")
viol = sum(1 for x in rows for m in ("svd", "prune", "gptq") if ("rA_" + m) in x and x["rA_" + m] > x["kappa"] * 1.01)
tot = sum(1 for x in rows for m in ("svd", "prune", "gptq") if ("rA_" + m) in x)
print("bound check r <= kappa on the same data half: %d violations out of %d" % (viol, tot))
S["h2"]["bound_violations"] = [viol, tot]


def fe(method, pred, conds=None):
    data = [(x["layer"], (x["layer"], x["site"], x["cond"]), math.log(x[pred]), math.log(x["rB_" + method]))
            for x in rows if ("rB_" + method) in x and (conds is None or x["cond"] in conds)]
    if not data:
        return None
    g = collections.defaultdict(list)
    for lay, key, x, y in data:
        g[key].append((lay, x, y))
    dm = []
    for key, v in g.items():
        mx, my = np.mean([a[1] for a in v]), np.mean([a[2] for a in v])
        dm += [(a[0], a[1] - mx, a[2] - my) for a in v]
    dm = np.array(dm)

    def slope(a):
        return float((a[:, 1] * a[:, 2]).sum() / (a[:, 1] ** 2).sum())
    b = slope(dm)
    r2 = float(np.corrcoef(dm[:, 1], dm[:, 2])[0, 1] ** 2)
    lays = sorted(set(dm[:, 0]))
    bs = []
    rg = np.random.default_rng(1)
    by = {l: dm[dm[:, 0] == l] for l in lays}
    for _ in range(2000):
        pick = rg.choice(lays, len(lays))
        bs.append(slope(np.concatenate([by[p] for p in pick])))
    rho = float(spearmanr([d[2] for d in data], [d[3] for d in data])[0])
    return dict(slope=b, ci=list(ci(np.array(bs))), r2_within=r2, spearman_pooled=rho, n=len(data))


for method in ("svd", "prune", "gptq"):
    for pred in ("kappa", "kbar"):
        res = fe(method, pred)
        if res:
            S["h2"]["%s|%s" % (method, pred)] = res
            print("%-6s %-5s slope %.3f [%.3f, %.3f]  within-R2 %.3f  pooled Spearman %.3f  n=%d"
                  % (method, pred, res["slope"], res["ci"][0], res["ci"][1], res["r2_within"], res["spearman_pooled"], res["n"]))

print()
print("--- mismatch of each language under each calibration (median over layers and sites) ---")
for c in ("EN", "MIX", "BAL"):
    line = []
    for l in langs:
        ks = [x["kappa"] for x in rows if x["cond"] == c and x["lang"] == l]
        kb = [x["kbar"] for x in rows if x["cond"] == c and x["lang"] == l]
        S["h2"]["kappa_median|%s|%s" % (c, l)] = [float(np.median(ks)), float(np.median(kb)), float(np.max(ks))]
        line.append("%s: kappa %.1f (max %.0f), kbar %.2f" % (l, np.median(ks), np.max(ks), np.median(kb)))
    print("%-4s" % c, " | ".join(line))

print()
print("--- activation energy per token, relative to English (median over layers) ---")
en = collections.defaultdict(dict)
for e in r["energy"]:
    en[(e["layer"], e["site"])][e["lang"]] = e["e"]
for s in ("attn", "o", "mlp", "down"):
    rel = {l: float(np.median([v[l] / v["en"] for (lay, ss), v in en.items() if ss == s])) for l in langs}
    S["energy"][s] = rel
    print("%-5s" % s, " ".join("%s=%.3f" % (l, rel[l]) for l in langs))

print()
print("timing (s):", {k: round(v) for k, v in r["timing"].items()})
if out_json:
    json.dump(S, open(out_json, "w"), indent=1)
