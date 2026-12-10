# X1 (start-token / sink surgery on the GPTQ calibration matrix) and X4 (extra calibration draws d3, d4).
# Reads x1x4_*/results_<model>-x1.json / -x4.json plus the main-grid results of the same model.
# Run: python -I analyze_x1x4.py
import json, glob, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze_stats as A          # same two-level bootstrap as the main grid (B, per-contrast seed)


def load(f):
    R = json.load(open(f))
    return R["langs"], {v: {l: np.array(x) for l, x in per.items()} for v, per in R["nll_bits"].items()}


def D(N, v, l):
    return 100 * (N[v][l].sum() / N["base"][l].sum() - 1)


def two_level(langs, N, v1, v2, key):
    return A.two_level({"langs": langs, "nll": N}, v1, v2, key=key)


K = lambda c, d, f, r=0: "gptq|%s|%g|%s|d%d" % (c, d, f, r)
X1C = [("bos - mid", "bos", "mid"), ("mid-1 - mid", "mid-1", "mid"), ("bos-1 - bos", "bos-1", "bos"),
       ("midB - mid", "midB", "mid"), ("bosM - bos", "bosM", "bos"), ("alt - mid", "alt", "mid"), ("alt - bos", "alt", "bos")]
out = {}
for f1 in sorted(glob.glob(os.path.join(HERE, "2_Cause_Start_Token_Row/E05-06_*", "results_*-x1.json"))):
    m = os.path.basename(f1)[8:-8]
    langs, N = load(f1)
    o = out.setdefault(m, {"x1": {}, "x1_contrasts": {}, "borderline": {}, "x4": {}})
    print("\n== %s  X1 (EN, damping 0.01, draw 0): mean D over %d languages; languages above RTN (point estimate)" % (m, len(langs)))
    for v in N:
        if v == "base":
            continue
        md = np.mean([D(N, v, l) for l in langs]); w = sum(D(N, v, l) > D(N, "rtn", l) for l in langs)
        o["x1"][v.split("|")[3] if v.startswith("gptq") else v] = dict(meanD=md, n_langs_point_above_rtn=int(w), bn=D(N, v, "bn"))
        print("  %-22s mean D %6.2f  bn %6.2f  langs above RTN (point, untested) %2d/21" % (v, md, D(N, v, "bn"), w))
    for name, a, b in X1C:
        p, lo, hi = two_level(langs, N, K("EN", .01, a), K("EN", .01, b), key=m)
        o["x1_contrasts"][name] = [p, lo, hi]
        bl = A.borderline({"langs": langs, "nll": N}, K("EN", .01, a), K("EN", .01, b), m, lo, hi)
        if bl:
            o["borderline"][name] = bl
        print("  %-14s %+7.2f [%+7.2f, %+7.2f] %s %s" % (name, p, lo, hi, "*" if lo > 0 or hi < 0 else "", "(borderline: %s)" % bl if bl else ""))
    # 2x2 factorial: start-token row (absent / present) x start-token context for the other tokens (mid / bos windows).
    # Exact identities: H_midB = H_mid-1 + n s s^T and H_bos = H_bos-1 + n s s^T; H_bos-1 vs H_mid-1 is the context effect.
    k = lambda f: K("EN", .01, f)
    dd = {"langs": langs, "nll": N}
    fac = {"row | no context (midB - mid-1)": {k("midB"): 1, k("mid-1"): -1},
           "row | context (bos - bos-1)": {k("bos"): 1, k("bos-1"): -1},
           "context | no row (bos-1 - mid-1)": {k("bos-1"): 1, k("mid-1"): -1},
           "context | row (bos - midB)": {k("bos"): 1, k("midB"): -1},
           "interaction (bos - bos-1) - (midB - mid-1)": {k("bos"): 1, k("bos-1"): -1, k("midB"): -1, k("mid-1"): 1}}
    o["factorial"] = {name: list(A.two_level_lin(dd, w, key=m)) for name, w in fac.items()}
    x1 = o["x1"]
    o["factorial"]["share of bos gain from the start row: (mid - midB) / (mid - bos)"] = \
        (x1["mid"]["meanD"] - x1["midB"]["meanD"]) / (x1["mid"]["meanD"] - x1["bos"]["meanD"])
    o["factorial"]["share of bos gain from a fixed newline row: (mid - alt) / (mid - bos)"] = \
        (x1["mid"]["meanD"] - x1["alt"]["meanD"]) / (x1["mid"]["meanD"] - x1["bos"]["meanD"])
    print("  factorial (start row x start-token context):")
    for name, val in o["factorial"].items():
        if isinstance(val, list):
            print("    %-44s %+7.2f [%+7.2f, %+7.2f] %s" % (name, *val, "*" if val[1] > 0 or val[2] < 0 else ""))
        else:
            print("    %-66s %.2f" % (name, val))
    f4 = f1.replace("-x1.json", "-x4.json")
    if os.path.exists(f4):
        _, N4 = load(f4)
        main = {}
        for f in glob.glob(os.path.join(HERE, "*", "*", "results_%s-*.json" % m)):
            if A.skip_folder(f) or os.path.basename(os.path.dirname(f)).startswith("x") \
                    or os.path.basename(os.path.dirname(os.path.dirname(f))).startswith(("6_", "7_", "8_", "9_", "10_", "11_")):   # groups added after this script (20 Nov)
                continue
            main.update(load(f)[1])
        print("  X4 draws: mean D per draw (d0-d2 from the main grid, d3-d4 new); RTN mean D %.2f" % np.mean([D(N4, "rtn", l) for l in langs]))
        for c, dmp, fm in [("EN", .01, "mid"), ("BAL21", .1, "bos")]:
            row = {}
            for r in range(5):
                k = K(c, dmp, fm, r); src = N4 if k in N4 else main if k in main else None
                if src is not None and "base" in src:
                    row["d%d" % r] = np.mean([D(src, k, l) for l in langs])
            vals = list(row.values())
            o["x4"]["%s-%s %g" % (c, fm, dmp)] = dict(per_draw=row, mean=float(np.mean(vals)), sd=float(np.std(vals, ddof=1)) if len(vals) > 1 else None)
            print("    %-14s %s | mean %.2f sd %.2f (n=%d)" % ("%s-%s %g" % (c, fm, dmp), " ".join("%s %.2f" % kv for kv in row.items()),
                                                         np.mean(vals), np.std(vals, ddof=1) if len(vals) > 1 else 0, len(vals)))
json.dump(out, open(os.path.join(HERE, "x1x4_analysis.json"), "w"), indent=1, default=float)
