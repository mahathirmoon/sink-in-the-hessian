# Independent re-computation of the paper's headline numbers straight from the raw results_*.json files.
# Written from scratch on 24 Nov 2026; does NOT import analyze_stats or any other analysis script.
# Run: python -I recheck_independent.py   (prints PASS/FAIL per claim; writes recheck_independent.txt)
import glob, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
out = []
def say(s):
    print(s); out.append(s)

# ---- load every non-superseded results file, merge per model (base must agree across files)
NLL, BELE, GOLD, LANGS = {}, {}, {}, {}
for f in sorted(glob.glob(os.path.join(HERE, "*", "*", "results_*.json"))):
    folder = os.path.basename(os.path.dirname(f))
    group = os.path.basename(os.path.dirname(os.path.dirname(f)))
    if "PARTIAL" in folder or "FAILED" in folder or folder.startswith("_"):
        continue
    if group.startswith(("6_", "7_", "9_", "10_", "11_")):   # later reviewer-response groups (added after this script); checked by their own analysis scripts
        continue
    R = json.load(open(f))
    m = os.path.basename(f)[8:-5].rsplit("-", 1)[0]
    L = R["langs"]; LANGS.setdefault(m, L); assert LANGS[m] == L, f
    for v, p in R["nll_bits"].items():
        if f.endswith("-x2.json") and v.startswith("sgpt|"):
            continue                                       # superseded stacked-matrix SparseGPT keys
        arr = {l: np.asarray(p[l], float) for l in L}
        if v in NLL.setdefault(m, {}):
            if v == "base":
                assert all(np.allclose(NLL[m][v][l], arr[l], rtol=0, atol=1e-6) for l in L), ("base differs", f)
            continue
        NLL[m][v] = arr
    for v, p in (R.get("bele") or {}).items():
        BELE.setdefault(m, {}).setdefault(v, p)
    if R.get("bele_gold"):
        GOLD.setdefault(m, R["bele_gold"])

def Dl(m, v, l):
    return 100.0 * (NLL[m][v][l].sum() / NLL[m]["base"][l].sum() - 1.0)
def mD(m, v):
    return float(np.mean([Dl(m, v, l) for l in LANGS[m]]))

def boot(m, a, b, B=4000, seed=12345):
    """two-level paired bootstrap (languages, then passages), own implementation and own seed"""
    rng = np.random.default_rng(seed); L = LANGS[m]
    xa = {l: NLL[m][a][l] for l in L}; xb = {l: NLL[m][b][l] for l in L}; x0 = {l: NLL[m]["base"][l] for l in L}
    vals = np.empty(B)
    for i in range(B):
        ls = rng.choice(len(L), len(L)); acc = 0.0
        for j in ls:
            l = L[j]; n = len(x0[l]); idx = rng.integers(0, n, n)
            s0 = x0[l][idx].sum(); acc += 100 * (xa[l][idx].sum() - xb[l][idx].sum()) / s0
        vals[i] = acc / len(L)
    p = mD(m, a) - mD(m, b)
    return p, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

def check(name, got, want, tol):
    ok = abs(got - want) <= tol
    say("%s %-62s got %9.3f  claimed %9.3f" % ("PASS" if ok else "FAIL", name, got, want))
    return ok

K = lambda c, d, f, dr="d0", meth="gptq": "%s|%s|%s|%s|%s" % (meth, c, d, f, dr)
STD, BEST = K("EN", "0.01", "mid"), K("BAL21", "0.1", "bos")
MODELS = ["Qwen3-0.6B", "Llama-3.2-1B", "Qwen3-1.7B", "Gemma-2-2B", "Llama-3.2-3B", "Qwen3-4B", "Llama-3.1-8B", "Mistral-7B",
          "Llama-3.1-8B-Instruct", "Qwen2.5-7B-Instruct"]
say("== 1. Main table: mean D (claimed values from the handbook / FACTS)")
CL = {"Qwen3-0.6B": (12.53, 14.28, 6.75), "Llama-3.2-1B": (17.90, 20.88, 4.40), "Qwen3-1.7B": (7.70, 8.54, 3.68),
      "Gemma-2-2B": (4.13, 5.43, 1.75), "Llama-3.2-3B": (5.31, 9.14, 2.18), "Qwen3-4B": (5.17, 4.10, 1.76),
      "Llama-3.1-8B": (5.19, 9.24, 2.36), "Mistral-7B": (2.83, 5.63, 1.68), "Llama-3.1-8B-Instruct": (6.32, 9.88, 2.57),
      "Qwen2.5-7B-Instruct": (4.64, 5.64, 1.54)}
for m in MODELS:
    for v, w in zip(["rtn", STD, BEST], CL[m]):
        check("%s %s" % (m, v.split("|")[0] if v == "rtn" else v), mD(m, v), w, 0.006)
check("Llama-3.1-8B-Instruct released", mD("Llama-3.1-8B-Instruct", "released"), 4.48, 0.006)
check("Qwen2.5-7B-Instruct released", mD("Qwen2.5-7B-Instruct", "released"), 2.48, 0.006)

say("\n== 2. Standard GPTQ vs RTN (own bootstrap, B=4000, own seed): claimed significantly worse in 8/10, best beats RTN 10/10")
worse = better = 0
for m in MODELS:
    p, lo, hi = boot(m, STD, "rtn"); p2, lo2, hi2 = boot(m, BEST, "rtn")
    worse += lo > 0; better += hi2 < 0
    say("   %-22s standard-RTN %+6.2f [%+6.2f,%+6.2f] %s | best-RTN %+6.2f [%+6.2f,%+6.2f] %s" % (
        m, p, lo, hi, "*" if lo > 0 or hi < 0 else " ", p2, lo2, hi2, "*" if lo2 > 0 or hi2 < 0 else " "))
check("models where standard GPTQ is significantly worse than RTN", worse, 8, 0)
check("models where best GPTQ significantly beats RTN", better, 10, 0)

say("\n== 3. Who pays: non-Latin vs Latin harm (standard - RTN, mean over the 8 base + 2 instruct models), Bangla")
LATIN = {"en", "es", "fr", "de", "tr", "vi", "id", "sw", "yo"}
harm = {l: [Dl(m, STD, l) - Dl(m, "rtn", l) for m in MODELS] for l in LANGS["Llama-3.2-1B"]}
lat = [np.mean(h) for l, h in harm.items() if l in LATIN]; non = [np.mean(h) for l, h in harm.items() if l not in LATIN]
check("non-Latin mean harm", float(np.mean(non)), 3.25, 0.01)
check("Latin mean harm", float(np.mean(lat)), 0.58, 0.01)
check("models in which Bangla is harmed", int(np.sum(np.array(harm["bn"]) > 0)), 9, 0)

say("\n== 4. Belebele, Bangla, best minus standard (accuracy points)")
def acc(m, v, l):
    return 100 * float(np.mean(np.argmax(np.asarray(BELE[m][v][l]), 1) == np.asarray(GOLD[m][l])))
check("Llama-3.1-8B bn", acc("Llama-3.1-8B", BEST, "bn") - acc("Llama-3.1-8B", STD, "bn"), 9.0, 0.05)
check("Llama-3.1-8B-Instruct bn", acc("Llama-3.1-8B-Instruct", BEST, "bn") - acc("Llama-3.1-8B-Instruct", STD, "bn"), 12.0, 0.05)

say("\n== 5. One row: share of the format gain recovered by 'body + sink row' = (mid - midB)/(mid - bos)")
for m, w in [("Llama-3.2-1B", 0.96), ("Llama-3.2-3B", 0.98), ("Llama-3.1-8B", 0.97)]:
    mid, bos, midB = mD(m, STD), mD(m, K("EN", "0.01", "bos")), mD(m, K("EN", "0.01", "midB"))
    check("%s share" % m, (mid - midB) / (mid - bos), w, 0.006)
for m, w in [("Llama-3.2-3B", 3.09), ("Llama-3.1-8B", 4.15)]:
    check("%s sink-row-removed minus start-token" % m, mD(m, K("EN", "0.01", "bos-1")) - mD(m, K("EN", "0.01", "bos")), w, 0.006)

say("\n== 6. Factorial (Llama-3.2-1B): row effect without / with context")
m = "Llama-3.2-1B"; a, b_, c, d = [mD(m, K("EN", "0.01", f)) for f in ("mid-1", "midB", "bos-1", "bos")]
check("row effect, no context (midB - mid-1)", b_ - a, -6.05, 0.006)
check("row effect, with context (bos - bos-1)", d - c, -7.72, 0.006)
check("context effect, no row (bos-1 - mid-1)", c - a, 1.25, 0.006)

say("\n== 7. Dose-response and random control (Llama-3.2-1B)")
for f, w in [("mid-1", 17.25), ("midA0.25", 11.47), ("midA0.5", 11.24), ("midB", 11.20), ("midA2", 10.74), ("midA4", 10.74), ("midR", 18.14)]:
    check("alpha series %s" % f, mD(m, K("EN", "0.01", f)), w, 0.006)
check("alpha 0.25 recovered share (mid-1 - midA0.25)/(mid-1 - bos)", (a - mD(m, K("EN", "0.01", "midA0.25"))) / (a - d), 0.89, 0.006)

say("\n== 8. Toolkit settings (Llama-3.2-1B): sink-row-removed minus start-token per setting")
for meth, w in [("gptq", 7.72), ("gptq_act", 25.23), ("gptq_sym", 10.33), ("gptq_sym_act", 48.28)]:
    check("%s" % meth, mD(m, K("EN", "0.01", "bos-1", meth=meth)) - mD(m, K("EN", "0.01", "bos", meth=meth)), w, 0.006)
check("sym+act-order sink-row-removed mean D", mD(m, K("EN", "0.01", "bos-1", meth="gptq_sym_act")), 61.96, 0.006)
check("act-order standard minus RTN", mD(m, K("EN", "0.01", "mid", meth="gptq_act")) - mD(m, "rtn"), -3.12, 0.006)

say("\n== 9. Lemma premise (Llama-3.2-1B mechanism run): start rows identical in every layer, rank one")
X = json.load(open(glob.glob(os.path.join(HERE, "*", "E12_*", "results_*-x6.json"))[0]))["x6"]
mx = max(r["bos_p0_maxabs"] for r in X["d2_layer_input"])
fro = min(X["d1_hessian"][li][s]["within_fro_over_trace_bos"] for li in range(len(X["d1_hessian"])) for s in X["d1_hessian"][li])
check("max |diff| of start rows across 160 windows, any layer", mx, 0.0, 0.0)
check("min Frobenius/trace of the start-row block (1 = rank one)", fro, 1.0, 1e-6)
share = X["d1_hessian"][1]["down"]["within_trace_share_bos"]
check("start-row share of tr(H), layer-1 down_proj", share, 0.995, 0.0006)

# ---- 10-12 added 9 Dec 2026 for the v2 paper (own code; does not import analysis_evaluation_protocol_ranking,
#      analysis_gptqmodel_conflict or analysis_belebele_start_token_alone)
def rd(path):
    return json.load(open(os.path.join(HERE, path)))

def dmean(nb, v):
    return float(np.mean([100.0 * (np.sum(nb[v][l]) / np.sum(nb["base"][l]) - 1.0) for l in nb["base"]]))

def dlang(nb, v, l):
    return 100.0 * (np.sum(nb[v][l]) / np.sum(nb["base"][l]) - 1.0)

say("\n== 10. Which evaluation picks the FLORES-best calibration (RQ2, 29 cells)")
TB = rd("9_Toolkit_conflict_and_Belebele/E24_Textbook_GPTQ_conflict_Llama-3.2-1B/results_Llama-3.2-1B-x10tb.json")
GM = rd("9_Toolkit_conflict_and_Belebele/E23_GPTQModel_conflict_Llama-3.2-1B/results_Llama-3.2-1B-x10gm.json")
# meaning of wikitext_ppl = [a, b] in the main engines (final_resident.py wt_ppl): a = all 2048-token test windows,
# none with the start token; b = the same windows with the start token put first. The Rev6 files (make_rev6.py
# wt2_ppl) use the first 40 windows, the first of which carries the start token (GPTQ-paper style), so their base
# values (9.29 / 9.36) differ from the engines' (9.76 / 9.81); only the ranking within a file is compared.
cells = []
src = (glob.glob(os.path.join(HERE, "3_*", "E13*", "results_*.json")) + glob.glob(os.path.join(HERE, "6_*", "E13a*", "results_*.json"))
       + glob.glob(os.path.join(HERE, "6_*", "E14*", "results_*x8*.json")))
for f in sorted(src):
    R = json.load(open(f)); nb, wt = R["nll_bits"], R["wikitext_ppl"]
    name = os.path.basename(f)
    for meth in sorted({k.split("|")[0] for k in nb if k.count("|") == 4}):
        ks = {c: "%s|EN|0.01|%s|d0" % (meth, fm) for c, fm in (("omit", "mid"), ("keep", "bos"), ("delete", "bos-1"))}
        if all(k in nb and k in wt for k in ks.values()):
            cells.append((name, {c: (dmean(nb, k), dlang(nb, k, "bn"), wt[k][0], wt[k][1]) for c, k in ks.items()}))
for R, ks in ((GM, [("GM1|their-recipe|their-rows|bs8|keep", "GM2|their-recipe|their-rows|bs8|exclude", None),
                    ("GM5|their-recipe|our-windows|keep", "GM6|their-recipe|our-windows|exclude", None),
                    ("GM7|e15-config|our-windows|keep", "GM8|e15-config|our-windows|exclude", None)]),
              (TB, [("T1|their-rows|bos-kept|sym-act|d0.01", "T2|their-rows|bos-row-deleted|sym-act|d0.01",
                     "T3|their-rows|no-bos|sym-act|d0.01")])):
    for kk, kd, ko in ks:
        c = {n: (dmean(R["nll_bits"], k), dlang(R["nll_bits"], k, "bn"), R["wt2"][k]["std"], R["wt2"][k]["bos_each"])
             for n, k in (("keep", kk), ("delete", kd), ("omit", ko)) if k}
        cells.append(("Llama-3.2-1B rev6", c))
# five asymmetric cells from the row-surgery runs (added 9 Dec; each D uses its own file's unquantized baseline)
def one(pattern):
    return json.load(open([x for x in glob.glob(os.path.join(HERE, pattern)) if "PARTIAL" not in x][0]))
for name, files in (("Gemma-2-2B surgery", {c: "2_*/E05-06*Gemma*/results_Gemma-2-2B-x1.json" for c in ("omit", "keep", "delete")}),
                    ("Qwen3-0.6B surgery", {c: "2_*/E05-06*/results_Qwen3-0.6B-x1.json" for c in ("omit", "keep", "delete")}),
                    ("Qwen3-1.7B surgery", {c: "2_*/E05-06*/results_Qwen3-1.7B-x1.json" for c in ("omit", "keep", "delete")}),
                    ("Llama-3.2-3B surgery", {c: "6_*/E12a*3B/results_Llama-3.2-3B-x6.json" for c in ("omit", "keep", "delete")}),
                    ("Llama-3.1-8B surgery", {"keep": "1_*/E02a*/results_Llama-3.1-8B-A.json",
                                              "omit": "2_*/E08*8B/results_Llama-3.1-8B-x1.json",
                                              "delete": "2_*/E08*8B/results_Llama-3.1-8B-x1.json"})):
    c = {}
    for cal, fm in (("omit", "mid"), ("keep", "bos"), ("delete", "bos-1")):
        R = one(files[cal]); k = "gptq|EN|0.01|%s|d0" % fm
        c[cal] = (dmean(R["nll_bits"], k), dlang(R["nll_bits"], k, "bn"), R["wikitext_ppl"][k][0], R["wikitext_ppl"][k][1])
    cells.append((name, c))
# two keep-vs-omit cells from the main grid (no delete run exists for these models; added at the second audit, 9 Dec)
for name, pat in (("Mistral-7B grid", "1_*/E02d*Mistral-7B_English_calibration/results_Mistral-7B-A.json"),
                  ("Qwen3-4B grid", "1_*/E01e*/results_Qwen3-4B-A.json")):
    R = one(pat)
    cells.append((name, {cal: (dmean(R["nll_bits"], k), dlang(R["nll_bits"], k, "bn"), R["wikitext_ppl"][k][0],
                               R["wikitext_ppl"][k][1])
                         for cal, k in (("omit", "gptq|EN|0.01|mid|d0"), ("keep", "gptq|EN|0.01|bos|d0"))}))
def tally(sel):
    n = right_std = right_start = 0; cost, cost_bn = [], []
    for name, c in cells:
        if not sel(name):
            continue
        best = min(c, key=lambda x: c[x][0]); ps = min(c, key=lambda x: c[x][2]); pd = min(c, key=lambda x: c[x][3])
        n += 1; right_std += ps == best; right_start += pd == best
        cost.append(c[ps][0] - c[best][0]); cost_bn.append(c[ps][1] - c[best][1])
    return n, right_std, right_start, float(np.mean(cost)), float(np.mean(cost_bn)), float(max(cost))
llama_base = lambda s: "Llama" in s and "Instruct" not in s
native_base = lambda s: ("Llama" in s or "Gemma" in s or "Mistral" in s) and "Instruct" not in s
for label, sel, want in (("all cells", lambda s: True, (29, 8, 28, 5.96, 13.83, 43.85)),
                         ("native base cells", native_base, (15, 0, 15, 10.23, 24.14, 43.85)),
                         ("Qwen cells", lambda s: "Qwen" in s, (10, 6, 9, 0.27, 0.42, 1.26)),
                         ("Llama base cells", llama_base, (13, 0, 13, 11.60, 27.26, 43.85))):
    got = tally(sel)
    for nm, g, w, tol in zip(("cells", "standard picks best", "start-per-window picks best", "mean cost of standard pick",
                              "mean Bangla cost of standard pick", "max cost of standard pick"), got, want,
                             (0, 0, 0, 0.006, 0.006, 0.006)):
        check("%s: %s" % (label, nm), g, w, tol)

say("\n== 11. Textbook GPTQ on GPTQModel's rows (Table 4 bottom) and main-grid WikiText")
for k, (s, b, d) in {"T1|their-rows|bos-kept|sym-act|d0.01": (274.77, 10.16, 15.17),
                     "T2|their-rows|bos-row-deleted|sym-act|d0.01": (15.37, 15.22, 60.84),
                     "T3|their-rows|no-bos|sym-act|d0.01": (11.40, 32.05, 59.02)}.items():
    check(k.split("|")[0] + " WikiText standard", TB["wt2"][k]["std"], s, 0.006)
    check(k.split("|")[0] + " WikiText start per window", TB["wt2"][k]["bos_each"], b, 0.006)
    check(k.split("|")[0] + " FLORES D", dmean(TB["nll_bits"], k), d, 0.006)
for m, s, b in (("Llama-3.2-1B", 4135, 10.6), ("Llama-3.2-3B", 3965, 8.2), ("Llama-3.1-8B", 9481, 6.6)):
    f = [x for x in glob.glob(os.path.join(HERE, "1_*", "E0*", "results_%s-A.json" % m)) if "PARTIAL" not in x][0]
    w = json.load(open(f))["wikitext_ppl"][K("EN", "0.01", "bos")]
    check("%s keep: WikiText standard" % m, w[0], s, 0.5)
    check("%s keep: WikiText start per window" % m, w[1], b, 0.05)

say("\n== 12. Belebele, start token alone (EN start d.1 minus EN no-start d.1), accuracy points")
REFB = {"Llama-3.2-3B": "E01d_Main_grid_Llama-3.2-3B/results_Llama-3.2-3B-A.json",
        "Llama-3.1-8B": "E02a_Big_model_Llama-3.1-8B_English_calibration/results_Llama-3.1-8B-A.json"}
def acc(R, v):
    g = R["bele_gold"]; per = [np.mean([int(np.argmax(q)) == a for q, a in zip(R["bele"][v][l], g[l])]) for l in g]
    return 100.0 * float(np.mean(per))
for m, w in (("Llama-3.2-3B", 5.6), ("Llama-3.1-8B", 5.1)):
    new = json.load(open(glob.glob(os.path.join(HERE, "9_Toolkit_conflict_and_Belebele", "E*_Belebele_*", "results_%s-bele.json" % m))[0]))
    old = rd("1_Main_Result_GPTQ_vs_RTN_10_models/" + REFB[m])
    assert new["bele_gold"] == old["bele_gold"]
    check("%s start token alone" % m, acc(old, K("EN", "0.1", "bos")) - acc(new, K("EN", "0.1", "mid")), w, 0.06)

n_fail = sum(1 for s in out if s.startswith("FAIL"))
say("\nSUMMARY: %d checks, %d FAIL" % (sum(1 for s in out if s.startswith(("PASS", "FAIL"))), n_fail))
open(os.path.join(HERE, "recheck_independent.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")
