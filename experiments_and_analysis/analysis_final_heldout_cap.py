# Final held-out cap test (1 Dec 2026). Scores the predictions frozen in
# 8_Final_Held-out_Cap_Test_1Dec/FROZEN_RECIPE_AND_PREDICTIONS_1Dec2026.md. Written BEFORE the results arrived.
# Run: python -I analysis_final_heldout_cap.py   -> analysis_final_heldout_cap.txt / .json
import glob, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
G7 = os.path.join(HERE, "7_Second_Reviewer_Response_Experiments_28Nov"); G8 = os.path.join(HERE, "8_Final_Held-out_Cap_Test_1Dec")
out, J = [], []
def say(s=""):
    print(s); out.append(s)
def load(pat):
    fs = [f for f in glob.glob(pat) if "INVALID" not in f and "smoke" not in f.lower()]
    assert len(fs) == 1, (pat, fs)
    return json.load(open(fs[0]))
K = lambda m, f: "%s|EN|0.01|%s|d0" % (m, f)
SET = {"gptq": "asymmetric", "gptq_act": "asym + act-order"}
CELLS = [  # model, setting, old run (full + removed), new run (full anchor + capped)
    ("SmolLM2-1.7B", "gptq", os.path.join(G7, "E18_*SmolLM2*", "results_*-x9.json"), os.path.join(G8, "*SmolLM2*", "results_*-x9c.json")),
    ("SmolLM2-1.7B", "gptq_act", os.path.join(G7, "E18_*SmolLM2*", "results_*-x9.json"), os.path.join(G8, "*SmolLM2*", "results_*-x9c.json")),
    ("Granite-3.3-2B", "gptq", os.path.join(G7, "E18_*Granite*", "results_*-x9ga.json"), os.path.join(G8, "*Granite*", "results_*-x9gc.json")),
    ("Granite-3.3-2B", "gptq_act", os.path.join(G7, "E18_*Granite*", "results_*-x9gb.json"), os.path.join(G8, "*Granite*", "results_*-x9gd.json")),
]

def D(N, v, L):
    return float(np.mean([100 * (sum(N[v][l]) / sum(N["base"][l]) - 1) for l in L]))
def boot(N, a, b, L, B=4000, seed=2027):
    X = {v: {l: np.asarray(N[v][l], float) for l in L} for v in (a, b, "base")}
    rng = np.random.default_rng(seed); vals = []
    for _ in range(B):
        acc = 0.0
        for j in rng.choice(len(L), len(L)):
            l = L[j]; n = len(X["base"][l]); idx = rng.integers(0, n, n)
            acc += 100 * (X[a][l][idx].sum() - X[b][l][idx].sum()) / X["base"][l][idx].sum()
        vals.append(acc / len(L))
    lo, hi = np.percentile(vals, [2.5, 97.5]); return float(lo), float(hi)

say("== Final held-out cap test (predictions frozen 1 Dec 2026 before the runs)")
say("   mean D %% over 21 FLORES languages, lower is better; [95%% two-level paired bootstrap]")
for m, meth, p_old, p_new in CELLS:
    O, Nw = load(p_old), load(p_new); L = O["langs"]; assert Nw["langs"] == L
    # anchor check: same base evaluation, and the re-run full row reproduces the 29 Nov full row
    base_same = all(np.allclose(O["nll_bits"]["base"][l], Nw["nll_bits"]["base"][l], rtol=0, atol=1e-6) for l in L)
    full_old, full_new = D(O["nll_bits"], K(meth, "bos"), L), D(Nw["nll_bits"], K(meth, "bos"), L)
    anchor = base_same and abs(full_old - full_new) < 1e-6
    # merge into one table; if the anchor fails, compare the cap only with the re-run full row (as frozen)
    N = {"base": O["nll_bits"]["base"], "full": Nw["nll_bits"][K(meth, "bos")], "cap": Nw["nll_bits"][K(meth, "bosC4")],
         "removed": O["nll_bits"][K(meth, "bos-1")]}
    WT = {"full": Nw["wikitext_ppl"][K(meth, "bos")][1], "cap": Nw["wikitext_ppl"][K(meth, "bosC4")][1]}
    d = {k: D(N, k, L) for k in ("full", "cap", "removed")}
    lo1, hi1 = boot(N, "cap", "removed", L)
    choice = min(WT, key=WT.get); best = min(d, key=d.get)
    lo2, hi2 = boot(N, choice, best, L) if choice != best else (0.0, 0.0)
    W = {"base": Nw["nll_bits_heldout_wiki"]["base"], "full": Nw["nll_bits_heldout_wiki"][K(meth, "bos")],
         "cap": Nw["nll_bits_heldout_wiki"][K(meth, "bosC4")], "removed": O["nll_bits_heldout_wiki"][K(meth, "bos-1")]}
    WL = list(W["base"].keys())
    row = dict(model=m, setting=SET[meth], anchor_reproduced=anchor, full_29nov=full_old, full=d["full"], cap=d["cap"],
               removed=d["removed"], cap_minus_removed=d["cap"] - d["removed"], ci_cap_minus_removed=[lo1, hi1],
               wikitext=WT, recipe_choice=choice, best=best, loss=d[choice] - d[best], ci_choice_minus_best=[lo2, hi2],
               P1=d["cap"] < d["removed"], P2=lo2 <= 0, bangla={k: D(N, k, ["bn"]) for k in d},
               heldout_wiki={k: D(W, k, WL) for k in d})
    J.append(row)
    say("\n   %s, %s   (anchor full row reproduced: %s; 29 Nov %.3f vs now %.3f)" % (m, SET[meth], "yes" if anchor else "NO", full_old, full_new))
    say("      full %.2f | capped %.2f | removed %.2f   capped - removed %+.2f [%+.2f, %+.2f]" % (d["full"], d["cap"], d["removed"], d["cap"] - d["removed"], lo1, hi1))
    say("      WikiText (start token): full %.3f, capped %.3f -> recipe picks %s; best of three = %s; loss %.2f [%+.2f, %+.2f]" % (
        WT["full"], WT["cap"], choice, best, d[choice] - d[best], lo2, hi2))
    say("      Bangla D: full %.2f capped %.2f removed %.2f | held-out Wikipedia D: full %.2f capped %.2f removed %.2f" % (
        row["bangla"]["full"], row["bangla"]["cap"], row["bangla"]["removed"], row["heldout_wiki"]["full"], row["heldout_wiki"]["cap"], row["heldout_wiki"]["removed"]))

say("\n== Frozen predictions")
p1 = sum(r["P1"] for r in J); p2 = sum(r["P2"] for r in J); ml = float(np.mean([r["loss"] for r in J]))
g = [r for r in J if r["model"] == "Granite-3.3-2B" and r["setting"] == "asym + act-order"]
say("   P1 capped better than removed: %d / %d cells  -> %s" % (p1, len(J), "HOLDS" if p1 == len(J) else "FAILS"))
say("   P2 recipe not significantly worse than best: %d / %d cells; mean loss %.2f (<= 0.5?)  -> %s" % (
    p2, len(J), ml, "HOLDS" if p2 == len(J) and ml <= 0.5 else "FAILS"))
say("   P3 Granite act-order capped %.2f < 20 (removed %.2f)  -> %s" % (g[0]["cap"], g[0]["removed"], "HOLDS" if g[0]["cap"] < 20 else "FAILS"))
json.dump(J, open(os.path.join(HERE, "analysis_final_heldout_cap.json"), "w"), indent=1)
open(os.path.join(HERE, "analysis_final_heldout_cap.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")
