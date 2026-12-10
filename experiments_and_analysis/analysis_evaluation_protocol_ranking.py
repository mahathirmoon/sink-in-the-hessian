# Does the evaluation protocol pick the calibration that is best at deployment? (9 Dec 2026, existing data only)
# For every model x quantizer setting where omit (no start token), keep (start token) and delete (start-token row left
# out of the Hessian) were all run - plus the Rev6 keep/delete cells - we ask which calibration each evaluation picks:
#   standard : WikiText-2 perplexity, windows without the start token (GPTQ-paper protocol)
#   start    : WikiText-2 perplexity, every window begins with the start token (as Llama/Gemma/Mistral are deployed)
# and compare with the calibration that has the lowest 21-language FLORES damage D (evaluated with the start token).
# Cost of a pick = D(picked) - D(best), also for Bangla. Main grid (E01-E02): keep vs omit in both protocols.
# Run: python -I analysis_evaluation_protocol_ranking.py
import json, glob, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
out = []


def say(s=""):
    print(s); out.append(s)


def Dmean(A, k, L):
    return float(np.mean([100 * (np.sum(A[k][l]) / np.sum(A["base"][l]) - 1) for l in L]))


def Dl(A, k, l):
    return float(100 * (np.sum(A[k][l]) / np.sum(A["base"][l]) - 1))


cells = []
files = sorted(glob.glob(os.path.join(HERE, "3_*", "E13*", "results_*.json")) +
               glob.glob(os.path.join(HERE, "6_*", "E13a*", "results_*.json")) +
               glob.glob(os.path.join(HERE, "6_*", "E14*", "results_*x8*.json")))
for f in files:
    d = json.load(open(f)); A, W, L = d["nll_bits"], d["wikitext_ppl"], d["langs"]
    model = os.path.basename(f)[8:-5].rsplit("-", 1)[0]
    for me in sorted(set(k.split("|")[0] for k in A if "|" in k)):
        row = {}
        for fmt, name in (("mid", "omit"), ("bos", "keep"), ("bos-1", "delete")):
            k = "%s|EN|0.01|%s|d0" % (me, fmt)
            if k in A and k in W:
                row[name] = dict(D=Dmean(A, k, L), bn=Dl(A, k, "bn"), std=W[k][0], start=W[k][1])
        if len(row) == 3:
            cells.append(dict(model=model, setting=me, source=os.path.relpath(f, HERE), row=row))
# Added 9 Dec 2026 (a reviewer-style audit found these were missed): asymmetric cells whose omit/keep/delete live in
# other files. Rule: the earliest file holding all three; Llama-3.1-8B combines E02a (keep) and E08 (omit, delete),
# whose unquantized FLORES and WikiText values are identical (checked below). Llama-3.2-1B asymmetric is already in E13.
EXTRA = [("Gemma-2-2B", {"all": "2_*/E05-06*Gemma*/results_Gemma-2-2B-x1.json"}),
         ("Qwen3-0.6B", {"all": "2_*/E05-06*/results_Qwen3-0.6B-x1.json"}),
         ("Qwen3-1.7B", {"all": "2_*/E05-06*/results_Qwen3-1.7B-x1.json"}),
         ("Llama-3.2-3B", {"all": "6_*/E12a*3B/results_Llama-3.2-3B-x6.json"}),
         ("Llama-3.1-8B", {"keep": "1_*/E02a*/results_Llama-3.1-8B-A.json", "omit": "2_*/E08*8B/results_Llama-3.1-8B-x1.json",
                           "delete": "2_*/E08*8B/results_Llama-3.1-8B-x1.json"})]
for model, srcs in EXTRA:
    row, used = {}, set()
    for fmt, name in (("mid", "omit"), ("bos", "keep"), ("bos-1", "delete")):
        f = glob.glob(os.path.join(HERE, srcs.get(name, srcs.get("all"))))[0]; used.add(f)
        d = json.load(open(f)); A, W, L = d["nll_bits"], d["wikitext_ppl"], d["langs"]
        k = "gptq|EN|0.01|%s|d0" % fmt
        row[name] = dict(D=Dmean(A, k, L), bn=Dl(A, k, "bn"), std=W[k][0], start=W[k][1])
    if len(used) > 1:
        ds = [json.load(open(f)) for f in used]
        assert all(np.allclose(ds[0]["nll_bits"]["base"][l], x["nll_bits"]["base"][l], atol=1e-6) for x in ds for l in ds[0]["langs"])
        assert all(np.allclose(ds[0]["wikitext_ppl"]["base"], x["wikitext_ppl"]["base"]) for x in ds)
    cells.append(dict(model=model, setting="gptq", source=";".join(sorted(os.path.relpath(f, HERE) for f in used)), row=row))
# Added 9 Dec 2026, second audit: Mistral-7B and Qwen3-4B have no delete run, but their main-grid keep vs omit cell meets
# the same rule ("two of the three calibrations on the same model"), so leaving them out was a selection. Two-way cells.
for model, pat in (("Mistral-7B", "1_*/E02d*Mistral-7B_English_calibration/results_Mistral-7B-A.json"),
                   ("Qwen3-4B", "1_*/E01e*/results_Qwen3-4B-A.json")):
    f = [x for x in glob.glob(os.path.join(HERE, pat)) if "PARTIAL" not in x][0]
    d = json.load(open(f)); A, W, L = d["nll_bits"], d["wikitext_ppl"], d["langs"]
    row = {name: dict(D=Dmean(A, k, L), bn=Dl(A, k, "bn"), std=W[k][0], start=W[k][1])
           for name, k in (("omit", "gptq|EN|0.01|mid|d0"), ("keep", "gptq|EN|0.01|bos|d0"))}
    cells.append(dict(model=model, setting="gptq (keep vs omit only)", source=os.path.relpath(f, HERE), row=row))
REV6 = [("9_Toolkit_conflict_and_Belebele/E23_GPTQModel_conflict_Llama-3.2-1B/results_Llama-3.2-1B-x10gm.json", "GPTQModel, their recipe + rows",
         {"keep": "GM1|their-recipe|their-rows|bs8|keep", "delete": "GM2|their-recipe|their-rows|bs8|exclude"}),
        ("9_Toolkit_conflict_and_Belebele/E23_GPTQModel_conflict_Llama-3.2-1B/results_Llama-3.2-1B-x10gm.json", "GPTQModel, their recipe, our windows",
         {"keep": "GM5|their-recipe|our-windows|keep", "delete": "GM6|their-recipe|our-windows|exclude"}),
        ("9_Toolkit_conflict_and_Belebele/E23_GPTQModel_conflict_Llama-3.2-1B/results_Llama-3.2-1B-x10gm.json", "GPTQModel, our config",
         {"keep": "GM7|e15-config|our-windows|keep", "delete": "GM8|e15-config|our-windows|exclude"}),
        ("9_Toolkit_conflict_and_Belebele/E24_Textbook_GPTQ_conflict_Llama-3.2-1B/results_Llama-3.2-1B-x10tb.json", "textbook, their rows, sym+act",
         {"keep": "T1|their-rows|bos-kept|sym-act|d0.01", "delete": "T2|their-rows|bos-row-deleted|sym-act|d0.01",
          "omit": "T3|their-rows|no-bos|sym-act|d0.01"})]
for f, setting, keys in REV6:
    d = json.load(open(os.path.join(HERE, f))); A, L = d["nll_bits"], d["langs"]
    row = {n: dict(D=Dmean(A, k, L), bn=Dl(A, k, "bn"), std=d["wt2"][k]["std"], start=d["wt2"][k]["bos_each"])
           for n, k in keys.items()}
    cells.append(dict(model="Llama-3.2-1B", setting=setting, source=f, row=row))


def group(c):
    if c["model"].startswith("Qwen"):
        return "Qwen (convention)"
    if "Instruct" in c["model"]:
        return "Llama-3.2-1B-Instruct"
    return "Native base (Llama, Gemma, Mistral)"


say("%-24s %-38s %-7s | %-24s | %-24s" % ("model", "setting", "best", "standard pick (cost, bn)", "start pick (cost, bn)"))
res = []
for c in cells:
    r = c["row"]; best = min(r, key=lambda x: r[x]["D"])
    pN = min(r, key=lambda x: r[x]["std"]); pS = min(r, key=lambda x: r[x]["start"])
    c.update(best=best, pick_std=pN, pick_start=pS, cost_std=r[pN]["D"] - r[best]["D"], cost_std_bn=r[pN]["bn"] - r[best]["bn"],
             cost_start=r[pS]["D"] - r[best]["D"], group=group(c))
    res.append(c)
    say("%-24s %-38s %-7s | %-7s %+6.2f %+7.2f | %-7s %+6.2f" % (c["model"], c["setting"], best, pN, c["cost_std"],
                                                                 c["cost_std_bn"], pS, c["cost_start"]))
say("")
summ = {}
for g in ["Native base (Llama, Gemma, Mistral)", "Llama base only", "Llama-3.2-1B-Instruct", "Qwen (convention)", "all"]:
    C = [c for c in res if g == "all" or c["group"] == g or
         (g == "Llama base only" and c["model"].startswith("Llama") and "Instruct" not in c["model"])]
    summ[g] = dict(cells=len(C), std_right=sum(c["pick_std"] == c["best"] for c in C),
                   start_right=sum(c["pick_start"] == c["best"] for c in C),
                   mean_cost_std=float(np.mean([c["cost_std"] for c in C])),
                   mean_cost_std_bn=float(np.mean([c["cost_std_bn"] for c in C])),
                   max_cost_std=float(max(c["cost_std"] for c in C)))
    s = summ[g]
    say("%-22s cells %2d | standard right %2d | start right %2d | mean cost of standard pick %.2f (Bangla %.2f), max %.2f" % (
        g, s["cells"], s["std_right"], s["start_right"], s["mean_cost_std"], s["mean_cost_std_bn"], s["max_cost_std"]))

say("")
say("Main grid (E01-E02): WikiText-2 perplexity [standard / start] and FLORES D, keep vs omit, d=0.01")
grid = {}
for f in sorted(glob.glob(os.path.join(HERE, "1_*", "E0*", "results_*-A.json"))):
    if "PARTIAL" in f:
        continue
    d = json.load(open(f)); m = os.path.basename(f)[8:-5].rsplit("-", 1)[0]; A, W, L = d["nll_bits"], d["wikitext_ppl"], d["langs"]
    g = {}
    for k, n in (("base", "base"), ("rtn", "rtn"), ("gptq|EN|0.01|mid|d0", "omit"), ("gptq|EN|0.01|bos|d0", "keep")):
        g[n] = dict(std=W[k][0], start=W[k][1], D=None if n == "base" else Dmean(A, k, L))
    grid[m] = g
    say("  %-14s base %.1f/%.1f | rtn %.1f/%.1f D %.2f | omit %.1f/%.1f D %.2f | keep %.1f/%.1f D %.2f" % (
        m, g["base"]["std"], g["base"]["start"], g["rtn"]["std"], g["rtn"]["start"], g["rtn"]["D"], g["omit"]["std"],
        g["omit"]["start"], g["omit"]["D"], g["keep"]["std"], g["keep"]["start"], g["keep"]["D"]))
say("")
say("Per model (added 9 Dec): the cells come from few models, so count per model")
per_model = {}
for c in res:
    p = per_model.setdefault(c["model"], dict(cells=0, std_right=0, start_right=0))
    p["cells"] += 1; p["std_right"] += c["pick_std"] == c["best"]; p["start_right"] += c["pick_start"] == c["best"]
for m, p in per_model.items():
    say("  %-24s cells %d | standard right %d | start right %d" % (m, p["cells"], p["std_right"], p["start_right"]))
say("Main grid, keep vs omit, per model:")
grid_pick = {}
for m, g in grid.items():
    best = "keep" if g["keep"]["D"] < g["omit"]["D"] else "omit"
    ps = "keep" if g["keep"]["std"] < g["omit"]["std"] else "omit"
    pd = "keep" if g["keep"]["start"] < g["omit"]["start"] else "omit"
    grid_pick[m] = dict(best=best, pick_std=ps, pick_start=pd, D_gap=abs(g["keep"]["D"] - g["omit"]["D"]),
                        start_gap=abs(g["keep"]["start"] - g["omit"]["start"]))
    say("  %-14s best %-4s | standard picks %-4s | start picks %-4s | FLORES gap %.2f, start-ppl gap %.2f" % (
        m, best, ps, pd, grid_pick[m]["D_gap"], grid_pick[m]["start_gap"]))
say("  standard right %d of %d, start right %d of %d" % (
    sum(v["pick_std"] == v["best"] for v in grid_pick.values()), len(grid_pick),
    sum(v["pick_start"] == v["best"] for v in grid_pick.values()), len(grid_pick)))
json.dump(dict(cells=res, summary=summ, main_grid=grid, per_model=per_model, main_grid_picks=grid_pick), open(os.path.join(HERE, "analysis_evaluation_protocol_ranking.json"), "w"),
          indent=1)
open(os.path.join(HERE, "analysis_evaluation_protocol_ranking.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")
