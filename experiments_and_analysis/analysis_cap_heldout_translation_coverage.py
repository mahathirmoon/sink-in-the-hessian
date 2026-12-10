# Second reviewer-response batch (28-29 Nov 2026): every table used in the report, computed from the raw result files.
#   1. capped / scaled sink row across families (E19, E20)
#   2. frozen WikiText rule on held-out models (E18) and the three-way choice (full / cap / removed)
#   3. language confusion in Bangla->English translation (E19, full outputs saved)
#   4. diagnostics: n*kappa and language coverage (E21), with a tokenization control for the coverage result
# Run: python -I analysis_cap_heldout_translation_coverage.py   -> analysis_cap_heldout_translation_coverage.txt / .json
import glob, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); G7 = os.path.join(HERE, "7_Held-out_families_cap_and_diagnostics")
out, J = [], {}
def say(s=""):
    print(s); out.append(s)
def load(pat):
    fs = [f for f in glob.glob(os.path.join(G7, pat)) if "INVALID" not in f]
    assert len(fs) == 1, (pat, fs)
    return json.load(open(fs[0]))
def D(R, v, langs=None):
    N, L = R["nll_bits"], langs or R["langs"]
    return float(np.mean([100 * (sum(N[v][l]) / sum(N["base"][l]) - 1) for l in L]))
def boot(R, a, b, B=4000, seed=7):
    N, L = R["nll_bits"], R["langs"]; X = {v: {l: np.asarray(N[v][l], float) for l in L} for v in (a, b, "base")}
    rng = np.random.default_rng(seed); vals = []
    for _ in range(B):
        acc = 0.0
        for j in rng.choice(len(L), len(L)):
            l = L[j]; n = len(X["base"][l]); idx = rng.integers(0, n, n)
            acc += 100 * (X[a][l][idx].sum() - X[b][l][idx].sum()) / X["base"][l][idx].sum()
        vals.append(acc / len(L))
    lo, hi = np.percentile(vals, [2.5, 97.5]); return float(lo), float(hi)
def rank(a): return np.argsort(np.argsort(np.asarray(a, float)))
def sp(a, b): return float(np.corrcoef(rank(a), rank(b))[0, 1])
K = lambda m, f: "%s|EN|0.01|%s|d0" % (m, f)
SET = {"gptq": "asymmetric", "gptq_act": "asym + act-order", "gptq_sym": "symmetric", "gptq_sym_act": "sym + act-order"}

# ---------------------------------------------------------------- 1. cap across families
RUNS = [("Llama-3.2-1B-Instruct", "E19_*Instruct/results_*-x9a.json"), ("Llama-3.2-1B-Instruct", "E19_*Instruct/results_*-x9b.json"),
        ("Llama-3.2-1B", "E19_*_base/results_*-x9a.json"), ("Qwen3-1.7B", "E20_*/results_Qwen3-1.7B-x9c.json"),
        ("OLMo-2-1B", "E20_*/results_OLMo-2-1B-x9c.json")]
say("== 1. Sink-row weight and cap (mean D %, 21 FLORES languages; lower is better)")
say("   %-22s %-17s %7s %7s %7s %7s %7s %7s  %s" % ("model", "setting", "full", "removed", "x1/4", "x1/2", "cap", "RTN", "cap - removed [95% CI]"))
cells, Rs = [], {}
for m, pat in RUNS:
    R = load(pat); Rs.setdefault(m, []).append(R)
    for meth in SET:
        if K(meth, "bos") not in R["nll_bits"]:
            continue
        g = lambda f: D(R, K(meth, f)) if K(meth, f) in R["nll_bits"] else float("nan")
        rtn = D(R, "rtn_sym" if "sym" in meth and "rtn_sym" in R["nll_bits"] else "rtn")
        lo, hi = boot(R, K(meth, "bosC4"), K(meth, "bos-1"))
        c = dict(model=m, setting=SET[meth], full=g("bos"), removed=g("bos-1"), quarter=g("bosA0.25"), half=g("bosA0.5"), cap=g("bosC4"),
                 rtn=rtn, cap_minus_removed=g("bosC4") - g("bos-1"), ci=[lo, hi],
                 wt={f: R["wikitext_ppl"][K(meth, f)][1] for f in ("bos", "bos-1", "bosC4")})
        cells.append(c)
        say("   %-22s %-17s %7.2f %7.2f %7.2f %7.2f %7.2f %7.2f  %+6.2f [%+5.2f, %+5.2f]%s" % (
            m, SET[meth], c["full"], c["removed"], c["quarter"], c["half"], c["cap"], rtn, c["cap_minus_removed"], lo, hi, "*" if hi < 0 or lo > 0 else ""))
better = sum(c["cap"] < c["removed"] for c in cells); sig = sum(c["ci"][1] < 0 for c in cells)
say("   cap better than removal in %d / %d cells (significantly in %d); cap better than full row in %d / %d" % (
    better, len(cells), sig, sum(c["cap"] < c["full"] for c in cells), len(cells)))
J["cap"] = cells

say("\n== 2a. Three-way choice by English WikiText perplexity (with start token) among full / cap / removed")
hit = 0; loss = []
for c in cells:
    opts = {"full": c["full"], "cap": c["cap"], "removed": c["removed"]}
    pick = min(c["wt"], key=c["wt"].get); pick = {"bos": "full", "bosC4": "cap", "bos-1": "removed"}[pick]
    best = min(opts, key=opts.get); ok = opts[pick] - opts[best] < 1e-9; hit += ok; loss.append(opts[pick] - opts[best])
    say("   %-22s %-17s picks %-8s best %-8s %s (loss %.2f)" % (c["model"], c["setting"], pick, best, "OK" if ok else "MISS", opts[pick] - opts[best]))
say("   best option chosen in %d / %d cells; mean loss %.2f D" % (hit, len(cells), float(np.mean(loss))))
J["three_way"] = dict(hit=hit, n=len(cells), mean_loss=float(np.mean(loss)))

say("\n== 2b. Frozen keep/remove rule on held-out models (rule fixed before the runs)")
HO = [("OLMo-2-1B", "E18_*OLMo-2-1B/results_*.json"), ("SmolLM2-1.7B", "E18_*SmolLM2*/results_*.json"),
      ("Granite-3.3-2B", "E18_*Granite*/results_*-x9ga.json"), ("Granite-3.3-2B", "E18_*Granite*/results_*-x9gb.json")]
ho = []
for m, pat in HO:
    R = load(pat)
    for meth in SET:
        a, b = K(meth, "bos"), K(meth, "bos-1")
        if a not in R["nll_bits"]:
            continue
        dF = D(R, b) - D(R, a); lo, hi = boot(R, b, a); s = lo > 0 or hi < 0
        pick = "keep" if R["wikitext_ppl"][a][1] < R["wikitext_ppl"][b][1] else "remove"; truth = "keep" if dF > 0 else "remove"
        W = R["nll_bits_heldout_wiki"]; Dw = lambda v: float(np.mean([100 * (sum(W[v][l]) / sum(W["base"][l]) - 1) for l in W["base"]]))
        dW = Dw(b) - Dw(a)
        row = dict(model=m, setting=SET[meth], keep=D(R, a), remove=D(R, b), diff=dF, ci=[lo, hi], sig=s, rule=pick, truth=truth,
                   correct=pick == truth, heldout_wiki_agrees=(dW > 0) == (pick == "keep"), bangla_agrees=(D(R, b, ["bn"]) - D(R, a, ["bn"]) > 0) == (pick == "keep"))
        ho.append(row)
        say("   %-16s %-17s keep %6.2f remove %6.2f diff %+6.2f [%+5.2f, %+5.2f]%s | rule %-6s truth %-6s %s | held-out wiki %s | Bangla %s" % (
            m, SET[meth], row["keep"], row["remove"], dF, lo, hi, "*" if s else " ", pick, truth, "CORRECT" if row["correct"] else "WRONG",
            "agrees" if row["heldout_wiki_agrees"] else "disagrees", "agrees" if row["bangla_agrees"] else "disagrees"))
dec = [r for r in ho if r["sig"]]
say("   significant cells: %d / %d correct; all cells: %d / %d correct (non-significant cells are near-ties)" % (
    sum(r["correct"] for r in dec), len(dec), sum(r["correct"] for r in ho), len(ho)))
J["heldout"] = ho

# ---------------------------------------------------------------- 3. language confusion
say("\n== 3. Bangla->English translation: share of outputs written mainly in Bengali script (Llama-3.2-1B-Instruct, 30 passages)")
conf = {}
for R in Rs["Llama-3.2-1B-Instruct"]:
    for v, c in R["chrf"].items():
        n = len(c["hyp"]) // 3; sc = c["script"][2 * n:]
        conf[v] = dict(bengali_share=float(np.mean([s["bn"] > 0.5 for s in sc])), chrf_bn_en=c["per_dir"]["bn-en"],
                       chrf_en_bn=c["per_dir"]["en-bn"], chrf_en_hi=c["per_dir"]["en-hi"])
for v, c in conf.items():
    say("   %-30s Bengali-script outputs %4.0f%% | chrF bn->en %5.1f en->bn %5.1f en->hi %5.1f" % (v, 100 * c["bengali_share"], c["chrf_bn_en"], c["chrf_en_bn"], c["chrf_en_hi"]))
J["language_confusion"] = conf

# ---------------------------------------------------------------- 4. diagnostics
DG = load("E21_*/results_x9diag.json")
say("\n== 4a. Sink strength at layer 1 down_proj (no quantization)")
for m, M in DG["models"].items():
    k = [kk for kk in M["sink"] if kk.startswith("1|down")][0]; v = M["sink"][k]
    say("   %-24s n*kappa %10.3g | sink share of trace %.4f | start rows max |diff| %.1e | alpha* %.1e" % (
        m, v["n_kappa"], v["sink_trace_share"], v["start_rows_max_abs_diff"], v["alpha_star_median"]))
say("\n== 4b. Language coverage (English calibration, layer-1 attention input) vs per-language damage of standard GPTQ;")
say("       partial Spearman controls for tokens per byte (a tokenization confound)")
SRC = {"Llama-3.2-1B": "1_*/E01a_*/results_Llama-3.2-1B-A.json", "Qwen3-1.7B": "1_*/E01b_*/results_Qwen3-1.7B-A.json",
       "Llama-3.2-1B-Instruct": "6_*/E14_*Llama*/results_*-x8a.json", "Qwen2.5-1.5B-Instruct": "6_*/E14_*Qwen*/results_*-x8a.json"}
def partial(x, y, z):
    rx, ry, rz = rank(x).astype(float), rank(y).astype(float), rank(z).astype(float)
    res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)
    return float(np.corrcoef(res(rx), res(ry))[0, 1])
covs = {}
for m, pat in SRC.items():
    R = json.load(open(glob.glob(os.path.join(HERE, pat))[0])); N, L = R["nll_bits"], R["langs"]
    cov = DG["models"][m]["coverage"]; li = DG["models"][m]["layers"][0]; langs = [l for l in L if l in cov]
    dmg = [100 * (sum(N[K("gptq", "mid")][l]) / sum(N["base"][l]) - 1) for l in langs]
    r = [cov[l]["%d|standard|body" % li]["mean_ratio"] for l in langs]
    tpb = [sum(R["passage_tokens"][l]) / sum(R["bytes"][l]) if "passage_tokens" in R else float(np.mean(R["tokens_per_passage"][l])) for l in langs]
    rho, rho_t, rho_p = sp(r, dmg), sp(tpb, dmg), partial(r, dmg, tpb)
    bn_rank = sorted(langs, key=lambda l: -cov[l]["%d|standard|body" % li]["mean_ratio"]).index("bn") + 1
    covs[m] = dict(rho=rho, rho_tokens_per_byte=rho_t, partial_rho=rho_p, bangla_rank=bn_rank)
    say("   %-24s rho(coverage, damage) %+.2f | rho(tokens/byte, damage) %+.2f | partial rho given tokens/byte %+.2f | Bangla rank %d/21" % (
        m, rho, rho_t, rho_p, bn_rank))
J["coverage"] = covs
json.dump(J, open(os.path.join(HERE, "analysis_cap_heldout_translation_coverage.json"), "w"), indent=1)
open(os.path.join(HERE, "analysis_cap_heldout_translation_coverage.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")
