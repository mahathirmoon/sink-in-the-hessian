# Rev6 (8 Dec 2026): why GPTQModel (issue #6498 / PR #6500) finds "exclude the BOS sink" better on base Llama-3.2-1B
# while our data find "keep" better. Two kernels, both base Llama-3.2-1B:
#  (1) ACCOUNT/gptq-rev6-gptqmodel-conflict (GPTQModel 7.15.0 @ 8d0e75b). Factors: calibration rows (theirs: first
#      128 wikitext-2 train rows > 400 chars / ours: 160 x 512 Wikipedia windows with the start token), batch size
#      (8 / 1), recipe (theirs: sym, desc_act, damp 0.05 / ours = E15: asym, no act-order, damp 0.01), keep vs
#      exclude_attention_sinks.
#  (2) ACCOUNT/gptq-rev6-textbook-conflict (our own textbook GPTQ, no toolkit). Their rows with the start row kept,
#      deleted, or no start token at all (sym + act-order, damp .01); plus three anchors on our windows that must
#      reproduce the paper's numbers (asym 10.78, sym+act 13.69, sym+act row deleted 61.96).
# Two evaluations of each quantized model:
#   wt2 "std"     : GPTQ-paper style. The test set is one token stream cut into 40 windows of 2048 tokens; only the first
#                   window starts with the start token (39 of 40 do not). Off-deployment for Llama.
#   wt2 "bos_each": every window = [start token] + 2047 tokens, as the Llama tokenizer produces by default.
#   FLORES        : 21 languages, start token prepended (as in the paper). D = 100 (bits_q / bits_base - 1).
# CI: two-level paired bootstrap (languages, then passages), B = 2000, seed 2027.
# Run: python -I analysis_gptqmodel_conflict.py
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LATIN = {"en", "es", "fr", "de", "tr", "vi", "id", "sw", "yo"}
out = []


def say(s=""):
    print(s); out.append(s)


def analyse(F, pairs, title, short):
    R = json.load(open(F)); L = R["langs"]; NB = R["nll_bits"]

    def D(v, langs=None, idxs=None):
        langs = langs or L; vals = []
        for k, l in enumerate(langs):
            a, b = np.asarray(NB[v][l]), np.asarray(NB["base"][l])
            if idxs is not None:
                a, b = a[idxs[k]], b[idxs[k]]
            vals.append(100 * (a.sum() / b.sum() - 1))
        return float(np.mean(vals))

    def boot(a, b, B=2000, seed=2027):
        rng = np.random.default_rng(seed); v = np.empty(B)
        for i in range(B):
            langs = list(rng.choice(L, len(L)))
            idxs = [rng.integers(0, len(NB["base"][l]), len(NB["base"][l])) for l in langs]
            v[i] = D(a, langs, idxs) - D(b, langs, idxs)
        return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))

    say("=" * 30 + " " + title)
    say("base: wt2 std %.2f | wt2 start token per window %.2f | their rows: mean %.0f tokens" % (
        R["wt2"]["base"]["std"], R["wt2"]["base"]["bos_each"], R["their_rows_mean_tokens"]))
    say("%-52s %9s %9s %7s %7s %8s %7s" % ("variant", "wt2 std", "wt2 S/win", "FLORES", "Bangla", "nonLat", "Latin"))
    res = {}
    for v in NB:
        if v == "base":
            continue
        Dl = {l: D(v, [l]) for l in L}
        res[v] = dict(wt2_std=R["wt2"][v]["std"], wt2_bos_each=R["wt2"][v]["bos_each"], D=D(v), bn=Dl["bn"],
                      nonlatin=float(np.mean([Dl[l] for l in L if l not in LATIN])),
                      latin=float(np.mean([Dl[l] for l in L if l in LATIN])))
        r = res[v]
        say("%-52s %9.2f %9.2f %7.2f %7.2f %8.2f %7.2f" % (v, r["wt2_std"], r["wt2_bos_each"], r["D"], r["bn"],
                                                             r["nonlatin"], r["latin"]))
    say("")
    say("first minus second (FLORES mean D; 95% CI):")
    cmp = []
    for a, b in pairs:
        lo, hi = boot(a, b); d = res[a]["D"] - res[b]["D"]
        cmp.append(dict(first=a, second=b, diff=d, lo=lo, hi=hi, wt2_std_second=res[b]["wt2_std"],
                        wt2_std_first=res[a]["wt2_std"], wt2_bos_second=res[b]["wt2_bos_each"],
                        wt2_bos_first=res[a]["wt2_bos_each"], bn_diff=res[a]["bn"] - res[b]["bn"],
                        nonlatin_diff=res[a]["nonlatin"] - res[b]["nonlatin"],
                        latin_diff=res[a]["latin"] - res[b]["latin"]))
        c = cmp[-1]
        say("  %-26s %+7.2f [%+6.2f, %+6.2f]%s | Bangla %+7.2f | non-Latin %+6.2f | Latin %+6.2f | "
            "wt2 std prefers %s, wt2 S/window prefers %s" % (
                short(a, b), d, lo, hi, "*" if lo > 0 or hi < 0 else " ", c["bn_diff"], c["nonlatin_diff"],
                c["latin_diff"], "first" if c["wt2_std_first"] < c["wt2_std_second"] else "second",
                "first" if c["wt2_bos_first"] < c["wt2_bos_second"] else "second"))
    say("")
    return R, NB, res, cmp


# (1) GPTQModel
F1 = os.path.join(HERE, "9_Toolkit_conflict_and_Belebele", "E23_GPTQModel_conflict_Llama-3.2-1B", "results_Llama-3.2-1B-x10gm.json")
P1 = [("GM2|their-recipe|their-rows|bs8|exclude", "GM1|their-recipe|their-rows|bs8|keep"),
      ("GM4|their-recipe|their-rows|bs1|exclude", "GM3|their-recipe|their-rows|bs1|keep"),
      ("GM6|their-recipe|our-windows|exclude", "GM5|their-recipe|our-windows|keep"),
      ("GM8|e15-config|our-windows|exclude", "GM7|e15-config|our-windows|keep")]
R1, NB1, res1, cmp1 = analyse(F1, P1, "GPTQModel %s (exclude minus keep)" % json.load(open(F1))["gptqmodel_version"],
                              lambda a, b: "|".join(a.split("|")[1:3] + ([a.split("|")[3]] if "bs" in a else [])))
say("batch size 8 vs 1 identical: %s" % all(
    NB1["GM1|their-recipe|their-rows|bs8|keep"][l] == NB1["GM3|their-recipe|their-rows|bs1|keep"][l] for l in R1["langs"]))
say("")

# (2) textbook GPTQ
F2 = os.path.join(HERE, "9_Toolkit_conflict_and_Belebele", "E24_Textbook_GPTQ_conflict_Llama-3.2-1B", "results_Llama-3.2-1B-x10tb.json")
P2 = [("T2|their-rows|bos-row-deleted|sym-act|d0.01", "T1|their-rows|bos-kept|sym-act|d0.01"),
      ("T3|their-rows|no-bos|sym-act|d0.01", "T1|their-rows|bos-kept|sym-act|d0.01"),
      ("T6|anchor|our-windows|start-row-deleted|sym-act|d0.01", "T5|anchor|our-windows|start|sym-act|d0.01")]
R2, NB2, res2, cmp2 = analyse(F2, P2, "textbook GPTQ (no toolkit)",
                              lambda a, b: a.split("|")[0] + " - " + b.split("|")[0])
ANCH = {"T4|anchor|our-windows|start|asym|d0.01": 10.78, "T5|anchor|our-windows|start|sym-act|d0.01": 13.69,
        "T6|anchor|our-windows|start-row-deleted|sym-act|d0.01": 61.96}
say("anchors (FLORES mean D: this run vs paper):")
for v, p in ANCH.items():
    say("  %-52s %6.2f vs %6.2f" % (v, res2[v]["D"], p))
say("premise check (layer 0, position 0 max |diff| across rows): " + ", ".join(
    "%s %.3g" % (v.split("|")[0], R2["quant"][v]["premise_layer0_pos0_maxdiff"]) for v in R2["quant"]))
say("transformers %s, torch %s" % (R2["transformers"], R2["torch"]))

json.dump(dict(gptqmodel=dict(variants=res1, exclude_minus_keep=cmp1),
               textbook=dict(variants=res2, contrasts=cmp2, anchors={v: [res2[v]["D"], p] for v, p in ANCH.items()})),
          open(os.path.join(HERE, "analysis_gptqmodel_conflict.json"), "w"), indent=1)
open(os.path.join(HERE, "analysis_gptqmodel_conflict.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")
