# Belebele: the effect of the start token ALONE, at equal damping.
# Earlier runs had Belebele only for English calibration without the start token at damping .01 and with the start
# token at damping .1, so their difference mixed the start-token effect with the damping effect. The Dec 2026 runs
# (folder 9_Toolkit_conflict_and_Belebele, E24-E27) add English calibration without the start token at damping .1. This script pairs
# each new run with the model's earlier file (same 300 questions, same 21 languages) and reports, with a paired
# cluster bootstrap over questions (a question is resampled jointly across languages):
#   start token alone        = EN with start token .1  - EN without start token .1
#   damping alone            = EN without start token .1 - EN without start token .01
#   old mixed contrast       = EN with start token .1  - EN without start token .01   (for reference)
# overall (mean over 21 languages), Bangla only, and non-Latin vs Latin script groups.
# Sanity checks: identical question keys; agreement of the base model's answers between the two files.
# Run: python -I analysis_belebele_start_token_alone.py
import json, glob, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze_stats import seed_for

B = 10000
MID01, MID1, BOS1 = "gptq|EN|0.01|mid|d0", "gptq|EN|0.1|mid|d0", "gptq|EN|0.1|bos|d0"
LATIN = {"en", "es", "fr", "de", "tr", "vi", "id", "sw", "yo"}
REF = {  # model -> earlier file holding base, rtn, EN-mid .01 and EN-bos .1 on Belebele
    "Mistral-7B": "1_Main_Result_GPTQ_vs_RTN_10_models/E02d_Big_model_Mistral-7B_English_calibration/results_Mistral-7B-A.json",
    "Llama-3.2-3B": "1_Main_Result_GPTQ_vs_RTN_10_models/E01d_Main_grid_Llama-3.2-3B/results_Llama-3.2-3B-A.json",
    "Qwen3-4B": "1_Main_Result_GPTQ_vs_RTN_10_models/E01e_Main_grid_Qwen3-4B/results_Qwen3-4B-A.json",
    "Llama-3.1-8B": "1_Main_Result_GPTQ_vs_RTN_10_models/E02a_Big_model_Llama-3.1-8B_English_calibration/results_Llama-3.1-8B-A.json",
}


def correct(R, v):
    lp, gold = R["bele"][v], R["bele_gold"]
    langs = [l for l in R["langs"] if len(lp.get(l, []))]
    return {l: (np.argmax(np.array(lp[l]), 1) == np.array(gold[l][:len(lp[l])])).astype(float) for l in langs}


def ci(d, idx):
    bs = d[idx].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    return dict(diff=float(d.mean()), lo=float(lo), hi=float(hi), p=float(p), sig=bool(lo > 0 or hi < 0))


def fmt(r):
    return "%+6.1f [%+5.1f, %+5.1f] p=%.4f%s" % (100 * r["diff"], 100 * r["lo"], 100 * r["hi"], r["p"],
                                                  " *" if r["sig"] else "")


if __name__ == "__main__":
    out = {}
    for f in sorted(glob.glob(os.path.join(HERE, "9_Toolkit_conflict_and_Belebele", "E*_Belebele_*", "results_*-bele.json"))):
        N = json.load(open(f))
        m = os.path.basename(f)[8:-len("-bele.json")]
        O = json.load(open(os.path.join(HERE, REF[m])))
        assert N["qkeys"] == O["qkeys"], m + ": question keys differ"
        cn, co = correct(N, "base"), correct(O, "base")
        langs = [l for l in O["langs"] if l in cn and l in co]
        agree = float(np.mean([np.mean(cn[l] == co[l]) for l in langs]))
        acc_n = float(np.mean([cn[l].mean() for l in langs]))
        acc_o = float(np.mean([co[l].mean() for l in langs]))
        V = {"EN no start .01": correct(O, MID01), "EN no start .1": correct(N, MID1),
             "EN start .1": correct(O, BOS1), "RTN": correct(O, "rtn"), "base": co}
        nq = len(V["base"][langs[0]])
        idx = np.random.default_rng(seed_for("bele_start_alone", m)).integers(0, nq, (B, nq))
        groups = {"all 21": langs, "Bangla": ["bn"], "non-Latin": [l for l in langs if l not in LATIN],
                  "Latin": [l for l in langs if l in LATIN]}
        res = dict(base_agreement=agree, base_acc_new_file=acc_n, base_acc_old_file=acc_o, acc={}, contrasts={})
        print("\n== %s | %d questions x %d languages | base answers agree %.1f%% (acc %.3f vs %.3f)"
              % (m, nq, len(langs), 100 * agree, acc_n, acc_o))
        for k, c in V.items():
            res["acc"][k] = {g: float(np.mean([c[l].mean() for l in L])) for g, L in groups.items()}
            print("  %-16s " % k + "  ".join("%s %.3f" % (g, a) for g, a in res["acc"][k].items()))
        for name, (x, y) in {"start token alone (start .1 - no start .1)": ("EN start .1", "EN no start .1"),
                             "damping alone (no start .1 - no start .01)": ("EN no start .1", "EN no start .01"),
                             "old mixed (start .1 - no start .01)": ("EN start .1", "EN no start .01")}.items():
            res["contrasts"][name] = {}
            print("  " + name)
            for g, L in groups.items():
                d = np.mean([V[x][l] - V[y][l] for l in L], 0)     # per-question difference, mean over languages
                r = ci(d, idx)
                res["contrasts"][name][g] = r
                print("     %-10s %s" % (g, fmt(r)))
        out[m] = res
    json.dump(out, open(os.path.join(HERE, "analysis_belebele_start_token_alone.json"), "w"), indent=1)
