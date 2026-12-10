"""Script gap in extra damage of omit-GPTQ over RTN (paper Section 5.3, "Non-Latin scripts lose more"; Table 5 models).

For each model of Table 5 and each FLORES language: extra = D(omit-GPTQ, English, d=0.01) - D(RTN), where
D = 100 (bits_q / bits_base - 1) summed over the language's passages. Average over models per language, then compare
the 12 non-Latin-script with the 9 Latin-script languages (units: the 21 per-language means) with a Mann-Whitney test.
Writes analysis_script_gap_test.txt / .json next to this file."""
import glob, json, os
import numpy as np
from scipy.stats import mannwhitneyu

HERE = os.path.dirname(os.path.abspath(__file__))
G1 = os.path.join(HERE, "1_Main_Result_GPTQ_vs_RTN_10_models")
LATIN = {"en", "es", "fr", "de", "tr", "vi", "id", "sw", "yo"}
OMIT, RTN = "gptq|EN|0.01|mid|d0", "rtn"
GROUPS = {
    "native (six models of Table 4)": ["Llama-3.2-1B-A", "Gemma-2-2B-A", "Llama-3.2-3B-A", "Mistral-7B-A",
                                       "Llama-3.1-8B-A", "Llama-3.1-8B-Instruct-full"],
    "Qwen (four models of Table 4)": ["Qwen3-0.6B-A", "Qwen3-1.7B-A", "Qwen3-4B-A", "Qwen2.5-7B-Instruct-full"],
}


def result_file(tag):
    fs = [f for f in glob.glob(os.path.join(G1, "*", "results_%s.json" % tag)) if "PARTIAL" not in f]
    assert len(fs) == 1, (tag, fs)
    return fs[0]


def D(A, k, l):
    return 100 * (np.sum(A[k][l]) / np.sum(A["base"][l]) - 1)


out, lines = {}, []
for name, tags in GROUPS.items():
    per_lang = None
    for tag in tags:
        R = json.load(open(result_file(tag)))
        A, L = R["nll_bits"], R["langs"]
        per_lang = per_lang or {l: [] for l in L}
        for l in L:
            per_lang[l].append(D(A, OMIT, l) - D(A, RTN, l))
    m = {l: float(np.mean(v)) for l, v in per_lang.items()}
    nl = np.array([v for l, v in m.items() if l not in LATIN]); la = np.array([v for l, v in m.items() if l in LATIN])
    p = {f"{alt}_{meth}": float(mannwhitneyu(nl, la, alternative=alt, method=meth).pvalue)
         for alt in ("two-sided", "greater") for meth in ("exact", "asymptotic")}
    out[name] = dict(models=tags, n_nonlatin=len(nl), n_latin=len(la), nonlatin_mean=float(nl.mean()),
                     latin_mean=float(la.mean()), gap=float(nl.mean() - la.mean()), p=p,
                     bonferroni_two_tests={k: min(1.0, 2 * v) for k, v in p.items()}, per_language=m)
    lines.append(f"{name}: non-Latin {nl.mean():+.2f} (n={len(nl)}) vs Latin {la.mean():+.2f} (n={len(la)}), "
                 f"gap {nl.mean() - la.mean():.2f}")
    lines.append("   Mann-Whitney p: " + ", ".join(f"{k} {v:.5f}" for k, v in p.items()))

txt = "\n".join(lines)
print(txt)
open(os.path.join(HERE, "analysis_script_gap_test.txt"), "w", encoding="utf-8").write(txt + "\n")
json.dump(out, open(os.path.join(HERE, "analysis_script_gap_test.json"), "w"), indent=1)
