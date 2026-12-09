# Extra analyses on existing results (no new runs). Run: python -I analyze_extra.py  -> extra_analysis.json
#  (A) no-start-token deployment: FLORES D when evaluated WITHOUT the start token, and WikiText-2 ppl (no-start / start)
#  (B) attention-sink spike size (X5) vs the size of the effects across the 8 base models
#  (C) per-language view: which languages are hurt most by EN-mid GPTQ (vs RTN) and helped most by BAL-bos, across models;
#      relation to script (Latin vs non-Latin) and to base BPB (resource proxy)
#  (D) damping 0.01 vs 0.1
#  (E) English-only vs non-English: does EN-mid help English while hurting the rest?
import json, glob, os
import numpy as np
from scipy.stats import spearmanr, mannwhitneyu

HERE = os.path.dirname(os.path.abspath(__file__))
K = lambda c, dmp, f, dr=0: "gptq|%s|%g|%s|d%d" % (c, dmp, f, dr)
LATIN = {"en", "es", "fr", "de", "tr", "vi", "id", "sw", "yo"}


def load():
    runs = {}
    for f in sorted(glob.glob(os.path.join(HERE, "*", "*", "results_*.json"))):
        if "PARTIAL" in f or "FAILED" in f or "_code_backup" in f or os.path.basename(os.path.dirname(f)).startswith("x") \
                or os.path.basename(os.path.dirname(os.path.dirname(f))).startswith(("6_", "7_", "8_", "9_", "10_", "11_")):   # groups added after this script (20 Nov)
            continue
        R = json.load(open(f))
        name = os.path.basename(f)[8:-5].rsplit("-", 1)[0]
        d = runs.setdefault(name, {"nll": {}, "ns": {}, "wt": {}, "langs": R["langs"]})
        d["bytes"] = {l: np.array(v, float) for l, v in R["bytes"].items()}
        for v, per in R["nll_bits"].items():
            d["nll"][v] = {l: np.array(x) for l, x in per.items()}
        for v, per in (R.get("nll_bits_nostart") or {}).items():
            d["ns"][v] = {l: np.array(x) for l, x in per.items()}
        for v, p in (R.get("wikitext_ppl") or {}).items():
            d["wt"][v] = p
    return runs


def D(tab, v, l):
    return 100 * (tab[v][l].sum() / tab["base"][l].sum() - 1)


def mD(tab, v, langs):
    return float(np.mean([D(tab, v, l) for l in langs]))


if __name__ == "__main__":
    runs = load()
    out = {"A_nostart": {}, "B_spike": {}, "C_lang": {}, "D_damp": {}, "E_english": {}}
    VA = [("RTN", "rtn"), ("EN-mid .01", K("EN", .01, "mid")), ("EN-bos .01", K("EN", .01, "bos")),
          ("BAL-mid .1", K("BAL21", .1, "mid")), ("BAL-bos .1", K("BAL21", .1, "bos")), ("released", "released")]

    print("== (A) no-start-token deployment: mean FLORES D with start token -> without start token | WikiText-2 ppl no-start (start)")
    for m, d in runs.items():
        o = out["A_nostart"][m] = {}
        line = []
        for lab, v in VA:
            if v in d["nll"] and v in d["ns"]:
                s, n = mD(d["nll"], v, d["langs"]), mD(d["ns"], v, d["langs"])
                wt = d["wt"].get(v)
                o[lab] = dict(D_start=s, D_nostart=n, wt_nostart=wt[0] if wt else None, wt_start=wt[1] if wt else None)
                line.append("%s %.1f->%.1f wt %s" % (lab, s, n, "%.1f(%.1f)" % (wt[0], wt[1]) if wt else "-"))
        bw = d["wt"].get("base")
        print("  %-22s base wt %s\n     %s" % (m, "%.2f(%.2f)" % tuple(bw) if bw else "-", "\n     ".join(line)))

    print("\n== (B) sink spike (X5, |x0|/median at down_proj input) vs effect size across the 8 base models")
    x5 = json.load(open(os.path.join(HERE, "5_Not_in_Paper_Failed_Ideas/E07_NotInPaper_downproj_kbar_and_sink_spike", "x5_analysis.json")))["spike_layer"]
    S = json.load(open(os.path.join(HERE, "stats_final.json")))["two_level"]
    ms = [m for m in x5 if m in S]
    sp = np.log([x5[m][1] for m in ms])
    for name in ["EN-mid .01 - RTN", "EN-mid - EN-bos (.01)", "BAL-mid - BAL-bos (.1)", "EN-mid - BAL-mid (.01)", "BAL-bos .1 - RTN"]:
        y = [S[m][name][0] for m in ms]
        r = spearmanr(sp, y)[0]
        out["B_spike"][name] = dict(rho=r, n=len(ms), per_model={m: [x5[m][1], S[m][name][0]] for m in ms})
        print("  Spearman(log spike, %-24s) = %+.2f  (n=%d)" % (name, r, len(ms)))

    print("\n== (C) per-language: mean over models of D(EN-mid .01) - D(RTN) and D(BAL-bos .1) - D(RTN)")
    langs = runs[next(iter(runs))]["langs"]
    harm, gain, base_bpb = {l: [] for l in langs}, {l: [] for l in langs}, {l: [] for l in langs}
    for m, d in runs.items():
        if "rtn" not in d["nll"]:
            continue
        for l in langs:
            harm[l].append(D(d["nll"], K("EN", .01, "mid"), l) - D(d["nll"], "rtn", l))
            gain[l].append(D(d["nll"], K("BAL21", .1, "bos"), l) - D(d["nll"], "rtn", l))
            base_bpb[l].append(d["nll"]["base"][l].sum() / d["bytes"][l].sum())
    rows = sorted(langs, key=lambda l: -np.mean(harm[l]))
    for l in rows:
        out["C_lang"][l] = dict(harm_ENmid=float(np.mean(harm[l])), models_harmed=int(np.sum(np.array(harm[l]) > 0)),
                                n_models=len(harm[l]), BALbos_vs_rtn=float(np.mean(gain[l])), base_bpb=float(np.mean(base_bpb[l])),
                                latin=l in LATIN)
        print("  %-3s %s EN-mid-RTN %+6.2f (harmed in %2d/%d models) | BAL-bos-RTN %+6.2f | base BPB %.3f" % (
            l, "L" if l in LATIN else "N", np.mean(harm[l]), np.sum(np.array(harm[l]) > 0), len(harm[l]), np.mean(gain[l]), np.mean(base_bpb[l])))
    h = np.array([np.mean(harm[l]) for l in langs]); bb = np.array([np.mean(base_bpb[l]) for l in langs])
    lat = np.array([l in LATIN for l in langs])
    r_bpb = spearmanr(bb, h)[0]; p_lat = mannwhitneyu(h[~lat], h[lat], alternative="greater").pvalue
    out["C_summary"] = dict(rho_basebpb_harm=r_bpb, latin_mean=float(h[lat].mean()), nonlatin_mean=float(h[~lat].mean()), p_nonlatin_greater=p_lat)
    print("  Spearman(base BPB, EN-mid harm) over languages = %+.2f | Latin mean %+.2f vs non-Latin %+.2f (Mann-Whitney p=%.3f)" % (
        r_bpb, h[lat].mean(), h[~lat].mean(), p_lat))

    print("\n== (D) damping: mean D at .01 vs .1")
    for m, d in runs.items():
        o = out["D_damp"][m] = {}
        for c in ["EN", "BAL21"]:
            for f in ["mid", "bos"]:
                a, b = K(c, .01, f), K(c, .1, f)
                if a in d["nll"] and b in d["nll"]:
                    o["%s-%s" % (c, f)] = [mD(d["nll"], a, d["langs"]), mD(d["nll"], b, d["langs"])]
        print("  %-22s %s" % (m, "  ".join("%s %.2f/%.2f" % (k, *v) for k, v in o.items())))

    print("\n== (E) English vs non-English: D(en) and mean D(other 20) for RTN / EN-mid .01 / BAL-bos .1")
    for m, d in runs.items():
        if "rtn" not in d["nll"]:
            continue
        o = out["E_english"][m] = {}
        oth = [l for l in d["langs"] if l != "en"]
        for lab, v in VA[:5]:
            if v in d["nll"]:
                o[lab] = [D(d["nll"], v, "en"), mD(d["nll"], v, oth)]
        print("  %-22s %s" % (m, "  ".join("%s en %.2f oth %.2f" % (k, *v) for k, v in o.items())))
    json.dump(out, open(os.path.join(HERE, "extra_analysis.json"), "w"), indent=1, default=float)
