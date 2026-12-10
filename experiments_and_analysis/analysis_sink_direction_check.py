# Rev7 (9 Dec 2026): E29 sink-direction check, base Llama-3.2-1B, textbook GPTQ, damping 0.01, our 160 x 512 windows.
# Question: why does the standard WikiText-2 protocol (39 of 40 windows start without the start token) favour
# calibrations that leave the start token out? Predictions were frozen before the run in
#   10_Sink_direction_check/FROZEN_PREDICTIONS_E29_9Dec2026.md
#   P1: error on s' (first tokens of standard windows 1..32, which sit at position 0 without the start token)
#       is larger under keep than under omit, in both settings (asym, no act-order; sym + act-order).
#   P2: error on s (the start token) is smaller under keep than under omit and than under delete.
#   P3: error on ordinary body tokens differs by less than 15% between keep and omit.
# Error of one linear for one probe set = mean over probe vectors v of ||(Wq - W) v|| / ||W v||.
# Summary = mean over the 112 decoder linears (16 layers x 7). CI: bootstrap over layers (B = 10000, seed 2027)
# of the ratio of mean errors, layers resampled with all 7 linears of a layer kept together.
# Run: python -I analysis_sink_direction_check.py
import glob, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LATIN = {"en", "es", "fr", "de", "tr", "vi", "id", "sw", "yo"}
F = sorted(glob.glob(os.path.join(HERE, "10_Sink_direction_check", "E29_*", "**", "results_*x11mech.json"), recursive=True))
assert F, "no E29 result file found"
R = json.load(open(F[0]))
assert R.get("partial") is False
out = []


def say(s=""):
    print(s); out.append(s)


PE = R["probe_err"]
keys = sorted(PE["A1|omit|asym"]["s"], key=lambda k: (int(k.split(".")[0]), k))
layers = sorted({int(k.split(".")[0]) for k in keys})


def mat(v, p):
    return np.array([[PE[v][p][k] for k in keys if int(k.split(".")[0]) == li] for li in layers])  # layers x 7


def ratio_ci(a, b, p, B=10000, seed=2027):
    A, Bm = mat(a, p), mat(b, p)
    r = float(A.mean() / Bm.mean())
    rng = np.random.default_rng(seed); v = np.empty(B)
    for i in range(B):
        idx = rng.integers(0, len(layers), len(layers))
        v[i] = A[idx].mean() / Bm[idx].mean()
    frac = float(np.mean(A > Bm))
    return r, float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)), frac


def D(v, langs):
    NB = R["nll_bits"]
    return float(np.mean([100 * (np.sum(NB[v][l]) / np.sum(NB["base"][l]) - 1) for l in langs]))


say("E29 sink-direction check, base Llama-3.2-1B, file " + os.path.relpath(F[0], HERE))
say("first tokens of standard windows 1..%d: %s" % (len(R["first_tokens"]), R["first_tokens"][:8]))
say("")
say("Mean relative error over %d linears (s = start token, s' = first tokens of standard windows, body)" % len(keys))
say("%-22s %8s %8s %8s | %8s %8s %8s %8s" % ("variant", "s", "s'", "body", "wt2 std", "wt2 S/w", "FLORES", "Bangla"))
L = R["langs"]
res = {}
for v in PE:
    ps = R["probe_summary"][v]
    row = dict(s=ps["s"], s_prime=ps["s_prime"], body=ps["body"])
    if v in R["nll_bits"]:
        row.update(wt2_std=R["wt2"][v]["std"], wt2_bos_each=R["wt2"][v]["bos_each"], D=D(v, L), bn=D(v, ["bn"]))
        say("%-22s %8.4f %8.4f %8.4f | %8.2f %8.2f %8.2f %8.2f" % (v, row["s"], row["s_prime"], row["body"],
            row["wt2_std"], row["wt2_bos_each"], row["D"], row["bn"]))
    else:
        say("%-22s %8.4f %8.4f %8.4f |" % (v, row["s"], row["s_prime"], row["body"]))
    res[v] = row
say("base: wt2 std %.2f, wt2 S/w %.2f" % (R["wt2"]["base"]["std"], R["wt2"]["base"]["bos_each"]))
say("")
say("Geometry of s' at the input of down_proj / q_proj (unquantized model), mean over layers:")
G = R["geometry"]
for suf in ("mlp.down_proj", "self_attn.q_proj"):
    g = [G[k] for k in G if k.endswith(suf)]
    say("  %-16s |s|/median body %.1f   |s'|/median body %.2f   cos(s', s) %.3f" % (
        suf, np.mean([x["s_norm_ratio"] for x in g]), np.mean([x["sprime_norm_ratio"] for x in g]),
        np.mean([x["cos_sprime_s"] for x in g])))
say("")

verdict = {}
say("Frozen predictions (ratio of mean errors, 95% CI over layers, share of linears where first > second):")
for tag, (o, k, d) in {"asym": ("A1|omit|asym", "A2|keep|asym", "A3|delete|asym"),
                       "sym-act": ("A4|omit|sym-act", "A5|keep|sym-act", "A6|delete|sym-act")}.items():
    if k not in PE:
        continue
    r1 = ratio_ci(k, o, "s_prime")
    r2a = ratio_ci(k, o, "s"); r2b = ratio_ci(k, d, "s")
    r3 = ratio_ci(k, o, "body")
    p1 = r1[1] > 1
    p2 = r2a[2] < 1 and r2b[2] < 1
    p3 = abs(r3[0] - 1) < 0.15
    verdict[tag] = dict(P1=dict(keep_over_omit_sprime=r1, holds=p1),
                        P2=dict(keep_over_omit_s=r2a, keep_over_delete_s=r2b, holds=p2),
                        P3=dict(keep_over_omit_body=r3, holds=p3))
    say("  [%s]" % tag)
    say("   P1 s'  keep/omit   %.3f [%.3f, %.3f], keep larger in %.0f%% of linears -> %s" % (
        *r1[:3], 100 * r1[3], "HOLDS" if p1 else "FAILS"))
    say("   P2 s   keep/omit   %.3f [%.3f, %.3f]; keep/delete %.3f [%.3f, %.3f] -> %s" % (
        *r2a[:3], *r2b[:3], "HOLDS" if p2 else "FAILS"))
    say("   P3 body keep/omit  %.3f [%.3f, %.3f] -> %s" % (*r3[:3], "HOLDS" if p3 else "FAILS"))
    rd = ratio_ci(d, o, "s_prime")
    say("   (no prediction) s' delete/omit %.3f [%.3f, %.3f]" % rd[:3])
    verdict[tag]["sprime_delete_over_omit"] = rd

# Exploratory (NOT among the frozen predictions; added after seeing the results): where is keep's extra s' error?
say("")
say("Exploratory: per-layer excess s' error (keep minus omit, summed over the 7 linears) and how close s' is to s")
cosq = [G["%d.self_attn.q_proj" % li]["cos_sprime_s"] for li in layers]
cosd = [G["%d.mlp.down_proj" % li]["cos_sprime_s"] for li in layers]
say("  cos(s', s) at q_proj input:    " + " ".join("%5.2f" % c for c in cosq))
say("  cos(s', s) at down_proj input: " + " ".join("%5.2f" % c for c in cosd))
explo = {}
for tag, (o, k) in {"asym": ("A1|omit|asym", "A2|keep|asym"), "sym-act": ("A4|omit|sym-act", "A5|keep|sym-act")}.items():
    ex = mat(k, "s_prime").sum(1) - mat(o, "s_prime").sum(1)
    differ = [i for i, li in enumerate(layers) if min(cosq[i], cosd[i]) < 0.9]
    share = float(ex[differ].sum() / ex.sum())
    explo[tag] = dict(excess_per_layer=ex.tolist(), layers_where_cos_below_0_9=[layers[i] for i in differ],
                      share_of_excess_there=share)
    say("  [%s] excess per layer: %s" % (tag, " ".join("%5.3f" % x for x in ex)))
    say("        layers with cos < 0.9 (%s) carry %.0f%% of the excess" % (
        ",".join(str(layers[i]) for i in differ), 100 * share))
    l0 = "0.mlp.down_proj"
    say("        layer-0 MLP output projection, s' error: keep %.3f | omit %.3f | delete %.3f | RTN %.3f" % (
        PE[k]["s_prime"][l0], PE[o]["s_prime"][l0],
        PE[{"asym": "A3|delete|asym", "sym-act": "A6|delete|sym-act"}[tag]]["s_prime"][l0],
        PE["rtn|sym" if tag == "sym-act" else "rtn|asym"]["s_prime"][l0]))
verdict["exploratory"] = explo

base = os.path.join(HERE, "analysis_sink_direction_check")
open(base + ".txt", "w", encoding="utf-8").write("\n".join(out) + "\n")
json.dump(dict(summary=res, verdict=verdict, geometry_file=os.path.relpath(F[0], HERE)), open(base + ".json", "w"),
          indent=1)
