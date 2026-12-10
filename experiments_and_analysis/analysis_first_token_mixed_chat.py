# Rev8 (9 Dec 2026): first-token identity (E30), mixed calibration (E31), chat templates (E32), position-0 cosine (E33).
# Scores the predictions frozen in 11_First_tokens_mixed_calibration_chat/FROZEN_PREDICTIONS_Rev8_9Dec2026.md with the definitions written there.
# Run: python -I analysis_first_token_mixed_chat.py  -> .txt / .json next to this script
import glob, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); G = os.path.join(HERE, "11_First_tokens_mixed_calibration_chat")
out, J = [], {}
def say(s=""):
    print(s); out.append(s)
def load(pat):
    fs = glob.glob(os.path.join(G, "**", pat), recursive=True)
    if len(fs) != 1:
        say("   (missing or ambiguous: %s -> %d files)" % (pat, len(fs))); return None
    return json.load(open(fs[0]))
FIELD = {"start": "nll_bits", "nostart": "nll_bits_nostart", "chat": "nll_bits_chat"}
def D(R, v, ev="start"):
    N = R[FIELD[ev]]
    if v not in N or N[v] is None:
        return float("nan")
    return float(np.mean([100 * (sum(N[v][l]) / sum(N["base"][l]) - 1) for l in N["base"]]))
def boot(R, a, b, ev="start", B=4000, seed=7):
    N = R[FIELD[ev]]; L = list(N["base"]); X = {v: {l: np.asarray(N[v][l], float) for l in L} for v in (a, b, "base")}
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
K = lambda f: "gptq|EN|0.01|%s|d0" % f
def star(ci): return "*" if ci[0] > 0 or ci[1] < 0 else " "
def wt(R, f):
    w = R["wikitext_ppl"].get(K(f)); return (float("nan"), float("nan")) if w is None else tuple(w)

COS = load("results_x12_first_token_cosine.json")
NAMES = {"alt": "newline", "altP": "'.'", "altW": "'The'", "altR": "random word"}
BASE = [("Llama-3.2-1B", "results_Llama-3.2-1B-x12.json"), ("Llama-3.2-3B", "results_Llama-3.2-3B-x12.json"),
        ("Gemma-2-2B", "results_Gemma-2-2B-x12.json")]

# ---------------------------------------------------------------- E30 + E33
say("== E30 first-token identity: mean FLORES damage D (%) with the start token at evaluation (deployment)")
say("   recovery = (D_omit - D_x) / (D_omit - D_keep); CI = 95% bootstrap of D_x - D_omit over languages and passages")
pairs, J["E30"] = [], {}
for m, pat in BASE:
    R = load(pat)
    if R is None:
        continue
    d_mid, d_bos = D(R, K("mid")), D(R, K("bos"))
    toks = R.get("x12_first_tokens", {})
    say("   %s: omit %.2f | keep %.2f | RTN %.2f | first tokens %s" % (m, d_mid, d_bos, D(R, "rtn"), toks))
    rows = {}
    for f in ("alt", "altP", "altW", "altR"):
        d = D(R, K(f)); ci = boot(R, K(f), K("mid")); rec = (d_mid - d) / (d_mid - d_bos)
        cos = float(np.mean(list(COS[m]["cos"][f].values()))) if COS and m in COS else float("nan")
        rows[f] = dict(D=d, ci=ci, recovery=rec, cos=cos, D_nostart=D(R, K(f), "nostart"), wt=wt(R, f))
        say("     %-12s D %6.2f  vs omit %+6.2f [%+6.2f, %+6.2f]%s  recovery %5.0f%%  mean cos to start token %.3f  | no-token D %.2f" % (
            NAMES[f], d, d - d_mid, ci[0], ci[1], star(ci), 100 * rec, cos, rows[f]["D_nostart"]))
        if not m.startswith("Gemma"):
            pairs.append((rec, cos))
    J["E30"][m] = dict(omit=d_mid, keep=d_bos, rtn=D(R, "rtn"), first_tokens=toks, rows=rows)
    if not m.startswith("Gemma"):
        p1 = all(d_bos <= r["D"] < d_mid for r in rows.values())
        say("     P1 (every ordinary first token between keep and omit): %s" % ("HOLDS" if p1 else "FAILS"))
if pairs and all(np.isfinite(c) for _, c in pairs):
    rho = sp([p[0] for p in pairs], [p[1] for p in pairs])
    say("   P2 Spearman(recovery, cosine) over %d token-model pairs (Llama models): %.2f -> %s" % (len(pairs), rho, "HOLDS" if rho > 0 else "FAILS"))
    J["E30"]["P2_rho"] = rho
if COS:
    say("   E33 per-layer view (mean cosine over the linears of each layer, first token vs start token):")
    for m in COS:
        for f in ("alt", "altP", "altW", "altR"):
            c = COS[m]["cos"][f]; nl = 1 + max(int(k.split(".")[0]) for k in c)
            per = [np.mean([v for k, v in c.items() if int(k.split(".")[0]) == li]) for li in range(nl)]
            say("     %-13s %-12s %s" % (m, NAMES[f], " ".join("%.2f" % x for x in per)))
    J["E33"] = {m: {f: float(np.mean(list(COS[m]["cos"][f].values()))) for f in COS[m]["cos"]} for m in COS}

# ---------------------------------------------------------------- E31
say(); say("== E31 mixed calibration: D with and without the start token at evaluation; WikiText-2 (standard, deployment-matched)")
J["E31"] = {}
for m, pat in BASE:
    R = load(pat)
    if R is None:
        continue
    d_mid, d_bos = D(R, K("mid")), D(R, K("bos"))
    rows = {}
    for f in ("mid", "mix0.1", "mix0.5", "bos"):
        rows[f] = dict(D=D(R, K(f)), D_nostart=D(R, K(f), "nostart"), wt=wt(R, f),
                       recovery=(d_mid - D(R, K(f))) / (d_mid - d_bos))
        say("   %-13s %-7s with token %6.2f (recovery %4.0f%%) | without %8.2f | WikiText-2 %8.2f / %6.2f" % (
            m, f, rows[f]["D"], 100 * rows[f]["recovery"], rows[f]["D_nostart"], *rows[f]["wt"]))
    for f in ("mix0.1", "mix0.5"):
        ci = boot(R, K(f), K("bos")); rows[f]["ci_vs_keep"] = ci
        say("     %s - keep, with token: %+.2f [%+.2f, %+.2f]%s" % (f, rows[f]["D"] - d_bos, ci[0], ci[1], star(ci)))
    if not m.startswith("Gemma"):
        p3 = all(rows[f]["recovery"] >= 0.8 for f in ("mix0.1", "mix0.5"))
        p4 = all(rows[f]["D_nostart"] < rows["bos"]["D_nostart"] / 10 for f in ("mix0.1", "mix0.5"))
        say("     P3 (both mixes recover >= 80%%): %s | P4 (both mixes < 1/10 of keep's no-token damage): %s" % (
            "HOLDS" if p3 else "FAILS", "HOLDS" if p4 else "FAILS"))
    if R.get("bele") and len(R["bele"]) > 1:
        gold = R["bele_gold"]
        acc = {v: float(np.mean([np.mean(np.asarray(R["bele"][v][l]).argmax(1) == np.asarray(gold[l][:len(R["bele"][v][l])]))
                                 for l in R["bele"][v]])) for v in R["bele"]}
        say("     Belebele mean accuracy (21 languages): " + ", ".join("%s %.3f" % (k.split("|")[3] if "|" in k else k, a) for k, a in acc.items()))
        rows["belebele"] = acc
    J["E31"][m] = rows

# ---------------------------------------------------------------- E32
say(); say("== E32 instruct models: D under three evaluations (start token only / no start token / chat template)")
J["E32"] = {}
for m, pat, fs in (("Llama-3.2-1B-Instruct", "results_Llama-3.2-1B-Instruct-x12.json", ("mid", "bos", "bos-1", "chat")),
                   ("Qwen2.5-1.5B-Instruct", "results_Qwen2.5-1.5B-Instruct-x12.json", ("mid", "bos", "chat"))):
    R = load(pat)
    if R is None:
        continue
    rows = {}
    say("   %s, chat prefix %d tokens" % (m, len(R.get("x12_chat_prefix") or [])))
    for f in fs:
        rows[f] = {ev: D(R, K(f), ev) for ev in FIELD}
        ch = R.get("chrf", {}).get(K(f))
        if ch:
            rows[f]["chrF"] = ch["per_dir"]
        say("     %-6s start %6.2f | no start %6.2f | chat %6.2f%s" % (f, rows[f]["start"], rows[f]["nostart"], rows[f]["chat"],
            "" if not ch else " | chrF " + " ".join("%s %.1f" % kv for kv in ch["per_dir"].items())))
    best = min(fs, key=lambda f: rows[f]["chat"])
    say("     best under chat-template evaluation: %s" % best)
    for f in fs:
        if f != "chat":
            ci = boot(R, K("chat"), K(f), "chat")
            say("     chat - %-5s (chat evaluation): %+.2f [%+.2f, %+.2f]%s" % (f, rows["chat"]["chat"] - rows[f]["chat"], ci[0], ci[1], star(ci)))
    if "bos-1" in fs:  # keep vs delete under each evaluation (added after the results, descriptive only)
        for ev in ("start", "nostart", "chat"):
            ci = boot(R, K("bos"), K("bos-1"), ev)
            say("     keep - delete (%-7s evaluation): %+.2f [%+.2f, %+.2f]%s" % (ev, rows["bos"][ev] - rows["bos-1"][ev], ci[0], ci[1], star(ci)))
    if m.startswith("Qwen"):
        say("     P5 (chat calibration best under chat evaluation): %s" % ("HOLDS" if best == "chat" else "FAILS"))
    J["E32"][m] = rows

open(os.path.join(HERE, "analysis_first_token_mixed_chat.txt"), "w", encoding="utf-8").write("\n".join(out) + "\n")
json.dump(J, open(os.path.join(HERE, "analysis_first_token_mixed_chat.json"), "w"), indent=1)
