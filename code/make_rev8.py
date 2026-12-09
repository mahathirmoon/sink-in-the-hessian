"""Rev8 (9 Dec 2026).
Answers the third external review. Predictions are frozen in
3_Experiments_and_Analysis/11_Rev8_Dec/FROZEN_PREDICTIONS_Rev8_9Dec2026.md (written before this push).

Engine final_x12 = final_x9 plus
  first-token variants  alt (newline, as before), altP ("."), altW ("The"), altR (one random lower-case word token,
                        drawn with a fixed seed from all tokens that decode to " [a-z]{4,10}")
  mixed calibration     mix<p>: the first round(p*n) windows begin with the start token, the rest do not
  chat calibration      chat: every window begins with the model's chat-template prefix for a user turn
  chat evaluation       FLORES passages placed in a user turn of the chat template; bits of the passage tokens only
                        (sum over the full sequence minus the sum over the prefix alone; exact under causal attention)
Everything else as E18/E19: English calibration 160 x 512, damping 0.01, 4-bit, group 128, asymmetric, no act-order.
In-script smoke pass first. Never ACCOUNT.

  E30+E31 base models  : mid, bos, alt, altP, altW, altR, mix0.1, mix0.5
  E32 instruct models  : mid, bos, bos-1, chat (+ chat evaluation; Llama also translation)
  E33 diagnostic       : cosine between the position-0 activation of each first token and of the start token,
                         at the input of every decoder linear (unquantized models), separate small script
"""
import ast, json, os

HERE = os.path.dirname(os.path.abspath(__file__))
SP = "<LOCAL>"
x9 = open(os.path.join(HERE, "final_x9.py"), encoding="utf-8").read()


def patch(src, a, b, n=1):
    assert src.count(a) == n, (src.count(a), a[:80])
    return src.replace(a, b)


x12 = x9
x12 = patch(x12, '    FMTS = ("mid", "bos", "mid-1", "bos-1", "midB", "bosM", "alt")\n', r'''    import re as _re

    def _one(s_):
        ids_ = tok(s_, add_special_tokens=False)["input_ids"]
        assert len(ids_) == 1, (s_, ids_)
        return int(ids_[0])
    X12_PFX = {"alt": int(alt_id), "altP": _one("."), "altW": _one("The")}
    _special = set(tok.all_special_ids)
    _cands = [i for i in range(len(tok)) if i not in _special and _re.fullmatch(r" [a-z]{4,10}", tok.decode([i]) or "")]
    X12_PFX["altR"] = int(_cands[np.random.RandomState(12).randint(len(_cands))])
    assert len(set(X12_PFX.values())) == 4 and start_id not in X12_PFX.values()
    log(tag, "X12 first-token variants", {k_: (v_, repr(tok.decode([v_]))) for k_, v_ in X12_PFX.items()},
        "| random-word candidates", len(_cands))
    chat_pfx = None
    if mc.get("chat"):
        _t = tok.apply_chat_template([{"role": "user", "content": "QQQZZZ"}], tokenize=False, add_generation_prompt=False)
        chat_pfx = tok(_t.split("QQQZZZ")[0], add_special_tokens=False)["input_ids"]
        assert 1 < len(chat_pfx) < 100, len(chat_pfx)
        log(tag, "X12 chat prefix", len(chat_pfx), "tokens", repr(_t.split("QQQZZZ")[0]))
    FMTS = ("mid", "bos", "mid-1", "bos-1", "midB", "bosM", "alt", "altP", "altW", "altR", "chat")
''')
x12 = patch(x12, '        assert fmt in FMTS or x6_alpha(fmt) is not None or x9_bosw(fmt) is not None, fmt\n',
            '        assert fmt in FMTS or x6_alpha(fmt) is not None or x9_bosw(fmt) is not None or fmt.startswith("mix"), fmt\n'
            '        assert fmt != "chat" or chat_pfx is not None, "chat calibration needs mc[\'chat\']"\n')
x12 = patch(x12, '''            elif fmt == "alt":
                ws = [[alt_id] + w[:-1] for w in mid_ws]
''', '''            elif fmt in X12_PFX:                     # X12: a fixed ordinary first token (alt = newline, as before)
                ws = [[X12_PFX[fmt]] + w[:-1] for w in mid_ws]
            elif fmt.startswith("mix"):              # X12: the first round(p*n) windows with the start token
                k12 = int(round(float(fmt[3:]) * n))
                assert 0 < k12 < n, (fmt, n)
                ws = bos_ws[:k12] + mid_ws[k12:]
            elif fmt == "chat":                      # X12: chat-template prefix of a user turn, then text
                ws = [chat_pfx + w[:T - len(chat_pfx)] for w in mid_ws]
                assert all(len(w_) == T for w_ in ws)
''')
# chat evaluation inside the pipeline (base and every variant)
x12 = patch(x12, '''        nll_nb = {"base": {l: b_nb[l].tolist() for l in e_nb}}
''', '''        nll_nb = {"base": {l: b_nb[l].tolist() for l in e_nb}}
        nll_ch = {}

        def chat_eval():
            if chat_pfx is None:
                return None
            e_ch = {l: [chat_pfx + x[1:] for x in (enc[l] if full else enc[l][:2])] for l in langs}
            rc = eval_nll(model, e_ch, start_id, dev, cfg, amp=amp)
            p0 = float(eval_nll(model, {"p": [chat_pfx]}, start_id, dev, cfg, amp=amp)["p"][0])
            out_ = {l: (rc[l] - p0).tolist() for l in e_ch}
            assert all(np.isfinite(out_[l]).all() for l in out_)
            return out_
        nll_ch["base"] = chat_eval()
''')
x12 = patch(x12, '''            nll_nb[key] = {l: rn[l].tolist() for l in e_nb}
''', '''            nll_nb[key] = {l: rn[l].tolist() for l in e_nb}
            nll_ch[key] = chat_eval()
            if nll_ch[key] is not None:
                Dc = np.mean([100 * (np.sum(nll_ch[key][l]) - np.sum(nll_ch["base"][l])) / np.sum(nll_ch["base"][l]) for l in langs])
                log(tag, phase, key, "X12 chat-template FLORES mean D %.2f" % Dc)
''')
x12 = patch(x12, 'chrf=chrf, nll_bits_heldout_wiki=x9_nll_wk)',
            'chrf=chrf, nll_bits_heldout_wiki=x9_nll_wk,\n'
            '                           nll_bits_chat=nll_ch, x12_first_tokens=X12_PFX, x12_chat_prefix=chat_pfx)')
x12 = patch(x12, """            with torch.autocast("cuda", dtype=torch.float16, enabled=bool(amp)):
                model.model(input_ids=inp, attention_mask=att, use_cache=False)
            return float(m.sum())""", """            with torch.autocast("cuda", dtype=torch.float16, enabled=bool(amp) and not mc.get("sink_fp32")):
                model.model(input_ids=inp, attention_mask=att, use_cache=False)
            return float(m.sum())""")   # Rev8 v2: Qwen2.5-Instruct eager attention gave non-finite weights under fp16
x12 = "# X12 (Rev8, 9 Dec 2026): first-token variants, mixed calibration, chat-template calibration and evaluation.\n" + x12
ast.parse(x12)
open(os.path.join(HERE, "final_x12.py"), "w", encoding="utf-8").write(x12)

# ------------------------------------------------------------------ diagnostic (E33)
DIAG = r'''# E33 (Rev8): position-0 activation of each first token vs the start token, unquantized models.
import os, sys, json, re, time, subprocess
import numpy as np, torch, torch.nn as nn
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers"], check=False)
from transformers import AutoTokenizer, AutoModelForCausalLM
from datasets import load_dataset
MODELS = MODELS_HERE
dev = "cuda"
text = "\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
out = {}
for name, tag in MODELS:
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32).to(dev).eval()
    start = tok.bos_token_id
    one = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    special = set(tok.all_special_ids)
    cands = [i for i in range(len(tok)) if i not in special and re.fullmatch(r" [a-z]{4,10}", tok.decode([i]) or "")]
    firsts = {"bos": start, "alt": one("\n")[-1], "altP": one(".")[0], "altW": one("The")[0],
              "altR": cands[np.random.RandomState(12).randint(len(cands))]}
    ids = one(text)
    body = [ids[2000 + 64 * k: 2000 + 64 * k + 63] for k in range(16)]          # 16 windows of 63 text tokens
    acts = {}
    for f, fid in firsts.items():
        store, hooks = {}, []
        for li, layer in enumerate(model.model.layers):
            for n, m in layer.named_modules():
                if isinstance(m, nn.Linear):
                    def hk(mod, inp, o, key="%d.%s" % (li, n)):
                        store.setdefault(key, []).append(inp[0][:, 0].float().cpu())
                    hooks.append(m.register_forward_hook(hk))
        x = torch.tensor([[fid] + b for b in body], device=dev)
        with torch.no_grad():
            model(input_ids=x, use_cache=False)
        for h in hooks:
            h.remove()
        acts[f] = {k: torch.cat(v).mean(0) for k, v in store.items()}
        # attention mass on position 0 (layers 2.., mean over heads and later query positions)
    res = {"first_tokens": {f: [int(v), tok.decode([v])] for f, v in firsts.items()}, "cos": {}, "norm_ratio": {}}
    for f in firsts:
        if f == "bos":
            continue
        res["cos"][f] = {k: float(nn.functional.cosine_similarity(acts[f][k], acts["bos"][k], dim=0)) for k in acts["bos"]}
        res["norm_ratio"][f] = {k: float(acts[f][k].norm() / acts["bos"][k].norm().clamp_min(1e-12)) for k in acts["bos"]}
        c = np.array(list(res["cos"][f].values()))
        print(tag, f, repr(tok.decode([firsts[f]])), "mean cos %.3f median %.3f" % (c.mean(), np.median(c)), flush=True)
    out[tag] = res
    del model
    torch.cuda.empty_cache()
    print(tag, "done", round(time.time() - t0), "s", flush=True)
json.dump(out, open("results_x12_first_token_cosine.json", "w"))
print("ALL DONE")
'''

L1 = dict(name="unsloth/Llama-3.2-1B", half=False, bs=8, gptq_chunk=12)
L3 = dict(name="unsloth/Llama-3.2-3B", half=True, bs=4, gptq_chunk=3)
G2 = dict(name="unsloth/gemma-2-2b", half=True, bs=4, gptq_chunk=3)
L1I = dict(name="unsloth/Llama-3.2-1B-Instruct", half=False, bs=8, gptq_chunk=12)
Q15I = dict(name="Qwen/Qwen2.5-1.5B-Instruct", half=False, bs=8, gptq_chunk=5)
BASE_F = ["mid", "bos", "alt", "altP", "altW", "altR", "mix0.1", "mix0.5"]
INST_F = ["mid", "bos", "bos-1", "chat"]
J = lambda fs: [["EN", 0.01, f, 0, "asym"] for f in fs]
BELE3 = ["base"] + ["gptq|EN|0.01|%s|d0" % f for f in ("mid", "bos", "altR", "mix0.5")]
K = {  # dir: (kaggle id, model config, tag, jobs, extra)
    "rev8-prefix-mix-llama1b": ("ACCOUNT/gptq-rev8-prefix-mix-llama1b", L1, "Llama-3.2-1B-x12", J(BASE_F), {}),
    "rev8-prefix-mix-llama3b": ("ACCOUNT/gptq-rev8-prefix-mix-llama3b", L3, "Llama-3.2-3B-x12", J(BASE_F), dict(bele_scope=BELE3)),
    "rev8-prefix-mix-gemma2b": ("ACCOUNT/gptq-rev8-prefix-mix-gemma2b", G2, "Gemma-2-2B-x12", J(BASE_F), {}),
    "rev8-chat-llama1b-inst": ("ACCOUNT/gptq-rev8-chat-llama1b-inst", L1I, "Llama-3.2-1B-Instruct-x12", J(INST_F),
                               dict(chat=True, translate=True, n_translate=30)),
    "rev8-chat-qwen15-inst": ("ACCOUNT/gptq-rev8-chat-qwen15-inst", Q15I, "Qwen2.5-1.5B-Instruct-x12", J(["mid", "bos", "chat"]),
                              dict(chat=True, sink_fp32=True)),
}
os.makedirs(SP, exist_ok=True)


def meta(d, kid):
    json.dump(dict(id=kid, title=kid.split("/")[1], code_file="run.py", language="python", kernel_type="script", is_private=True,
                   enable_gpu=True, enable_internet=True, dataset_sources=[], competition_sources=[], kernel_sources=[],
                   machine_shape="NvidiaTeslaT4"), open(SP + d + "/kernel-metadata.json", "w"), indent=2)


for d, (kid, base, tag, jobs, extra) in K.items():
    mc = dict(base, tag=tag, jobs=jobs, bele_scope=[])
    mc.update(extra)
    src = x12.replace("MODELS = MODELS_HERE", "MODELS = " + repr([mc]))
    assert "MODELS_HERE" not in src
    ast.parse(src)
    os.makedirs(SP + d, exist_ok=True)
    open(SP + d + "/run.py", "w", encoding="utf-8").write(src)
    meta(d, kid)
    print(d, kid, tag, len(jobs), "jobs", sorted(extra))
d = "rev8-first-token-cosine"
src = DIAG.replace("MODELS = MODELS_HERE", "MODELS = " + repr([("unsloth/Llama-3.2-1B", "Llama-3.2-1B"), ("unsloth/Llama-3.2-3B", "Llama-3.2-3B"),
                                                               ("unsloth/gemma-2-2b", "Gemma-2-2B")]))
ast.parse(src)
os.makedirs(SP + d, exist_ok=True)
open(SP + d + "/run.py", "w", encoding="utf-8").write(src)
meta(d, "ACCOUNT/gptq-rev8-first-token-cosine")
print(d, "ACCOUNT/gptq-rev8-first-token-cosine")
