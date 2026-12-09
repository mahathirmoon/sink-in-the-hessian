"""Rev7 / E29 (9 Dec 2026). One Kaggle kernel on ACCOUNT.

Mechanism check for the reverse mismatch. Predictions are frozen in
3_Experiments_and_Analysis/10_Rev7_Dec/FROZEN_PREDICTIONS_E29_9Dec2026.md (written before this push).
Base Llama-3.2-1B, textbook GPTQ (identical function to rev6-tb), our 160 x 512 windows, d 0.01.
Variants: omit / keep / delete x (asym, no act-order) and (sym + act-order); RTN asym / sym as references.
For every decoder linear: relative error ||(Wq - W) v|| / ||W v|| for probe vectors v taken from the unquantized model:
  s      : position 0 of the start token
  s'     : position 0 of the first tokens of WikiText-2 test windows 1..32 (standard protocol, no start token)
  body   : 128 later positions of start-token windows
Each GPTQ variant is also evaluated (FLORES 21 languages + WikiText-2 both ways) to tie errors to outcomes.
In-script smoke pass first. Never ACCOUNT.
"""
import os, re

HERE = os.path.dirname(os.path.abspath(__file__))
SP = "<LOCAL>"
src6 = open(os.path.join(HERE, "make_rev6.py"), encoding="utf-8").read()
ns = {"__file__": os.path.join(HERE, "make_rev6.py")}
exec(src6.split("# ------------------------------------------------------------------ B.")[0], ns)   # meta, write, resident
COMMON = re.search(r"COMMON = r'''(.*?)'''\n", src6, re.S).group(1)
TBSRC = re.search(r"TB = COMMON \+ r'''(.*?)\ndef rev6_tb", src6, re.S).group(1)          # textbook_gptq only
assert "def textbook_gptq" in TBSRC
base_src = ns["resident"].replace("MODELS = MODELS_HERE", "MODELS = []").replace('if __name__ == "__main__":\n    main()', "")

MECH = r'''
@torch.no_grad()
def capture(model, ids, positions, dev):
    """Inputs of every decoder linear at the given positions (unquantized model)."""
    store, hooks = {}, []
    for li, layer in enumerate(model.model.layers):
        for n, m in layer.named_modules():
            if isinstance(m, nn.Linear):
                def hk(mod, inp, out, key="%d.%s" % (li, n)):
                    x = inp[0][:, positions]
                    store.setdefault(key, []).append(x.reshape(-1, x.shape[-1]).float().cpu())
                hooks.append(m.register_forward_hook(hk))
    for i in range(0, ids.shape[0], 8):
        with torch.autocast("cuda", dtype=torch.float16):
            model(input_ids=ids[i:i + 8].to(dev), use_cache=False)
    for h in hooks:
        h.remove()
    return {k: torch.cat(v) for k, v in store.items()}


@torch.no_grad()
def probe_errors(model, W0, probes, dev):
    """Relative error per linear and probe: mean over probe vectors of ||(Wq-W)v|| / ||Wv||."""
    out = {p: {} for p in probes}
    for li, layer in enumerate(model.model.layers):
        for n, m in layer.named_modules():
            if isinstance(m, nn.Linear):
                key = "%d.%s" % (li, n)
                w0 = W0["model.layers.%s.weight" % key].to(dev).float()
                dw = m.weight.data.float() - w0
                for p, P in probes.items():
                    V = P[key].to(dev)
                    out[p][key] = float(((V @ dw.T).norm(dim=1) / (V @ w0.T).norm(dim=1).clamp_min(1e-12)).mean())
    return out


def summary(err):
    return {p: float(np.mean(list(v.values()))) for p, v in err.items()}


def rev7(smoke):
    t0 = time.time()
    cfg = dict(CFG)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import transformers
    dev = "cuda"
    log("device", torch.cuda.get_device_name(0), "torch", torch.__version__, "transformers", transformers.__version__)
    tok = AutoTokenizer.from_pretrained(NAME)
    start_id = tok.bos_token_id
    assert start_id == 128000
    enc, nbytes, mid, bos = prep_flores(tok, cfg, smoke)
    wt = wt2_test_ids(tok)
    assert int(wt[0, 0]) == start_id
    if smoke:
        mid, bos = mid[:8], bos[:8]
    R = Run("results_%s-x11mech%s.json" % (MTAG, "-smoke" if smoke else ""), tok, enc, nbytes, wt, cfg, dev,
            dict(transformers=transformers.__version__, torch=torch.__version__, probe_err={}, probe_summary={}))
    m = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.float16).to(dev).eval()
    R.evaluate(m, "base", smoke)
    W0 = {k: v.detach().clone().cpu() for k, v in m.state_dict().items()}
    # probes from the unquantized model
    n_first = 4 if smoke else 32
    first = [int(wt[0, i * 2048]) for i in range(1, n_first + 1)]          # standard-protocol windows 1..n (no start token)
    assert start_id not in first
    body_ids = torch.tensor([[start_id] + wt[0, 1 + j * 600: 1 + j * 600 + 511].tolist() for j in range(8)])
    probes = dict(s=capture(m, torch.tensor([[start_id]]), [0], dev),
                  s_prime=capture(m, torch.tensor([[t] for t in first]), [0], dev),
                  body=capture(m, body_ids, list(range(64, 512, 28)), dev))
    # how sink-like are s' vectors: norm relative to median body norm, cosine with s (layer inputs of down_proj, q_proj)
    geo = {}
    for key in probes["s"]:
        if key.endswith("mlp.down_proj") or key.endswith("self_attn.q_proj"):
            s = probes["s"][key][0]; sp = probes["s_prime"][key]; bd = probes["body"][key]
            med = float(bd.norm(dim=1).median())
            geo[key] = dict(s_norm_ratio=float(s.norm()) / med, sprime_norm_ratio=float(sp.norm(dim=1).mean()) / med,
                            cos_sprime_s=float(torch.nn.functional.cosine_similarity(sp, s.unsqueeze(0)).mean()))
    R.res["geometry"] = geo
    R.res["first_tokens"] = first
    with torch.no_grad():
        for sym in (False, True):
            for layer in m.model.layers:
                for mod in layer.modules():
                    if isinstance(mod, nn.Linear):
                        mod.weight.data.copy_(rtn(mod.weight.data.float(), 4, 128, sym=sym).to(mod.weight.dtype))
            k = "rtn|sym" if sym else "rtn|asym"
            R.res["probe_err"][k] = probe_errors(m, W0, probes, dev)
            R.res["probe_summary"][k] = summary(R.res["probe_err"][k])
            log(MTAG, k, "probe error", {p: round(v, 4) for p, v in R.res["probe_summary"][k].items()})
            m.load_state_dict(W0)
    plan = [("A1|omit|asym", mid, False, False, False), ("A2|keep|asym", bos, False, False, False),
            ("A3|delete|asym", bos, False, False, True), ("A4|omit|sym-act", mid, True, True, False),
            ("A5|keep|sym-act", bos, True, True, False), ("A6|delete|sym-act", bos, True, True, True)]
    if smoke:
        plan = plan[:2]
    for key, seqs, sym, act, drop0 in plan:
        t = time.time()
        m.load_state_dict(W0)
        st = textbook_gptq(m, seqs, dev, sym, act, 0.01, drop0)
        R.res["quant"][key] = dict(sym=sym, act=act, damp=0.01, drop0=drop0, n_seqs=len(seqs), seconds=time.time() - t, **st)
        R.res["probe_err"][key] = probe_errors(m, W0, probes, dev)
        R.res["probe_summary"][key] = summary(R.res["probe_err"][key])
        log(MTAG, key, "quantised in %ds | probe error" % (time.time() - t),
            {p: round(v, 4) for p, v in R.res["probe_summary"][key].items()})
        R.evaluate(m, key, smoke)
    R.res["partial"] = False
    R.save()
    log("REV7-MECH", "smoke" if smoke else "full", "DONE", round(time.time() - t0), "s")


if __name__ == "__main__":
    rev7(smoke=True)
    log("SMOKE OK")
    rev7(smoke=False)
    log("ALL DONE")
'''

ns["write"]("rev7-mech", "ACCOUNT/gptq-rev7-sink-direction-check", base_src + COMMON + TBSRC + MECH)
