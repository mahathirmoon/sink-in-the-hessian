"""Rev6 (8 Dec 2026). Builds 6 Kaggle kernels.

A. GPTQModel conflict check (base Llama-3.2-1B). GPTQModel PR #6500 (30 Nov 2026) made BOS-sink exclusion the default for
   Llama-3 GPTQ and reports Llama-3.2-1B wikitext2 PPL 130.05 (BOS kept) -> 12.51 (excluded), desc_act=True, 128 wikitext2
   train rows > 400 chars, batch_size 8. Our paper finds the opposite on base Llama-3.2-1B (keep 13.69 vs delete 61.96 FLORES
   damage, symmetric + act-order). Two kernels evaluate every variant on BOTH metrics (wikitext2 test PPL as GPTQModel does it,
   and our 21-language FLORES damage):
   rev6-gm : GPTQModel main pinned at GM_SHA.
             GM1/GM2 their recipe (GPTQConfig(bits=4, group_size=128, desc_act=True)), their rows, batch 8, keep / exclude
             GM3/GM4 same with batch 1 (padding check)
             GM5/GM6 their recipe on OUR calibration (160 x 512 English Wikipedia windows that start with BOS), keep / exclude
             GM7/GM8 our E15 configuration (asym, no act-order, act_group_aware off, damp 0.01) on our windows (E15 used
                     GPTQModel 7.12.2 and found keep 10.60 vs exclude 18.81) -> did the toolkit version change it?
   rev6-tb : our textbook GPTQ (the paper's math: trace-normalised H, percdamp-equivalent ridge, act-order = stable sort of the
             damped diagonal, groups in permuted order, IST-DASLab symmetric grid), sequential layer by layer, one sequence at a
             time (no padding):
             T1/T2/T3 their rows, sym + act-order, d 0.01: BOS kept / BOS row deleted / no BOS at all
             T4 anchor: our windows, start format, asym, no act-order   (paper: Llama-3.2-1B EN 0.01 start = 10.78)
             T5 anchor: our windows, start format, sym + act-order      (paper: 13.69)
             T6 anchor: our windows, start format, sym + act-order, row deleted (paper: 61.96)
B. Belebele start-token isolation (damping and language fixed): English calibration, NO start token, damping 0.1, so that it
   can be compared with the existing "English, start token, damping 0.1" Belebele results. Same engines as the paper
   (final_resident.py / final_stream.py unchanged). Llama-3.2-3B, Qwen3-4B (resident), Llama-3.1-8B, Mistral-7B (stream).
Every kernel runs an in-script smoke pass first. Results go to 3_Experiments_and_Analysis/9_Rev6_Dec/<kernel>/.
Accounts: never ACCOUNT.
"""
import os, json

HERE = os.path.dirname(os.path.abspath(__file__))
SP = "<LOCAL>"
GM_SHA = "8d0e75b7ea4e6ed7b1627d93167a428720116c34"   # GPTQModel main, 2026-12-08 12:17 UTC (contains PR #6500)

resident = open(os.path.join(HERE, "final", "final_resident.py"), encoding="utf-8").read()
stream = open(os.path.join(HERE, "final", "final_stream.py"), encoding="utf-8").read()
assert resident.count("MODELS = MODELS_HERE") == 1 and stream.count("MODEL = MODEL_HERE") == 1
assert resident.count('if __name__ == "__main__":\n    main()') == 1

BELE_JOB = [["EN", 0.1, "mid", 0]]
BELE_SCOPE = ["base", "gptq|EN|0.1|mid|d0"]


def meta(kid):
    return dict(id=kid, title=kid.split("/")[1], code_file="run.py", language="python", kernel_type="script", is_private=True,
                enable_gpu=True, enable_internet=True, dataset_sources=[], competition_sources=[], kernel_sources=[],
                machine_shape="NvidiaTeslaT4")


def write(d, kid, src):
    os.makedirs(SP + d, exist_ok=True)
    open(SP + d + "/run.py", "w", encoding="utf-8").write(src)
    json.dump(meta(kid), open(SP + d + "/kernel-metadata.json", "w"), indent=2)
    print(d, kid, len(src))


# ------------------------------------------------------------------ B. Belebele isolation (paper engines, unchanged)
write("rev6-bele-llama3b", "ACCOUNT/gptq-rev6-bele-llama3b", resident.replace("MODELS = MODELS_HERE", "MODELS = %r" % [
    dict(name="unsloth/Llama-3.2-3B", tag="Llama-3.2-3B-bele", half=True, bs=4, gptq_chunk=3, jobs=BELE_JOB, bele_scope=BELE_SCOPE)]))
write("rev6-bele-qwen4b", "ACCOUNT/gptq-rev6-bele-qwen4b", resident.replace("MODELS = MODELS_HERE", "MODELS = %r" % [
    dict(name="Qwen/Qwen3-4B-Base", tag="Qwen3-4B-bele", half=True, bs=4, gptq_chunk=3, jobs=BELE_JOB, bele_scope=BELE_SCOPE)]))
write("rev6-bele-llama8b", "ACCOUNT/gptq-rev6-bele-llama8b", stream.replace("MODEL = MODEL_HERE", "MODEL = %r" % dict(
    name="unsloth/Meta-Llama-3.1-8B", tag="Llama-3.1-8B-bele", jobs=BELE_JOB, rtn=False, bele_scope=BELE_SCOPE)))
write("rev6-bele-mistral7b", "ACCOUNT/gptq-rev6-bele-mistral7b", stream.replace("MODEL = MODEL_HERE", "MODEL = %r" % dict(
    name="mistralai/Mistral-7B-v0.1", tag="Mistral-7B-bele", jobs=BELE_JOB, rtn=False, bele_scope=BELE_SCOPE)))

# ------------------------------------------------------------------ A. conflict check
COMMON = r'''
# =============================================================================== REV6 conflict check (shared part)
def ensure_torch():
    """GPTQModel refuses old torch. Upgrade once and restart this script in a fresh process."""
    from packaging import version
    if version.parse(torch.__version__.split("+")[0]) >= version.parse("2.13.0"):
        return
    if os.environ.get("REV6_TORCH_UPGRADED") == "1":
        raise RuntimeError("torch still too old after upgrade: " + torch.__version__)
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "torch>=2.13", "torchvision", "torchaudio",
                        "transformers", "accelerate"], capture_output=True, text=True)
    log("torch upgrade rc", r.returncode, (r.stdout + r.stderr)[-500:].replace(chr(10), " "))
    os.environ["REV6_TORCH_UPGRADED"] = "1"
    sys.stdout.flush()
    os.execv(sys.executable, [sys.executable] + sys.argv)


NAME, MTAG = "unsloth/Llama-3.2-1B", "Llama-3.2-1B"


def their_rows():
    """GPTQModel issue #6498 / PR #6500 calibration: first 128 wikitext-2 train rows longer than 400 characters."""
    from datasets import load_dataset
    train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    rows = [t for t in train["text"] if len(t) > 400][:128]
    assert len(rows) == 128
    return rows


def wt2_test_ids(tok):
    from datasets import load_dataset
    test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    return tok("\n\n".join(test["text"]), return_tensors="pt").input_ids   # GPTQ-paper style: one BOS at the very start


@torch.no_grad()
def wt2_ppl(model, ids, start_id, dev, n=40, L=2048, bos_each=False):
    """WikiText-2 test perplexity on the first n non-overlapping windows. bos_each: every window = [BOS] + 2047 tokens."""
    nll, cnt = 0.0, 0
    step = L - 1 if bos_each else L
    for i in range(n):
        w = ids[:, i * step:(i + 1) * step]
        if w.shape[1] < step:
            break
        if bos_each:
            w = torch.cat([torch.tensor([[start_id]]), w], 1)
        w = w.to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            lg = model(input_ids=w, use_cache=False).logits.float()
        lp = torch.log_softmax(lg[0, :-1], -1).gather(-1, w[0, 1:].unsqueeze(-1)).squeeze(-1)
        nll -= float(lp.sum())
        cnt += lp.numel()
    return float(math.exp(nll / cnt))


def prep_flores(tok, cfg, smoke):
    core = cfg["core"]
    texts_cal, passages, extra = {}, {}, []
    for l in core + cfg["extra"]:               # same data preparation and passage selection as the main grid
        need = (cfg["n_en"] if l == "en" else (cfg["n_core"] if l in core else cfg["n_extra"])) * 3
        try:
            _, used = token_windows(tok, wiki_texts(l), need + 2, cfg["seq_len"])
            p, q = load_bele(cfg["bele"][l])
        except Exception as e:
            if l in core:
                raise
            log("dropping language", l, repr(e)[:200])
            continue
        texts_cal[l], passages[l] = used, p
        if l not in core:
            extra.append(l)
    langs = core + extra
    common = sorted(set.intersection(*[set(passages[l]) for l in langs]))
    random.Random(0).shuffle(common)
    links = common[:cfg["n_eval"]]
    start_id = tok.bos_token_id
    texts = {l: [unicodedata.normalize("NFC", passages[l][k]).strip() for k in (links if l in core else links[:cfg["n_eval_extra"]])]
             for l in langs}
    enc = {l: [[start_id] + tok(t, add_special_tokens=False)["input_ids"] for t in texts[l]] for l in langs}
    if smoke:
        enc = {l: enc[l][:3] for l in core}
    nbytes = {l: [len(t.encode("utf-8")) for t in texts[l]] for l in langs}
    mid = token_windows(tok, texts_cal["en"], cfg["n_en"], cfg["seq_len"])[0]   # 160 x 512 English Wikipedia windows
    bos = [[start_id] + w[:-1] for w in mid]                                   # the paper's start format
    return enc, nbytes, mid, bos


class Run:
    def __init__(self, out, tok, enc, nbytes, wt_ids, cfg, dev, extra_meta):
        self.out, self.enc, self.wt, self.cfg, self.dev = out, enc, wt_ids, cfg, dev
        self.start_id = tok.bos_token_id
        self.res = dict(model=NAME, langs=list(enc), bytes=nbytes, nll_bits={}, wt2={}, timing={}, quant={}, errors={},
                        partial=True, **extra_meta)

    def evaluate(self, model, key, smoke):
        t = time.time()
        r = eval_nll(model, self.enc, self.start_id, self.dev, self.cfg, amp=True)
        assert all(np.isfinite(r[l]).all() for l in r), key
        self.res["nll_bits"][key] = {l: r[l].tolist() for l in r}
        n = 2 if smoke else 40
        self.res["wt2"][key] = dict(std=wt2_ppl(model, self.wt, self.start_id, self.dev, n=n),
                                    bos_each=wt2_ppl(model, self.wt, self.start_id, self.dev, n=n, bos_each=True))
        msg = "wt2 %.2f (BOS-per-window %.2f)" % (self.res["wt2"][key]["std"], self.res["wt2"][key]["bos_each"])
        if key != "base":
            D = [100 * (sum(self.res["nll_bits"][key][l]) / sum(self.res["nll_bits"]["base"][l]) - 1) for l in r]
            msg += " | FLORES mean D %.2f | bn %.2f" % (np.mean(D), D[list(r).index("bn")])
        log(MTAG, "%-34s %s | %ds" % (key, msg, time.time() - t))
        self.res["timing"][key] = time.time() - t
        self.save()

    def save(self):
        json.dump(self.res, open(self.out, "w"))
'''

GM = COMMON + r'''
def install_gptqmodel():
    t = time.time()
    env = dict(os.environ, BUILD_CUDA_EXT="0", GPTQMODEL_BUILD_CUDA_EXT="0")
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation",
                        "git+https://github.com/ModelCloud/GPTQModel.git@GM_SHA_HERE"], env=env, capture_output=True, text=True)
    log("pip gptqmodel@GM_SHA_HERE rc", r.returncode, "|", (r.stdout + r.stderr)[-800:].replace("\n", " "), "| s", round(time.time() - t))
    import gptqmodel
    from gptqmodel import GPTQModel, CalibrationConfig, BACKEND
    try:
        from gptqmodel import GPTQConfig as QC
    except Exception:
        from gptqmodel.quantization.config import QuantizeConfig as QC
    log("gptqmodel", getattr(gptqmodel, "__version__", "?"), "QC", QC.__name__)
    return gptqmodel, GPTQModel, CalibrationConfig, BACKEND, QC


def qc_fields(QC):
    import dataclasses
    try:
        return {f.name for f in dataclasses.fields(QC)}
    except Exception:
        import inspect
        return set(inspect.signature(QC).parameters)


def rev6_gm(smoke):
    ensure_torch()
    t0 = time.time()
    cfg = dict(CFG)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import transformers
    dev = "cuda"
    gm, GPTQModel, CalibrationConfig, BACKEND, QC = install_gptqmodel()
    fields = qc_fields(QC)
    log("device", torch.cuda.get_device_name(0), "torch", torch.__version__, "transformers", transformers.__version__,
        "| QC fields", sorted(fields)[:80])
    tok = AutoTokenizer.from_pretrained(NAME)
    assert tok.bos_token_id == 128000
    rows = their_rows()
    log("their rows: n", len(rows), "| first ids of row 0 with default tokenisation", tok(rows[0])["input_ids"][:3],
        "| mean tokens", np.mean([len(tok(r)["input_ids"]) for r in rows]))
    enc, nbytes, mid, bos = prep_flores(tok, cfg, smoke)
    wt = wt2_test_ids(tok)
    if smoke:
        rows, bos = rows[:8], bos[:8]
    R = Run("results_%s-x10gm%s.json" % (MTAG, "-smoke" if smoke else ""), tok, enc, nbytes, wt, cfg, dev,
            dict(gptqmodel_version=getattr(gm, "__version__", "?"), gptqmodel_sha="GM_SHA_HERE", transformers=transformers.__version__,
                 torch=torch.__version__, their_rows_mean_tokens=float(np.mean([len(tok(r)["input_ids"]) for r in rows]))))
    m = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.float16).to(dev).eval()
    R.evaluate(m, "base", smoke)
    del m; gc.collect(); torch.cuda.empty_cache()
    theirs = dict(bits=4, group_size=128, desc_act=True)
    e15 = dict(bits=4, group_size=128, sym=False, desc_act=False, damp_percent=0.01, act_group_aware=False)
    ours_ids = [dict(input_ids=w, attention_mask=[1] * len(w)) for w in bos]
    plan = [("GM1|their-recipe|their-rows|bs8|keep", theirs, [{"text": t} for t in rows], 8, False),
            ("GM2|their-recipe|their-rows|bs8|exclude", theirs, [{"text": t} for t in rows], 8, True),
            ("GM3|their-recipe|their-rows|bs1|keep", theirs, [{"text": t} for t in rows], 1, False),
            ("GM4|their-recipe|their-rows|bs1|exclude", theirs, [{"text": t} for t in rows], 1, True),
            ("GM5|their-recipe|our-windows|keep", theirs, ours_ids, 4, False),
            ("GM6|their-recipe|our-windows|exclude", theirs, ours_ids, 4, True),
            ("GM7|e15-config|our-windows|keep", e15, ours_ids, 4, False),
            ("GM8|e15-config|our-windows|exclude", e15, ours_ids, 4, True)]
    if smoke:
        plan = plan[:2]
    for key, kw, data, bs, excl in plan:
        t = time.time()
        kw_ = {k: v for k, v in kw.items() if k in fields}
        dropped = sorted(set(kw) - set(kw_))
        try:
            qm = GPTQModel.load(NAME, QC(**kw_))
            cc = CalibrationConfig(dataset=data, batch_size=bs, exclude_attention_sinks=excl)
            be = getattr(BACKEND, "GPTQ_TORCH", None)
            if be is not None:
                try:
                    qm.quantize(cc, backend=be)
                except TypeError:
                    qm.quantize(cc)
            else:
                qm.quantize(cc)
            d = "/tmp/q_rev6_%d" % len(R.res["quant"])
            qm.save(d)
            info = {}
            for f in ("meta", "quantize_config"):
                try:
                    info[f] = str(getattr(qm, f, None))[:1500]
                except Exception:
                    pass
            del qm; gc.collect(); torch.cuda.empty_cache()
            R.res["quant"][key] = dict(config=kw_, dropped_fields=dropped, batch_size=bs, exclude=excl, seconds=time.time() - t, info=info)
            try:
                lm = GPTQModel.load(d, backend=BACKEND.TORCH)
            except Exception:
                lm = GPTQModel.load(d)
            model = getattr(lm, "model", lm).eval()
            R.evaluate(model, key, smoke)
            del lm, model; gc.collect(); torch.cuda.empty_cache()
            shutil.rmtree(d, ignore_errors=True)
        except Exception as e:
            R.res["errors"][key] = traceback.format_exc()[-3000:]
            log("ERROR", key, repr(e)[:600])
            R.save()
            gc.collect(); torch.cuda.empty_cache()
            if smoke:
                raise
    R.res["partial"] = False
    R.save()
    log("REV6-GM", "smoke" if smoke else "full", "DONE", round(time.time() - t0), "s")


if __name__ == "__main__":
    rev6_gm(smoke=True)
    log("SMOKE OK")
    rev6_gm(smoke=False)
    log("ALL DONE")
'''.replace("GM_SHA_HERE", GM_SHA)

TB = COMMON + r'''
@torch.no_grad()
def textbook_gptq(model, seqs, dev, sym, act, damp, drop0):
    """Sequential GPTQ, one sequence at a time (no padding). Per decoder layer: pass 1 accumulates G = sum x x^T for every
    linear (drop0: position 0 left out = the paper's "row deleted"), then each linear is quantised with the paper's math
    (trace-normalised G, ridge lambda = d/(1+d) == percdamp d up to scale; act-order = stable sort of the damped diagonal,
    groups formed in permuted order; IST-DASLab grid), then pass 2 propagates the quantised layer's outputs."""
    layers = model.model.layers
    cache = []

    class Catcher(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x, *a, **kw):
            cache.append((x.detach(), kw))
            raise Stop

    layers[0] = Catcher(layers[0])
    for ids in seqs:
        try:
            model(input_ids=torch.tensor([ids], device=dev), use_cache=False)
        except Stop:
            pass
    layers[0] = layers[0].m
    xs, kws = [c[0] for c in cache], [c[1] for c in cache]
    p0 = torch.stack([x[0, 0].float() for x in xs])
    premise = float((p0 - p0[:1]).abs().max())
    stats = dict(premise_layer0_pos0_maxdiff=premise, n_tokens=int(sum(x.shape[1] for x in xs)))

    def fwd(layer, x, kw):
        with torch.autocast("cuda", dtype=torch.float16):
            o = layer(x, **kw)
        return (o[0] if isinstance(o, tuple) else o).to(x.dtype)

    for li, layer in enumerate(layers):
        mods = {n: m for n, m in layer.named_modules() if isinstance(m, nn.Linear)}
        G = {n: torch.zeros(m.in_features, m.in_features, device=dev, dtype=torch.float32) for n, m in mods.items()}
        hooks = []
        for n, m in mods.items():
            def hk(mod, inp, out, n=n):
                x = inp[0].reshape(-1, inp[0].shape[-1]).float()
                if drop0:
                    x = x[1:]
                G[n].addmm_(x.T, x)
            hooks.append(m.register_forward_hook(hk))
        for x, kw in zip(xs, kws):
            fwd(layer, x, kw)
        for h in hooks:
            h.remove()
        for n, m in mods.items():
            Hd = reg(norm_tr(G[n].double()).float(), damp / (1 + damp))
            if act:
                p = torch.sort(torch.diag(Hd), descending=True, stable=True).indices
            else:
                p = torch.arange(Hd.shape[0], device=dev)
            Hinv = hinv_upper(Hd[p][:, p].contiguous()).unsqueeze(0)
            Q = gptq_q(m.weight.data.float()[:, p].unsqueeze(0), Hinv, 4, 128, sym=sym)[0]
            m.weight.data.copy_(Q[:, torch.argsort(p)].to(m.weight.dtype))
        del G
        xs = [fwd(layer, x, kw) for x, kw in zip(xs, kws)]
    torch.cuda.empty_cache()
    return stats


def rev6_tb(smoke):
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
    rows = their_rows()
    rows_bos = [tok(r)["input_ids"] for r in rows]
    assert all(r[0] == start_id for r in rows_bos), "default tokenisation does not add BOS"
    rows_nobos = [r[1:] for r in rows_bos]
    enc, nbytes, mid, bos = prep_flores(tok, cfg, smoke)
    wt = wt2_test_ids(tok)
    if smoke:
        rows_bos, rows_nobos, bos = rows_bos[:8], rows_nobos[:8], bos[:8]
    R = Run("results_%s-x10tb%s.json" % (MTAG, "-smoke" if smoke else ""), tok, enc, nbytes, wt, cfg, dev,
            dict(transformers=transformers.__version__, torch=torch.__version__,
                 their_rows_mean_tokens=float(np.mean([len(r) for r in rows_bos]))))
    m = AutoModelForCausalLM.from_pretrained(NAME, torch_dtype=torch.float16).to(dev).eval()
    R.evaluate(m, "base", smoke)
    W0 = {k: v.detach().clone().cpu() for k, v in m.state_dict().items()}
    with torch.no_grad():
        for sym in (True, False):
            for layer in m.model.layers:
                for mod in layer.modules():
                    if isinstance(mod, nn.Linear):
                        mod.weight.data.copy_(rtn(mod.weight.data.float(), 4, 128, sym=sym).to(mod.weight.dtype))
            R.evaluate(m, "rtn|sym" if sym else "rtn|asym", smoke)
            m.load_state_dict(W0)
    plan = [("T1|their-rows|bos-kept|sym-act|d0.01", rows_bos, True, True, 0.01, False),
            ("T2|their-rows|bos-row-deleted|sym-act|d0.01", rows_bos, True, True, 0.01, True),
            ("T3|their-rows|no-bos|sym-act|d0.01", rows_nobos, True, True, 0.01, False),
            ("T4|anchor|our-windows|start|asym|d0.01", bos, False, False, 0.01, False),
            ("T5|anchor|our-windows|start|sym-act|d0.01", bos, True, True, 0.01, False),
            ("T6|anchor|our-windows|start-row-deleted|sym-act|d0.01", bos, True, True, 0.01, True)]
    if smoke:
        plan = plan[:2]
    for key, seqs, sym, act, damp, drop0 in plan:
        t = time.time()
        m.load_state_dict(W0)
        st = textbook_gptq(m, seqs, dev, sym, act, damp, drop0)
        R.res["quant"][key] = dict(sym=sym, act=act, damp=damp, drop0=drop0, n_seqs=len(seqs), seconds=time.time() - t, **st)
        log(MTAG, key, "quantised in %ds | premise %.3g | tokens %d" % (time.time() - t, st["premise_layer0_pos0_maxdiff"], st["n_tokens"]))
        R.evaluate(m, key, smoke)
    R.res["partial"] = False
    R.save()
    log("REV6-TB", "smoke" if smoke else "full", "DONE", round(time.time() - t0), "s")


if __name__ == "__main__":
    rev6_tb(smoke=True)
    log("SMOKE OK")
    rev6_tb(smoke=False)
    log("ALL DONE")
'''

base_src = resident.replace("MODELS = MODELS_HERE", "MODELS = []").replace('if __name__ == "__main__":\n    main()', "")
write("rev6-gm", "ACCOUNT/gptq-rev6-gptqmodel-conflict", base_src + GM)
write("rev6-tb", "ACCOUNT/gptq-rev6-textbook-conflict", base_src + TB)
