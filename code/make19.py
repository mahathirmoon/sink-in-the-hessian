s = open("kernel10/run.py", encoding="utf-8").read()


def rep(a, b, cnt=1):
    global s
    assert s.count(a) == cnt, (s.count(a), a[:90])
    s = s.replace(a, b)


s = s[s.index("import os"):]
s = ("# Diagnostic D1 (Llama-3.2-1B): is the Llama long-context collapse of GPTQ a calibration-length effect, and does it\n"
     "# confound the language results? Same English token budget (81,920) as 160 x 512 or 40 x 2048 windows; damping 0.01\n"
     "# and 0.1; plus the reference IST-DASLab GPTQ on the 512 setting. Per-position WikiText-2 loss (2048 windows) and\n"
     "# per-passage token counts for FLORES so harm can be split by passage length.\n" + s)
rep('''    models=[
        dict(name="Qwen/Qwen3-0.6B-Base", tag="Qwen-0.6B", half=False),
        dict(name="unsloth/Llama-3.2-1B", tag="Llama-1B", half=False),
        dict(name="Qwen/Qwen3-1.7B-Base", tag="Qwen-1.7B", half=False),
    ],''', '''    models=[
        dict(name="unsloth/Llama-3.2-1B", tag="L1B-len512", seq_len=512, n_en=160,
             jobs=[["EN", 0.01, 0], ["EN", 0.1, 0], ["EN", 0.01, 2]]),
        dict(name="unsloth/Llama-3.2-1B", tag="L1B-len2048", seq_len=2048, n_en=40, bs=4,
             jobs=[["EN", 0.01, 0], ["EN", 0.1, 0]]),
    ],''')
rep('''def jkey(j):
    return "%s|%g|sym%s" % (j[0], j[1], "+act" if j[2] else "")''', '''def jkey(j):
    return "%s|%g%s" % (j[0], j[1], {0: "", 1: "|act", 2: "|reference"}[j[2]])''')
# asymmetric grid everywhere (as in the main experiments)
rep("                Q = gptq_q(Wb, Hu.pop(s), bits, group, sym=True)", "                Q = gptq_q(Wb, Hu.pop(s), bits, group, sym=False)")
rep("                        m.weight.data.copy_(rtn(m.weight.data, bits, group, sym=True))",
    "                        m.weight.data.copy_(rtn(m.weight.data, bits, group, sym=False))")
rep('''        variants = [("rtn", None, "rtn_sym")]''', '''        variants = [("rtn", None, "rtn")]''')
# per-model jobs, calibration length and batch
rep('''    jobs = [tuple(j) for j in cfg["jobs"] if j[0] in spec]''', '''    jobs = [tuple(j) for j in mc.get("jobs", cfg["jobs"]) if j[0] in spec]''')
rep('''    windows = {}
    for l in langs:
        need = cfg["n_en"] if l == "en" else (cfg["n_core"] if l in core else cfg["n_extra"])
        try:
            windows[l], _ = token_windows(tok, texts_cal[l], need, cfg["seq_len"])
        except RuntimeError:
            windows[l], _ = token_windows(tok, wiki_texts(l), need, cfg["seq_len"])''', '''    windows = {}
    SL, NE = mc.get("seq_len", cfg["seq_len"]), mc.get("n_en", cfg["n_en"])
    try:
        windows["en"], _ = token_windows(tok, texts_cal["en"], NE, SL)
    except RuntimeError:
        windows["en"], _ = token_windows(tok, wiki_texts("en"), NE, SL)
    cfg = dict(cfg, n_en=NE, bs=mc.get("bs", cfg["bs"]))
    log(tag, "English calibration", len(windows["en"]), "x", len(windows["en"][0]))''')
rep('''    tag, bits, group, B = mc["tag"], cfg["bits"], cfg["group"], cfg["bs"]''', '''    tag, bits, group, B = mc["tag"], cfg["bits"], cfg["group"], mc.get("bs", cfg["bs"])''')
# reference implementation as a job
rep('''                for s in SITES:
                    R = acc[s].matrix(lams[j]).float()
                    n = R.shape[0]''', '''                for s in SITES:
                    if jobs[j][2] == 2:
                        refC[(s, j)] = acc[s].matrix(0.0).float()
                    R = acc[s].matrix(lams[j]).float()
                    n = R.shape[0]''')
rep('''                    if jobs[j][2]:                      # act-order: columns by decreasing Hessian diagonal''',
    '''                    if jobs[j][2] == 1:                 # act-order: columns by decreasing Hessian diagonal''')
rep('''                Q = gptq_q(Wb, Hu.pop(s), bits, group, sym=False)
                for j in range(J):
                    if (s, j) in perms:
                        inv = torch.argsort(perms[(s, j)])
                        Q[j] = Q[j][:, inv]''', '''                Q = gptq_q(Wb, Hu.pop(s), bits, group, sym=False)
                for j in range(J):
                    if (s, j) in perms:
                        inv = torch.argsort(perms[(s, j)])
                        Q[j] = Q[j][:, inv]
                    if jobs[j][2] == 2:
                        Qr = reference_gptq(Wst, refC.pop((s, j)), jobs[j][1])
                        if li < 2:
                            log(tag, phase, "layer", li, s, "reference vs ours: identical %.3f, |diff|/|quant err| %.3f, "
                                "proxy loss ours %.4g reference %.4g" % (
                                    float((Qr == Q[0]).float().mean()), float((Qr - Q[0]).norm() / (Wst - Q[0]).norm()),
                                    proxy(Wst, Q[0], lastC[s]), proxy(Wst, Qr, lastC[s])))
                        Q[j] = Qr''')
rep('''            Hu, perms = {}, {}
            for j in range(J):''', '''            Hu, perms, refC, lastC = {}, {}, {}, {}
            for j in range(J):''')
rep('''                    if jobs[j][2] == 2:
                        refC[(s, j)] = acc[s].matrix(0.0).float()''', '''                    if jobs[j][2] == 2:
                        refC[(s, j)] = acc[s].matrix(0.0).float()
                    if j == 0:
                        lastC[s] = acc[s].matrix(0.0).float()''')
rep('''def dequant(codes, scale, zero, group=128):''', '''def proxy(W, Q, C):
    dW = (W.float() - Q.float())
    return float(((dW @ C) * dW).sum())


def reference_gptq(W, C, damp):
    """The IST-DASLab reference implementation (gptq.py, quant.py), run on the same weight and calibration matrix."""
    if not os.path.exists("/tmp/gptqref"):
        subprocess.run(["git", "clone", "-q", "https://github.com/IST-DASLab/gptq", "/tmp/gptqref"], check=True)
    if "/tmp/gptqref" not in sys.path:
        sys.path.insert(0, "/tmp/gptqref")
    from gptq import GPTQ
    from quant import Quantizer
    lin = nn.Linear(W.shape[1], W.shape[0], bias=False).to(W.device)
    lin.weight.data = W.float().clone()
    g = GPTQ(lin)
    g.H = C.clone()
    g.nsamples = 1
    g.quantizer = Quantizer()
    g.quantizer.configure(4, perchannel=True, sym=False, mse=False)
    g.fasterquant(blocksize=128, percdamp=damp, groupsize=128, actorder=False)
    out = lin.weight.data.float().clone()
    del lin, g
    return out


def dequant(codes, scale, zero, group=128):''')


# per-position WikiText loss and per-passage token counts
rep('''def eval_nll(model, enc, start_id, dev, cfg, amp):''', '''@torch.no_grad()
def wt_positions(model, wins, dev, amp, bs=4):
    """Mean bits per token at every position of fixed-length windows (no start token, as in the usual WikiText-2 protocol)."""
    T = len(wins[0])
    tot = torch.zeros(T - 1, dtype=torch.float64, device=dev)
    for b0 in range(0, len(wins), bs):
        inp = torch.tensor(wins[b0:b0 + bs], device=dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=bool(amp)):
            h = model.model(input_ids=inp, use_cache=False).last_hidden_state
        for c0 in range(0, T - 1, 256):
            c1 = min(c0 + 256, T - 1)
            with torch.autocast("cuda", dtype=torch.float16, enabled=bool(amp)):
                lg = model.lm_head(h[:, c0:c1])
            lp = torch.log_softmax(lg.float(), -1)
            tot[c0:c1] += (-lp.gather(-1, inp[:, c0 + 1:c1 + 1].unsqueeze(-1)).squeeze(-1)).sum(0).double()
            del lg, lp
    return (tot / len(wins) / math.log(2)).cpu().numpy()


def eval_nll(model, enc, start_id, dev, cfg, amp):''')
rep('''        nll = {"base": {l: base_all[l].tolist() for l in enc_all}}
        bele = {"base": {l: bbase_all[l].tolist() for l in encq_all}}''', '''        nll = {"base": {l: base_all[l].tolist() for l in enc_all}}
        bele = {"base": {l: bbase_all[l].tolist() for l in encq_all}}
        wins = enc_wt if phase == "full" else enc_wt[:2]
        wtpos = {"base": wt_positions(model, wins, dev, amp).tolist()}''')
rep('''            D = {l: 100 * (r[l].sum() - base_all[l].sum()) / base_all[l].sum() for l in enc_all}
            msg = ""''', '''            D = {l: 100 * (r[l].sum() - base_all[l].sum()) / base_all[l].sum() for l in enc_all}
            wp = wt_positions(model, wins, dev, amp)
            wtpos[key] = wp.tolist()
            b0 = np.array(wtpos["base"])
            msg = "| WikiText-2 ppl %.2f (base %.2f); by position 0-511 %.2f, 512-1023 %.2f, 1024-2047 %.2f (base %.2f %.2f %.2f)" % (
                2 ** wp.mean(), 2 ** b0.mean(), 2 ** wp[:511].mean(), 2 ** wp[511:1023].mean(), 2 ** wp[1023:].mean(),
                2 ** b0[:511].mean(), 2 ** b0[511:1023].mean(), 2 ** b0[1023:].mean())''')
rep('''                           qkeys=[list(k) for k in qkeys])''', '''                           qkeys=[list(k) for k in qkeys], wt_positions=wtpos,
                           passage_tokens={l: [len(x) for x in enc[l]] for l in langs})''')
rep('''    gold = {l: [bq[l][k][3] for k in qkeys] for l in langs}
''', '''    gold = {l: [bq[l][k][3] for k in qkeys] for l in langs}
    wids = tok(WT2_TEXT[0], add_special_tokens=False)["input_ids"]
    enc_wt = [wids[i:i + 2048] for i in range(0, len(wids) - 2048 + 1, 2048)]
    log(tag, "WikiText-2 windows", len(enc_wt), "| FLORES tokens per passage (mean, max):",
        {l: (round(float(np.mean([len(x) for x in enc[l]]))), max(len(x) for x in enc[l])) for l in langs})
''')
rep('''    log("data done", round(time.time() - t_start), "s; common questions", len(qcommon))''', '''    log("data done", round(time.time() - t_start), "s; common questions", len(qcommon))
    from datasets import load_dataset
    WT2_TEXT.append("\\n\\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"]))''')
rep('''GQDIR = "/tmp/gq"''', '''GQDIR = "/tmp/gq"
WT2_TEXT = []''')
open("kernel19/run.py", "w", encoding="utf-8").write(s)
print("ok")
