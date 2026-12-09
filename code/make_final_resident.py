"""Builds final_resident.py (models that fit on one T4) from the tested D3 kernel."""
s = open("kernel23/run.py", encoding="utf-8").read()


def rep(a, b, cnt=1):
    global s
    assert s.count(a) == cnt, (s.count(a), a[:100])
    s = s.replace(a, b)


s = s[s.index("import os"):]
s = ("# FINAL PIPELINE (resident engine). Calibration/deployment mismatch in GPTQ: language (English vs balanced 21) x\n"
     "# start-token format (mid-text windows vs windows that start with the start token) x damping (0.01, 0.1), three\n"
     "# calibration draws for the headline cells, plus the standard C4 128x2048 recipe. Evaluation: FLORES BPB in 21\n"
     "# languages with and without the start token, WikiText-2 with and without it, Belebele for the key variants.\n" + s)
s = s.replace("import os", "import os\nos.environ.setdefault(\"PYTORCH_CUDA_ALLOC_CONF\", \"expandable_segments:True\")\nimport os", 1)

# ---- configuration placeholder
a = s[s.index("MODELS = ["):s.index("CFG = dict(")]
s = s.replace(a, "MODELS = MODELS_HERE\n")
rep("    n_eval=100, n_eval_extra=60, n_bele=100,", "    n_eval=100, n_eval_extra=60, n_bele=300, c4_n=128, c4_len=2048,")
rep('    bele_scope="all",', '    bele_scope=[],')

# ---- job key: (condition, damping, format, draw)
rep('''def jkey(j):
    return "%s|%g%s" % (j[0], j[1], {0: "", 1: "|act", 2: "|reference", 3: "|nosink", 4: "|nosink1", 5: "|outlier", 6: "|bos", 7: "|bos-mask1", 8: "|bos-mask4"}[j[2]])''',
    '''def jkey(j):
    return "%s|%g|%s|d%d" % (j[0], j[1], j[2], j[3])''')
rep('''    spec = {"EN": ("mix", [("en", 0, ne)]), "BAL": ("bal", [(l, 0, nc) for l in core])}''',
    '''    spec = {"EN": ("mix", [("en", 0, ne)]), "BAL": ("bal", [(l, 0, nc) for l in core]),
            "ENC4": ("mix", [("c4", 0, cfg["c4_n"])])}''')
rep('''def load_bele(code):''', '''def c4_texts():
    from datasets import load_dataset
    for ex in load_dataset("allenai/c4", "en", split="train", streaming=True):
        yield unicodedata.normalize("NFC", ex["text"]).strip()


def load_bele(code):''')

# ---- windows: enough for every draw; C4 windows when needed
rep('''    windows = {}
    for l in langs:
        need = cfg["n_en"] if l == "en" else (cfg["n_core"] if l in core else cfg["n_extra"])
        try:
            windows[l], _ = token_windows(tok, texts_cal[l], need, cfg["seq_len"])
        except RuntimeError:
            windows[l], _ = token_windows(tok, wiki_texts(l), need, cfg["seq_len"])''', '''    jobs_cfg = [tuple(j) for j in mc["jobs"]]
    ndraw = max(j[3] for j in jobs_cfg) + 1
    need_c4 = any(j[0] == "ENC4" for j in jobs_cfg)
    windows = {}
    for l in langs:
        need = (cfg["n_en"] if l == "en" else (cfg["n_core"] if l in core else cfg["n_extra"])) * ndraw
        try:
            windows[l], _ = token_windows(tok, texts_cal[l], need, cfg["seq_len"])
        except RuntimeError:
            windows[l], _ = token_windows(tok, wiki_texts(l), need, cfg["seq_len"])
    if need_c4:
        windows["c4"], _ = token_windows(tok, c4_texts(), cfg["c4_n"], cfg["c4_len"])
        log(tag, "C4 windows", len(windows["c4"]), "x", len(windows["c4"][0]))''')
rep('''    letters = []
    for L in "ABCD":
        ids = tok(" " + L, add_special_tokens=False)["input_ids"]
        assert len(ids) == 1, (L, ids)
        letters.append(ids[0])''', '''    bscope = mc.get("bele_scope", [])
    letters = []
    for L in "ABCD":
        ids = tok(" " + L, add_special_tokens=False)["input_ids"]
        letters.append(ids[-1])
        if bscope:
            assert len(ids) == 1, (L, ids)''')

# ---- per-job calibration ids: draw block and start-token format
rep('''    jobs = [tuple(j) for j in mc.get("jobs", cfg["jobs"]) if j[0] in spec]''', '''    jobs = [j for j in jobs_cfg if j[0] in spec]''')
rep('''    for jb in jobs:
        c = jb[0]
        mode, parts = spec[c]
        ids, part = [], []
        for pi, (l, a, b) in enumerate(parts):
            ws = windows[l][a:b]
            if jb[2] in (6, 7, 8):                   # start every calibration window with the start token, as at inference
                ws = [[start_id] + w[:-1] for w in ws]
            ids += ws''', '''    for jb in jobs:
        c, dr = jb[0], jb[3]
        mode, parts = spec[c]
        ids, part = [], []
        for pi, (l, a, b) in enumerate(parts):
            off = 0 if l == "c4" else (b - a) * dr               # draw k = the k-th disjoint block of windows
            ws = windows[l][a + off:b + off]
            if jb[2] == "bos":                       # start every calibration window with the start token, as at inference
                ws = [[start_id] + w[:-1] for w in ws]
            ids += ws''')
rep('''                            if jobs[j][2] in (3, 8):     # leave the first 4 tokens of every window (attention sinks) out
                                X = X[:, 4:]
                            elif jobs[j][2] in (4, 7):
                                X = X[:, 1:]
                            elif jobs[j][2] == 5:
                                nr = X.norm(dim=-1)
                                X = X[nr <= 10 * nr.median()].unsqueeze(0)
                            acc[s].add(X.reshape(-1, X.shape[-1]))''', '''                            acc[s].add(X.reshape(-1, X.shape[-1]))''')
rep('''                for s in SITES:
                    if jobs[j][2] == 2:
                        refC[(s, j)] = acc[s].matrix(0.0).float()
                    if j == 0:
                        lastC[s] = acc[s].matrix(0.0).float()
                    R = acc[s].matrix(lams[j]).float()''', '''                for s in SITES:
                    R = acc[s].matrix(lams[j]).float()''')
rep('''                    if s not in Hu:
                        Hu[s] = torch.empty((J, n, n), device=dev)
                    if jobs[j][2] == 1:                 # act-order: columns by decreasing Hessian diagonal
                        perm = torch.argsort(torch.diagonal(R), descending=True)
                        R = R[perm][:, perm]
                        perms[(s, j)] = perm
                    Hu[s][j] = hinv_upper(R)''', '''                    if s not in Hu:
                        Hu[s] = torch.empty((J, n, n), device="cpu" if half else dev)
                    Hu[s][j] = hinv_upper(R).to(Hu[s].device)''')
# GPTQ in chunks of jobs (memory) with the asymmetric grid
rep('''                Wst = torch.cat([W[name] for name in SITE_MATS[s]], 0).float()
                Wb = torch.stack([Wst[:, perms[(s, j)]] if (s, j) in perms else Wst for j in range(J)])
                Q = gptq_q(Wb, Hu.pop(s), bits, group, sym=False)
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
                        Q[j] = Qr
                G[s] = Q
                del Wst, Wb''', '''                Wst = torch.cat([W[name] for name in SITE_MATS[s]], 0).float()
                Hs = Hu.pop(s)
                JC = mc.get("gptq_chunk", J)
                Qs = []
                for j0 in range(0, J, JC):
                    j1 = min(J, j0 + JC)
                    Wb = Wst.unsqueeze(0).repeat(j1 - j0, 1, 1)
                    Qs.append(gptq_q(Wb, Hs[j0:j1].to(dev), bits, group, sym=False).half().cpu())
                    del Wb
                    torch.cuda.empty_cache()
                G[s] = torch.cat(Qs)
                del Wst, Hs, Qs''')
rep('''                for s in SITES:
                    Q = G[s][j]
                    sizes = [mods[name].weight.shape[0] for name in SITE_MATS[s]]''', '''                for s in SITES:
                    Q = G[s][j].to(dev).float()
                    sizes = [mods[name].weight.shape[0] for name in SITE_MATS[s]]''')
rep('''            Hu, perms, refC, lastC = {}, {}, {}, {}''', '''            Hu = {}''')

# ---- evaluation: FLORES with and without the start token, WikiText with and without it, Belebele for key variants
rep('''    enc = {l: [[start_id] + tok(t, add_special_tokens=False)["input_ids"] for t in texts[l]] for l in langs}''',
    '''    enc = {l: [[start_id] + tok(t, add_special_tokens=False)["input_ids"] for t in texts[l]] for l in langs}
    enc_nb = {l: [x[1:] for x in enc[l]] for l in langs}          # same passages, no start token''')
rep('''    enc_wt = [wids[i:i + 2048] for i in range(0, len(wids) - 2048 + 1, 2048)]''',
    '''    enc_wt = [wids[i:i + 2048] for i in range(0, len(wids) - 2048 + 1, 2048)]
    enc_wtb = [[start_id] + w[:-1] for w in enc_wt]''')
rep('''    t0 = time.time()
    bbase = eval_mc(model, encq, start_id, dev, cfg, amp, letters)
    timing["bele_base"] = time.time() - t0''', '''    base_nb = eval_nll(model, enc_nb, start_id, dev, cfg, amp=amp)
    t0 = time.time()
    bbase = eval_mc(model, encq, start_id, dev, cfg, amp, letters) if bscope else {l: np.zeros((0, 4)) for l in langs}
    timing["bele_base"] = time.time() - t0''')
rep('''        nll = {"base": {l: base_all[l].tolist() for l in enc_all}}
        bele = {"base": {l: bbase_all[l].tolist() for l in encq_all}}
        wins = enc_wt if phase == "full" else enc_wt[:2]
        wtpos = {"base": wt_positions(model, wins, dev, amp).tolist()}''', '''        full = phase == "full"
        e_nb = enc_nb if full else {l: enc_nb[l][:2] for l in langs}
        b_nb = base_nb if full else eval_nll(model, e_nb, start_id, dev, cfg, amp=amp)
        nll = {"base": {l: base_all[l].tolist() for l in enc_all}}
        nll_nb = {"base": {l: b_nb[l].tolist() for l in e_nb}}
        bele = {"base": {l: bbase_all[l].tolist() for l in encq_all}}
        wins = enc_wt if full else enc_wt[:2]
        winsb = enc_wtb if full else enc_wtb[:2]

        def wt_ppl():
            r1 = eval_nll(model, {"w": wins}, start_id, dev, cfg, amp=amp)["w"]
            r2 = eval_nll(model, {"w": winsb}, start_id, dev, cfg, amp=amp)["w"]
            return (float(2 ** (r1.sum() / sum(len(x) - 1 for x in wins))), float(2 ** (r2.sum() / sum(len(x) - 1 for x in winsb))))
        wt = {"base": wt_ppl()}''')
rep('''            wp = wt_positions(model, wins, dev, amp)
            wtpos[key] = wp.tolist()
            b0 = np.array(wtpos["base"])
            msg = "| WikiText-2 ppl %.2f (base %.2f); by position 0-511 %.2f, 512-1023 %.2f, 1024-2047 %.2f (base %.2f %.2f %.2f)" % (
                2 ** wp.mean(), 2 ** b0.mean(), 2 ** wp[:511].mean(), 2 ** wp[511:1023].mean(), 2 ** wp[1023:].mean(),
                2 ** b0[:511].mean(), 2 ** b0[511:1023].mean(), 2 ** b0[1023:].mean())
            if cfg["bele_scope"] == "all" or key in cfg["bele_scope"]:''', '''            rn = eval_nll(model, e_nb, start_id, dev, cfg, amp=amp)
            nll_nb[key] = {l: rn[l].tolist() for l in e_nb}
            Dn = {l: 100 * (rn[l].sum() - b_nb[l].sum()) / b_nb[l].sum() for l in e_nb}
            wt[key] = wt_ppl()
            msg = "| no-start-token mean %.2f | WikiText-2 ppl no-start %.2f start %.2f (base %.2f %.2f)" % (
                np.mean(list(Dn.values())), wt[key][0], wt[key][1], wt["base"][0], wt["base"][1])
            if key in bscope:''')
rep('''                msg = "| Belebele mean acc %.3f (base %.3f)" % (acc, acc0)''', '''                msg += " | Belebele mean acc %.3f (base %.3f)" % (acc, acc0)''')
rep('''                           qkeys=[list(k) for k in qkeys], wt_positions=wtpos,
                           passage_tokens={l: [len(x) for x in enc[l]] for l in langs})''', '''                           qkeys=[list(k) for k in qkeys], wikitext_ppl=wt, nll_bits_nostart=nll_nb,
                           passage_tokens={l: [len(x) for x in enc[l]] for l in langs})''')
rep('''            if amp and not all(np.isfinite(r[l]).all() for l in enc_all):
                r = eval_nll(model, enc_all, start_id, dev, cfg, amp=False)''', '''            if amp and not half and not all(np.isfinite(r[l]).all() for l in enc_all):
                r = eval_nll(model, enc_all, start_id, dev, cfg, amp=False)''')
# Gemma-2 caps its logits; apply the same cap when we call lm_head directly
rep('''        with torch.autocast("cuda", dtype=torch.float16, enabled=bool(amp)):
            lg = model.lm_head(h[:, c0:c1])
        lp = torch.log_softmax(lg.float(), dim=-1)''', '''        with torch.autocast("cuda", dtype=torch.float16, enabled=bool(amp)):
            lg = model.lm_head(h[:, c0:c1])
        lg = softcap(model, lg.float())
        lp = torch.log_softmax(lg, dim=-1)''')
rep('''        lg = model.lm_head(h[torch.arange(len(idx), device=dev), last])
    return torch.log_softmax(lg.float()[:, letters], -1).cpu().numpy()''', '''        lg = model.lm_head(h[torch.arange(len(idx), device=dev), last])
    lg = softcap(model, lg.float())
    return torch.log_softmax(lg[:, letters], -1).cpu().numpy()''')
rep('''def run_batched(fn, seqs, bs, budget, width):''', '''def softcap(model, lg):
    c = getattr(model.config, "final_logit_softcapping", None)
    return c * torch.tanh(lg / c) if c else lg


def run_batched(fn, seqs, bs, budget, width):''')
# main: models from MODELS; first model failure not fatal
rep('''            if mi == 0:
                raise
''', "")
rep('''    tok = AutoTokenizer.from_pretrained(cfg["models"][0]["name"])''', '''    cfg["models"] = MODELS
    tok = AutoTokenizer.from_pretrained(cfg["models"][0]["name"])''')
rep('''    need = cfg["n_en"] if l == "en" else (cfg["n_core"] if l in core else cfg["n_extra"])
        try:
            _, used = token_windows(tok, wiki_texts(l), need + 2, cfg["seq_len"])''', '''    need = (cfg["n_en"] if l == "en" else (cfg["n_core"] if l in core else cfg["n_extra"])) * 3
        try:
            _, used = token_windows(tok, wiki_texts(l), need + 2, cfg["seq_len"])''')
open("final/final_resident.py", "w", encoding="utf-8").write(s)
print("ok")
