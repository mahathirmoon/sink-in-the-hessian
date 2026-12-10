s = open("kernel8/run.py", encoding="utf-8").read()


def rep(a, b, cnt=1):
    global s
    assert s.count(a) == cnt, (s.count(a), a[:90])
    s = s.replace(a, b)


s = s[s.index("import os"):]
s = ("# Experiment M3: choosing GPTQ damping automatically. Damping = shrinkage of the calibration covariance toward the\n"
     "# identity. Selectors: fixed d (0.01, 0.1), Ledoit-Wolf shrinkage per site with token or sequence-block samples, and\n"
     "# held-out English output error over a grid (fit on one half of the sequences, score on the other).\n"
     "# English-only and balanced 21-language calibration, sequential GPTQ, 21 languages (BPB) plus WikiText-2 perplexity.\n"
     "# Also checks our GPTQ against the reference IST-DASLab implementation on layer 0.\n" + s)
rep('''    models=[
        dict(name="Qwen/Qwen3-4B-Base", tag="Qwen-4B", half=True),
        dict(name="unsloth/Llama-3.2-3B", tag="Llama-3B", half=True),
    ],
    jobs=[["EN", 0.01], ["EN", 0.25], ["EN", 1.0], ["BAL21", 0.01], ["BAL21", 0.25]],''',
    '''    models=[
        dict(name="unsloth/Llama-3.2-1B", tag="Llama-1B", half=False),
        dict(name="Qwen/Qwen3-0.6B-Base", tag="Qwen-0.6B", half=False),
        dict(name="Qwen/Qwen3-1.7B-Base", tag="Qwen-1.7B", half=False),
    ],
    jobs=[["EN", "d", 0.01], ["EN", "d", 0.1], ["EN", "lwtok", 0], ["EN", "lwblk", 0], ["EN", "cv", 0],
          ["BAL21", "d", 0.01], ["BAL21", "lwblk", 0]],
    cv_grid=[0.01, 0.03, 0.1, 0.3, 1.0],
    wt2_len=2048,''')
rep('''    bele_scope=["base", "rtn", "gptq|EN|0.01", "gptq|EN|0.25", "gptq|EN|1", "gptq|BAL21|0.01", "gptq|BAL21|0.25"],''',
    '''    bele_scope=[],''')
rep("n_bele=100, bs=4, eval_bs=16, tok_budget=8000,", "n_bele=0, bs=8, eval_bs=16, tok_budget=12000,")
rep('''def jkey(j):
    return "%s|%g" % (j[0], j[1])''', '''def jkey(j):
    return "%s|%s" % (j[0], ("d%g" % j[2]) if j[1] == "d" else j[1])''')

# ---- CovAcc with Ledoit-Wolf statistics
rep('''    def __init__(self, mode, n_parts):
        self.mode, self.n_parts, self.T, self.acc = mode, n_parts, None, None

    def add(self, x):
        g = x.T @ x
        self.T = g if self.T is None else self.T + g

    def flush(self):
        if self.T is None:
            return
        t = self.T.double()
        t = norm_tr(t) if self.mode == "bal" else t
        self.acc = t if self.acc is None else self.acc + t
        self.T = None

    def matrix(self, lam):
        self.flush()
        return reg(self.acc / self.n_parts if self.mode == "bal" else norm_tr(self.acc), lam)''',
    '''    def __init__(self, mode, n_parts):
        self.mode, self.n_parts, self.T, self.acc = mode, n_parts, None, None
        self.x4 = self.g2 = 0.0
        self.N = self.Bn = self.L = 0
        self.term_tok = self.term_blk = 0.0

    def add(self, x, seqs=None):
        """x: (tokens, n). seqs: the same tokens as (sequences, T, n), for sequence-block Ledoit-Wolf statistics."""
        g = x.T @ x
        self.T = g if self.T is None else self.T + g
        self.x4 += float(x.pow(2).sum(1).double().pow(2).sum())
        self.N += x.shape[0]
        if seqs is not None:
            G = torch.bmm(seqs, seqs.transpose(1, 2))           # ||X_b^T X_b||_F = ||X_b X_b^T||_F
            self.g2 += float(G.double().pow(2).sum())
            self.Bn += seqs.shape[0]

    def flush(self):
        if self.T is None:
            return
        t = self.T.double()
        tr = float(t.trace())
        Sh = t / tr
        s2 = float((Sh * Sh).sum())
        # variance of this part's trace-one mean estimator, with tokens or with whole sequences as samples
        self.term_tok += self.x4 / tr ** 2 - s2 / self.N
        if self.Bn:
            self.term_blk += self.g2 / tr ** 2 - s2 / self.Bn
        self.L += 1
        self.x4 = self.g2 = 0.0
        self.N = self.Bn = 0
        t = Sh if self.mode == "bal" else t
        self.acc = t if self.acc is None else self.acc + t
        self.T = None

    def chat(self):
        self.flush()
        return self.acc / self.n_parts if self.mode == "bal" else norm_tr(self.acc)

    def matrix(self, lam):
        return reg(self.chat(), lam)

    def lw(self, kind):
        """Ledoit-Wolf shrinkage intensity toward (tr/n) I for the trace-one matrix."""
        C = self.chat()
        n = C.shape[0]
        d2 = float((C * C).sum()) - 1.0 / n
        b2 = (self.term_tok if kind == "tok" else self.term_blk) / self.L ** 2
        return float(min(max(b2 / d2, 0.0), 1.0)), b2, d2''')

# ---- job tuples
rep("    lams = [d / (1 + d) for _, d in jobs]", "    lams = [(j[2] / (1 + j[2])) if j[1] == \"d\" else None for j in jobs]")
rep("    for c, _ in jobs:\n        mode, parts = spec[c]", "    for c, *_ in jobs:\n        mode, parts = spec[c]")
rep("    log(tag, \"jobs\", [(jkey(j), len(p), round(lm, 4)) for j, p, lm in zip(jobs, job_part, lams)])",
    "    log(tag, \"jobs\", [(jkey(j), len(p)) for j, p in zip(jobs, job_part)])")

# ---- pass 1: fold accumulators for the held-out selector, block statistics
rep('''            Hu = {}
            for j in range(J):
                t0 = time.time()
                st, part = streams[j], job_part[j]
                acc = {s: CovAcc(job_mode[j], job_np[j]) for s in SITES}
                cp = part[0]''', '''            Hu = {}
            for j in range(J):
                t0 = time.time()
                st, part = streams[j], job_part[j]
                acc = {s: CovAcc(job_mode[j], job_np[j]) for s in SITES}
                cva = {s: (CovAcc("mix", 1), CovAcc("mix", 1)) for s in SITES} if jobs[j][1] == "cv" else None
                cp = part[0]''')
rep('''                        for s in SITES:
                            X = cur[s][r:e].float()
                            acc[s].add(X.reshape(-1, X.shape[-1]))
                        r = e''', '''                        for s in SITES:
                            X = cur[s][r:e].float()
                            acc[s].add(X.reshape(-1, X.shape[-1]), X)
                            if cva is not None:
                                fold = (torch.arange(r, e) + i) % 2
                                for f in (0, 1):
                                    Xf = X[(fold == f).to(X.device)]
                                    if Xf.shape[0]:
                                        cva[s][f].add(Xf.reshape(-1, Xf.shape[-1]))
                        r = e''')
rep('''                for s in SITES:
                    R = acc[s].matrix(lams[j]).float()
                    n = R.shape[0]''', '''                for s in SITES:
                    kind = jobs[j][1]
                    info = {}
                    if kind == "d":
                        lam = lams[j]
                    elif kind in ("lwtok", "lwblk"):
                        lam, b2, d2 = acc[s].lw("tok" if kind == "lwtok" else "blk")
                        info = dict(b2=b2, d2=d2)
                    else:
                        lam, errs = cv_select(s, cva[s], W)
                        info = dict(errs=errs)
                    lamsel.append(dict(layer=li, site=s, job=j, lam=lam, phase=phase, **info))
                    if phase == "smoke" and li == 0 and j == 0:
                        refC[s] = acc[s].chat().float()
                    R = acc[s].matrix(lam).float()
                    n = R.shape[0]''')
rep('''                    Hu[s][j] = hinv_upper(R).to(Hu[s].device)
                    del R
                    acc[s] = None
                del acc''', '''                    Hu[s][j] = hinv_upper(R).to(Hu[s].device)
                    del R
                    acc[s] = None
                del acc, cva''')
rep('''        for li in range(n_proc):
            layer = layers[li]
            mods = get_mods(layer)
            W = {k: orig[li][k].to(dev) for k in mods}''', '''        refC = {}

        def cv_select(s, folds, W):
            """Fit GPTQ on fold A at every grid damping; pick the one with the lowest output error on fold B."""
            CA, CB = folds[0].chat().float(), folds[1].chat().float()
            grid = cfg["cv_grid"]
            H = torch.stack([hinv_upper(reg(CA, d / (1 + d))) for d in grid])
            Wst = torch.cat([W[name] for name in SITE_MATS[s]], 0).float()
            codes, sc, ze = gptq_b(Wst, H, bits, group)
            errs = []
            for g in range(len(grid)):
                dW = Wst - dequant(codes[g], sc[g], ze[g], group)
                errs.append(float(((dW @ CB) * dW).sum()))
            del H, codes, sc, ze, Wst
            d = grid[int(np.argmin(errs))]
            return d / (1 + d), errs

        def ref_check(s, Wst, Q):
            try:
                if not os.path.exists("/tmp/gptqref"):
                    subprocess.run(["git", "clone", "-q", "https://github.com/IST-DASLab/gptq", "/tmp/gptqref"], check=True)
                if "/tmp/gptqref" not in sys.path:
                    sys.path.insert(0, "/tmp/gptqref")
                from gptq import GPTQ
                from quant import Quantizer
                lin = nn.Linear(Wst.shape[1], Wst.shape[0], bias=False).to(dev)
                lin.weight.data = Wst.float().clone()
                g = GPTQ(lin)
                g.H = refC[s].clone()
                g.nsamples = 1
                g.quantizer = Quantizer()
                g.quantizer.configure(bits, perchannel=True, sym=False, mse=False)
                g.fasterquant(blocksize=128, percdamp=0.01, groupsize=group, actorder=False)
                ref = lin.weight.data.float()
                log(tag, "REFERENCE CHECK site", s, "max abs diff %.3g" % float((ref - Q).abs().max()),
                    "| diff / quantization error %.3g" % float((ref - Q).norm() / (ref - Wst.float()).norm()),
                    "| identical fraction %.4f" % float((ref == Q).float().mean()))
                del lin, g
            except Exception as ex:
                log(tag, "REFERENCE CHECK failed", repr(ex)[:300])

        for li in range(n_proc):
            layer = layers[li]
            mods = get_mods(layer)
            W = {k: orig[li][k].to(dev) for k in mods}''')
rep('''            for s in SITES:
                Wst = torch.cat([W[name] for name in SITE_MATS[s]], 0)
                G[s] = gptq_b(Wst, Hu.pop(s).to(dev), bits, group)
                del Wst''', '''            for s in SITES:
                Wst = torch.cat([W[name] for name in SITE_MATS[s]], 0)
                G[s] = gptq_b(Wst, Hu.pop(s).to(dev), bits, group)
                if s in refC and li == 0 and jobs[0] == ("EN", "d", 0.01):
                    ref_check(s, Wst, dequant(G[s][0][0], G[s][1][0], G[s][2][0], group))
                del Wst''')
rep('''    def pipeline(n_proc, enc_all, base_all, encq_all, bbase_all, phase):''', '''    lamsel = []

    def pipeline(n_proc, enc_all, base_all, encq_all, bbase_all, phase):''')
rep('''            nll[key] = {l: r[l].tolist() for l in enc_all}
            D = {l: 100 * (r[l].sum() - base_all[l].sum()) / base_all[l].sum() for l in enc_all}
            msg = ""''', '''            nll[key] = {l: r[l].tolist() for l in enc_all}
            D = {l: 100 * (r[l].sum() - base_all[l].sum()) / base_all[l].sum() for l in enc_all}
            wbits = eval_nll(model, wenc0, start_id, dev, cfg, amp=amp)["wt2"]
            wt2[key] = float(2 ** (wbits.sum() / sum(len(x) - 1 for x in wenc0["wt2"])))
            msg = "| WikiText-2 ppl %.3f (base %.3f)" % (wt2[key], wt2["base"])''')
rep('''        nll = {"base": {l: base_all[l].tolist() for l in enc_all}}
        bele = {"base": {l: bbase_all[l].tolist() for l in encq_all}}''', '''        nll = {"base": {l: base_all[l].tolist() for l in enc_all}}
        bele = {"base": {l: bbase_all[l].tolist() for l in encq_all}}
        wenc0 = {"wt2": enc_wt if phase == "full" else enc_wt[:2]}
        wb0 = eval_nll(model, wenc0, start_id, dev, cfg, amp=amp)["wt2"]
        wt2 = {"base": float(2 ** (wb0.sum() / sum(len(x) - 1 for x in wenc0["wt2"])))}''')
rep('''                           bytes={l: nbytes[l].tolist() for l in langs}, nll_bits=nll, bele=bele, bele_gold=gold,
                           qkeys=[list(k) for k in qkeys])''', '''                           bytes={l: nbytes[l].tolist() for l in langs}, nll_bits=nll, bele=bele, bele_gold=gold,
                           qkeys=[list(k) for k in qkeys], wt2_ppl=wt2,
                           lam_selected=[x for x in lamsel if x["phase"] == "full"])''')
rep('''    gold = {l: [bq[l][k][3] for k in qkeys] for l in langs}
''', '''    gold = {l: [bq[l][k][3] for k in qkeys] for l in langs}
    wids = tok(WT2_TEXT[0], add_special_tokens=False)["input_ids"]
    L_ = cfg["wt2_len"]
    enc_wt = [wids[i:i + L_] for i in range(0, len(wids) - L_ + 1, L_)]
    log(tag, "WikiText-2 windows", len(enc_wt))
''')
rep('''    log("data done", round(time.time() - t_start), "s; common questions", len(qcommon))''',
    '''    log("data done", round(time.time() - t_start), "s; common questions", len(qcommon))
    from datasets import load_dataset
    WT2_TEXT.append("\\n\\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"]))''')
rep('''GQDIR = "/tmp/gq"''', '''GQDIR = "/tmp/gq"
WT2_TEXT = []''')
open("kernel14/run.py", "w", encoding="utf-8").write(s)
print("ok")
