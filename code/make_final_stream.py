"""Builds final_stream.py (7-8B models, weights streamed from the CPU) from the tested M4 kernel."""
s = open("kernel16/run.py", encoding="utf-8").read()


def rep(a, b, cnt=1):
    global s
    assert s.count(a) == cnt, (s.count(a), a[:100])
    s = s.replace(a, b)


s = s[s.index("import os"):]
s = ("# FINAL PIPELINE (streaming engine, 7-8B). Same grid as the resident engine (language x start-token format x damping,\n"
     "# calibration draws) for base models; for instruct models also the released GPTQ checkpoint and X->English\n"
     "# translation (chrF). Evaluation: FLORES BPB with and without the start token, WikiText-2 with and without it,\n"
     "# Belebele for the key variants.\n" + s)
a = s[s.index("MODEL = dict("):s.index("CFG = dict(")]
s = s.replace(a, "MODEL = MODEL_HERE\n")
rep('''    jobs=[["EN", 0.1], ["BAL21", 0.1]],
    sym=True,''', '''    jobs=[],''')
rep("n_bele=200, bs=4,", "n_bele=300, bs=4,")
rep('''def jkey(j):
    return "%s|%g" % (j[0], j[1])''', '''def jkey(j):
    return "%s|%g|%s|d%d" % (j[0], j[1], j[2], j[3])''')

# ---- jobs with draws and start-token format
rep('''    windows = {}
    for l in langs:
        need = cfg["n_en"] if l == "en" else (cfg["n_core"] if l in core else cfg["n_extra"])
        try:''', '''    jobs_cfg = [tuple(j) for j in mc["jobs"]]
    ndraw = max(j[3] for j in jobs_cfg) + 1
    bscope = mc.get("bele_scope", [])
    windows = {}
    for l in langs:
        need = (cfg["n_en"] if l == "en" else (cfg["n_core"] if l in core else cfg["n_extra"])) * ndraw
        try:''')
rep('''    jobs = [tuple(j) for j in cfg["jobs"] if j[0] in spec]
    J = len(jobs)
    lams = [d / (1 + d) for _, d in jobs]
    job_ids, job_part, job_mode, job_np = [], [], [], []
    for c, _ in jobs:
        mode, parts = spec[c]
        ids, part = [], []
        for pi, (l, a, b) in enumerate(parts):
            ids += windows[l][a:b]''', '''    jobs = [j for j in jobs_cfg if j[0] in spec]
    J = len(jobs)
    lams = [j[1] / (1 + j[1]) for j in jobs]
    job_ids, job_part, job_mode, job_np = [], [], [], []
    for jb in jobs:
        c, dr = jb[0], jb[3]
        mode, parts = spec[c]
        ids, part = [], []
        for pi, (l, a, b) in enumerate(parts):
            off = (b - a) * dr
            ws = windows[l][a + off:b + off]
            if jb[2] == "bos":
                ws = [[start_id] + w[:-1] for w in ws]
            ids += ws''')
rep('''    letters = []
    for L in "ABCD":
        ids = tok(" " + L, add_special_tokens=False)["input_ids"]
        assert len(ids) == 1, (L, ids)
        letters.append(ids[0])''', '''    letters = []
    for L in "ABCD":
        ids = tok(" " + L, add_special_tokens=False)["input_ids"]
        assert len(ids) == 1, (L, ids)
        letters.append(ids[0])
    trans = None
    if mc.get("translate"):
        tl_langs = [l for l in langs if l != "en"]
        tlinks = links[:mc.get("n_translate", 30)]
        trans = dict(src=[(LNAMES[l], unicodedata.normalize("NFC", passages[l][k]).strip(), l, i) for l in tl_langs for i, k in enumerate(tlinks)],
                     ref=[unicodedata.normalize("NFC", passages["en"][k]).strip() for k in tlinks])''')

# ---- released checkpoint only when given; grid symmetric only to match a released checkpoint
rep('''    global REL
    REL = Released(mc["gptq"])
    log(tag, "released checkpoint config", REL.qcfg)
    SYM[0] = bool(REL.qcfg.get("sym", True))
    assert int(REL.qcfg.get("bits", 4)) == bits and int(REL.qcfg.get("group_size", 128)) == group
    errs = {}''', '''    global REL
    REL = None
    SYM[0] = False
    if mc.get("gptq"):
        REL = Released(mc["gptq"])
        log(tag, "released checkpoint config", REL.qcfg)
        SYM[0] = bool(REL.qcfg.get("sym", True))
        assert int(REL.qcfg.get("bits", 4)) == bits and int(REL.qcfg.get("group_size", 128)) == group
    errs = {}''')
rep('''    for off in (0, 1):
        REL.offset = off''', '''    for off in ((0, 1) if REL is not None else ()):
        REL.offset = off''')
rep('''    REL.offset = 0 if np.mean(errs[0]) < np.mean(errs[1]) else 1
    log(tag, "zero-point offset check (relative weight error per linear):", errs, "-> offset", REL.offset)''',
    '''    if REL is not None:
        REL.offset = 0 if np.mean(errs[0]) < np.mean(errs[1]) else 1
        log(tag, "zero-point offset check (relative weight error per linear):", errs, "-> offset", REL.offset)''')
rep('''        variants = [("rel", None, "released"), ("rtn", None, "rtn")] + [("gptq", j, "gptq|" + jkey(jobs[j])) for j in range(J)]''',
    '''        variants = ([("rel", None, "released")] if REL is not None else []) + ([("rtn", None, "rtn")] if mc.get("rtn", True) else []) \\
            + [("gptq", j, "gptq|" + jkey(jobs[j])) for j in range(J)]''')

# ---- evaluation additions
rep('''    enc = {l: [[start_id] + tok(t, add_special_tokens=False)["input_ids"] for t in texts[l]] for l in langs}''',
    '''    enc = {l: [[start_id] + tok(t, add_special_tokens=False)["input_ids"] for t in texts[l]] for l in langs}
    enc_nb = {l: [x[1:] for x in enc[l]] for l in langs}
    wids = tok(WT2_TEXT[0], add_special_tokens=False)["input_ids"]
    enc_wt = [wids[i:i + 2048] for i in range(0, len(wids) - 2048 + 1, 2048)][:mc.get("n_wt", 60)]
    enc_wtb = [[start_id] + w[:-1] for w in enc_wt]''')
rep('''    t0 = time.time()
    bbase = eval_mc(model, encq, start_id, dev, cfg, amp, letters)
    timing["bele_base"] = time.time() - t0''', '''    base_nb = eval_nll(model, enc_nb, start_id, dev, cfg, amp=amp)
    wt_base = (eval_nll(model, {"w": enc_wt}, start_id, dev, cfg, amp=amp)["w"], eval_nll(model, {"w": enc_wtb}, start_id, dev, cfg, amp=amp)["w"])
    t0 = time.time()
    bbase = eval_mc(model, encq, start_id, dev, cfg, amp, letters) if "base" in bscope else {l: np.zeros((0, 4)) for l in langs}
    timing["bele_base"] = time.time() - t0''')
rep('''        nll = {"base": {l: base_all[l].tolist() for l in enc_all}}
        bele = {"base": {l: bbase_all[l].tolist() for l in encq_all}}
        t0 = time.time()
        for vi, (kind, j, key) in enumerate(variants):
            apply(kind, j)
            r = eval_nll(model, enc_all, start_id, dev, cfg, amp=amp)
            nll[key] = {l: r[l].tolist() for l in enc_all}
            D = {l: 100 * (r[l].sum() - base_all[l].sum()) / base_all[l].sum() for l in enc_all}
            b = eval_mc(model, encq_all, start_id, dev, cfg, amp, letters)
            bele[key] = {l: b[l].tolist() for l in encq_all}
            acc = np.mean([np.mean(b[l].argmax(1) == np.array(gold[l][:len(b[l])])) for l in encq_all])
            acc0 = np.mean([np.mean(bbase_all[l].argmax(1) == np.array(gold[l][:len(b[l])])) for l in encq_all])
            log(tag, phase, "%-18s" % key, " ".join("%s=%6.2f" % (l, D[l]) for l in core),
                "| worst=%.2f mean=%.2f (%d langs) | Belebele mean acc %.3f (base %.3f) | %ds"
                % (max(D.values()), np.mean(list(D.values())), len(D), acc, acc0, time.time() - t0))''', '''        full = phase == "full"
        e_nb = enc_nb if full else {l: enc_nb[l][:2] for l in langs}
        b_nb = base_nb if full else None
        wins, winsb = (enc_wt, enc_wtb) if full else (enc_wt[:2], enc_wtb[:2])

        def wt_ppl(r1, r2):
            return (float(2 ** (r1.sum() / sum(len(x) - 1 for x in wins))), float(2 ** (r2.sum() / sum(len(x) - 1 for x in winsb))))
        if not full:
            set_base()
            b_nb = eval_nll(model, e_nb, start_id, dev, cfg, amp=amp)
            wb = (eval_nll(model, {"w": wins}, start_id, dev, cfg, amp=amp)["w"], eval_nll(model, {"w": winsb}, start_id, dev, cfg, amp=amp)["w"])
            all_mode(SLinear.set_cpu)
        else:
            wb = wt_base
        nll = {"base": {l: base_all[l].tolist() for l in enc_all}}
        nll_nb = {"base": {l: b_nb[l].tolist() for l in e_nb}}
        bele = {"base": {l: bbase_all[l].tolist() for l in encq_all}}
        wt = {"base": wt_ppl(*wb)}
        chrf = {}
        t0 = time.time()
        for vi, (kind, j, key) in enumerate(variants):
            apply(kind, j)
            r = eval_nll(model, enc_all, start_id, dev, cfg, amp=amp)
            nll[key] = {l: r[l].tolist() for l in enc_all}
            D = {l: 100 * (r[l].sum() - base_all[l].sum()) / base_all[l].sum() for l in enc_all}
            rn = eval_nll(model, e_nb, start_id, dev, cfg, amp=amp)
            nll_nb[key] = {l: rn[l].tolist() for l in e_nb}
            Dn = {l: 100 * (rn[l].sum() - b_nb[l].sum()) / b_nb[l].sum() for l in e_nb}
            wt[key] = wt_ppl(eval_nll(model, {"w": wins}, start_id, dev, cfg, amp=amp)["w"], eval_nll(model, {"w": winsb}, start_id, dev, cfg, amp=amp)["w"])
            msg = "| no-start mean %.2f | WikiText-2 no-start %.2f start %.2f (base %.2f %.2f)" % (
                np.mean(list(Dn.values())), wt[key][0], wt[key][1], wt["base"][0], wt["base"][1])
            if key in bscope:
                b = eval_mc(model, encq_all, start_id, dev, cfg, amp, letters)
                bele[key] = {l: b[l].tolist() for l in encq_all}
                acc = np.mean([np.mean(b[l].argmax(1) == np.array(gold[l][:len(b[l])])) for l in encq_all])
                msg += " | Belebele mean acc %.3f" % acc
            if trans is not None:
                src = trans["src"] if full else [x for x in trans["src"] if x[3] < 1][:4]
                hyp = translate(model, tok, src, dev)
                per = {}
                for (ln, _, l, i), h in zip(src, hyp):
                    per.setdefault(l, []).append(chrf_score(h, trans["ref"][i]))
                chrf[key] = dict(per_lang={l: float(np.mean(v)) for l, v in per.items()}, samples=hyp[:5])
                msg += " | chrF mean %.1f" % np.mean([np.mean(v) for v in per.values()])
            log(tag, phase, "%-22s" % key, " ".join("%s=%6.2f" % (l, D[l]) for l in core),
                "| worst=%.2f mean=%.2f (%d langs) %s | %ds" % (max(D.values()), np.mean(list(D.values())), len(D), msg, time.time() - t0))''')
rep('''                           bytes={l: nbytes[l].tolist() for l in langs}, nll_bits=nll, bele=bele, bele_gold=gold,
                           qkeys=[list(k) for k in qkeys])''', '''                           bytes={l: nbytes[l].tolist() for l in langs}, nll_bits=nll, bele=bele, bele_gold=gold,
                           qkeys=[list(k) for k in qkeys], nll_bits_nostart=nll_nb, wikitext_ppl=wt, chrf=chrf)''')

# ---- translation helpers and WikiText text
rep('''class Stop(Exception):
    pass


def run_model(''', '''LNAMES = {"en": "English", "ru": "Russian", "hi": "Hindi", "bn": "Bengali", "sw": "Swahili", "zh": "Chinese", "es": "Spanish",
          "fr": "French", "de": "German", "ja": "Japanese", "ar": "Arabic", "ko": "Korean", "tr": "Turkish", "vi": "Vietnamese",
          "th": "Thai", "id": "Indonesian", "fa": "Persian", "ur": "Urdu", "ta": "Tamil", "te": "Telugu", "yo": "Yoruba"}


def chrf_score(hyp, ref, n=6, beta=2.0):
    """chrF (character n-grams 1..6, beta 2, whitespace removed), as in sacreBLEU's default chrF."""
    import collections
    h, r = hyp.replace(" ", ""), ref.replace(" ", "")
    ps, rs = [], []
    for k in range(1, n + 1):
        hc = collections.Counter(h[i:i + k] for i in range(len(h) - k + 1))
        rc = collections.Counter(r[i:i + k] for i in range(len(r) - k + 1))
        m = sum((hc & rc).values())
        if sum(hc.values()) > 0:
            ps.append(m / sum(hc.values()))
        if sum(rc.values()) > 0:
            rs.append(m / sum(rc.values()))
    if not ps or not rs:
        return 0.0
    p, rr = np.mean(ps), np.mean(rs)
    return 0.0 if p + rr == 0 else float(100 * (1 + beta ** 2) * p * rr / (beta ** 2 * p + rr))


@torch.no_grad()
def translate(model, tok, src, dev, bs=16, max_new=200):
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    out = []
    for b0 in range(0, len(src), bs):
        msgs = [[{"role": "user", "content": "Translate the following %s text into English. Reply with the English translation only.\\n\\n%s" % (ln, t)}]
                for ln, t, _, _ in src[b0:b0 + bs]]
        texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        e = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            g = model.generate(**e, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        out += [x.strip() for x in tok.batch_decode(g[:, e["input_ids"].shape[1]:], skip_special_tokens=True)]
    return out


class Stop(Exception):
    pass


def run_model(''')
rep('''GQDIR = "/tmp/gq"''', '''GQDIR = "/tmp/gq"
WT2_TEXT = []''')
rep('''    log("data done", round(time.time() - t_start), "s; common questions", len(qcommon))''', '''    log("data done", round(time.time() - t_start), "s; common questions", len(qcommon))
    from datasets import load_dataset
    WT2_TEXT.append("\\n\\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"]))''')
rep('''    for l in core + cfg["extra"]:
        need = cfg["n_en"] if l == "en" else (cfg["n_core"] if l in core else cfg["n_extra"])
        try:
            _, used = token_windows(tok, wiki_texts(l), need + 2, cfg["seq_len"])''', '''    for l in core + cfg["extra"]:
        need = (cfg["n_en"] if l == "en" else (cfg["n_core"] if l in core else cfg["n_extra"])) * 3
        try:
            _, used = token_windows(tok, wiki_texts(l), need + 2, cfg["seq_len"])''')
open("final/final_stream.py", "w", encoding="utf-8").write(s)
print("ok")
