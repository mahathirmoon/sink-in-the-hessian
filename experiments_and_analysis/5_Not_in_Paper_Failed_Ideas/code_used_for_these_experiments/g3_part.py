# ----------------------------------------------------------------------------- G3: Riemannian calibration-deployment distance
G3MODELS = [("Qwen/Qwen3-0.6B-Base", "Qwen3-0.6B"), ("unsloth/Llama-3.2-1B", "Llama-3.2-1B"), ("Qwen/Qwen3-1.7B-Base", "Qwen3-1.7B"),
            ("unsloth/gemma-2-2b", "Gemma-2-2B"), ("unsloth/Llama-3.2-3B", "Llama-3.2-3B"), ("Qwen/Qwen3-4B-Base", "Qwen3-4B"),
            ("mistralai/Mistral-7B-v0.1", "Mistral-7B"), ("unsloth/Meta-Llama-3.1-8B", "Llama-3.1-8B")]
ALL = ["en", "ru", "hi", "bn", "sw", "zh", "es", "fr", "de", "ja", "ar", "ko", "tr", "vi", "th", "id", "fa", "ur", "ta", "te", "yo"]
N_EN, N_PER, N_PASS, DAMPS = 160, 8, 60, (0.01, 0.1)


def load_part(name, dev, upto):
    """Embedding and decoder layers 0..upto on the GPU (fp16 linears, fp32 norms/embeddings/residual)."""
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16, low_cpu_mem_usage=True).eval()
    inner = model.model
    nL = len(inner.layers)
    keep = min(nL, upto + 1)
    inner.layers = nn.ModuleList(list(inner.layers)[:keep])
    for _, mod in inner.named_modules():
        if "norm" in type(mod).__name__.lower() or isinstance(mod, nn.Embedding):
            mod.float()
    inner.to(dev)
    for p in inner.parameters():
        p.requires_grad_(False)
    start = tok.bos_token_id if tok.bos_token_id is not None else tok.convert_tokens_to_ids("<|endoftext|>")
    del model
    gc.collect()
    return tok, inner, start, nL


@torch.no_grad()
def covs(inner, seqs, layers_sel, dev, bs, part=None):
    """Trace-one covariance of the attention input (q_proj input) at each selected layer.
    If `part` (language per sequence) is given, the per-language trace-one covariances are averaged (balanced)."""
    cur = {}
    hooks = [inner.layers[li].self_attn.q_proj.register_forward_pre_hook(lambda m, i, li=li: cur.__setitem__(li, i[0].detach().float()))
             for li in layers_sel]
    acc = {}
    for b0 in range(0, len(seqs), bs):
        batch = seqs[b0:b0 + bs]
        T = max(len(s) for s in batch)
        inp = torch.zeros((len(batch), T), dtype=torch.long)
        att = torch.zeros((len(batch), T), dtype=torch.long)
        for r, s in enumerate(batch):
            inp[r, :len(s)] = torch.tensor(s)
            att[r, :len(s)] = 1
        with torch.autocast("cuda", dtype=torch.float16):
            inner(input_ids=inp.to(dev), attention_mask=att.to(dev), use_cache=False)
        m = att.to(dev).bool()
        for li, X in cur.items():
            for r in range(len(batch)):
                g = part[b0 + r] if part is not None else 0
                Xv = X[r][m[r]]
                k = (li, g)
                acc[k] = Xv.T @ Xv if k not in acc else acc[k] + Xv.T @ Xv
        cur.clear()
    for h in hooks:
        h.remove()
    out = {}
    for li in layers_sel:
        mats = [norm_tr(v.double()) for (l2, g), v in acc.items() if l2 == li]
        out[li] = (sum(mats) / len(mats)).float()
    return out


def geom_stats(Rcal, Cdep):
    """Generalized eigenvalues mu of (C_dep, R_cal): affine-invariant Riemannian distance sqrt(sum log^2 mu),
    kappa-bar = mean mu, and the largest mu."""
    L = safe_chol(Rcal)
    Li = torch.linalg.solve_triangular(L, torch.eye(L.shape[0], device=L.device), upper=False)
    M = Li @ Cdep @ Li.T
    mu = torch.linalg.eigvalsh((M + M.T) / 2).clamp(min=1e-12)
    lm = torch.log(mu.double())
    return dict(riem=float(torch.sqrt((lm ** 2).sum())), kbar=float(mu.mean()), mu_max=float(mu.max()), logdet=float(lm.sum()))


def run_g3(name, tag, dev, texts, flores):
    t0 = time.time()
    from transformers import AutoConfig
    nL = AutoConfig.from_pretrained(name).num_hidden_layers
    layers_sel = sorted(set([1, nL // 4, nL // 2]))
    tok, inner, start, _ = load_part(name, dev, max(layers_sel))
    bs = 4
    # calibration sets: English 160 x 512, balanced 21 x 8 x 512; mid-text windows or start-token windows
    win = {}
    for l in ALL:
        need = N_EN if l == "en" else N_PER
        win[l], _ = token_windows(tok, texts[l], need, 512)
    bal = [w for l in ALL for w in win[l][:N_PER]]
    part = [i for i, l in enumerate(ALL) for _ in range(N_PER)]
    cal = {("EN", "mid"): covs(inner, win["en"], layers_sel, dev, bs),
           ("EN", "bos"): covs(inner, [[start] + w[:-1] for w in win["en"]], layers_sel, dev, bs),
           ("BAL21", "mid"): covs(inner, bal, layers_sel, dev, bs, part),
           ("BAL21", "bos"): covs(inner, [[start] + w[:-1] for w in bal], layers_sel, dev, bs, part)}
    log(tag, "calibration covariances done", round(time.time() - t0), "s")
    rows = []
    for l in ALL:
        seqs_b = [[start] + tok(p, add_special_tokens=False)["input_ids"] for p in flores[l]]
        dep = {"bos": covs(inner, seqs_b, layers_sel, dev, 1), "nostart": covs(inner, [s[1:] for s in seqs_b], layers_sel, dev, 1)}
        for (c, cf), C in cal.items():
            for d in DAMPS:
                lam = d / (1 + d)
                for df, D in dep.items():
                    st = [geom_stats(reg(C[li], lam), reg(D[li], 1e-4)) for li in layers_sel]
                    rows.append(dict(lang=l, cal=c, cal_format=cf, damp=d, dep_format=df,
                                     riem=float(np.mean([x["riem"] for x in st])), kbar=float(np.mean([x["kbar"] for x in st])),
                                     mu_max=float(np.mean([x["mu_max"] for x in st])), logdet=float(np.mean([x["logdet"] for x in st])),
                                     per_layer=st))
        log(tag, l, "done", round(time.time() - t0), "s")
    json.dump(dict(model=name, tag=tag, layers=layers_sel, n_layers=nL, rows=rows, time=time.time() - t0),
              open("g3_%s.json" % tag, "w"))
    del inner, cal
    gc.collect()
    torch.cuda.empty_cache()
    shutil.rmtree(os.path.expanduser("~/.cache/huggingface/hub"), ignore_errors=True)


def main():
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    dev = "cuda"
    log("device", torch.cuda.get_device_name(0), "torch", torch.__version__)
    texts = {}
    for l in ALL:
        texts[l] = []
        for t in wiki_texts(l):
            texts[l].append(t)
            if len(texts[l]) >= (140 if l == "en" else 25):
                break
    P = {}
    for l in ALL:
        P[l], _ = load_bele(CFG["bele"][l])
    common = sorted(set.intersection(*[set(P[l]) for l in ALL]))
    random.Random(0).shuffle(common)
    flores = {l: [unicodedata.normalize("NFC", P[l][k]).strip() for k in common[:N_PASS]] for l in ALL}
    for name, tag in G3MODELS:
        try:
            run_g3(name, tag, dev, texts, flores)
        except Exception as ex:
            log("MODEL FAILED", tag, repr(ex)[:300])
            traceback.print_exc()
            gc.collect()
            torch.cuda.empty_cache()
    log("ALL DONE")


if __name__ == "__main__":
    main()
