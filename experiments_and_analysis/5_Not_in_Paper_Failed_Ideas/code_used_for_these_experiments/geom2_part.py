# ----------------------------------------------------------------------------- G2a: 3D views and 21-language geometry
GMODELS = [("unsloth/Llama-3.2-1B", "Llama-1B", False, True), ("Qwen/Qwen3-1.7B-Base", "Qwen-1.7B", False, True),
           ("Qwen/Qwen3-0.6B-Base", "Qwen-0.6B", False, False), ("unsloth/Llama-3.2-3B", "Llama-3B", True, False)]
ALL = ["en", "ru", "hi", "bn", "sw", "zh", "es", "fr", "de", "ja", "ar", "ko", "tr", "vi", "th", "id", "fa", "ur", "ta", "te", "yo"]
CLOUD = ["en", "ru", "hi", "bn", "zh", "es", "ta", "sw"]
N_WIN, N_PASS, DAMP = 64, 60, 0.01


def load_model(name, half, dev):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(name)
    if half:
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16)
        for _, mod in model.named_modules():
            if "norm" in type(mod).__name__.lower() or isinstance(mod, nn.Embedding):
                mod.float()
    else:
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32)
    model = model.to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    start = tok.bos_token_id if tok.bos_token_id is not None else tok.convert_tokens_to_ids("<|endoftext|>")
    return tok, model, start


@torch.no_grad()
def collect(model, seqs, keys, dev, bs, keep=None, keep_tokens=0, rng=None):
    """keys: list of (layer, site). Returns trace-one covariances (GPU), first-token vectors, typical norms, and for
    the key `keep`: per-sequence mean vectors (positions >= 1) and up to keep_tokens random token vectors per batch."""
    L = model.model.layers
    cur = {}
    hooks = []
    for li, s in keys:
        mod = L[li].self_attn.q_proj if s == "attn" else L[li].mlp.down_proj
        hooks.append(mod.register_forward_pre_hook(lambda m, i, k=(li, s): cur.__setitem__(k, i[0].detach().float())))
    cov, first, tn, tc = {}, {}, {}, {}
    means, toks = [], []
    for b0 in range(0, len(seqs), bs):
        batch = seqs[b0:b0 + bs]
        T = max(len(s) for s in batch)
        inp = torch.zeros((len(batch), T), dtype=torch.long)
        att = torch.zeros((len(batch), T), dtype=torch.long)
        for r, s in enumerate(batch):
            inp[r, :len(s)] = torch.tensor(s)
            att[r, :len(s)] = 1
        with torch.autocast("cuda", dtype=torch.float16):
            model.model(input_ids=inp.to(dev), attention_mask=att.to(dev), use_cache=False)
        m = att.to(dev).bool()
        pos = torch.arange(T, device=dev).unsqueeze(0).expand(len(batch), T)
        for k, X in cur.items():
            Xv = X[m]
            cov[k] = Xv.T @ Xv if k not in cov else cov[k] + Xv.T @ Xv
            first[k] = X[:, 0].cpu() if k not in first else torch.cat([first[k], X[:, 0].cpu()])
            sel = m & (pos >= 4)
            nr = X[sel].norm(dim=-1)
            tn[k] = tn.get(k, 0.0) + float(nr.sum())
            tc[k] = tc.get(k, 0) + int(nr.numel())
            if keep is not None and k == keep:
                for r in range(len(batch)):
                    n_ = int(m[r].sum())
                    means.append(X[r, 1:n_].mean(0).cpu())
                    if keep_tokens:
                        idx = rng.choice(np.arange(4, n_), size=min(keep_tokens, n_ - 4), replace=False)
                        toks.append(X[r, idx].cpu())
        cur.clear()
    for h in hooks:
        h.remove()
    cov = {k: norm_tr(v.double()).float() for k, v in cov.items()}
    return cov, first, {k: tn[k] / tc[k] for k in tn}, means, toks


def kbar(CA, CB, lam):
    n = CA.shape[0]
    Lc = safe_chol(reg(CA, lam))
    return float(torch.diagonal(torch.cholesky_solve(CB, Lc)).sum() / n)


def pca3(X):
    Xc = X - X.mean(0, keepdim=True)
    U, S, V = torch.linalg.svd(Xc, full_matrices=False)
    return (Xc @ V[:3].T), (S[:3] ** 2 / (S ** 2).sum())


def run_model_geom(name, tag, half, three_d, dev, texts_en, flores, rng):
    t0 = time.time()
    tok, model, start = load_model(name, half, dev)
    nL = len(model.model.layers)
    layers_sel = [1, nL // 2, nL - 1]
    keys = [(li, s) for li in layers_sel for s in ("attn", "down")]
    wins, _ = token_windows(tok, texts_en, N_WIN, 512)
    mid = wins
    bos = [[start] + w[:-1] for w in wins]
    bs = 4 if half else 8
    out = {"layers": layers_sel, "n_layers": nL}
    # sink layer for the 3D spike view: the down_proj input with the most extreme first token among the first 8 layers
    if three_d:
        k8 = [(li, "down") for li in range(min(8, nL))]
        _, f8, t8, _, _ = collect(model, mid[:16], k8, dev, bs)
        ratio = {li: float(f8[(li, "down")].norm(dim=-1).mean()) / t8[(li, "down")] for li in range(min(8, nL))}
        Ls = max(ratio, key=ratio.get)
        out["sink_layer"], out["first_token_ratio"] = Ls, ratio
        cm, fm, _, _, tk = collect(model, mid[:24], [(Ls, "down")], dev, bs, keep=(Ls, "down"), keep_tokens=60, rng=rng)
        _, fb, _, _, _ = collect(model, bos[:24], [(Ls, "down")], dev, bs)
        ev, V = torch.linalg.eigh(cm[(Ls, "down")])
        P = V[:, -3:].flip(1)                                    # top three directions of the calibration matrix
        T = torch.cat(tk).to(dev)
        out["spike3d"] = dict(layer=Ls, eig_share=[float(x) for x in (ev[-3:].flip(0) / ev.sum())],
                              typical=(T @ P).cpu().tolist(), content_sink=(fm[(Ls, "down")].to(dev) @ P).cpu().tolist(),
                              bos_sink=(fb[(Ls, "down")].to(dev) @ P).cpu().tolist(),
                              typical_norm=float(T.norm(dim=-1).mean()))
        log(tag, "3D spike view at layer", Ls, "first-token ratios", {k: round(v) for k, v in ratio.items()})
    cA, fA, tA, _, _ = collect(model, mid, keys, dev, bs)
    cB, fB, tB, _, _ = collect(model, bos, keys, dev, bs)
    lam = DAMP / (1 + DAMP)
    dW = {}
    for li, s in keys:
        W = torch.cat([model.model.layers[li].self_attn.q_proj.weight, model.model.layers[li].self_attn.k_proj.weight,
                       model.model.layers[li].self_attn.v_proj.weight], 0).float() if s == "attn" else model.model.layers[li].mlp.down_proj.weight.float()
        H = torch.stack([hinv_upper(reg(cA[(li, s)], lam)), hinv_upper(reg(cB[(li, s)], lam))])
        codes, sc, ze = gptq_b(W, H, 4, 128)
        dW[(li, s)] = ((W - dequant(codes[0], sc[0], ze[0], 128)).cpu(), (W - dequant(codes[1], sc[1], ze[1], 128)).cpu(),
                       (W - rtn(W, 4, 128)).cpu())
        del H, codes, sc, ze, W
        torch.cuda.empty_cache()
    mid_key = (nL // 2, "attn")
    rows = {}
    Uen = None
    cloud_means, cloud_tokens = {}, {}
    for l in ALL:
        seqs = [[start] + tok(p, add_special_tokens=False)["input_ids"] for p in flores[l]]
        want = three_d and l in CLOUD
        cl, _, _, means, toks = collect(model, seqs, keys, dev, 1, keep=mid_key if want else None, keep_tokens=8 if want else 0, rng=rng)
        if want:
            cloud_means[l] = torch.stack(means)
            cloud_tokens[l] = torch.cat(toks)
        r = {}
        for k in keys:
            kk = "%d_%s" % k
            C = cl[k]
            a, b, rr = (x.to(dev) for x in dW[k])
            e = lambda d: float(((d @ C) * d).sum())
            er = e(rr)
            r[kk] = dict(kbar_mid=kbar(cA[k], C, lam), kbar_bos=kbar(cB[k], C, lam), err_mid=e(a) / er, err_bos=e(b) / er)
            ev, V = torch.linalg.eigh(C)
            U = V[:, -32:]
            if l == "en":
                Uen = Uen or {}
                Uen[kk] = U
            r[kk]["overlap_en"] = float((torch.linalg.svdvals(Uen[kk].T @ U) ** 2).mean())
            del a, b, rr
        rows[l] = r
        del cl
        torch.cuda.empty_cache()
    out["languages"] = rows
    if three_d:
        allm = torch.cat([cloud_means[l] for l in CLOUD])
        Z, var = pca3(allm.to(dev))
        lab = sum([[l] * len(cloud_means[l]) for l in CLOUD], [])
        allt = torch.cat([cloud_tokens[l] for l in CLOUD])
        Zt, vart = pca3(allt.to(dev))
        labt = sum([[l] * len(cloud_tokens[l]) for l in CLOUD], [])
        out["lang3d"] = dict(layer=mid_key[0], site="attn", passage_means=Z.cpu().tolist(), passage_labels=lab,
                             var=var.cpu().tolist(), tokens=Zt.cpu().tolist(), token_labels=labt, var_tokens=vart.cpu().tolist())
    out["time"] = time.time() - t0
    json.dump(out, open("geom2_%s.json" % tag, "w"))
    log(tag, "done", round(out["time"]), "s")
    del model
    gc.collect()
    torch.cuda.empty_cache()


def main():
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    dev = "cuda"
    rng = np.random.default_rng(0)
    log("device", torch.cuda.get_device_name(0), "torch", torch.__version__)
    texts_en = []
    for t in wiki_texts("en"):
        texts_en.append(t)
        if len(texts_en) >= 120:
            break
    P = {}
    for l in ALL:
        P[l], _ = load_bele(CFG["bele"][l])
    common = sorted(set.intersection(*[set(P[l]) for l in ALL]))
    random.Random(0).shuffle(common)
    flores = {l: [unicodedata.normalize("NFC", P[l][k]).strip() for k in common[:N_PASS]] for l in ALL}
    for name, tag, half, three_d in GMODELS:
        try:
            run_model_geom(name, tag, half, three_d, dev, texts_en, flores, rng)
        except Exception:
            log("MODEL FAILED", tag)
            traceback.print_exc()
            gc.collect()
            torch.cuda.empty_cache()
    log("ALL DONE")


if __name__ == "__main__":
    main()
