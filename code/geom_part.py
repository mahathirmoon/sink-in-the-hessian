# ----------------------------------------------------------------------------- geometry
GMODELS = [("unsloth/Llama-3.2-1B", "Llama-1B", False), ("Qwen/Qwen3-1.7B-Base", "Qwen-1.7B", False),
           ("Qwen/Qwen3-0.6B-Base", "Qwen-0.6B", False), ("unsloth/Llama-3.2-3B", "Llama-3B", True)]
GLANGS = ["en", "ru", "hi", "bn", "zh", "es", "ta", "sw"]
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
def collect(model, seqs, layers_sel, dev, bs):
    """Per (layer, site): uncentred covariance sum (all tokens), first-token vectors, sum of norms of tokens at
    positions >= 4 and their count. Sites: 'attn' = input of q/k/v, 'down' = input of down_proj."""
    L = model.model.layers
    cur = {}
    hooks = []
    for li in layers_sel:
        hooks.append(L[li].self_attn.q_proj.register_forward_pre_hook(lambda m, i, li=li: cur.__setitem__((li, "attn"), i[0].detach().float())))
        hooks.append(L[li].mlp.down_proj.register_forward_pre_hook(lambda m, i, li=li: cur.__setitem__((li, "down"), i[0].detach().float())))
    cov, first, tnorm, tcount = {}, {}, {}, {}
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
        for k, X in cur.items():
            Xv = X[m]                                             # real tokens only
            g = Xv.T @ Xv
            cov[k] = g if k not in cov else cov[k] + g
            f = X[:, 0]
            first[k] = f.cpu() if k not in first else torch.cat([first[k], f.cpu()])
            pos = torch.arange(T, device=dev).unsqueeze(0).expand(len(batch), T)
            sel = m & (pos >= 4)
            nr = X[sel].norm(dim=-1)
            tnorm[k] = tnorm.get(k, 0.0) + float(nr.sum())
            tcount[k] = tcount.get(k, 0) + int(nr.numel())
        cur.clear()
    for h in hooks:
        h.remove()
    cov = {k: v.cpu() for k, v in cov.items()}
    torch.cuda.empty_cache()
    return cov, first, {k: tnorm[k] / tcount[k] for k in tnorm}


def kbar(CA, CB, lam):
    """tr(R_A^-1 C_B)/n for trace-one matrices, R_A regularized like the GPTQ Hessian."""
    n = CA.shape[0]
    R = reg(CA, lam)
    Lc = safe_chol(R)
    X = torch.cholesky_solve(CB, Lc)
    return float(torch.diagonal(X).sum() / n)


def overlap(CA, CB, k=32):
    """Mean squared cosine of principal angles between the top-k eigen-subspaces of two covariances (1 = same)."""
    ea, Ua = torch.linalg.eigh(CA)
    eb, Ub = torch.linalg.eigh(CB)
    s = torch.linalg.svdvals(Ua[:, -k:].T @ Ub[:, -k:])
    return float((s ** 2).mean())


def run_geometry(name, tag, half, dev, texts_en, flores):
    t0 = time.time()
    tok, model, start = load_model(name, half, dev)
    nL = len(model.model.layers)
    layers_sel = sorted(set([1, nL // 2, (3 * nL) // 4, nL - 1]))
    wins, _ = token_windows(tok, texts_en, N_WIN, 512)
    no_bos = wins                                                 # mid-text windows: the first token is a content token
    with_bos = [[start] + w[:-1] for w in wins]                   # same text, start token first
    bs = 4 if half else 8
    R = {"layers": layers_sel, "n_layers": nL}
    covA, firstA, typA = collect(model, no_bos, layers_sel, dev, bs)
    covB, firstB, typB = collect(model, with_bos, layers_sel, dev, bs)
    lang_cov = {}
    for l in GLANGS:
        seqs = [[start] + tok(p, add_special_tokens=False)["input_ids"] for p in flores[l]]
        c, _, _ = collect(model, seqs, layers_sel, dev, 1)
        lang_cov[l] = c
    log(tag, "collected", round(time.time() - t0), "s")
    rows = []
    mods = lambda li: model.model.layers[li]
    for li in layers_sel:
        for s in ("attn", "down"):
            k = (li, s)
            CA = norm_tr(covA[k].to(dev).double()).float()
            CB = norm_tr(covB[k].to(dev).double()).float()
            xb = firstB[k][0].to(dev)                              # the start-token vector (identical for every sequence)
            Xc = firstA[k].to(dev)                                 # content-token sinks of mid-text windows
            un = lambda v: v / v.norm(dim=-1, keepdim=True)
            cos_bos_cf = float((un(Xc) @ un(xb)).mean())
            Cc = un(Xc) @ un(Xc).T
            cos_cf_cf = float((Cc.sum() - Cc.diagonal().sum()) / (Cc.numel() - Cc.shape[0]))
            eA, VA = torch.linalg.eigh(CA)
            eB, VB = torch.linalg.eigh(CB)
            row = dict(layer=li, site=s,
                       norm_bos=float(xb.norm()) / typB[k], norm_content_first=float(Xc.norm(dim=-1).mean()) / typA[k],
                       cos_bos_vs_contentsink=cos_bos_cf, cos_contentsink_pairs=cos_cf_cf,
                       top_eig_frac_noBOS=float(eA[-1] / eA.sum()), top_eig_frac_BOS=float(eB[-1] / eB.sum()),
                       cos_topvec_noBOS_bos=abs(float(VA[:, -1] @ un(xb))), cos_topvec_BOS_bos=abs(float(VB[:, -1] @ un(xb))),
                       cos_topvec_noBOS_contentsink=abs(float(VA[:, -1] @ un(Xc.mean(0)))),
                       kbar_noBOS_to_BOS=kbar(CA, CB, DAMP / (1 + DAMP)), kbar_BOS_to_noBOS=kbar(CB, CA, DAMP / (1 + DAMP)))
            # languages: format of the deployment is with the start token (FLORES passages)
            Cen = norm_tr(lang_cov["en"][k].to(dev).double()).float()
            Uen = torch.linalg.eigh(Cen)[1][:, -32:]
            for l in GLANGS:
                Cl = norm_tr(lang_cov[l][k].to(dev).double()).float()
                row["kbar_calNoBOS_to_" + l] = kbar(CA, Cl, DAMP / (1 + DAMP))
                row["kbar_calBOS_to_" + l] = kbar(CB, Cl, DAMP / (1 + DAMP))
                if l != "en":
                    Ul = torch.linalg.eigh(Cl)[1][:, -32:]
                    row["overlap_en_" + l] = float((torch.linalg.svdvals(Uen.T @ Ul) ** 2).mean())
                del Cl
            # error geometry: GPTQ with each calibration format vs RTN, measured under deployment statistics
            W = torch.cat([mods(li).self_attn.q_proj.weight, mods(li).self_attn.k_proj.weight, mods(li).self_attn.v_proj.weight], 0) \
                if s == "attn" else mods(li).mlp.down_proj.weight
            W = W.float()
            H = torch.stack([hinv_upper(reg(CA, DAMP / (1 + DAMP))), hinv_upper(reg(CB, DAMP / (1 + DAMP)))])
            codes, sc, ze = gptq_b(W, H, 4, 128)
            dWa = W - dequant(codes[0], sc[0], ze[0], 128)
            dWb = W - dequant(codes[1], sc[1], ze[1], 128)
            dWr = W - rtn(W, 4, 128)
            e = lambda dW, C: float(((dW @ C) * dW).sum())
            row["sinkerr_gptqNoBOS_over_rtn"] = float((dWa @ xb).pow(2).sum() / (dWr @ xb).pow(2).sum())
            row["sinkerr_gptqBOS_over_rtn"] = float((dWb @ xb).pow(2).sum() / (dWr @ xb).pow(2).sum())
            for l in GLANGS:
                Cl = norm_tr(lang_cov[l][k].to(dev).double()).float()
                er = e(dWr, Cl)
                row["err_gptqNoBOS_over_rtn_" + l] = e(dWa, Cl) / er
                row["err_gptqBOS_over_rtn_" + l] = e(dWb, Cl) / er
            rows.append(row)
            log(tag, "layer %2d %-4s" % (li, s),
                "|BOS|/typ %.0f |contentsink|/typ %.0f | cos(BOS, content sink) %.3f, content sinks pairwise %.3f | top-eig frac noBOS %.3f BOS %.3f"
                % (row["norm_bos"], row["norm_content_first"], cos_bos_cf, cos_cf_cf, row["top_eig_frac_noBOS"], row["top_eig_frac_BOS"]),
                "| kbar noBOS->BOS %.2f BOS->noBOS %.2f | sink-direction error GPTQ/RTN: noBOS-cal %.2f BOS-cal %.2f | bn error GPTQ/RTN noBOS %.2f BOS %.2f"
                % (row["kbar_noBOS_to_BOS"], row["kbar_BOS_to_noBOS"], row["sinkerr_gptqNoBOS_over_rtn"], row["sinkerr_gptqBOS_over_rtn"],
                   row["err_gptqNoBOS_over_rtn_bn"], row["err_gptqBOS_over_rtn_bn"]))
            del H, codes, sc, ze, dWa, dWb, dWr, W
            torch.cuda.empty_cache()
    R["rows"] = rows
    R["time"] = time.time() - t0
    json.dump(R, open("geometry_%s.json" % tag, "w"))
    del model
    gc.collect()
    torch.cuda.empty_cache()


def main():
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    dev = "cuda"
    log("device", torch.cuda.get_device_name(0), "torch", torch.__version__)
    texts_en = []
    for t in wiki_texts("en"):
        texts_en.append(t)
        if len(texts_en) >= 120:
            break
    flores = {}
    links = None
    P = {}
    for l in GLANGS:
        P[l], _ = load_bele(CFG["bele"][l])
    common = sorted(set.intersection(*[set(P[l]) for l in GLANGS]))
    random.Random(0).shuffle(common)
    for l in GLANGS:
        flores[l] = [unicodedata.normalize("NFC", P[l][k]).strip() for k in common[:N_PASS]]
    for name, tag, half in GMODELS:
        try:
            run_geometry(name, tag, half, dev, texts_en, flores)
        except Exception:
            log("MODEL FAILED", tag)
            traceback.print_exc()
            gc.collect()
            torch.cuda.empty_cache()
    log("ALL DONE")


if __name__ == "__main__":
    main()
