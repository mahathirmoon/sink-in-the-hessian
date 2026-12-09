# ----------------------------------------------------------------------------- G2b: sink dominance across model families
XMODELS = ["unsloth/Llama-3.2-1B", "unsloth/Llama-3.2-3B", "unsloth/Meta-Llama-3.1-8B", "TinyLlama/TinyLlama_v1.1",
           "HuggingFaceTB/SmolLM2-1.7B", "mistralai/Mistral-7B-v0.1", "unsloth/gemma-2-2b", "microsoft/Phi-3-mini-4k-instruct",
           "allenai/OLMo-2-0425-1B", "Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-7B",
           "Qwen/Qwen3-0.6B-Base", "Qwen/Qwen3-1.7B-Base", "Qwen/Qwen3-4B-Base"]
K_LAYERS, N_CAL, N_DEP, DAMP = 8, 32, 16, 0.01


def load_truncated(name, dev):
    """Embedding and the first K decoder layers on the GPU (fp16 linears, fp32 norms/embeddings/residual)."""
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float16, low_cpu_mem_usage=True).eval()
    inner = model.model
    nL = len(inner.layers)
    inner.layers = nn.ModuleList(list(inner.layers)[:min(K_LAYERS, nL)])
    for _, mod in inner.named_modules():
        if "norm" in type(mod).__name__.lower() or isinstance(mod, nn.Embedding):
            mod.float()
    inner.to(dev)
    for p in inner.parameters():
        p.requires_grad_(False)
    start = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    del model
    gc.collect()
    return tok, inner, start, nL


@torch.no_grad()
def run_inner(inner, batch, dev):
    inp = torch.tensor(batch, device=dev)
    with torch.autocast("cuda", dtype=torch.float16):
        inner(input_ids=inp, use_cache=False)


@torch.no_grad()
def first_token_stats(inner, seqs, dev, bs):
    """Per layer: norm of the first-token down_proj input relative to the mean norm at positions >= 4."""
    cur = {}
    hooks = [l.mlp.down_proj.register_forward_pre_hook(lambda m, i, li=li: cur.__setitem__(li, i[0].detach().float()))
             for li, l in enumerate(inner.layers)]
    fr, tr = {}, {}
    for b0 in range(0, len(seqs), bs):
        run_inner(inner, seqs[b0:b0 + bs], dev)
        for li, X in cur.items():
            fr[li] = fr.get(li, 0.0) + float(X[:, 0].norm(dim=-1).sum())
            tr[li] = tr.get(li, 0.0) + float(X[:, 4:].norm(dim=-1).mean(1).sum())
        cur.clear()
    for h in hooks:
        h.remove()
    return {li: fr[li] / tr[li] for li in fr}


@torch.no_grad()
def layer_cov(inner, seqs, li, dev, bs):
    cur = {}
    h = inner.layers[li].mlp.down_proj.register_forward_pre_hook(lambda m, i: cur.__setitem__("x", i[0].detach().float()))
    C, firsts = None, []
    for b0 in range(0, len(seqs), bs):
        run_inner(inner, seqs[b0:b0 + bs], dev)
        X = cur.pop("x")
        firsts.append(X[:, 0].cpu())
        Xf = X.reshape(-1, X.shape[-1])
        C = Xf.T @ Xf if C is None else C + Xf.T @ Xf
    h.remove()
    return norm_tr(C.double()).float(), torch.cat(firsts)


def run_xmodel(name, dev, texts_en):
    t0 = time.time()
    tok, inner, start, nL = load_truncated(name, dev)
    wins, _ = token_windows(tok, texts_en, N_CAL + N_DEP, 512)
    mid = wins[:N_CAL]
    bos = [[start] + w[:-1] for w in wins[:N_CAL]]
    dep = [[start] + w[:-1] for w in wins[N_CAL:N_CAL + N_DEP]]
    big = inner.layers[0].mlp.down_proj.weight.shape[1] > 12000
    bs = 2 if big else 4
    r_mid = first_token_stats(inner, mid, dev, bs)
    r_bos = first_token_stats(inner, bos, dev, bs)
    L = max(r_mid, key=r_mid.get)                                 # layer where the first token is most extreme
    Cm, Fm = layer_cov(inner, mid, L, dev, bs)
    Cb, Fb = layer_cov(inner, bos, L, dev, bs)
    Cd, Fd = layer_cov(inner, dep, L, dev, bs)
    xb = Fd[0].to(dev)
    un = lambda v: v / v.norm(dim=-1, keepdim=True)
    em = torch.linalg.eigvalsh(Cm)
    eb = torch.linalg.eigvalsh(Cb)
    W = inner.layers[L].mlp.down_proj.weight.float()
    H = torch.stack([hinv_upper(reg(Cm, DAMP / (1 + DAMP))), hinv_upper(reg(Cb, DAMP / (1 + DAMP)))])
    codes, sc, ze = gptq_b(W, H, 4, 128)
    dWm = W - dequant(codes[0], sc[0], ze[0], 128)
    dWb = W - dequant(codes[1], sc[1], ze[1], 128)
    dWr = W - rtn(W, 4, 128)
    e = lambda dW, C: float(((dW @ C) * dW).sum())
    res = dict(model=name, n_layers=nL, sink_layer=L, ratio_mid={str(k): v for k, v in r_mid.items()},
               ratio_bos={str(k): v for k, v in r_bos.items()},
               top_share_mid=float(em[-1] / em.sum()), top_share_bos=float(eb[-1] / eb.sum()),
               cos_bos_contentsink=float((un(Fm.to(dev)) @ un(xb)).mean()),
               sinkerr_mid=float((dWm @ xb).pow(2).sum() / (dWr @ xb).pow(2).sum()),
               sinkerr_bos=float((dWb @ xb).pow(2).sum() / (dWr @ xb).pow(2).sum()),
               deperr_mid=e(dWm, Cd) / e(dWr, Cd), deperr_bos=e(dWb, Cd) / e(dWr, Cd),
               calerr_mid=e(dWm, Cm) / e(dWr, Cm), time=time.time() - t0)
    log(name, "| sink layer %d of %d | first-token ratio mid-text %.0fx, start token %.0fx | top share mid %.3f start %.3f"
        % (L, nL, r_mid[L], r_bos[L], res["top_share_mid"], res["top_share_bos"]),
        "| cos %.3f | deployment error GPTQ/RTN: mid-text cal %.2f, start-token cal %.2f | sink-direction %.2f vs %.3f | %ds"
        % (res["cos_bos_contentsink"], res["deperr_mid"], res["deperr_bos"], res["sinkerr_mid"], res["sinkerr_bos"], res["time"]))
    del inner, H, codes, W, dWm, dWb, dWr, Cm, Cb, Cd
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    dev = "cuda"
    log("device", torch.cuda.get_device_name(0), "torch", torch.__version__)
    texts_en = []
    for t in wiki_texts("en"):
        texts_en.append(t)
        if len(texts_en) >= 150:
            break
    out = []
    for name in XMODELS:
        try:
            out.append(run_xmodel(name, dev, texts_en))
        except Exception as ex:
            log("MODEL FAILED", name, repr(ex)[:300])
            traceback.print_exc()
            gc.collect()
            torch.cuda.empty_cache()
        json.dump(out, open("xmodel_sinks.json", "w"), indent=1)
        shutil.rmtree(os.path.expanduser("~/.cache/huggingface/hub"), ignore_errors=True)   # keep the disk small
    log("ALL DONE")


if __name__ == "__main__":
    main()
