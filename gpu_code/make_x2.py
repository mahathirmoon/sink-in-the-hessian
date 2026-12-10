"""Builds final_x2.py from final_resident.py.

X2: is the start-token (format) effect specific to GPTQ? Same calibration conditions (EN / BAL21 x mid / bos), other
    calibration-based compressors:
      sgpt   SparseGPT, 50% unstructured, damping 0.01 (IST-DASLab algorithm; checked against the reference code in smoke)
      awq    AWQ 4-bit g128: AutoAWQ scale search (duo scaling, 20-point grid, module-output loss for q/k/v and gate/up,
             linear-output loss for down and o) + AutoAWQ clip search (not q/k), full-precision propagation as in AutoAWQ
      wanda  Wanda, 50% unstructured, per output row, |W| * ||x||
    calibration-free baselines: rtn (4-bit g128), mag (magnitude 50% per matrix)
X3: calibration budget/source: GPTQ with C4 160x512 (token-matched to EN) mid and bos, and the original GPTQ recipe
    C4 128x2048 mid (separate model entry, needs its own sequence length).
Anchor: gptq EN 0.01 mid d0 must reproduce the main grid exactly.
Job = [condition, damping, format, draw, method].
"""
SP = "<LOCAL>"
s = open(SP + "final_resident.py", encoding="utf-8").read()


def rep(a, b, cnt=1):
    global s
    assert s.count(a) == cnt, (s.count(a), a[:120])
    s = s.replace(a, b)


rep("# FINAL PIPELINE (resident engine).", "# X2/X3 on the FINAL PIPELINE (resident engine): SparseGPT / AWQ / Wanda under the same calibration conditions,\n"
    "# and token-matched C4 calibration. See make_x2.py for the design.\n# Base: FINAL PIPELINE (resident engine).")
rep("MODELS = MODELS_HERE", "MODELS = MODELS_HERE\nSMOKE_ONLY = SMOKE_ONLY_HERE")

# ---------------------------------------------------------------- keys, new math
rep('''def jkey(j):
    return "%s|%g|%s|d%d" % (j[0], j[1], j[2], j[3])''', '''def jkey(j):
    return "%s|%g|%s|d%d" % (j[0], j[1], j[2], j[3])


def vkey(j):
    if j[4] in ("awq", "wanda"):
        return "%s|%s|%s|d%d" % (j[4], j[0], j[2], j[3])
    return "%s|%s" % (j[4], jkey(j))''')

rep('''def proxy(W, Q, C):''', '''@torch.no_grad()
def sgpt_b(W, Hinv, sp, block=128):
    """Batched SparseGPT (IST-DASLab sparsegpt.py, prunen=0). W: (m, n); Hinv: (J, n, n) upper Cholesky of H^-1."""
    J, (m, n) = Hinv.shape[0], W.shape
    Wb = W.float().unsqueeze(0).repeat(J, 1, 1)
    for i1 in range(0, n, block):
        i2 = min(i1 + block, n)
        W1 = Wb[:, :, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        E1 = torch.zeros_like(W1)
        H1 = Hinv[:, i1:i2, i1:i2]
        d = torch.diagonal(H1, dim1=1, dim2=2)
        tmp = W1 ** 2 / d.unsqueeze(1) ** 2
        k = int(tmp[0].numel() * sp)
        thresh = torch.kthvalue(tmp.reshape(J, -1), k + 1, dim=1).values      # = sort(tmp)[k], as in the reference
        mask = tmp <= thresh.view(J, 1, 1)
        for i in range(i2 - i1):
            w = W1[:, :, i]
            q = w.masked_fill(mask[:, :, i], 0)
            Q1[:, :, i] = q
            err = (w - q) / H1[:, i, i].unsqueeze(1)
            W1[:, :, i:] -= err.unsqueeze(2) * H1[:, i, i:].unsqueeze(1)
            E1[:, :, i] = err
        Wb[:, :, i1:i2] = Q1
        if i2 < n:
            Wb[:, :, i2:] -= torch.bmm(E1, Hinv[:, i1:i2, i2:])
    return Wb


@torch.no_grad()
def wanda_prune(W, diag, sp):
    """Wanda: score |W_ij| * ||x_j||, prune the lowest fraction sp in every output row."""
    metric = W.abs() * diag.clamp(min=0).sqrt().unsqueeze(0)
    k = int(W.shape[1] * sp)
    idx = torch.sort(metric, dim=1, stable=True)[1][:, :k]
    return W.float().clone().scatter_(1, idx, 0.0)


@torch.no_grad()
def mag_prune(W, sp):
    """Magnitude pruning: the fraction sp of smallest |W| in the whole matrix."""
    a = W.abs().float()
    k = int(a.numel() * sp)
    t = torch.kthvalue(a.reshape(-1), k).values
    return W.float() * (a > t)


def pack_sparse(Wp):
    m = (Wp != 0)
    return ("p", torch.from_numpy(np.packbits(m.reshape(-1).cpu().numpy())), Wp[m].half().cpu(), tuple(Wp.shape))


def unpack_entry(e, dev, group):
    if e[0] == "q":                                    # 4-bit codes of W * s, scale, zero, s (AWQ column scales or None)
        Q = dequant(unpack4(e[1].to(dev)), e[2].to(dev), e[3].to(dev), group)
        return Q if e[4] is None else Q / e[4].to(dev).unsqueeze(0)
    _, bits, vals, shape = e                           # sparse: packed mask bits, kept values (fp16), shape
    n = shape[0] * shape[1]
    m = torch.from_numpy(np.unpackbits(bits.numpy())[:n].astype(bool)).reshape(shape).to(dev)
    W = torch.zeros(shape, device=dev)
    W[m] = vals.to(dev).float()
    return W


@torch.no_grad()
def rtn_codes(W, bits, group=128):
    """Codes/scale/zero of the RTN quantizer (identical to rtn(W, sym=False))."""
    W = W.float()
    maxq = 2 ** bits - 1
    C, S, Z = [], [], []
    for i1 in range(0, W.shape[1], group):
        g = W[:, i1:i1 + group]
        scale, zero = _qparams(g, maxq, False)
        C.append(torch.clamp(torch.round(g / scale.unsqueeze(1)) + zero.unsqueeze(1), 0, maxq).to(torch.uint8))
        S.append(scale)
        Z.append(zero)
    return torch.cat(C, 1), torch.stack(S, -1), torch.stack(Z, -1)


def reference_sgpt(W, C, damp):
    """The IST-DASLab SparseGPT reference implementation, run on the same weight and calibration matrix."""
    if not os.path.exists("/tmp/sgptref"):
        subprocess.run(["git", "clone", "-q", "https://github.com/IST-DASLab/sparsegpt", "/tmp/sgptref"], check=True)
    if "/tmp/sgptref" not in sys.path:
        sys.path.insert(0, "/tmp/sgptref")
    from sparsegpt import SparseGPT
    lin = nn.Linear(W.shape[1], W.shape[0], bias=False).to(W.device)
    lin.weight.data = W.float().clone()
    g = SparseGPT(lin)
    g.H = C.clone().float()
    g.nsamples = 1
    g.fasterprune(0.5, prunen=0, prunem=0, blocksize=128, percdamp=damp)
    out = lin.weight.data.float().clone()
    del lin, g
    return out


class AbsAcc:
    """Mean |x| per channel (AWQ activation statistic); balanced calibration: mean of the per-language means."""

    def __init__(self, mode):
        self.mode, self.s, self.n, self.parts = mode, None, 0, []

    def add(self, x):
        a = x.abs().sum(0).double()
        self.s = a if self.s is None else self.s + a
        self.n += x.shape[0]

    def flush(self):
        if self.s is not None:
            self.parts.append((self.s, self.n))
        self.s, self.n = None, 0

    def mean(self):
        self.flush()
        if self.mode == "bal":
            return torch.stack([a / n for a, n in self.parts]).mean(0)
        return sum(a for a, _ in self.parts) / sum(n for _, n in self.parts)


def win_loss(err, en, parts, mode):
    """Module-output loss from per-window squared error and full-precision energy; balanced: mean over languages."""
    err, en = torch.cat(err), torch.cat(en)
    if mode == "bal":
        P = torch.tensor(parts, device=err.device)
        return float(torch.stack([err[P == p].sum() / en[P == p].sum() for p in torch.unique(P)]).mean())
    return float(err.sum() / en.sum())


def proxy(W, Q, C):''')

# ---------------------------------------------------------------- data: token-matched C4
rep('''            "ENC4": ("mix", [("c4", 0, cfg["c4_n"])])}''', '''            "ENC4": ("mix", [("c4", 0, cfg["c4_n"])]), "C4S": ("mix", [("c4s", 0, ne)])}''')
rep('''    need_c4 = any(j[0] == "ENC4" for j in jobs_cfg)''', '''    need_c4 = any(j[0] == "ENC4" for j in jobs_cfg)
    need_c4s = any(j[0] == "C4S" for j in jobs_cfg)
    assert len(set(cfg["c4_len"] if j[0] == "ENC4" else cfg["seq_len"] for j in jobs_cfg)) == 1, "one sequence length per model entry"''')
rep('''        log(tag, "C4 windows", len(windows["c4"]), "x", len(windows["c4"][0]))''', '''        log(tag, "C4 windows", len(windows["c4"]), "x", len(windows["c4"][0]))
    if need_c4s:
        windows["c4s"], _ = token_windows(tok, c4_texts(), cfg["n_en"] * ndraw, cfg["seq_len"])
        log(tag, "C4 token-matched windows", len(windows["c4s"]), "x", len(windows["c4s"][0]))''')
rep('''    log(tag, "jobs", [(jkey(j), len(p), round(lm, 4)) for j, p, lm in zip(jobs, job_part, lams)])''',
    '''    meth = [j[4] for j in jobs]
    assert set(meth) <= {"gptq", "sgpt", "awq", "wanda"}
    log(tag, "jobs", [(vkey(j), len(p), round(lm, 4)) for j, p, lm in zip(jobs, job_part, lams)])''')

# ---------------------------------------------------------------- pass 1: statistics per job and method
rep('''            Hu = {}
            for j in range(J):
                t0 = time.time()
                st, part = streams[j], job_part[j]
                acc = {s: CovAcc(job_mode[j], job_np[j]) for s in SITES}
                cp = part[0]''', '''            Hu, Cm, Dg, XM = {}, {}, {}, {}
            ref = {}
            j_ref = min([j for j in range(J) if meth[j] == "sgpt"], default=-1)
            for j in range(J):
                t0 = time.time()
                st, part = streams[j], job_part[j]
                acc = {s: CovAcc(job_mode[j], job_np[j]) for s in SITES}
                am = {s: AbsAcc(job_mode[j]) for s in SITES} if meth[j] == "awq" else None
                cp = part[0]''')
rep('''                        if part[i + r] != cp:
                            for s in SITES:
                                acc[s].flush()
                            cp = part[i + r]
                        for s in SITES:
                            X = cur[s][r:e].float()
                            acc[s].add(X.reshape(-1, X.shape[-1]))
                        r = e''', '''                        if part[i + r] != cp:
                            for s in SITES:
                                acc[s].flush()
                                if am:
                                    am[s].flush()
                            cp = part[i + r]
                        for s in SITES:
                            X = cur[s][r:e].float()
                            acc[s].add(X.reshape(-1, X.shape[-1]))
                            if am:
                                am[s].add(X.reshape(-1, X.shape[-1]))
                        r = e''')
rep('''                for s in SITES:
                    R = acc[s].matrix(lams[j]).float()
                    n = R.shape[0]
                    if s not in Hu:
                        Hu[s] = torch.empty((J, n, n), device="cpu" if half else dev)
                    Hu[s][j] = hinv_upper(R).to(Hu[s].device)
                    del R
                    acc[s] = None
                del acc''', '''                for s in SITES:
                    if meth[j] in ("gptq", "sgpt"):
                        if phase == "smoke" and j == j_ref:
                            ref[s] = acc[s].matrix(0.0).float()
                        Hu[(s, j)] = hinv_upper(acc[s].matrix(lams[j]).float()).to("cpu" if half else dev)
                    elif meth[j] == "awq":
                        Cm[(s, j)] = acc[s].matrix(0.0).float()
                        XM[(s, j)] = am[s].mean().float().to(dev)
                    else:
                        Dg[(s, j)] = torch.diagonal(acc[s].matrix(0.0)).float().to(dev)
                    acc[s] = None
                del acc, am''')

# ---------------------------------------------------------------- compression step and pass 2
old_q = s[s.index('''            t0 = time.time()
            G = {}
            for s in SITES:'''):s.index('''            tl["pass2"] += time.time() - t0''')]
new_q = '''            t0 = time.time()
            store = {j: {} for j in range(J)}
            for mth in ("gptq", "sgpt"):
                js = [j for j in range(J) if meth[j] == mth]
                for s in SITES if js else []:
                    Wst = torch.cat([W[name] for name in SITE_MATS[s]], 0).float()
                    Hs = torch.stack([Hu.pop((s, j)) for j in js])
                    JC = mc.get("gptq_chunk", len(js))
                    for j0 in range(0, len(js), JC):
                        jj = js[j0:j0 + JC]
                        Hc = Hs[j0:j0 + len(jj)].to(dev)
                        if mth == "gptq":
                            codes, sc, ze = gptq_b(Wst, Hc, bits, group)
                            for k, j in enumerate(jj):
                                store[j][s] = ("q", pack4(codes[k]).cpu(), sc[k].float().cpu(), ze[k].to(torch.uint8).cpu(), None)
                            del codes, sc, ze
                        else:
                            Wp = sgpt_b(Wst, Hc, 0.5, group)
                            for k, j in enumerate(jj):
                                z = float((Wp[k] == 0).float().mean())
                                assert 0.499 <= z <= 0.51, ("sparsegpt sparsity", z)
                                store[j][s] = pack_sparse(Wp[k])
                                if j == j_ref and s in ref:
                                    Cr = ref.pop(s)
                                    R0 = reference_sgpt(Wst, Cr, jobs[j][1])
                                    flip = float(((R0 == 0) != (Wp[k] == 0)).float().mean())
                                    rel = float((R0 - Wp[k]).norm() / R0.norm())
                                    lr = proxy(Wst, Wp[k], Cr) / proxy(Wst, R0, Cr)    # layer reconstruction loss, ours / reference
                                    log(tag, phase, "SparseGPT reference check layer", li, "site", s, "mask disagreement", flip,
                                        "relative difference", rel, "loss ratio ours/reference", lr)
                                    assert flip < 5e-3 and abs(lr - 1) < 0.02, "SparseGPT does not match the reference"
                                    del Cr, R0
                            del Wp
                        del Hc
                        torch.cuda.empty_cache()
                    del Hs, Wst
            for j in [j for j in range(J) if meth[j] == "wanda"]:
                for s in SITES:
                    Wp = wanda_prune(torch.cat([W[name] for name in SITE_MATS[s]], 0).float(), Dg.pop((s, j)), 0.5)
                    assert abs(float((Wp == 0).float().mean()) - 0.5) < 2e-3
                    store[j][s] = pack_sparse(Wp)
                    del Wp
            for j in [j for j in range(J) if meth[j] == "awq"]:
                store[j] = awq_layer(li, layer, mods, W, streams[j], job_part[j], job_mode[j], job_np[j],
                                     {s: Cm.pop((s, j)) for s in SITES}, {s: XM.pop((s, j)) for s in SITES}, phase, slice_kw)
                torch.cuda.empty_cache()
            tl["gptq"] += time.time() - t0
            t0 = time.time()
            for j in range(J):
                if meth[j] != "awq":                  # AWQ propagates full-precision outputs (AutoAWQ, llm-awq)
                    set_layer(mods, store[j])
                st = streams[j]
                for i in range(0, st.shape[0], B):
                    x = st[i:i + B].to(dev)
                    st[i:i + B] = fwd(layer, x, slice_kw(x.shape[0])).cpu()
                torch.save(store[j], os.path.join(GQDIR, "%d_%d.pt" % (li, j)))
                for k, m in mods.items():
                    m.weight.data.copy_(W[k])
'''
s = s.replace(old_q, new_q)
rep('''            del G, W
            if dev == "cuda":''', '''            del store, W
            if dev == "cuda":''')

# ---------------------------------------------------------------- AWQ, set_layer (inside run_model, before pipeline)
rep('''    def pipeline(n_proc, enc_all, base_all, encq_all, bbase_all, phase):''', '''    def set_layer(mods, ent):
        for s in SITES:
            Q = unpack_entry(ent[s], dev, group)
            sizes = [mods[name].weight.shape[0] for name in SITE_MATS[s]]
            for name, part_ in zip(SITE_MATS[s], torch.split(Q, sizes, 0)):
                mods[name].weight.data.copy_(part_)

    def awq_layer(li, layer, mods, W, st, part, mode, npart, Cs, Xm, phase, slice_kw):
        """AutoAWQ on one decoder layer for one calibration job: scale search per group, clip search, RTN codes."""
        per = max(1, -(-64 // npart))                    # search subset: 64 windows, balanced over languages
        idx, cnt = [], {}
        for i, p in enumerate(part):
            if cnt.get(p, 0) < per:
                idx.append(i)
                cnt[p] = cnt.get(p, 0) + 1
        parts = [part[i] for i in idx]
        sub = dict(ai=[], akw=[], aargs=[], apos=[], ao=[], mi=[], mo=[])

        def pre_attn(mod, args, kwargs):
            pos = "hidden_states" not in kwargs
            sub["ai"].append((args[0] if pos else kwargs["hidden_states"]).detach())
            sub["aargs"].append(args[1:] if pos else args)
            sub["akw"].append({k: v for k, v in kwargs.items() if k != "hidden_states"})
            sub["apos"].append(pos)

        def post_attn(mod, args, out):
            sub["ao"].append((out[0] if isinstance(out, tuple) else out).detach().float())

        def pre_mlp(mod, args):
            sub["mi"].append(args[0].detach())

        def post_mlp(mod, args, out):
            sub["mo"].append(out.detach().float())
        hs = [layer.self_attn.register_forward_pre_hook(pre_attn, with_kwargs=True), layer.self_attn.register_forward_hook(post_attn),
              layer.mlp.register_forward_pre_hook(pre_mlp), layer.mlp.register_forward_hook(post_mlp)]
        X = st[idx]
        for i in range(0, X.shape[0], B):
            x = X[i:i + B].to(dev)
            fwd(layer, x, slice_kw(x.shape[0]))
        for h in hs:
            h.remove()
        del X

        def run_attn():
            err, en = [], []
            with torch.autocast("cuda", dtype=torch.float16, enabled=bool(amp)):
                for c in range(len(sub["ai"])):
                    x = sub["ai"][c]
                    out = layer.self_attn(x, *sub["aargs"][c], **sub["akw"][c]) if sub["apos"][c] else \\
                        layer.self_attn(*sub["aargs"][c], hidden_states=x, **sub["akw"][c])
                    y = (out[0] if isinstance(out, tuple) else out).float()
                    err.append(((y - sub["ao"][c]) ** 2).sum((1, 2)))
                    en.append((sub["ao"][c] ** 2).sum((1, 2)))
            return win_loss(err, en, parts, mode)

        def run_mlp():
            err, en = [], []
            with torch.autocast("cuda", dtype=torch.float16, enabled=bool(amp)):
                for c in range(len(sub["mi"])):
                    y = layer.mlp(sub["mi"][c]).float()
                    err.append(((y - sub["mo"][c]) ** 2).sum((1, 2)))
                    en.append((sub["mo"][c] ** 2).sum((1, 2)))
            return win_loss(err, en, parts, mode)

        def run_lin(name, site):
            return proxy(W[name], mods[name].weight.data, Cs[site])

        def qfake(Wm):
            return rtn(Wm, bits, group, sym=False)

        def search(names, site, run):
            Ws = torch.cat([W[n] for n in names], 0).float()
            g = Ws.abs().view(-1, group)
            w_mean = (g / (g.amax(1, keepdim=True) + 1e-6)).view(Ws.shape).mean(0)
            x_mean = Xm[site]
            for n in names:
                mods[n].weight.data.copy_(qfake(W[n].float()))
            l_rtn = run()
            best, best_r, best_s = float("inf"), -1, None
            for r in range(20):
                ratio = r / 20
                sc = (x_mean.pow(ratio) / (w_mean.pow(1 - ratio) + 1e-4)).clamp(min=1e-4)
                sc = sc / (sc.max() * sc.min()).sqrt()
                sc[torch.isinf(sc)] = 1
                sc[torch.isnan(sc)] = 1
                for n in names:
                    mods[n].weight.data.copy_(qfake(W[n].float() * sc) / sc)
                loss = run()
                if loss < best:
                    best, best_r, best_s = loss, ratio, sc.clone()
            for n in names:
                mods[n].weight.data.copy_(W[n])
            assert best_r >= 0, "AWQ scale search found no finite loss"
            return best_s, best_r, best, l_rtn

        S = {s: torch.ones_like(Xm[s]) for s in SITES}
        res = {}
        for site, names, run in (("attn", ["q", "k", "v"], run_attn), ("mlp", ["gate", "up"], run_mlp),
                                 ("down", ["down"], lambda: run_lin("down", "down"))):
            S[site], r_, l_, l0 = search(names, site, run)
            res[site] = (r_, l_, l0)
        if mods["v"].weight.shape == mods["o"].weight.shape:          # v -> o scaling only without grouped-query attention
            S["o"], r_, l_, l0 = search(["o"], "o", lambda: run_lin("o", "o"))
            res["o"] = (r_, l_, l0)
        del sub
        # clip search (AutoAWQ auto_clip: every linear except q and k), on the scaled weights and scaled inputs
        ent = {}
        for site in SITES:
            s_ = S[site]
            C = Cs[site] / (s_.unsqueeze(0) * s_.unsqueeze(1))
            n = C.shape[0]
            Cb = torch.stack([C[g:g + group, g:g + group] for g in range(0, n, group)])        # (G, group, group)
            rows = []
            for name in SITE_MATS[site]:
                w = (W[name].float() * s_).view(W[name].shape[0], -1, group)                 # (m, G, group)
                if name not in ("q", "k"):
                    omax = w.abs().amax(-1, keepdim=True)
                    best_e = torch.full(w.shape[:2], float("inf"), device=dev)
                    best_m = omax.clone()
                    for i_s in range(10):
                        mx = omax * (1 - i_s / 20)
                        dq = qfake(torch.clamp(w, -mx, mx).reshape(w.shape[0], -1)).view_as(w) - w
                        e = torch.einsum("ogi,gij,ogj->og", dq, Cb, dq)
                        better = e < best_e
                        best_e = torch.where(better, e, best_e)
                        best_m = torch.where(better.unsqueeze(-1), mx, best_m)
                    w = torch.clamp(w, -best_m, best_m)
                rows.append(w.reshape(W[name].shape[0], -1))
            codes, sc_, ze_ = rtn_codes(torch.cat(rows, 0), bits, group)
            ent[site] = ("q", pack4(codes).cpu(), sc_.float().cpu(), ze_.to(torch.uint8).cpu(), s_.cpu())
        if li < 2 or li == len(layers) - 1:
            log(tag, phase, "AWQ layer", li, "job part-mode", mode, "| best ratio, loss / RTN loss:",
                {k: (v[0], round(v[1] / max(v[2], 1e-30), 3)) for k, v in res.items()})
        return ent

    def pipeline(n_proc, enc_all, base_all, encq_all, bbase_all, phase):''')

# ---------------------------------------------------------------- evaluation variants
rep('''        def apply(kind, j):
            restore()
            for li in range(n_proc):
                mods = get_mods(layers[li])
                if kind == "gptq":
                    g = torch.load(os.path.join(GQDIR, "%d_%d.pt" % (li, j)))
                    for s in SITES:
                        p_, sc_, ze_ = g[s]
                        Q = dequant(unpack4(p_.to(dev)), sc_.to(dev), ze_.to(dev), group)
                        sizes = [mods[name].weight.shape[0] for name in SITE_MATS[s]]
                        for name, part_ in zip(SITE_MATS[s], torch.split(Q, sizes, 0)):
                            mods[name].weight.data.copy_(part_)
                elif kind == "rtn":
                    for k, m in mods.items():
                        m.weight.data.copy_(rtn(m.weight.data, bits, group, sym=False))

        variants = [("rtn", None, "rtn")] + [("gptq", j, "gptq|" + jkey(jobs[j])) for j in range(J)]''',
    '''        def apply(kind, j):
            restore()
            for li in range(n_proc):
                mods = get_mods(layers[li])
                if kind == "job":
                    set_layer(mods, torch.load(os.path.join(GQDIR, "%d_%d.pt" % (li, j))))
                elif kind == "rtn":
                    for k, m in mods.items():
                        m.weight.data.copy_(rtn(m.weight.data, bits, group, sym=False))
                elif kind == "mag":
                    for k, m in mods.items():
                        m.weight.data.copy_(mag_prune(m.weight.data, 0.5))

        variants = ([("rtn", None, "rtn"), ("mag", None, "mag")] if mc.get("baselines", True) else []) + \\
            [("job", j, vkey(jobs[j])) for j in range(J)]''')
rep('''    log(tag, "SMOKE OK", round(timing["smoke"], 1), "s")''', '''    log(tag, "SMOKE OK", round(timing["smoke"], 1), "s")
    if SMOKE_ONLY:
        log(tag, "smoke only: stopping before the full run")
        return
    nlin = sum(m.weight.numel() for li in range(len(layers)) for m in get_mods(layers[li]).values())
    need = nlin * (1.15 * sum(m_ in ("sgpt", "wanda") for m_ in meth) + 0.6 * sum(m_ in ("gptq", "awq") for m_ in meth)) / 2 ** 30
    free = shutil.disk_usage("/tmp").free / 2 ** 30
    log(tag, "disk for compressed weights: need about %.1f GB, free %.1f GB" % (need, free))
    assert free > 1.3 * need, "not enough disk for the compressed weights"''')
open(SP + "final_x2.py", "w", encoding="utf-8").write(s)
print("ok", len(s))
