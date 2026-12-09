import sys

s = open("kernel9/run.py", encoding="utf-8").read()


def rep(a, b, cnt=1):
    global s
    assert s.count(a) == cnt, (s.count(a), a[:90])
    s = s.replace(a, b)


s = s[s.index("import os"):]
s = ("# Experiment M4: audit of released GPTQ checkpoints. For an instruct model and its public 4-bit GPTQ release, compare\n"
     "# full precision, round-to-nearest on the same grid (symmetric, group 128), the released checkpoint, and our own\n"
     "# re-quantization (same settings, English-only vs balanced 21-language calibration). 21 languages BPB + Belebele.\n" + s)
rep('''    models=[dict(name="Qwen/Qwen3-8B-Base", tag="Qwen-8B")],
    jobs=[["EN", 0.01], ["EN", 0.1], ["EN", 1.0], ["BAL21", 0.01]],''', '''    models=[MODEL],
    jobs=[["EN", 0.1], ["BAL21", 0.1]],
    sym=True,''')
rep('''CFG = dict(''', '''MODEL = dict(name="Qwen/Qwen2.5-7B-Instruct", gptq="Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4", tag="Qwen2.5-7B-Instruct")
CFG = dict(''')

# symmetric grid support
rep('''def _qparams(g, maxq):
    xmin = g.min(-1).values.clamp(max=0)
    xmax = g.max(-1).values.clamp(min=0)''', '''SYM = [False]


def _qparams(g, maxq, sym=None):
    sym = SYM[0] if sym is None else sym
    xmin = g.min(-1).values.clamp(max=0)
    xmax = g.max(-1).values.clamp(min=0)
    if sym:
        xmax = torch.maximum(-xmin, xmax)
        xmin = -xmax''')
rep('''    scale = (xmax - xmin) / maxq
    zero = torch.round(-xmin / scale)
    return scale, zero''', '''    scale = (xmax - xmin) / maxq
    zero = torch.full_like(scale, (maxq + 1) / 2) if sym else torch.round(-xmin / scale)
    return scale, zero''')

# SLinear: bias, and released checkpoints with an arbitrary column-to-group map (act-order)
rep('''    def __init__(self, lin, dev, group):
        super().__init__()
        assert lin.bias is None
        self.w_cpu = lin.weight.data.to(torch.float16)
        self.dev, self.group, self.mode, self.w_gpu, self.q = dev, group, "cpu", None, None''', '''    def __init__(self, lin, dev, group):
        super().__init__()
        self.w_cpu = lin.weight.data.to(torch.float16)
        self.b = None if lin.bias is None else lin.bias.data.to(torch.float16).to(dev)
        self.dev, self.group, self.mode, self.w_gpu, self.q = dev, group, "cpu", None, None
        self.gidx = None''')
rep('''    def set_q(self, packed, scale, zero):
        self.w_gpu = None
        self.q = (packed.to(self.dev), scale.to(self.dev).half(), zero.to(self.dev).half())
        self.mode = "q"''', '''    def set_q(self, packed, scale, zero, gidx=None):
        self.w_gpu = None
        self.q = (packed.to(self.dev), scale.to(self.dev).half(), zero.to(self.dev).half())
        self.gidx = None if gidx is None else gidx.to(self.dev)
        self.mode = "q"''')
rep('''            p, sc, ze = self.q
            m = p.shape[0]
            c = unpack4(p).view(m, -1, self.group).half()
            return ((c - ze.unsqueeze(-1)) * sc.unsqueeze(-1)).view(m, -1)''', '''            p, sc, ze = self.q
            m = p.shape[0]
            if self.gidx is not None:
                c = unpack4(p).half()
                return (c - ze[:, self.gidx]) * sc[:, self.gidx]
            c = unpack4(p).view(m, -1, self.group).half()
            return ((c - ze.unsqueeze(-1)) * sc.unsqueeze(-1)).view(m, -1)''')
rep('''    def forward(self, x):
        return F.linear(x.to(torch.float16), self.weight_now())''', '''    def forward(self, x):
        return F.linear(x.to(torch.float16), self.weight_now(), self.b)''')


# released checkpoint reader
rep('''class Stop(Exception):
    pass


def run_model(''', '''def unpack_rows(qw):
    """GPTQ qweight (in/8, out) int32 -> (in, out) codes, 8 values per int32 along the input dimension."""
    sh = torch.arange(0, 32, 4, dtype=torch.int32, device=qw.device).view(1, 8, 1)
    return ((qw.unsqueeze(1) >> sh) & 15).reshape(-1, qw.shape[1]).to(torch.uint8)


def unpack_cols(qz):
    """GPTQ qzeros (groups, out/8) int32 -> (groups, out)."""
    sh = torch.arange(0, 32, 4, dtype=torch.int32, device=qz.device).view(1, 1, 8)
    return ((qz.unsqueeze(2) >> sh) & 15).reshape(qz.shape[0], -1)


class Released:
    """Reads one linear of a released GPTQ checkpoint (AutoGPTQ format) as codes (out, in), scale and zero (out, G), g_idx."""

    def __init__(self, repo):
        from huggingface_hub import snapshot_download
        from safetensors import safe_open
        self.dir = snapshot_download(repo, allow_patterns=["*.safetensors", "*.json"])
        idx = os.path.join(self.dir, "model.safetensors.index.json")
        files = sorted(set(json.load(open(idx))["weight_map"].values())) if os.path.exists(idx) else ["model.safetensors"]
        self.h = [safe_open(os.path.join(self.dir, f), framework="pt") for f in files]
        self.where = {k: h for h in self.h for k in h.keys()}
        self.offset = 1                          # AutoGPTQ v1 stores zero - 1; checked against the original weights below
        cfgp = os.path.join(self.dir, "quantize_config.json")
        self.qcfg = json.load(open(cfgp)) if os.path.exists(cfgp) else json.load(open(os.path.join(self.dir, "config.json"))).get("quantization_config")

    def get(self, prefix, dev):
        t = lambda k: self.where[prefix + "." + k].get_tensor(prefix + "." + k).to(dev)
        codes = unpack_rows(t("qweight")).T.contiguous()                   # (out, in)
        zero = (unpack_cols(t("qzeros")).to(torch.int32) + self.offset).T.contiguous().half()
        scale = t("scales").T.contiguous().half()
        n = codes.shape[1]
        key = prefix + ".g_idx"
        gidx = t("g_idx").long() if key in self.where else None
        group = self.qcfg.get("group_size", 128)
        if gidx is not None and torch.equal(gidx, torch.arange(n, device=dev) // group):
            gidx = None
        return pack4(codes), scale, zero, gidx


class Stop(Exception):
    pass


def run_model(''')

# use the checkpoint for one extra variant; RTN on the symmetric grid
rep('''        def apply(kind, j):
            all_mode(SLinear.set_cpu)
            for li in range(n_proc):
                mods = get_mods(layers[li])
                if kind == "gptq":''', '''        def apply(kind, j):
            all_mode(SLinear.set_cpu)
            for li in range(n_proc):
                mods = get_mods(layers[li])
                if kind == "rel":
                    for name, m in mods.items():
                        a_, b_ = NAMES[name]
                        m.set_q(*REL.get("model.layers.%d.%s.%s" % (li, a_, b_), dev))
                elif kind == "gptq":''')
rep('''        variants = [("rtn", None, "rtn")] + [("gptq", j, "gptq|" + jkey(jobs[j])) for j in range(J)]''',
    '''        variants = [("rel", None, "released"), ("rtn", None, "rtn")] + [("gptq", j, "gptq|" + jkey(jobs[j])) for j in range(J)]''')

# open the checkpoint, set the grid from its config, and check the zero-point convention on layer 0
rep('''    amp = True
    layer_bytes = sum(m.w_cpu.numel() * 2 for m in get_mods(layers[0]).values())''', '''    amp = True
    layer_bytes = sum(m.w_cpu.numel() * 2 for m in get_mods(layers[0]).values())
    global REL
    REL = Released(mc["gptq"])
    log(tag, "released checkpoint config", REL.qcfg)
    SYM[0] = bool(REL.qcfg.get("sym", True))
    assert int(REL.qcfg.get("bits", 4)) == bits and int(REL.qcfg.get("group_size", 128)) == group
    errs = {}
    for off in (0, 1):
        REL.offset = off
        e_ = []
        for name, m in get_mods(layers[0]).items():
            a_, b_ = NAMES[name]
            p_, sc_, ze_, gi_ = REL.get("model.layers.0.%s.%s" % (a_, b_), dev)
            c_ = unpack4(p_).half()
            Wq = (c_ - ze_[:, gi_]) * sc_[:, gi_] if gi_ is not None else \\
                ((c_.view(c_.shape[0], -1, group) - ze_.unsqueeze(-1)) * sc_.unsqueeze(-1)).view(c_.shape[0], -1)
            w0 = m.w_cpu.to(dev).float()
            e_.append(float((Wq.float() - w0).norm() / w0.norm()))
        errs[off] = e_
    REL.offset = 0 if np.mean(errs[0]) < np.mean(errs[1]) else 1
    log(tag, "zero-point offset check (relative weight error per linear):", errs, "-> offset", REL.offset)
    for name, m in get_mods(layers[0]).items():
        c_, s_, z_ = rtn_codes(m.w_cpu.to(dev), bits, group)
        Wr = ((c_.view(c_.shape[0], -1, group).float() - z_.unsqueeze(-1)) * s_.unsqueeze(-1)).view(c_.shape[0], -1)
        w0 = m.w_cpu.to(dev).float()
        log(tag, "layer 0", name, "RTN relative weight error %.4f" % float((Wr - w0).norm() / w0.norm()))''')
rep('''GQDIR = "/tmp/gq"''', '''GQDIR = "/tmp/gq"
REL = None''')
# NAMES must be global for apply; it is defined inside run_model before use, fine. Results file name
open(sys.argv[1], "w", encoding="utf-8").write(s)
print("ok")
