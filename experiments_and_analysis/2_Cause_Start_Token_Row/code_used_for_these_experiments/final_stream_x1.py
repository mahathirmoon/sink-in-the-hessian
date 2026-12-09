# X1 on the FINAL PIPELINE (streaming engine): start-token (sink) surgery on the calibration matrix and extra
# calibration draws. Everything else (data, GPTQ, evaluation) is the final streaming engine unchanged.
# FINAL PIPELINE (streaming engine, 7-8B). Same grid as the resident engine (language x start-token format x damping,
# calibration draws) for base models; for instruct models also the released GPTQ checkpoint and X->English
# translation (chrF). Evaluation: FLORES BPB with and without the start token, WikiText-2 with and without it,
# Belebele for the key variants.
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import sys, time, json, math, random, unicodedata, subprocess, gc, traceback, shutil

import numpy as np
import torch
import torch.nn as nn

MODEL = MODEL_HERE
CFG = dict(
    models=[MODEL],
    jobs=[],
    act_reserve_gb=5.0,
    core=["en", "ru", "hi", "bn", "sw"],
    extra=["zh", "es", "fr", "de", "ja", "ar", "ko", "tr", "vi", "th", "id", "fa", "ur", "ta", "te", "yo"],
    bele={"en": "eng_Latn", "ru": "rus_Cyrl", "hi": "hin_Deva", "bn": "ben_Beng", "sw": "swh_Latn",
          "zh": "zho_Hans", "es": "spa_Latn", "fr": "fra_Latn", "de": "deu_Latn", "ja": "jpn_Jpan",
          "ar": "arb_Arab", "ko": "kor_Hang", "tr": "tur_Latn", "vi": "vie_Latn", "th": "tha_Thai",
          "id": "ind_Latn", "fa": "pes_Arab", "ur": "urd_Arab", "ta": "tam_Taml", "te": "tel_Telu",
          "yo": "yor_Latn"},
    seq_len=512, n_en=160, n_core=32, n_extra=8,
    n_eval=100, n_eval_extra=60, n_bele=300, bs=4, eval_bs=16, tok_budget=8000,
    bits=4, group=128,
)
SITES = ["down", "mlp", "attn", "o"]
SITE_MATS = {"attn": ["q", "k", "v"], "o": ["o"], "mlp": ["gate", "up"], "down": ["down"]}
GQDIR = "/tmp/gq"
WT2_TEXT = []
REL = None


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def jkey(j):
    return "%s|%g|%s|d%d" % (j[0], j[1], j[2], j[3])


# ----------------------------------------------------------------------------- math
def reg(Ch, lam):
    """(1-lam) * C_hat + (lam/n) * I, for a trace-one matrix C_hat."""
    n = Ch.shape[0]
    return (1 - lam) * Ch + (lam / n) * torch.eye(n, dtype=Ch.dtype, device=Ch.device)


def norm_tr(C):
    return C / C.trace()


def safe_chol(A, upper=False):
    L, info = torch.linalg.cholesky_ex(A, upper=upper)
    if int(info) != 0:
        L = torch.linalg.cholesky(A.double(), upper=upper).to(A.dtype)
    return L


def hinv_upper(R):
    """Upper Cholesky factor of R^-1 (fp32, double fallback)."""
    L = safe_chol(R)
    return safe_chol(torch.cholesky_inverse(L), upper=True)


SYM = [False]


def _qparams(g, maxq, sym=None):
    sym = SYM[0] if sym is None else sym
    xmin = g.min(-1).values.clamp(max=0)
    xmax = g.max(-1).values.clamp(min=0)
    if sym:
        xmax = torch.maximum(-xmin, xmax)
        xmin = -xmax
    same = (xmin == 0) & (xmax == 0)
    xmin = torch.where(same, -torch.ones_like(xmin), xmin)
    xmax = torch.where(same, torch.ones_like(xmax), xmax)
    scale = (xmax - xmin) / maxq
    zero = torch.full_like(scale, (maxq + 1) / 2) if sym else torch.round(-xmin / scale)
    return scale, zero


@torch.no_grad()
def gptq_b(W, Hinv, bits, group=128):
    """Batched reference GPTQ. W: (m, n). Hinv: (J, n, n) upper Cholesky factors of H^-1, one per job."""
    J, (m, n) = Hinv.shape[0], W.shape
    Wb = W.float().unsqueeze(0).repeat(J, 1, 1)
    codes = torch.empty((J, m, n), dtype=torch.uint8, device=W.device)
    scales, zeros = [], []
    maxq = 2 ** bits - 1
    for i1 in range(0, n, group):
        i2 = min(i1 + group, n)
        W1 = Wb[:, :, i1:i2].clone()
        E1 = torch.zeros_like(W1)
        H1 = Hinv[:, i1:i2, i1:i2]
        scale, zero = _qparams(W1, maxq)
        for i in range(i2 - i1):
            w = W1[:, :, i]
            c = torch.clamp(torch.round(w / scale) + zero, 0, maxq)
            q = scale * (c - zero)
            codes[:, :, i1 + i] = c.to(torch.uint8)
            err = (w - q) / H1[:, i, i].unsqueeze(1)
            W1[:, :, i:] -= err.unsqueeze(2) * H1[:, i, i:].unsqueeze(1)
            E1[:, :, i] = err
        if i2 < n:
            Wb[:, :, i2:] -= torch.bmm(E1, Hinv[:, i1:i2, i2:])
        scales.append(scale)
        zeros.append(zero)
    return codes, torch.stack(scales, -1), torch.stack(zeros, -1)


def dequant(codes, scale, zero, group=128):
    n = codes.shape[-1]
    s = scale.repeat_interleave(group, dim=-1)[..., :n]
    z = zero.repeat_interleave(group, dim=-1)[..., :n]
    return s * (codes.float() - z.float())


def pack4(codes):
    return (codes[..., 0::2] << 4) | codes[..., 1::2]


def unpack4(p):
    return torch.stack([p >> 4, p & 15], -1).reshape(*p.shape[:-1], p.shape[-1] * 2)


@torch.no_grad()
def rtn(W, bits, group=128):
    W = W.float()
    Q = torch.zeros_like(W)
    maxq = 2 ** bits - 1
    for i1 in range(0, W.shape[1], group):
        g = W[:, i1:i1 + group]
        scale, zero = _qparams(g, maxq)
        scale, zero = scale.unsqueeze(1), zero.unsqueeze(1)
        Q[:, i1:i1 + group] = scale * (torch.clamp(torch.round(g / scale) + zero, 0, maxq) - zero)
    return Q


# ----------------------------------------------------------------------------- calibration design
def cond_spec(cfg, extra):
    core, nc, ne = cfg["core"], cfg["n_core"], cfg["n_en"]
    spec = {"EN": ("mix", [("en", 0, ne)]), "BAL": ("bal", [(l, 0, nc) for l in core])}
    if extra:
        spec["BAL21"] = ("bal", [(l, 0, cfg["n_extra"]) for l in core + extra])
    return spec


class CovAcc:
    """Streaming calibration matrix for one job and one site: flush once per part (language)."""

    def __init__(self, mode, n_parts):
        self.mode, self.n_parts, self.T, self.acc = mode, n_parts, None, None

    def add(self, x):
        g = x.T @ x
        self.T = g if self.T is None else self.T + g

    def flush(self):
        if self.T is None:
            return
        t = self.T                                  # fp32, in place: the MLP width of 7B models is too large for fp64 copies
        if self.mode == "bal":
            t.div_(t.trace())
        if self.acc is None:
            self.acc = t
        else:
            self.acc.add_(t)
            del t
        self.T = None

    def matrix(self, lam):
        self.flush()
        C = self.acc.div(self.n_parts) if self.mode == "bal" else self.acc.div(self.acc.trace())
        self.acc = None
        n = C.shape[0]
        C.mul_(1 - lam)
        C.diagonal().add_(lam / n)
        return C


# ----------------------------------------------------------------------------- data
def wiki_texts(lang):
    from datasets import load_dataset
    for ex in load_dataset("wikimedia/wikipedia", "20231101." + lang, split="train", streaming=True):
        text = unicodedata.normalize("NFC", ex["text"]).strip()
        if len(text) >= 500:
            yield text


def token_windows(tok, texts, n_windows, seq_len):
    buf, out, used = [], [], []
    for text in texts:
        used.append(text)
        buf.extend(tok(text[:8000], add_special_tokens=False)["input_ids"][:2 * seq_len])
        while len(buf) >= seq_len:
            out.append(buf[:seq_len])
            buf = buf[seq_len:]
            if len(out) >= n_windows:
                return out, used
    raise RuntimeError("not enough text")


def load_bele(code):
    from datasets import load_dataset
    try:
        ds = load_dataset("facebook/belebele", code, split="test")
    except Exception:
        ds = load_dataset("facebook/belebele", split=code)
    P, Q = {}, {}
    for ex in ds:
        P.setdefault(ex["link"], ex["flores_passage"])
        Q[(ex["link"], int(ex["question_number"]))] = (ex["flores_passage"], ex["question"],
                                                       [ex["mc_answer%d" % i] for i in range(1, 5)],
                                                       int(ex["correct_answer_num"]) - 1)
    return P, Q


def bele_prompt(p, q, opts):
    nf = lambda s: unicodedata.normalize("NFC", s).strip()
    return "P: %s\nQ: %s\nA: %s\nB: %s\nC: %s\nD: %s\nAnswer:" % (nf(p), nf(q), *[nf(o) for o in opts])


# ----------------------------------------------------------------------------- eval
def batches(seqs, bs, budget):
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    out, cur = [], []
    for i in order:
        if cur and (len(cur) >= bs or len(seqs[i]) * (len(cur) + 1) > budget):
            out.append(cur)
            cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


def pad(seqs, idx, start_id, dev):
    T = max(len(seqs[i]) for i in idx)
    inp = torch.full((len(idx), T), start_id, dtype=torch.long)
    att = torch.zeros((len(idx), T), dtype=torch.long)
    for r, i in enumerate(idx):
        inp[r, :len(seqs[i])] = torch.tensor(seqs[i])
        att[r, :len(seqs[i])] = 1
    return inp.to(dev), att.to(dev), T


@torch.no_grad()
def _batch_nll(model, seqs, idx, start_id, dev, amp):
    inp, att, T = pad(seqs, idx, start_id, dev)
    with torch.autocast("cuda", dtype=torch.float16, enabled=bool(amp)):
        h = model.model(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state
    s = torch.zeros(len(idx), dtype=torch.float64, device=inp.device)
    step = max(16, 2048 // len(idx))
    for c0 in range(0, T - 1, step):
        c1 = min(c0 + step, T - 1)
        with torch.autocast("cuda", dtype=torch.float16, enabled=bool(amp)):
            lg = model.lm_head(h[:, c0:c1])
        lp = torch.log_softmax(lg.float(), dim=-1)
        tn = -lp.gather(-1, inp[:, c0 + 1:c1 + 1].unsqueeze(-1)).squeeze(-1)
        s += (tn * att[:, c0 + 1:c1 + 1]).sum(1).double()
        del lg, lp, tn
    return (s / math.log(2)).cpu().numpy()


@torch.no_grad()
def _batch_mc(model, seqs, idx, start_id, dev, amp, letters):
    inp, att, T = pad(seqs, idx, start_id, dev)
    with torch.autocast("cuda", dtype=torch.float16, enabled=bool(amp)):
        h = model.model(input_ids=inp, attention_mask=att, use_cache=False).last_hidden_state
        last = torch.tensor([len(seqs[i]) - 1 for i in idx], device=dev)
        lg = model.lm_head(h[torch.arange(len(idx), device=dev), last])
    return torch.log_softmax(lg.float()[:, letters], -1).cpu().numpy()


def run_batched(fn, seqs, bs, budget, width):
    res = np.zeros((len(seqs),) + width)
    todo = batches(seqs, bs, budget)
    k = 0
    while k < len(todo):
        idx = todo[k]
        try:
            res[idx] = fn(idx)
            k += 1
        except RuntimeError as e:
            if "out of memory" not in str(e).lower() or len(idx) == 1:
                raise
            gc.collect()
            torch.cuda.empty_cache()
            todo[k:k + 1] = [idx[:len(idx) // 2], idx[len(idx) // 2:]]
            log("eval: out of memory, splitting a batch of", len(idx))
    return res


def eval_nll(model, enc, start_id, dev, cfg, amp):
    return {l: run_batched(lambda idx: _batch_nll(model, s, idx, start_id, dev, amp), s, cfg["eval_bs"], cfg["tok_budget"], ())
            for l, s in enc.items()}


def eval_mc(model, encq, start_id, dev, cfg, amp, letters):
    return {l: run_batched(lambda idx: _batch_mc(model, s, idx, start_id, dev, amp, letters), s, cfg["eval_bs"], cfg["tok_budget"], (4,))
            for l, s in encq.items()}


# ----------------------------------------------------------------------------- 8B on one T4: weights on the CPU, 4-bit codes on the GPU
import torch.nn.functional as F


@torch.no_grad()
def rtn_codes(W, bits, group=128):
    """RTN on the same asymmetric min-max grid, returned as codes, scale and zero (like gptq_b with J=1)."""
    W = W.float()
    m, n = W.shape
    G = W.view(m, n // group, group)
    maxq = 2 ** bits - 1
    scale, zero = _qparams(G, maxq)                      # (m, n/group)
    c = torch.clamp(torch.round(G / scale.unsqueeze(-1)) + zero.unsqueeze(-1), 0, maxq)
    return c.view(m, n).to(torch.uint8), scale, zero


class SLinear(nn.Module):
    """A bias-free linear whose fp16 weight lives on the CPU. Modes: 'cpu' (copied to the GPU for every call),
    'gpu' (resident fp16 copy), 'q' (packed 4-bit codes on the GPU, dequantized in fp16 for every call)."""

    def __init__(self, lin, dev, group):
        super().__init__()
        self.w_cpu = lin.weight.data.to(torch.float16)
        self.b = None if lin.bias is None else lin.bias.data.to(torch.float16).to(dev)
        self.dev, self.group, self.mode, self.w_gpu, self.q = dev, group, "cpu", None, None
        self.gidx = None

    def set_gpu(self):
        self.w_gpu, self.q, self.mode = self.w_cpu.to(self.dev), None, "gpu"

    def set_cpu(self):
        self.w_gpu, self.q, self.mode = None, None, "cpu"

    def set_q(self, packed, scale, zero, gidx=None):
        self.w_gpu = None
        self.q = (packed.to(self.dev), scale.to(self.dev).half(), zero.to(self.dev).half())
        self.gidx = None if gidx is None else gidx.to(self.dev)
        self.mode = "q"

    def weight_now(self):
        if self.mode == "gpu":
            return self.w_gpu
        if self.mode == "q":
            p, sc, ze = self.q
            m = p.shape[0]
            if self.gidx is not None:
                c = unpack4(p).half()
                return (c - ze[:, self.gidx]) * sc[:, self.gidx]
            c = unpack4(p).view(m, -1, self.group).half()
            return ((c - ze.unsqueeze(-1)) * sc.unsqueeze(-1)).view(m, -1)
        return self.w_cpu.to(self.dev, non_blocking=True)

    def forward(self, x):
        return F.linear(x.to(torch.float16), self.weight_now(), self.b)


def unpack_rows(qw):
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


LNAMES = {"en": "English", "ru": "Russian", "hi": "Hindi", "bn": "Bengali", "sw": "Swahili", "zh": "Chinese", "es": "Spanish",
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
        msgs = [[{"role": "user", "content": "Translate the following %s text into English. Reply with the English translation only.\n\n%s" % (ln, t)}]
                for ln, t, _, _ in src[b0:b0 + bs]]
        texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in msgs]
        e = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            g = model.generate(**e, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        out += [x.strip() for x in tok.batch_decode(g[:, e["input_ids"].shape[1]:], skip_special_tokens=True)]
    return out


class Stop(Exception):
    pass


def run_model(mc, cfg, texts_cal, passages, links, bq, qkeys, core, extra, dev, t_start):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tag, bits, group, B = mc["tag"], cfg["bits"], cfg["group"], cfg["bs"]
    langs = core + extra
    timing = {}
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(mc["name"])
    start_id = tok.bos_token_id if tok.bos_token_id is not None else tok.convert_tokens_to_ids("<|endoftext|>")
    assert isinstance(start_id, int) and start_id >= 0
    log(tag, "start token", start_id, tok.convert_ids_to_tokens(start_id))
    letters = []
    for L in "ABCD":
        ids = tok(" " + L, add_special_tokens=False)["input_ids"]
        assert len(ids) == 1, (L, ids)
        letters.append(ids[0])
    trans = None
    if mc.get("translate"):
        tl_langs = [l for l in langs if l != "en"]
        tlinks = links[:mc.get("n_translate", 30)]
        trans = dict(src=[(LNAMES[l], unicodedata.normalize("NFC", passages[l][k]).strip(), l, i) for l in tl_langs for i, k in enumerate(tlinks)],
                     ref=[unicodedata.normalize("NFC", passages["en"][k]).strip() for k in tlinks])
    jobs_cfg = [tuple(j) for j in mc["jobs"]]
    ndraw = max(j[3] for j in jobs_cfg) + 1
    bscope = mc.get("bele_scope", [])
    windows = {}
    for l in langs:
        need = (cfg["n_en"] if l == "en" else (cfg["n_core"] if l in core else cfg["n_extra"])) * ndraw
        try:
            windows[l], _ = token_windows(tok, texts_cal[l], need, cfg["seq_len"])
        except RuntimeError:
            windows[l], _ = token_windows(tok, wiki_texts(l), need, cfg["seq_len"])
    texts = {l: [unicodedata.normalize("NFC", passages[l][k]).strip() for k in (links if l in core else links[:cfg["n_eval_extra"]])]
             for l in langs}
    enc = {l: [[start_id] + tok(t, add_special_tokens=False)["input_ids"] for t in texts[l]] for l in langs}
    enc_nb = {l: [x[1:] for x in enc[l]] for l in langs}
    wids = tok(WT2_TEXT[0], add_special_tokens=False)["input_ids"]
    enc_wt = [wids[i:i + 2048] for i in range(0, len(wids) - 2048 + 1, 2048)][:mc.get("n_wt", 60)]
    enc_wtb = [[start_id] + w[:-1] for w in enc_wt]
    nbytes = {l: np.array([len(t.encode("utf-8")) for t in texts[l]], dtype=np.float64) for l in langs}
    encq = {l: [[start_id] + tok(bele_prompt(*bq[l][k][:3]), add_special_tokens=False)["input_ids"] for k in qkeys] for l in langs}
    gold = {l: [bq[l][k][3] for k in qkeys] for l in langs}

    spec = cond_spec(cfg, extra)
    jobs = [j for j in jobs_cfg if j[0] in spec]
    J = len(jobs)
    lams = [j[1] / (1 + j[1]) for j in jobs]
    alt_id = tok("\n", add_special_tokens=False)["input_ids"][-1]
    assert alt_id != start_id
    log(tag, "alt start token", alt_id, repr(tok.convert_ids_to_tokens(alt_id)))
    FMTS = ("mid", "bos", "mid-1", "bos-1", "midB", "bosM", "alt")
    job_ids, job_part, job_mode, job_np, job_w = [], [], [], [], []
    for jb in jobs:
        c, dr, fmt = jb[0], jb[3], jb[2]
        assert fmt in FMTS, fmt
        mode, parts = spec[c]
        ids, part, wt = [], [], []
        for pi, (l, a, b) in enumerate(parts):
            off = (b - a) * dr                                  # draw k = the k-th disjoint block of windows
            mid_ws = windows[l][a + off:b + off]
            n, T = len(mid_ws), len(mid_ws[0])
            bos_ws = [[start_id] + w[:-1] for w in mid_ws]
            rest = [0.0] + [1.0] * (T - 1)                      # every position except 0
            first = lambda k: [float(k)] + [0.0] * (T - 1)      # position 0 only, with weight k
            if fmt == "mid":
                ws = mid_ws
            elif fmt == "bos":                       # start every calibration window with the start token, as at inference
                ws = bos_ws
            elif fmt == "alt":
                ws = [[alt_id] + w[:-1] for w in mid_ws]
            elif fmt == "mid-1":
                ws, wt = mid_ws, wt + [rest] * n
            elif fmt == "bos-1":
                ws, wt = bos_ws, wt + [rest] * n
            elif fmt == "midB":                      # one bos window carries the (context-free) start-token row, weight n
                ws, wt = mid_ws + bos_ws[:1], wt + [rest] * n + [first(n)]
            elif fmt == "bosM":
                ws, wt = bos_ws + mid_ws, wt + [rest] * n + [first(1)] * n
            ids += ws
            part += [pi] * len(ws)
        assert len(wt) in (0, len(ids)), (fmt, len(wt), len(ids))
        job_ids.append(torch.tensor(ids, dtype=torch.long))
        job_part.append(part)
        job_mode.append(mode)
        job_np.append(len(parts))
        job_w.append(torch.tensor(wt, dtype=torch.float32).sqrt() if wt else None)
    log(tag, "row weight per job (None = all rows, weight 1)",
        [(jkey(j), len(p), None if w is None else round(float((w ** 2).sum()))) for j, p, w in zip(jobs, job_part, job_w)])
    log(tag, "jobs", [(jkey(j), len(p), round(lm, 4)) for j, p, lm in zip(jobs, job_part, lams)])

    # load on the CPU in fp16; move everything except the decoder linears to the GPU
    model = AutoModelForCausalLM.from_pretrained(mc["name"], torch_dtype=torch.float16, low_cpu_mem_usage=True).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    layers = model.model.layers
    NAMES = {"q": ("self_attn", "q_proj"), "k": ("self_attn", "k_proj"), "v": ("self_attn", "v_proj"), "o": ("self_attn", "o_proj"),
             "gate": ("mlp", "gate_proj"), "up": ("mlp", "up_proj"), "down": ("mlp", "down_proj")}
    for layer in layers:
        for k, (a, b) in NAMES.items():
            parent = getattr(layer, a)
            setattr(parent, b, SLinear(getattr(parent, b), dev, group))
    gc.collect()
    for name, mod in model.named_modules():
        if isinstance(mod, SLinear):
            continue
        if "norm" in type(mod).__name__.lower():
            mod.float()
    model.model.embed_tokens.register_forward_hook(lambda m, i, o: o.float())     # fp32 residual stream
    # move non-SLinear parameters and buffers to the GPU
    for mod in model.modules():
        if isinstance(mod, SLinear):
            continue
        for pn, p in list(mod.named_parameters(recurse=False)):
            p.data = p.data.to(dev)
        for bn, b in list(mod.named_buffers(recurse=False)):
            setattr(mod, bn, b.to(dev)) if b is not None else None
    torch.cuda.empty_cache()
    timing["load"] = time.time() - t0
    log(tag, "loaded; GPU GB", round(torch.cuda.memory_allocated() / 2 ** 30, 2), "| disk free GB",
        round(shutil.disk_usage("/tmp").free / 2 ** 30, 1))

    def get_mods(layer):
        return {k: getattr(getattr(layer, a), b) for k, (a, b) in NAMES.items()}

    amp = True
    layer_bytes = sum(m.w_cpu.numel() * 2 for m in get_mods(layers[0]).values())
    global REL
    REL = None
    SYM[0] = False
    if mc.get("gptq"):
        REL = Released(mc["gptq"])
        log(tag, "released checkpoint config", REL.qcfg)
        SYM[0] = bool(REL.qcfg.get("sym", True))
        assert int(REL.qcfg.get("bits", 4)) == bits and int(REL.qcfg.get("group_size", 128)) == group
    errs = {}
    for off in ((0, 1) if REL is not None else ()):
        REL.offset = off
        e_ = []
        for name, m in get_mods(layers[0]).items():
            a_, b_ = NAMES[name]
            p_, sc_, ze_, gi_ = REL.get("model.layers.0.%s.%s" % (a_, b_), dev)
            c_ = unpack4(p_).half()
            Wq = (c_ - ze_[:, gi_]) * sc_[:, gi_] if gi_ is not None else \
                ((c_.view(c_.shape[0], -1, group) - ze_.unsqueeze(-1)) * sc_.unsqueeze(-1)).view(c_.shape[0], -1)
            w0 = m.w_cpu.to(dev).float()
            e_.append(float((Wq.float() - w0).norm() / w0.norm()))
        errs[off] = e_
    if REL is not None:
        REL.offset = 0 if np.mean(errs[0]) < np.mean(errs[1]) else 1
        log(tag, "zero-point offset check (relative weight error per linear):", errs, "-> offset", REL.offset)
    for name, m in get_mods(layers[0]).items():
        c_, s_, z_ = rtn_codes(m.w_cpu.to(dev), bits, group)
        Wr = ((c_.view(c_.shape[0], -1, group).float() - z_.unsqueeze(-1)) * s_.unsqueeze(-1)).view(c_.shape[0], -1)
        w0 = m.w_cpu.to(dev).float()
        log(tag, "layer 0", name, "RTN relative weight error %.4f" % float((Wr - w0).norm() / w0.norm()))

    def all_mode(fn):
        for layer in layers:
            for m in get_mods(layer).values():
                fn(m)
        torch.cuda.empty_cache()

    def set_base():
        all_mode(SLinear.set_cpu)
        free = torch.cuda.mem_get_info()[0]
        K = max(0, min(len(layers), int((free - cfg["act_reserve_gb"] * 2 ** 30) / layer_bytes)))
        for li in range(K):
            for m in get_mods(layers[li]).values():
                m.set_gpu()
        log(tag, "base mode: %d of %d layers resident on the GPU" % (K, len(layers)))

    set_base()
    t0 = time.time()
    base = eval_nll(model, enc, start_id, dev, cfg, amp=amp)
    assert all(np.isfinite(base[l]).all() for l in langs), "non-finite baseline"
    timing["eval_base"] = time.time() - t0
    log(tag, "baseline BPB", {l: round(float(base[l].sum() / nbytes[l].sum()), 4) for l in langs}, "sec", round(timing["eval_base"], 1))
    base_nb = eval_nll(model, enc_nb, start_id, dev, cfg, amp=amp)
    wt_base = (eval_nll(model, {"w": enc_wt}, start_id, dev, cfg, amp=amp)["w"], eval_nll(model, {"w": enc_wtb}, start_id, dev, cfg, amp=amp)["w"])
    t0 = time.time()
    bbase = eval_mc(model, encq, start_id, dev, cfg, amp, letters) if "base" in bscope else {l: np.zeros((0, 4)) for l in langs}
    timing["bele_base"] = time.time() - t0
    if len(bbase[langs[0]]):
        log(tag, "baseline Belebele accuracy", {l: round(float(np.mean(bbase[l].argmax(1) == np.array(gold[l]))), 3) for l in langs},
        "sec", round(timing["bele_base"], 1))
    all_mode(SLinear.set_cpu)

    def fwd(layer, x, kw):
        with torch.autocast("cuda", dtype=torch.float16, enabled=True):
            out = layer(x, **kw)
        return (out[0] if isinstance(out, tuple) else out).float()

    def pipeline(n_proc, enc_all, base_all, encq_all, bbase_all, phase):
        tl = {"pass1": 0.0, "chol": 0.0, "gptq": 0.0, "pass2": 0.0}
        cache = {"x": [], "kw": None}
        shutil.rmtree(GQDIR, ignore_errors=True)
        os.makedirs(GQDIR, exist_ok=True)

        class Catcher(nn.Module):
            def __init__(self, module):
                super().__init__()
                self.module = module

            def forward(self, x, *args, **kwargs):
                cache["x"].append(x.detach().float().cpu())
                if cache["kw"] is None:
                    cache["kw"] = kwargs
                raise Stop

        layers[0] = Catcher(layers[0])
        streams = []
        for ids in job_ids:
            cache["x"] = []
            for i in range(0, ids.shape[0], B):
                try:
                    model(input_ids=ids[i:i + B].to(dev), use_cache=False)
                except Stop:
                    pass
            streams.append(torch.cat(cache["x"]))
        layers[0] = layers[0].module
        kw = cache["kw"]
        for j in range(J):
            if jobs[j][2] in ("bos", "bos-1"):
                r0 = streams[j][:, 0]
                log(tag, phase, "premise: start-token rows at layer 0 identical across windows, max |diff|",
                    float((r0 - r0[:1]).abs().max()), jkey(jobs[j]))
                break

        def slice_kw(b):
            def f(v):
                if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == B and b != B:
                    return v[:b]
                if isinstance(v, (tuple, list)):
                    return type(v)(f(u) for u in v)
                return v
            return {k: f(v) for k, v in kw.items()}

        for li in range(n_proc):
            layer = layers[li]
            mods = get_mods(layer)
            for m in mods.values():
                m.set_gpu()
            cur = {}

            def mk(site):
                def hook(mod, inp):
                    cur[site] = inp[0].detach()
                return hook

            hooks = [mods["q"].register_forward_pre_hook(mk("attn")), mods["o"].register_forward_pre_hook(mk("o")),
                     mods["gate"].register_forward_pre_hook(mk("mlp")), mods["down"].register_forward_pre_hook(mk("down"))]
            Hu = {}
            for j in range(J):
                t0 = time.time()
                st, part = streams[j], job_part[j]
                acc = {s: CovAcc(job_mode[j], job_np[j]) for s in SITES}
                cp = part[0]
                for i in range(0, st.shape[0], B):
                    x = st[i:i + B].to(dev)
                    fwd(layer, x, slice_kw(x.shape[0]))
                    r = 0
                    while r < x.shape[0]:
                        e = r
                        while e < x.shape[0] and part[i + e] == part[i + r]:
                            e += 1
                        if part[i + r] != cp:
                            for s in SITES:
                                acc[s].flush()
                            cp = part[i + r]
                        wj = job_w[j]
                        for s in SITES:
                            X = cur[s][r:e].float()
                            if wj is not None:                  # sqrt-weights: row weight w enters x x^T as w
                                X = X * wj[i + r:i + e].to(X.device).unsqueeze(-1)
                            acc[s].add(X.reshape(-1, X.shape[-1]))
                        r = e
                cur.clear()
                tl["pass1"] += time.time() - t0
                t0 = time.time()
                for s in SITES:
                    R = acc[s].matrix(lams[j]).float()
                    n = R.shape[0]
                    if s not in Hu:
                        Hu[s] = torch.empty((J, n, n), device="cpu")
                    Hu[s][j] = hinv_upper(R).cpu()
                    del R
                    acc[s] = None
                del acc
                torch.cuda.empty_cache()
                tl["chol"] += time.time() - t0
            for h in hooks:
                h.remove()
            t0 = time.time()
            G = {}
            for s in SITES:
                Wst = torch.cat([mods[name].w_gpu for name in SITE_MATS[s]], 0)
                codes, scale, zero = gptq_b(Wst, Hu.pop(s).to(dev), bits, group)
                sizes = [mods[name].w_cpu.shape[0] for name in SITE_MATS[s]]
                G[s] = (torch.split(pack4(codes), sizes, 1), torch.split(scale, sizes, 1), torch.split(zero.to(torch.uint8), sizes, 1))
                del Wst, codes, scale, zero
                torch.cuda.empty_cache()
            tl["gptq"] += time.time() - t0
            t0 = time.time()
            for j in range(J):
                save = {}
                for s in SITES:
                    P, SC, ZE = G[s]
                    for t_, name in enumerate(SITE_MATS[s]):
                        mods[name].set_q(P[t_][j], SC[t_][j], ZE[t_][j])
                        save[name] = (P[t_][j].cpu(), SC[t_][j].half().cpu(), ZE[t_][j].cpu())
                torch.save(save, os.path.join(GQDIR, "%d_%d.pt" % (li, j)))
                st = streams[j]
                for i in range(0, st.shape[0], B):
                    x = st[i:i + B].to(dev)
                    st[i:i + B] = fwd(layer, x, slice_kw(x.shape[0])).cpu()
            for m in mods.values():
                m.set_cpu()
            del G
            torch.cuda.empty_cache()
            tl["pass2"] += time.time() - t0
            log(tag, phase, "layer", li, {k: round(v, 1) for k, v in tl.items()}, "elapsed", round(time.time() - t_start),
                "gpu peak GB", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2))
        del streams
        gc.collect()

        def apply(kind, j):
            all_mode(SLinear.set_cpu)
            for li in range(n_proc):
                mods = get_mods(layers[li])
                if kind == "rel":
                    for name, m in mods.items():
                        a_, b_ = NAMES[name]
                        m.set_q(*REL.get("model.layers.%d.%s.%s" % (li, a_, b_), dev))
                elif kind == "gptq":
                    g = torch.load(os.path.join(GQDIR, "%d_%d.pt" % (li, j)))
                    for name, m in mods.items():
                        m.set_q(*g[name])
                else:
                    for name, m in mods.items():
                        c, sc, ze = rtn_codes(m.w_cpu.to(dev), bits, group)
                        m.set_q(pack4(c), sc, ze)
            torch.cuda.empty_cache()

        variants = ([("rel", None, "released")] if REL is not None else []) + ([("rtn", None, "rtn")] if mc.get("rtn", True) else []) \
            + [("gptq", j, "gptq|" + jkey(jobs[j])) for j in range(J)]
        full = phase == "full"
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
                "| worst=%.2f mean=%.2f (%d langs) %s | %ds" % (max(D.values()), np.mean(list(D.values())), len(D), msg, time.time() - t0))
            if phase == "full":
                out = dict(cfg=cfg, model=mc, langs=langs, core=core, extra=extra, amp=amp, n_layers=len(layers),
                           partial=vi != len(variants) - 1, jobs=[list(j_) for j_ in jobs], lams=lams,
                           timing=dict(timing, **{"layer_" + k: v for k, v in tl.items()}, eval=time.time() - t0,
                                       total=time.time() - t_start),
                           tokens_per_passage={l: float(np.mean([len(s) for s in enc[l]])) for l in langs},
                           bytes={l: nbytes[l].tolist() for l in langs}, nll_bits=nll, bele=bele, bele_gold=gold,
                           qkeys=[list(k) for k in qkeys], nll_bits_nostart=nll_nb, wikitext_ppl=wt, chrf=chrf)
                with open("results_%s.json" % tag, "w") as f:
                    json.dump(out, f)
        all_mode(SLinear.set_cpu)
        shutil.rmtree(GQDIR, ignore_errors=True)
        gc.collect()

    t0 = time.time()
    enc_s = {l: sorted(enc[l], key=len)[-2:] for l in langs}
    encq_s = {l: encq[l][:2] for l in langs}
    set_base()
    base_s = eval_nll(model, enc_s, start_id, dev, cfg, amp=amp)
    bbase_s = {l: bbase[l][:2] for l in langs}
    all_mode(SLinear.set_cpu)
    pipeline(2, enc_s, base_s, encq_s, bbase_s, "smoke")
    timing["smoke"] = time.time() - t0
    log(tag, "SMOKE OK", round(timing["smoke"], 1), "s")
    pipeline(len(layers), enc, base, encq, bbase, "full")
    log(tag, "DONE; total elapsed", round(time.time() - t_start))
    del model
    gc.collect()
    torch.cuda.empty_cache()


def main():
    t_start = time.time()
    cfg = dict(CFG)
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        import transformers
        from packaging import version
        if version.parse(transformers.__version__) < version.parse("4.51.0"):
            raise ImportError
    except Exception:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers"], check=False)
    from transformers import AutoTokenizer
    import transformers
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    log("device", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "", "torch", torch.__version__,
        "transformers", transformers.__version__)
    torch.manual_seed(0)
    core = cfg["core"]

    tok = AutoTokenizer.from_pretrained(cfg["models"][0]["name"])
    texts_cal, passages, bq, extra = {}, {}, {}, []
    for l in core + cfg["extra"]:
        need = (cfg["n_en"] if l == "en" else (cfg["n_core"] if l in core else cfg["n_extra"])) * 3
        try:
            _, used = token_windows(tok, wiki_texts(l), need + 2, cfg["seq_len"])
            p, q = load_bele(cfg["bele"][l])
        except Exception as e:
            if l in core:
                raise
            log("dropping language", l, repr(e)[:200])
            continue
        texts_cal[l], passages[l], bq[l] = used, p, q
        if l not in core:
            extra.append(l)
        log("data", l, "articles", len(used), "passages", len(p), "questions", len(q))
    langs = core + extra
    common = sorted(set.intersection(*[set(passages[l]) for l in langs]))
    random.Random(0).shuffle(common)
    links = common[:cfg["n_eval"]]
    qcommon = sorted(set.intersection(*[set(bq[l]) for l in langs]))
    random.Random(1).shuffle(qcommon)
    qkeys = qcommon[:cfg["n_bele"]]
    log("data done", round(time.time() - t_start), "s; common questions", len(qcommon))
    from datasets import load_dataset
    WT2_TEXT.append("\n\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"]))

    for mi, mc in enumerate(cfg["models"]):
        try:
            run_model(mc, cfg, texts_cal, passages, links, bq, qkeys, core, extra, dev, t_start)
        except Exception:
            log("MODEL FAILED", mc["tag"])
            traceback.print_exc()
            gc.collect()
            if dev == "cuda":
                torch.cuda.empty_cache()
    log("ALL DONE", round(time.time() - t_start), "s")


if __name__ == "__main__":
    main()
