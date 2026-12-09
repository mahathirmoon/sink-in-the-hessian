# X2/X3 on the FINAL PIPELINE (resident engine): SparseGPT / AWQ / Wanda under the same calibration conditions,
# and token-matched C4 calibration. See make_x2.py for the design.
# Base: FINAL PIPELINE (resident engine). Calibration/deployment mismatch in GPTQ: language (English vs balanced 21) x
# start-token format (mid-text windows vs windows that start with the start token) x damping (0.01, 0.1), three
# calibration draws for the headline cells, plus the standard C4 128x2048 recipe. Evaluation: FLORES BPB in 21
# languages with and without the start token, WikiText-2 with and without it, Belebele for the key variants.
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import os, sys, time, json, math, random, unicodedata, subprocess, gc, traceback, shutil

import numpy as np
import torch
import torch.nn as nn

# job kinds: 0 standard, 3 first 4 tokens of every window left out, 4 first token left out,
# 5 tokens whose input norm exceeds 10x the batch median left out (position-free outlier rule)
MODELS = MODELS_HERE
SMOKE_ONLY = SMOKE_ONLY_HERE
CFG = dict(
    models=MODELS,
    jobs=[["EN", 0.1, 0], ["BAL21", 0.1, 0], ["EN", 0.05, 1], ["BAL21", 0.05, 1], ["EN", 0.01, 1]],   # (condition, damp, act-order)
    bele_scope=[],
    core=["en", "ru", "hi", "bn", "sw"],
    extra=["zh", "es", "fr", "de", "ja", "ar", "ko", "tr", "vi", "th", "id", "fa", "ur", "ta", "te", "yo"],
    bele={"en": "eng_Latn", "ru": "rus_Cyrl", "hi": "hin_Deva", "bn": "ben_Beng", "sw": "swh_Latn",
          "zh": "zho_Hans", "es": "spa_Latn", "fr": "fra_Latn", "de": "deu_Latn", "ja": "jpn_Jpan",
          "ar": "arb_Arab", "ko": "kor_Hang", "tr": "tur_Latn", "vi": "vie_Latn", "th": "tha_Thai",
          "id": "ind_Latn", "fa": "pes_Arab", "ur": "urd_Arab", "ta": "tam_Taml", "te": "tel_Telu",
          "yo": "yor_Latn"},
    seq_len=512, n_en=160, n_core=32, n_extra=8,
    n_eval=100, n_eval_extra=60, n_bele=300, c4_n=128, c4_len=2048, bs=16, eval_bs=16, tok_budget=8000,
    bits=4, group=128,
)
SITES = ["down", "mlp", "attn", "o"]
SITE_MATS = {"attn": ["q", "k", "v"], "o": ["o"], "mlp": ["gate", "up"], "down": ["down"]}
GQDIR = "/tmp/gq"
WT2_TEXT = []


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def jkey(j):
    return "%s|%g|%s|d%d" % (j[0], j[1], j[2], j[3])


def vkey(j):
    if j[4] in ("awq", "wanda"):
        return "%s|%s|%s|d%d" % (j[4], j[0], j[2], j[3])
    return "%s|%s" % (j[4], jkey(j))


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


def _qparams(g, maxq, sym=False):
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


@torch.no_grad()
def gptq_q(Wb, Hinv, bits, group=128, sym=True):
    """Batched reference GPTQ on per-job weights Wb (J, m, n) (columns possibly permuted); returns dequantized (J, m, n)."""
    J, m, n = Wb.shape
    Wb = Wb.float().clone()
    Q = torch.empty_like(Wb)
    maxq = 2 ** bits - 1
    for i1 in range(0, n, group):
        i2 = min(i1 + group, n)
        W1 = Wb[:, :, i1:i2].clone()
        E1 = torch.zeros_like(W1)
        H1 = Hinv[:, i1:i2, i1:i2]
        scale, zero = _qparams(W1, maxq, sym)
        for i in range(i2 - i1):
            w = W1[:, :, i]
            q = scale * (torch.clamp(torch.round(w / scale) + zero, 0, maxq) - zero)
            Q[:, :, i1 + i] = q
            err = (w - q) / H1[:, i, i].unsqueeze(1)
            W1[:, :, i:] -= err.unsqueeze(2) * H1[:, i, i:].unsqueeze(1)
            E1[:, :, i] = err
        if i2 < n:
            Wb[:, :, i2:] -= torch.bmm(E1, Hinv[:, i1:i2, i2:])
    return Q


@torch.no_grad()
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


def proxy(W, Q, C):
    dW = (W.float() - Q.float())
    return float(((dW @ C) * dW).sum())


def reference_gptq(W, C, damp):
    """The IST-DASLab reference implementation (gptq.py, quant.py), run on the same weight and calibration matrix."""
    if not os.path.exists("/tmp/gptqref"):
        subprocess.run(["git", "clone", "-q", "https://github.com/IST-DASLab/gptq", "/tmp/gptqref"], check=True)
    if "/tmp/gptqref" not in sys.path:
        sys.path.insert(0, "/tmp/gptqref")
    from gptq import GPTQ
    from quant import Quantizer
    lin = nn.Linear(W.shape[1], W.shape[0], bias=False).to(W.device)
    lin.weight.data = W.float().clone()
    g = GPTQ(lin)
    g.H = C.clone()
    g.nsamples = 1
    g.quantizer = Quantizer()
    g.quantizer.configure(4, perchannel=True, sym=False, mse=False)
    g.fasterquant(blocksize=128, percdamp=damp, groupsize=128, actorder=False)
    out = lin.weight.data.float().clone()
    del lin, g
    return out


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
def rtn(W, bits, group=128, sym=False):
    W = W.float()
    Q = torch.zeros_like(W)
    maxq = 2 ** bits - 1
    for i1 in range(0, W.shape[1], group):
        g = W[:, i1:i1 + group]
        scale, zero = _qparams(g, maxq, sym)
        scale, zero = scale.unsqueeze(1), zero.unsqueeze(1)
        Q[:, i1:i1 + group] = scale * (torch.clamp(torch.round(g / scale) + zero, 0, maxq) - zero)
    return Q


# ----------------------------------------------------------------------------- calibration design
def cond_spec(cfg, extra):
    core, nc, ne = cfg["core"], cfg["n_core"], cfg["n_en"]
    spec = {"EN": ("mix", [("en", 0, ne)]), "BAL": ("bal", [(l, 0, nc) for l in core]),
            "ENC4": ("mix", [("c4", 0, cfg["c4_n"])]), "C4S": ("mix", [("c4s", 0, ne)])}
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
        t = self.T.double()
        t = norm_tr(t) if self.mode == "bal" else t
        self.acc = t if self.acc is None else self.acc + t
        self.T = None

    def matrix(self, lam):
        self.flush()
        return reg(self.acc / self.n_parts if self.mode == "bal" else norm_tr(self.acc), lam)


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


def c4_texts():
    from datasets import load_dataset
    for ex in load_dataset("allenai/c4", "en", split="train", streaming=True):
        yield unicodedata.normalize("NFC", ex["text"]).strip()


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
        lg = softcap(model, lg.float())
        lp = torch.log_softmax(lg, dim=-1)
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
    lg = softcap(model, lg.float())
    return torch.log_softmax(lg[:, letters], -1).cpu().numpy()


def softcap(model, lg):
    c = getattr(model.config, "final_logit_softcapping", None)
    return c * torch.tanh(lg / c) if c else lg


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


@torch.no_grad()
def wt_positions(model, wins, dev, amp, bs=4):
    """Mean bits per token at every position of fixed-length windows (no start token, as in the usual WikiText-2 protocol)."""
    T = len(wins[0])
    tot = torch.zeros(T - 1, dtype=torch.float64, device=dev)
    for b0 in range(0, len(wins), bs):
        inp = torch.tensor(wins[b0:b0 + bs], device=dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=bool(amp)):
            h = model.model(input_ids=inp, use_cache=False).last_hidden_state
        for c0 in range(0, T - 1, 256):
            c1 = min(c0 + 256, T - 1)
            with torch.autocast("cuda", dtype=torch.float16, enabled=bool(amp)):
                lg = model.lm_head(h[:, c0:c1])
            lp = torch.log_softmax(lg.float(), -1)
            tot[c0:c1] += (-lp.gather(-1, inp[:, c0 + 1:c1 + 1].unsqueeze(-1)).squeeze(-1)).sum(0).double()
            del lg, lp
    return (tot / len(wins) / math.log(2)).cpu().numpy()


def eval_nll(model, enc, start_id, dev, cfg, amp):
    return {l: run_batched(lambda idx: _batch_nll(model, s, idx, start_id, dev, amp), s, cfg["eval_bs"], cfg["tok_budget"], ())
            for l, s in enc.items()}


def eval_mc(model, encq, start_id, dev, cfg, amp, letters):
    return {l: run_batched(lambda idx: _batch_mc(model, s, idx, start_id, dev, amp, letters), s, cfg["eval_bs"], cfg["tok_budget"], (4,))
            for l, s in encq.items()}


# ----------------------------------------------------------------------------- one model
class Stop(Exception):
    pass


def run_model(mc, cfg, texts_cal, passages, links, bq, qkeys, core, extra, dev, t_start):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tag, bits, group, B = mc["tag"], cfg["bits"], cfg["group"], mc.get("bs", cfg["bs"])
    half = bool(mc.get("half"))
    langs = core + extra
    timing = {}
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(mc["name"])
    start_id = tok.bos_token_id if tok.bos_token_id is not None else tok.convert_tokens_to_ids("<|endoftext|>")
    assert isinstance(start_id, int) and start_id >= 0
    log(tag, "start token", start_id, tok.convert_ids_to_tokens(start_id))
    bscope = mc.get("bele_scope", [])
    letters = []
    for L in "ABCD":
        ids = tok(" " + L, add_special_tokens=False)["input_ids"]
        letters.append(ids[-1])
        if bscope:
            assert len(ids) == 1, (L, ids)
    jobs_cfg = [tuple(j) for j in mc["jobs"]]
    ndraw = max(j[3] for j in jobs_cfg) + 1
    need_c4 = any(j[0] == "ENC4" for j in jobs_cfg)
    need_c4s = any(j[0] == "C4S" for j in jobs_cfg)
    assert len(set(cfg["c4_len"] if j[0] == "ENC4" else cfg["seq_len"] for j in jobs_cfg)) == 1, "one sequence length per model entry"
    windows = {}
    for l in langs:
        need = (cfg["n_en"] if l == "en" else (cfg["n_core"] if l in core else cfg["n_extra"])) * ndraw
        try:
            windows[l], _ = token_windows(tok, texts_cal[l], need, cfg["seq_len"])
        except RuntimeError:
            windows[l], _ = token_windows(tok, wiki_texts(l), need, cfg["seq_len"])
    if need_c4:
        windows["c4"], _ = token_windows(tok, c4_texts(), cfg["c4_n"], cfg["c4_len"])
        log(tag, "C4 windows", len(windows["c4"]), "x", len(windows["c4"][0]))
    if need_c4s:
        windows["c4s"], _ = token_windows(tok, c4_texts(), cfg["n_en"] * ndraw, cfg["seq_len"])
        log(tag, "C4 token-matched windows", len(windows["c4s"]), "x", len(windows["c4s"][0]))
    texts = {l: [unicodedata.normalize("NFC", passages[l][k]).strip() for k in (links if l in core else links[:cfg["n_eval_extra"]])]
             for l in langs}
    enc = {l: [[start_id] + tok(t, add_special_tokens=False)["input_ids"] for t in texts[l]] for l in langs}
    enc_nb = {l: [x[1:] for x in enc[l]] for l in langs}          # same passages, no start token
    nbytes = {l: np.array([len(t.encode("utf-8")) for t in texts[l]], dtype=np.float64) for l in langs}
    encq = {l: [[start_id] + tok(bele_prompt(*bq[l][k][:3]), add_special_tokens=False)["input_ids"] for k in qkeys] for l in langs}
    gold = {l: [bq[l][k][3] for k in qkeys] for l in langs}
    wids = tok(WT2_TEXT[0], add_special_tokens=False)["input_ids"]
    enc_wt = [wids[i:i + 2048] for i in range(0, len(wids) - 2048 + 1, 2048)]
    enc_wtb = [[start_id] + w[:-1] for w in enc_wt]
    log(tag, "WikiText-2 windows", len(enc_wt), "| FLORES tokens per passage (mean, max):",
        {l: (round(float(np.mean([len(x) for x in enc[l]]))), max(len(x) for x in enc[l])) for l in langs})

    spec = cond_spec(cfg, extra)
    jobs = [j for j in jobs_cfg if j[0] in spec]
    J = len(jobs)
    lams = [j[1] / (1 + j[1]) for j in jobs]
    job_ids, job_part, job_mode, job_np = [], [], [], []
    for jb in jobs:
        c, dr = jb[0], jb[3]
        mode, parts = spec[c]
        ids, part = [], []
        for pi, (l, a, b) in enumerate(parts):
            off = 0 if l == "c4" else (b - a) * dr               # draw k = the k-th disjoint block of windows
            ws = windows[l][a + off:b + off]
            if jb[2] == "bos":                       # start every calibration window with the start token, as at inference
                ws = [[start_id] + w[:-1] for w in ws]
            ids += ws
            part += [pi] * (b - a)
        job_ids.append(torch.tensor(ids, dtype=torch.long))
        job_part.append(part)
        job_mode.append(mode)
        job_np.append(len(parts))
    meth = [j[4] for j in jobs]
    assert set(meth) <= {"gptq", "sgpt", "awq", "wanda"}
    log(tag, "jobs", [(vkey(j), len(p), round(lm, 4)) for j, p, lm in zip(jobs, job_part, lams)])

    if half:
        model = AutoModelForCausalLM.from_pretrained(mc["name"], torch_dtype=torch.float16)
        for name, mod in model.named_modules():          # residual stream, norms and embeddings in fp32; linears in fp16
            if "norm" in type(mod).__name__.lower() or isinstance(mod, nn.Embedding):
                mod.float()
        model = model.to(dev).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(mc["name"], torch_dtype=torch.float32).to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    layers = model.model.layers
    timing["load"] = time.time() - t0

    amp = True if half else False
    if dev == "cuda" and not half:
        t0 = time.time()
        sub = {l: enc[l][:25] for l in core}
        b32 = eval_nll(model, sub, start_id, dev, cfg, amp=False)
        b16 = eval_nll(model, sub, start_id, dev, cfg, amp=True)
        gap = max(abs(b16[l].sum() - b32[l].sum()) / b32[l].sum() for l in core)
        amp = bool(all(np.isfinite(b16[l]).all() for l in core) and gap < 0.002)
        timing["amp_check"] = time.time() - t0
        log(tag, "amp check: max relative gap", gap, "use amp:", amp)
    t0 = time.time()
    base = eval_nll(model, enc, start_id, dev, cfg, amp=amp)
    assert all(np.isfinite(base[l]).all() for l in langs), "non-finite baseline"
    timing["eval_base"] = time.time() - t0
    log(tag, "baseline BPB", {l: round(float(base[l].sum() / nbytes[l].sum()), 4) for l in langs}, "sec", round(timing["eval_base"], 1))
    base_nb = eval_nll(model, enc_nb, start_id, dev, cfg, amp=amp)
    t0 = time.time()
    bbase = eval_mc(model, encq, start_id, dev, cfg, amp, letters) if bscope else {l: np.zeros((0, 4)) for l in langs}
    timing["bele_base"] = time.time() - t0
    if len(bbase[langs[0]]):
        log(tag, "baseline Belebele accuracy", {l: round(float(np.mean(bbase[l].argmax(1) == np.array(gold[l]))), 3) for l in langs},
        "sec", round(timing["bele_base"], 1))

    def get_mods(layer):
        return {"q": layer.self_attn.q_proj, "k": layer.self_attn.k_proj, "v": layer.self_attn.v_proj,
                "o": layer.self_attn.o_proj, "gate": layer.mlp.gate_proj, "up": layer.mlp.up_proj,
                "down": layer.mlp.down_proj}

    # original weights on the CPU; bf16 when that is lossless (bf16 checkpoints loaded in fp32)
    w0 = layers[0].mlp.down_proj.weight.data
    store = torch.bfloat16 if (not half and torch.equal(w0.to(torch.bfloat16).float(), w0.float())) else w0.dtype
    log(tag, "original weights stored as", store)
    orig = [{k: m.weight.data.to(store).cpu() for k, m in get_mods(layers[li]).items()} for li in range(len(layers))]

    def fwd(layer, x, kw):
        with torch.autocast("cuda", dtype=torch.float16, enabled=bool(amp)):
            out = layer(x, **kw)
        return (out[0] if isinstance(out, tuple) else out).float()

    def set_layer(mods, ent):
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
                    out = layer.self_attn(x, *sub["aargs"][c], **sub["akw"][c]) if sub["apos"][c] else \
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
            W = {k: orig[li][k].to(dev) for k in mods}
            cur = {}

            def mk(site):
                def hook(mod, inp):
                    cur[site] = inp[0].detach()
                return hook

            hooks = [mods["q"].register_forward_pre_hook(mk("attn")), mods["o"].register_forward_pre_hook(mk("o")),
                     mods["gate"].register_forward_pre_hook(mk("mlp")), mods["down"].register_forward_pre_hook(mk("down"))]
            Hu, Cm, Dg, XM = {}, {}, {}, {}
            ref = {}
            j_ref = min([j for j in range(J) if meth[j] == "sgpt"], default=-1)
            for j in range(J):
                t0 = time.time()
                st, part = streams[j], job_part[j]
                acc = {s: CovAcc(job_mode[j], job_np[j]) for s in SITES}
                am = {s: AbsAcc(job_mode[j]) for s in SITES} if meth[j] == "awq" else None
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
                                if am:
                                    am[s].flush()
                            cp = part[i + r]
                        for s in SITES:
                            X = cur[s][r:e].float()
                            acc[s].add(X.reshape(-1, X.shape[-1]))
                            if am:
                                am[s].add(X.reshape(-1, X.shape[-1]))
                        r = e
                cur.clear()
                tl["pass1"] += time.time() - t0
                t0 = time.time()
                for s in SITES:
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
                del acc, am
                tl["chol"] += time.time() - t0
            for h in hooks:
                h.remove()
            t0 = time.time()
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
                            # SparseGPT prunes every nn.Linear on its own (IST-DASLab): per-matrix 50% blocks, shared Hessian
                            mrows = [W[name].shape[0] for name in SITE_MATS[s]]
                            Wp = torch.cat([sgpt_b(Wm, Hc, 0.5, group) for Wm in torch.split(Wst, mrows, 0)], 1)
                            for k, j in enumerate(jj):
                                zs = [float((P == 0).float().mean()) for P in torch.split(Wp[k], mrows, 0)]
                                assert all(0.499 <= z <= 0.51 for z in zs), ("sparsegpt per-matrix sparsity", s, zs)
                                log(tag, phase, "SparseGPT per-matrix sparsity layer", li, "job", j, "site", s,
                                    " ".join("%s=%.4f" % (nm, z) for nm, z in zip(SITE_MATS[s], zs)))
                                store[j][s] = pack_sparse(Wp[k])
                                if j == j_ref and s in ref:
                                    Cr = ref.pop(s)
                                    R0 = torch.cat([reference_sgpt(Wm, Cr, jobs[j][1]) for Wm in torch.split(Wst, mrows, 0)], 0)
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
            tl["pass2"] += time.time() - t0
            del store, W
            if dev == "cuda":
                torch.cuda.empty_cache()
            import psutil
            log(tag, phase, "layer", li, {k: round(v, 1) for k, v in tl.items()}, "elapsed", round(time.time() - t_start),
                "gpu peak GB", round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if dev == "cuda" else 0,
                "| RAM used GB %.1f of %.1f | /tmp used GB %.1f" % (psutil.virtual_memory().used / 2 ** 30, psutil.virtual_memory().total / 2 ** 30,
                                                                   shutil.disk_usage("/tmp").used / 2 ** 30))
        del streams
        gc.collect()

        def restore():
            for li in range(n_proc):
                for k, m in get_mods(layers[li]).items():
                    m.weight.data.copy_(orig[li][k])

        def apply(kind, j):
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

        variants = ([("rtn", None, "rtn"), ("mag", None, "mag")] if mc.get("baselines", True) else []) + \
            [("job", j, vkey(jobs[j])) for j in range(J)]
        full = phase == "full"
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
        wt = {"base": wt_ppl()}
        t0 = time.time()
        for vi, (kind, j, key) in enumerate(variants):
            apply(kind, j)
            r = eval_nll(model, enc_all, start_id, dev, cfg, amp=amp)
            if amp and not half and not all(np.isfinite(r[l]).all() for l in enc_all):
                r = eval_nll(model, enc_all, start_id, dev, cfg, amp=False)
            nll[key] = {l: r[l].tolist() for l in enc_all}
            D = {l: 100 * (r[l].sum() - base_all[l].sum()) / base_all[l].sum() for l in enc_all}
            rn = eval_nll(model, e_nb, start_id, dev, cfg, amp=amp)
            nll_nb[key] = {l: rn[l].tolist() for l in e_nb}
            Dn = {l: 100 * (rn[l].sum() - b_nb[l].sum()) / b_nb[l].sum() for l in e_nb}
            wt[key] = wt_ppl()
            msg = "| no-start-token mean %.2f | WikiText-2 ppl no-start %.2f start %.2f (base %.2f %.2f)" % (
                np.mean(list(Dn.values())), wt[key][0], wt[key][1], wt["base"][0], wt["base"][1])
            if key in bscope:
                b = eval_mc(model, encq_all, start_id, dev, cfg, amp, letters)
                bele[key] = {l: b[l].tolist() for l in encq_all}
                acc = np.mean([np.mean(b[l].argmax(1) == np.array(gold[l][:len(b[l])])) for l in encq_all])
                acc0 = np.mean([np.mean(bbase_all[l].argmax(1) == np.array(gold[l][:len(b[l])])) for l in encq_all])
                msg += " | Belebele mean acc %.3f (base %.3f)" % (acc, acc0)
            log(tag, phase, "%-18s" % key, " ".join("%s=%6.2f" % (l, D[l]) for l in core),
                "| worst=%.2f mean=%.2f (%d langs) %s | %ds" % (max(D.values()), np.mean(list(D.values())), len(D), msg, time.time() - t0))
            if phase == "full":
                out = dict(cfg=cfg, model=mc, langs=langs, core=core, extra=extra, amp=amp, n_layers=len(layers),
                           partial=vi != len(variants) - 1, jobs=[list(j) for j in jobs], lams=lams,
                           timing=dict(timing, **{"layer_" + k: v for k, v in tl.items()}, eval=time.time() - t0,
                                       total=time.time() - t_start),
                           tokens_per_passage={l: float(np.mean([len(s) for s in enc[l]])) for l in langs},
                           bytes={l: nbytes[l].tolist() for l in langs}, nll_bits=nll, bele=bele, bele_gold=gold,
                           qkeys=[list(k) for k in qkeys], wikitext_ppl=wt, nll_bits_nostart=nll_nb,
                           passage_tokens={l: [len(x) for x in enc[l]] for l in langs})
                with open("results_%s.json" % tag, "w") as f:
                    json.dump(out, f)
        restore()
        shutil.rmtree(GQDIR, ignore_errors=True)
        gc.collect()

    t0 = time.time()
    enc_s = {l: sorted(enc[l], key=len)[-2:] for l in langs}
    base_s = eval_nll(model, enc_s, start_id, dev, cfg, amp=amp)
    encq_s = {l: encq[l][:2] for l in langs}
    bbase_s = {l: bbase[l][:2] for l in langs}
    pipeline(2, enc_s, base_s, encq_s, bbase_s, "smoke")
    timing["smoke"] = time.time() - t0
    log(tag, "SMOKE OK", round(timing["smoke"], 1), "s")
    if SMOKE_ONLY:
        log(tag, "smoke only: stopping before the full run")
        return
    nlin = sum(m.weight.numel() for li in range(len(layers)) for m in get_mods(layers[li]).values())
    need = nlin * (1.15 * sum(m_ in ("sgpt", "wanda") for m_ in meth) + 0.6 * sum(m_ in ("gptq", "awq") for m_ in meth)) / 2 ** 30
    free = shutil.disk_usage("/tmp").free / 2 ** 30
    log(tag, "disk for compressed weights: need about %.1f GB, free %.1f GB" % (need, free))
    assert free > 1.3 * need, "not enough disk for the compressed weights"
    pipeline(len(layers), enc, base, encq, bbase, "full")
    log(tag, "DONE; total elapsed", round(time.time() - t_start))
    del model, orig
    gc.collect()
    if dev == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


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

    cfg["models"] = MODELS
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
