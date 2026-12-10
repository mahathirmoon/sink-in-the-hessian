# X1/X4 on the FINAL PIPELINE (resident engine): start-token (sink) surgery on the calibration matrix and extra
# calibration draws. Everything else (data, GPTQ, evaluation) is the final resident engine unchanged.
# FINAL PIPELINE (resident engine). Calibration/deployment mismatch in GPTQ: language (English vs balanced 21) x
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
MODELS = [{'name': 'Qwen/Qwen3-0.6B-Base', 'tag': 'Qwen3-0.6B-x1', 'half': False, 'bs': 8, 'gptq_chunk': 12, 'jobs': [['EN', 0.01, 'mid', 0], ['EN', 0.01, 'bos', 0], ['EN', 0.01, 'mid-1', 0], ['EN', 0.01, 'bos-1', 0], ['EN', 0.01, 'midB', 0], ['EN', 0.01, 'bosM', 0], ['EN', 0.01, 'alt', 0]], 'bele_scope': []}, {'name': 'Qwen/Qwen3-0.6B-Base', 'tag': 'Qwen3-0.6B-x4', 'half': False, 'bs': 8, 'gptq_chunk': 12, 'jobs': [['EN', 0.01, 'mid', 3], ['EN', 0.01, 'mid', 4], ['BAL21', 0.1, 'bos', 3], ['BAL21', 0.1, 'bos', 4]], 'bele_scope': []}, {'name': 'unsloth/Llama-3.2-1B', 'tag': 'Llama-3.2-1B-x1', 'half': False, 'bs': 8, 'gptq_chunk': 12, 'jobs': [['EN', 0.01, 'mid', 0], ['EN', 0.01, 'bos', 0], ['EN', 0.01, 'mid-1', 0], ['EN', 0.01, 'bos-1', 0], ['EN', 0.01, 'midB', 0], ['EN', 0.01, 'bosM', 0], ['EN', 0.01, 'alt', 0]], 'bele_scope': []}, {'name': 'unsloth/Llama-3.2-1B', 'tag': 'Llama-3.2-1B-x4', 'half': False, 'bs': 8, 'gptq_chunk': 12, 'jobs': [['EN', 0.01, 'mid', 3], ['EN', 0.01, 'mid', 4], ['BAL21', 0.1, 'bos', 3], ['BAL21', 0.1, 'bos', 4]], 'bele_scope': []}]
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
            "ENC4": ("mix", [("c4", 0, cfg["c4_n"])])}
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
            off = 0 if l == "c4" else (b - a) * dr               # draw k = the k-th disjoint block of windows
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
            W = {k: orig[li][k].to(dev) for k in mods}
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
                        Hu[s] = torch.empty((J, n, n), device="cpu" if half else dev)
                    Hu[s][j] = hinv_upper(R).to(Hu[s].device)
                    del R
                    acc[s] = None
                del acc
                tl["chol"] += time.time() - t0
            for h in hooks:
                h.remove()
            t0 = time.time()
            G = {}
            for s in SITES:
                Wst = torch.cat([W[name] for name in SITE_MATS[s]], 0).float()
                Hs = Hu.pop(s)
                JC = mc.get("gptq_chunk", J)
                P_, S_, Z_ = [], [], []                 # packed 4-bit codes (a quarter of fp16 on disk and in RAM)
                for j0 in range(0, J, JC):
                    j1 = min(J, j0 + JC)
                    codes, sc, ze = gptq_b(Wst, Hs[j0:j1].to(dev), bits, group)
                    P_.append(pack4(codes).cpu())
                    S_.append(sc.float().cpu())
                    Z_.append(ze.to(torch.uint8).cpu())
                    del codes, sc, ze
                    torch.cuda.empty_cache()
                G[s] = (torch.cat(P_), torch.cat(S_), torch.cat(Z_))
                del Wst, Hs, P_, S_, Z_
                if dev == "cuda":
                    torch.cuda.empty_cache()
            tl["gptq"] += time.time() - t0
            t0 = time.time()
            for j in range(J):
                for s in SITES:
                    Q = dequant(unpack4(G[s][0][j].to(dev)), G[s][1][j].to(dev), G[s][2][j].to(dev), group)
                    sizes = [mods[name].weight.shape[0] for name in SITE_MATS[s]]
                    for name, part_ in zip(SITE_MATS[s], torch.split(Q, sizes, 0)):
                        mods[name].weight.data.copy_(part_)
                st = streams[j]
                for i in range(0, st.shape[0], B):
                    x = st[i:i + B].to(dev)
                    st[i:i + B] = fwd(layer, x, slice_kw(x.shape[0])).cpu()
                torch.save({s: (G[s][0][j].clone(), G[s][1][j].clone(), G[s][2][j].clone()) for s in SITES},
                           os.path.join(GQDIR, "%d_%d.pt" % (li, j)))
            for k, m in mods.items():
                m.weight.data.copy_(W[k])
            tl["pass2"] += time.time() - t0
            del G, W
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

        variants = [("rtn", None, "rtn")] + [("gptq", j, "gptq|" + jkey(jobs[j])) for j in range(J)]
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
