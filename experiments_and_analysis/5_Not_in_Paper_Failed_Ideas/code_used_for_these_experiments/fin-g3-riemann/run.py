# FINAL G3: affine-invariant Riemannian distance between calibration and deployment statistics (attention input),
# 8 models x 4 calibration sets (English/balanced x mid-text/start-token) x 2 dampings x 21 languages x 2 deployment formats.
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import sys, time, json, math, random, unicodedata, subprocess, gc, traceback, shutil

import numpy as np
import torch
import torch.nn as nn

CFG = dict(
    models=[
        dict(name="Qwen/Qwen3-4B-Base", tag="Qwen-4B", half=True),
        dict(name="unsloth/Llama-3.2-3B", tag="Llama-3B", half=True),
    ],
    jobs=[["EN", 0.01], ["EN", 0.25], ["EN", 1.0], ["BAL21", 0.01], ["BAL21", 0.25]],
    bele_scope=["base", "rtn", "gptq|EN|0.01", "gptq|EN|0.25", "gptq|EN|1", "gptq|BAL21|0.01", "gptq|BAL21|0.25"],
    core=["en", "ru", "hi", "bn", "sw"],
    extra=["zh", "es", "fr", "de", "ja", "ar", "ko", "tr", "vi", "th", "id", "fa", "ur", "ta", "te", "yo"],
    bele={"en": "eng_Latn", "ru": "rus_Cyrl", "hi": "hin_Deva", "bn": "ben_Beng", "sw": "swh_Latn",
          "zh": "zho_Hans", "es": "spa_Latn", "fr": "fra_Latn", "de": "deu_Latn", "ja": "jpn_Jpan",
          "ar": "arb_Arab", "ko": "kor_Hang", "tr": "tur_Latn", "vi": "vie_Latn", "th": "tha_Thai",
          "id": "ind_Latn", "fa": "pes_Arab", "ur": "urd_Arab", "ta": "tam_Taml", "te": "tel_Telu",
          "yo": "yor_Latn"},
    seq_len=512, n_en=160, n_core=32, n_extra=8,
    n_eval=100, n_eval_extra=60, n_bele=100, bs=4, eval_bs=16, tok_budget=8000,
    bits=4, group=128,
)
SITES = ["down", "mlp", "attn", "o"]
SITE_MATS = {"attn": ["q", "k", "v"], "o": ["o"], "mlp": ["gate", "up"], "down": ["down"]}
GQDIR = "/tmp/gq"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def jkey(j):
    return "%s|%g" % (j[0], j[1])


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


def _qparams(g, maxq):
    xmin = g.min(-1).values.clamp(max=0)
    xmax = g.max(-1).values.clamp(min=0)
    same = (xmin == 0) & (xmax == 0)
    xmin = torch.where(same, -torch.ones_like(xmin), xmin)
    xmax = torch.where(same, torch.ones_like(xmax), xmax)
    scale = (xmax - xmin) / maxq
    zero = torch.round(-xmin / scale)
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
        try:
            win[l], _ = token_windows(tok, texts[l], need, 512)
        except RuntimeError:
            win[l], _ = token_windows(tok, wiki_texts(l), need, 512)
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
