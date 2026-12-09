"""Builds final_x1.py from final_resident.py: X1 Hessian surgery on the start-token (sink) rows + X4 extra draws.

Position 0 of a causal window sees only itself, so its layer input depends on the token alone: in 'bos' windows every
position-0 row is the same vector s (the start token), and the start-token part of the bos calibration matrix is
exactly the rank-one term n_windows * s s^T. Surgery formats (EN, damping 0.01, draw 0):
  mid    mid-text windows, all positions                      (anchor; must reproduce the main grid)
  bos    windows that start with the start token               (anchor; must reproduce the main grid)
  mid-1  mid windows without position 0
  bos-1  bos windows without position 0 (start-token rows removed = rank-one term removed)
  midB   mid windows without position 0 + the start-token row with weight n_windows   (mid body, bos sink)
  bosM   bos windows without position 0 + the position-0 rows of the mid windows      (bos body, mid first rows)
  alt    windows that start with a fixed non-start token (newline), all positions
"""
SP = "<LOCAL>"
s = open(SP + "final_resident.py", encoding="utf-8").read()


def rep(a, b, cnt=1):
    global s
    assert s.count(a) == cnt, (s.count(a), a[:120])
    s = s.replace(a, b)


rep("# FINAL PIPELINE (resident engine).", "# X1/X4 on the FINAL PIPELINE (resident engine): start-token (sink) surgery on the calibration matrix and extra\n"
    "# calibration draws. Everything else (data, GPTQ, evaluation) is the final resident engine unchanged.\n# FINAL PIPELINE (resident engine).")

# ---- per-job windows with optional per-position weights
rep('''    job_ids, job_part, job_mode, job_np = [], [], [], []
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
        job_np.append(len(parts))''', '''    alt_id = tok("\\n", add_special_tokens=False)["input_ids"][-1]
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
        [(jkey(j), len(p), None if w is None else round(float((w ** 2).sum()))) for j, p, w in zip(jobs, job_part, job_w)])''')

rep('''                        for s in SITES:
                            X = cur[s][r:e].float()
                            acc[s].add(X.reshape(-1, X.shape[-1]))''', '''                        wj = job_w[j]
                        for s in SITES:
                            X = cur[s][r:e].float()
                            if wj is not None:                  # sqrt-weights: row weight w enters x x^T as w
                                X = X * wj[i + r:i + e].to(X.device).unsqueeze(-1)
                            acc[s].add(X.reshape(-1, X.shape[-1]))''')

# ---- check of the premise: position-0 input rows of bos windows are identical (context-free) at the first layer
rep('''        layers[0] = layers[0].module
        kw = cache["kw"]''', '''        layers[0] = layers[0].module
        kw = cache["kw"]
        for j in range(J):
            if jobs[j][2] in ("bos", "bos-1"):
                r0 = streams[j][:, 0]
                log(tag, phase, "premise: start-token rows at layer 0 identical across windows, max |diff|",
                    float((r0 - r0[:1]).abs().max()), jkey(jobs[j]))
                break''')
open(SP + "final_x1.py", "w", encoding="utf-8").write(s)
print("ok")
