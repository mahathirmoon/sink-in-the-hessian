"""Second, cleaner numerical check.  Reference = 50-digit mpmath solution of the OBS problem on the FULL H
(block elimination, no Sherman-Morrison), with Hb, s, c, delta entered exactly as their float64 values."""
import numpy as np
import mpmath as mp

mp.mp.dps = 50
rng = np.random.default_rng(2026)


def formula_inv(Hb, s, c, q, delta):
    G = np.linalg.inv(Hb)
    a = G[q, q]; Gs = G @ s; b = Gs[q]; kappa = s @ Gs
    kq = kappa - b * b / a
    return (delta * b / a) / (1.0 + c * kq), kq, kappa


def formula_schur(Hb, s, c, q, delta):
    d = len(s); R = [i for i in range(d) if i != q]
    if not R:
        return delta * s[q], 0.0
    L = np.linalg.cholesky(Hb[np.ix_(R, R)])
    y = np.linalg.solve(L, s[R]); z = np.linalg.solve(L, Hb[R, q])
    kq = y @ y
    return delta * (s[q] - z @ y) / (1.0 + c * kq), kq


def direct_float(Hb, s, c, q, delta):
    H = Hb + c * np.outer(s, s)
    d = len(s); R = [i for i in range(d) if i != q]
    e = np.zeros(d); e[q] = delta
    e[R] = -delta * np.linalg.solve(H[np.ix_(R, R)], H[R, q])
    return e @ s


def direct_mp(Hb, s, c, q, delta):
    d = len(s); R = [i for i in range(d) if i != q]
    S = [mp.mpf(float(v)) for v in s]
    C = mp.mpf(float(c))
    Hm = mp.matrix(d, d)
    for i in range(d):
        for j in range(d):
            Hm[i, j] = mp.mpf(float(Hb[i, j])) + C * S[i] * S[j]
    A = mp.matrix(len(R), len(R)); rhs = mp.matrix(len(R), 1)
    for ii, i in enumerate(R):
        rhs[ii] = Hm[i, q]
        for jj, j in enumerate(R):
            A[ii, jj] = Hm[i, j]
    x = mp.lu_solve(A, rhs)
    val = S[q] - mp.fsum(S[R[ii]] * x[ii] for ii in range(len(R)))
    return mp.mpf(float(delta)) * val


def make_Hb(d, kind):
    if kind == "wishart":
        X = rng.standard_normal((d, 4 * d + 5)); return X @ X.T / X.shape[1] + 1e-3 * np.eye(d)
    if kind == "rank-deficient + 1% damping":
        X = rng.standard_normal((d, max(1, d // 3))); H = X @ X.T
        return H + 0.01 * np.mean(np.diag(H)) * np.eye(d)
    lo = float(kind.split("1e")[1])
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    H = (Q * np.logspace(lo, 0, d)) @ Q.T
    return (H + H.T) / 2


def make_s(d, kind):
    if kind == "gaussian": return rng.standard_normal(d)
    if kind == "sink-like":
        s = 0.05 * rng.standard_normal(d); idx = rng.choice(d, size=max(1, d // 16), replace=False)
        s[idx] = 300 * rng.standard_normal(len(idx)); return s
    return 1e3 * rng.standard_normal(d)


def rel(x, ref):
    ref = float(ref); return abs(float(x) - ref) / abs(ref) if ref != 0 else float("nan")


hk_list = ["wishart", "rank-deficient + 1% damping", "cond 1e-6", "cond 1e-10", "cond 1e-14"]
sk_list = ["gaussian", "sink-like", "huge (|s|~1e3)"]
c_list = [0.0, 1e-3, 1.0, 160.0, 1e4, 1e8, 1e12]
dims = [2, 3, 8, 24, 48]
print("Test 1: single GPTQ step, reference = 50-digit solve of the full problem")
print(f"{'Hb kind':30s} {'n':>4s} {'formula(inv) max':>17s} {'formula(Schur) max':>19s} {'direct float max':>17s} {'min kq/kappa':>13s}")
tot = 0; overall = []
for hk in hk_list:
    r_inv, r_sch, r_dir, kqr = [], [], [], []
    for d in dims:
        for sk in sk_list:
            for _ in range(2):
                Hb = make_Hb(d, hk); s = make_s(d, sk); q = int(rng.integers(d)); delta = float(rng.standard_normal())
                for c in c_list:
                    ref = direct_mp(Hb, s, c, q, delta)
                    if ref == 0: continue
                    f1, kq, kap = formula_inv(Hb, s, c, q, delta)
                    f2, _ = formula_schur(Hb, s, c, q, delta)
                    try: f3 = direct_float(Hb, s, c, q, delta)
                    except np.linalg.LinAlgError: f3 = np.nan
                    r_inv.append(rel(f1, ref)); r_sch.append(rel(f2, ref)); r_dir.append(rel(f3, ref)); kqr.append(kq / kap)
                    tot += 1
    overall += r_inv
    print(f"{hk:30s} {len(r_inv):4d} {np.max(r_inv):17.2e} {np.max(r_sch):19.2e} {np.nanmax(r_dir):17.2e} {np.min(kqr):13.2e}")
print(f"total {tot} cases; max rel err of the paper's formula (float64, via inverse) = {np.max(overall):.2e}")

# well-conditioned subset only (what a paper-style check would use)
print("\nTest 2: 2000 random well-conditioned instances (Wishart Hb, d 4..128, c in {0,1,10,160,1e3,1e4}), formula vs float direct solve")
errs = []
for i in range(2000):
    d = int(rng.integers(4, 129)); Hb = make_Hb(d, "wishart"); s = make_s(d, ["gaussian", "sink-like"][i % 2])
    c = float(rng.choice([0.0, 1.0, 10.0, 160.0, 1e3, 1e4])); q = int(rng.integers(d)); delta = float(rng.standard_normal())
    errs.append(rel(formula_inv(Hb, s, c, q, delta)[0], direct_float(Hb, s, c, q, delta)))
errs = np.array(errs)
print(f"  max rel diff {errs.max():.2e}; 99th pct {np.quantile(errs, .99):.2e}; median {np.median(errs):.2e}")

# Schur-complement identity for kappa_q, and kappa_q = 0 iff s_R = 0
print("\nTest 3: kappa_q == s_R^T (Hb)_RR^{-1} s_R")
mx = 0
for _ in range(500):
    d = int(rng.integers(2, 64)); Hb = make_Hb(d, "wishart"); s = make_s(d, "gaussian"); q = int(rng.integers(d))
    _, kq1, _ = formula_inv(Hb, s, 1.0, q, 1.0); _, kq2 = formula_schur(Hb, s, 1.0, q, 1.0)
    mx = max(mx, abs(kq1 - kq2) / kq2)
print(f"  max rel diff over 500 cases {mx:.2e}")
d = 10; Hb = make_Hb(d, "wishart"); s = np.zeros(d); s[3] = 5.0
print(f"  s = 5*e_3, q=3: kappa_q = {formula_inv(Hb, s, 1.0, 3, 1.0)[1]:.2e}  (equality case of Cauchy-Schwarz -> no protection)")

# Full GPTQ sweep
print("\nTest 4: full GPTQ sweep (upper Cholesky of H^-1, damping 0.01*mean diag), formula checked at EVERY step")


def sweep(d, c, actorder):
    Xb = rng.standard_normal((d, 6 * d)); Hb0 = Xb @ Xb.T; s = make_s(d, "sink-like")
    lam = 0.01 * np.mean(np.diag(Hb0 + c * np.outer(s, s)))
    Hb = Hb0 + lam * np.eye(d); H = Hb + c * np.outer(s, s)
    perm = np.argsort(-np.diag(H)) if actorder else np.arange(d)
    H = H[np.ix_(perm, perm)]; Hb = Hb[np.ix_(perm, perm)]; s = s[perm]
    U = np.linalg.cholesky(np.linalg.inv(H)).T
    w = rng.standard_normal(d); m = 0; kqs = []
    for i in range(d):
        delta = np.round(w[i] / 0.05) * 0.05 - w[i]
        dw = np.zeros(d); dw[i:] = delta * U[i, i:] / U[i, i]; w += dw
        F = np.arange(i, d)
        f, kq, _ = formula_inv(Hb[np.ix_(F, F)], s[F], c, 0, delta); kqs.append(kq)
        act = dw @ s
        if abs(delta) > 1e-12: m = max(m, rel(f, act))
    kqs = np.array(kqs)
    return m, kqs


for d in [16, 64, 256]:
    for c in [0.0, 160.0, 1e4]:
        for ao in [False, True]:
            m, kqs = sweep(d, c, ao)
            mono = bool(np.all(np.diff(kqs) <= 1e-9 * kqs.max()))
            print(f"  d={d:3d} c={c:7.0f} act-order={ao!s:5s}: max rel err over all {d} steps {m:.1e}; "
                  f"kappa_q at first/last step {kqs[0]:.2e}/{kqs[-1]:.0e}; nonincreasing: {mono}")

# damping coupling
print("\nTest 5: GPTQ relative damping makes Hb depend on c")
d = 256; Xb = 0.3 * rng.standard_normal((d, 20000)); Hb0 = Xb @ Xb.T; s = make_s(d, "sink-like")
s *= np.sqrt(0.995 / 0.005 * np.trace(Hb0) / (160 * s @ s))   # tune so the row holds 99.5% of trace at c=160
for c in [0.0, 160.0]:
    H0 = Hb0 + c * np.outer(s, s)
    print(f"  c={c:4.0f}: row share of trace {c * (s @ s) / np.trace(H0):.4f}; lambda = 0.01*mean diag = {0.01 * np.mean(np.diag(H0)):.3e}")

# Added 9 Dec 2026: the three claims of Appendix A about the ridge (proved there; checked here on random instances)
#  (R1) kappa_q = s_R'^T (Hb)_R'R'^{-1} s_R' is non-increasing when a ridge r*I is added to Hb (r >= 0)
#  (R2) with the trace-relative ridge Hb(c) = M + c*t*I (t = d|s|^2/m), the factor 1 + c*kappa_q(c) is non-decreasing in c
#  (R3) and stays below 1 + |s_R'|^2 / t   (the cap; <= 1 + m/d)
#  (R4) kappa_q over a column set S is non-increasing as S shrinks (nested sets, as in the GPTQ sweep)
print("\nTest 6: ridge and nesting claims of Appendix A (random instances)")
viol = dict(R1=0, R2=0, R3=0, R4=0); n = 0
for _ in range(400):
    d = int(rng.integers(3, 96)); Hb = make_Hb(d, ["wishart", "rank-deficient + 1% damping"][_ % 2])
    s = make_s(d, ["gaussian", "sink-like"][_ % 2]); q = int(rng.integers(d)); Rp = [i for i in range(d) if i != q]
    kap = lambda M: float(s[Rp] @ np.linalg.solve(M[np.ix_(Rp, Rp)], s[Rp]))
    ridges = [0.0, 1e-3, 1e-1, 1.0, 10.0, 1e3]
    ks = [kap(Hb + r * np.eye(d)) for r in ridges]
    viol["R1"] += int(any(ks[i + 1] > ks[i] * (1 + 1e-9) for i in range(len(ks) - 1)))
    dd = 0.01; t = dd * (s @ s) / d
    cs = [0.0, 1.0, 10.0, 160.0, 1e3, 1e5, 1e8]
    fac = [1 + c * kap(Hb + c * t * np.eye(d)) for c in cs]
    viol["R2"] += int(any(fac[i + 1] < fac[i] * (1 - 1e-9) for i in range(len(fac) - 1)))
    viol["R3"] += int(max(fac) > (1 + (s[Rp] @ s[Rp]) / t) * (1 + 1e-9))
    order = list(rng.permutation(d)); ksets = []
    for j in range(d):
        S = order[j:]
        ksets.append(float(s[S] @ np.linalg.solve(Hb[np.ix_(S, S)], s[S])))
    viol["R4"] += int(any(ksets[i + 1] > ksets[i] * (1 + 1e-9) for i in range(len(ksets) - 1)))
    n += 1
print("  %d instances; violations: %s" % (n, viol))
