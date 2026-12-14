"""Recheck of the linking result on two feature models. Synthetic data only.
Model A: the generator from experiments/two_layer_sim2.py (independent feature dimensions).
Model B: same, but with correlated dimensions (decaying spectrum), noise tuned to a similar EER.
Options: keyed shuffle, BioHash on BioHash, and a new independent code at each rotation."""
import numpy as np, time

t0 = time.time()
B, N, D = 512, 2000, 512
rng = np.random.default_rng(20261106)
f32 = np.float32


def proj(m, d):
    return rng.standard_normal((m, d)).astype(f32)


def bits(X, R):
    return (X @ R.T) >= 0


def pm(a):
    return a.astype(f32) * 2 - 1


def dm(a, b=None):
    A = pm(a)
    C = A if b is None else pm(b)
    return np.rint((B - A @ C.T) / 2).astype(np.int32)


def key():
    return rng.permutation(B), rng.integers(0, 2, B).astype(bool)


def shuf(v, k):
    return v[:, k[0]] ^ k[1]


def offdiag(M):
    return M[~np.eye(M.shape[0], dtype=bool)]


def eer(g, i):
    ts = np.arange(0, B + 1)
    a = np.searchsorted(np.sort(g), ts, side="right") / len(g)
    b = np.searchsorted(np.sort(i), ts, side="right") / len(i)
    j = np.argmin(np.abs((1 - a) - b))
    return 100 * ((1 - a[j]) + b[j]) / 2


def dsys(m, n):
    edges = np.arange(0, B + 5, 4)
    p, _ = np.histogram(m, bins=edges)
    q, _ = np.histogram(n, bins=edges)
    p, q = p / p.sum(), q / q.sum()
    total = p[(p > 0) & (q == 0)].sum()
    ok = (p > 0) & (q > 0)
    lr = p[ok] / q[ok]
    return float(total + (p[ok] * np.where(lr > 1, 2 * lr / (1 + lr) - 1, 0.0)).sum())


def means(lam):
    mu = rng.standard_normal((N, D)) * np.sqrt(lam)
    return mu / np.linalg.norm(mu, axis=1, keepdims=True)


def samples(mu, s0, sd=0.30):
    n = len(mu)
    sig = np.exp(rng.normal(np.log(s0), sd, size=(n, 2)))
    eps = rng.standard_normal((n, 2, D)) / np.sqrt(D)
    X = mu[:, None, :] + sig[..., None] * eps
    return X[:, 0].astype(f32), X[:, 1].astype(f32)


def hist_link(Da, Db):
    def H(M):
        h = np.zeros((N, B + 1), np.int32)
        np.add.at(h, (np.repeat(np.arange(N), N), M.ravel()), 1)
        return h[:, 1:]
    Ha, Hb = H(Da), H(Db)
    keep = (Ha.any(0) | Hb.any(0))
    Ha, Hb = Ha[:, keep], Hb[:, keep]
    return 100 * np.mean([np.abs(Ha - Hb[j]).sum(1).argmin() == j for j in range(N)])


def quant_link(Da, Db):
    qs = (np.array([0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]) * (N - 2)).astype(int)
    Qa, Qb = np.sort(Da, 1)[:, 1:][:, qs].astype(f32), np.sort(Db, 1)[:, 1:][:, qs].astype(f32)
    s = Qa.std(0) + 1e-6
    Qa, Qb = (Qa - Qa.mean(0)) / s, (Qb - Qb.mean(0)) / s
    d = (Qa**2).sum(1, keepdims=True) + (Qb**2).sum(1)[None, :] - 2 * Qa @ Qb.T
    return 100 * float((d.argmin(1) == np.arange(N)).mean())


def spec(M, r=20):
    M = M.astype(np.float64)
    J = M - M.mean(0, keepdims=True) - M.mean(1, keepdims=True) + M.mean()
    w, v = np.linalg.eigh(-J / 2)
    U = v[:, ::-1][:, :r] * np.sqrt(np.abs(w[::-1][:r]))
    return U * np.sign((U**3).sum(0))


def spec_link(Ua, Ub, r):
    A, C = Ua[:, :r], Ub[:, :r]
    d = (A**2).sum(1, keepdims=True) + (C**2).sum(1)[None, :] - 2 * A @ C.T
    return 100 * float((d.argmin(1) == np.arange(N)).mean())


def seed_link(Da, Db, k):
    idx = rng.permutation(N)
    s, r = idx[:k], idx[k:]
    P = Da[np.ix_(r, s)].astype(f32) - 256
    Q = Db[np.ix_(r, s)].astype(f32) - 256
    d = (P**2).sum(1, keepdims=True) + (Q**2).sum(1)[None, :] - 2 * P @ Q.T
    return 100 * float((d.argmin(1) == np.arange(len(r))).mean())


def recover(a, b):
    oc, nc = a.T, b.T
    co, cn = oc ^ oc[:, :1], nc ^ nc[:, :1]
    bucket = {}
    for j in range(B):
        bucket.setdefault(co[j].tobytes(), []).append(j)
    s, f = np.zeros(B, int), np.zeros(B, bool)
    for t in range(B):
        lst = bucket.get(cn[t].tobytes(), [])
        if lst:
            s[t] = lst.pop()
            f[t] = oc[s[t], 0] ^ nc[t, 0]
    return s, f


def embed(Do, Sub):
    M = Sub.shape[0]
    counts = np.bincount(Do.ravel(), minlength=B + 1)
    iu = np.triu_indices(M, 1)
    k = np.argmin(counts[Sub[iu]])
    a, b = iu[0][k], iu[1][k]
    order = [a, b] + [x for x in range(M) if x not in (a, b)]

    def dfs(assign):
        n = len(assign)
        if n == M:
            return assign
        c = order[n]
        mask = np.ones(N, bool)
        for pos, i in enumerate(assign):
            mask &= Do[i] == Sub[order[pos], c]
        mask[assign] = False
        for l in np.flatnonzero(mask):
            r = dfs(assign + [int(l)])
            if r is not None:
                return r
        return None

    for i, j in np.argwhere(Do == Sub[a, b]):
        if i != j:
            r = dfs([int(i), int(j)])
            if r is not None:
                out = np.zeros(M, int)
                for pos, x in enumerate(order):
                    out[x] = r[pos]
                return out
    return None


def run(name, lam, s0):
    print(f"\n================ {name} (noise level {s0:.2f}) ================")
    mu = means(lam)
    enrol, probe = samples(mu, s0)
    R0, R0b, R1, R2 = proj(B, D), proj(B, D), proj(B, B), proj(B, B)
    c, pc = bits(enrol, R0), bits(probe, R0)
    cb, pcb = bits(enrol, R0b), bits(probe, R0b)
    k1, k2 = key(), key()
    opts = {
        "keyed shuffle": (shuf(c, k1), shuf(c, k2), shuf(c, k1), shuf(pc, k1)),
        "BioHash on BioHash": (bits(pm(c), R1), bits(pm(c), R2), bits(pm(c), R1), bits(pm(pc), R1)),
        "new code each rotation": (shuf(c, k1), shuf(cb, k2), shuf(cb, k2), shuf(pcb, k2)),
    }
    ks = (5, 10, 25, 50, 100, 200, 400)
    iu = np.triu_indices(N, 1)
    for label, (old, new, gal, prb) in opts.items():
        G = dm(gal, prb)
        Da, Db, X = dm(old), dm(new), dm(old, new)
        print(f"\n{label}")
        print(f"  EER {eer(np.diag(G), offdiag(G)):.2f}%   impostor distance sd {offdiag(G).std():.1f} bits")
        print(f"  stolen old copy vs rebuilt DB: rank-1 {100 * (X.argmin(1) == np.arange(N)).mean():.2f}%, same-person distance {np.diag(X).mean():.1f}")
        print(f"  D_sys {dsys(np.diag(X), offdiag(X)):.3f}   correlation of pairwise distances across versions {np.corrcoef(Da[iu], Db[iu])[0, 1]:.3f}")
        Ua, Ub = spec(Da), spec(Db)
        sp = {r: spec_link(Ua, Ub, r) for r in (3, 5, 8, 12, 20)}
        print(f"  no known people: histogram {hist_link(Da, Db):.1f}%, quantiles {quant_link(Da, Db):.1f}%, spectral " + ", ".join(f"r={r}: {v:.1f}%" for r, v in sp.items()))
        print("  known people: " + ", ".join(f"{k}: {seed_link(Da, Db, k):.1f}%" for k in ks))
    old, new, _, _ = opts["keyed shuffle"]
    Do, Dn = dm(old), dm(new)
    for M in (10, 20):
        placed, hits, dist = [], [], []
        for _ in range(3):
            idx = rng.choice(N, M, replace=False)
            found = embed(Do, Dn[np.ix_(idx, idx)])
            placed.append((found == idx).mean())
            s, f = recover(old[found], new[idx])
            T = dm(old[:, s] ^ f, new)
            hits.append((T.argmin(1) == np.arange(N)).mean())
            dist.append(np.diag(T).mean())
        print(f"  shuffle, {M} new records leak: placed {100 * np.mean(placed):.0f}%, whole old copy matches {100 * np.mean(hits):.1f}%, true distance {np.mean(dist):.1f}")


flat = np.ones(D)
curve = 1.0 / np.arange(1, D + 1)
print("effective dimensions: model A", round(flat.sum() ** 2 / (flat**2).sum()), " model B", round(curve.sum() ** 2 / (curve**2).sum()))


def calibrate(lam, target=1.77):
    best, gap = None, 1e9
    for s0 in np.arange(0.2, 2.01, 0.1):
        mu = means(lam)[:800]
        e, p = samples(mu, s0)
        R = proj(B, D)
        ce, cp = pm(bits(e, R)), pm(bits(p, R))
        G = np.rint((B - ce @ cp.T) / 2)
        v = eer(np.diag(G), offdiag(G))
        if abs(v - target) < gap:
            best, gap = s0, abs(v - target)
    return float(best)


run("Model A: independent dimensions, as in two_layer_sim2.py", flat, 1.15)
sB = calibrate(curve)
run("Model B: correlated dimensions", curve, sB)
print(f"\nchance is about {100 / N:.2f}%.  ran in {time.time() - t0:.0f}s")
