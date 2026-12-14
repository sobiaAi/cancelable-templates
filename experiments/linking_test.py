"""Scratch test: can old and new versions of the online database be linked?
Synthetic data only: random 512-d features, N people. Not real biometrics."""
import numpy as np, time
t0 = time.time()
B, N = 512, 2000
rng = np.random.default_rng(20261105)


def orth(n):
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    return q.astype(np.float32)


def pm(a):
    return a.astype(np.float32) * 2 - 1


def dm(a, b=None):
    A = pm(a)
    C = A if b is None else pm(b)
    return np.rint((B - A @ C.T) / 2).astype(np.int32)


def key():
    return rng.permutation(B), rng.integers(0, 2, B).astype(bool)


def shuf(v, k):
    return v[:, k[0]] ^ k[1]


def rebio(v, R2):
    return (pm(v) @ R2) > 0


def offdiag(D):
    return D[~np.eye(D.shape[0], dtype=bool)]


def eer(gen, imp):
    ts = np.arange(0, B + 1)
    g = np.searchsorted(np.sort(gen), ts, side="right") / len(gen)  # genuine at or below t
    i_ = np.searchsorted(np.sort(imp), ts, side="right") / len(imp)  # impostor at or below t
    i = np.argmin(np.abs((1 - g) - i_))
    return ((1 - g[i]) + i_[i]) / 2


def dsys(m, n, edges):
    """Gomez-Barrero D_sys with omega = 1, histogram estimate."""
    pm_, _ = np.histogram(m, bins=edges)
    pn, _ = np.histogram(n, bins=edges)
    pm_ = pm_ / pm_.sum()
    pn = pn / pn.sum()
    total = pm_[(pm_ > 0) & (pn == 0)].sum()
    ok = (pm_ > 0) & (pn > 0)
    lr = pm_[ok] / pn[ok]
    return float(total + (pm_[ok] * np.where(lr > 1, 2 * lr / (1 + lr) - 1, 0.0)).sum())


def hist(D):
    H = np.zeros((D.shape[0], B + 1), np.int32)
    np.add.at(H, (np.repeat(np.arange(D.shape[0]), D.shape[1]), D.ravel()), 1)
    return H[:, 180:333]


def hist_link(Da, Db, n_true):
    Ha, Hb = hist(Da), hist(Db)
    return np.mean([np.abs(Ha - Hb[j]).sum(1).argmin() == j for j in range(n_true)])


def seed_link(Da, Db, k):
    idx = rng.permutation(N)
    s, r = idx[:k], idx[k:]
    P = Da[np.ix_(r, s)].astype(np.float32) - 256
    Q = Db[np.ix_(r, s)].astype(np.float32) - 256
    d = (P**2).sum(1, keepdims=True) + (Q**2).sum(1)[None, :] - 2 * P @ Q.T
    return float((d.argmin(1) == np.arange(len(r))).mean())


def recover(a, b):
    """From linked rows, find s, f so that new[:, t] = old[:, s[t]] ^ f[t]."""
    oc, nc = a.T, b.T
    co, cn = oc ^ oc[:, :1], nc ^ nc[:, :1]
    bucket = {}
    for j in range(B):
        bucket.setdefault(co[j].tobytes(), []).append(j)
    s = np.zeros(B, int)
    f = np.zeros(B, bool)
    for t in range(B):
        lst = bucket.get(cn[t].tobytes(), [])
        if not lst:
            continue
        s[t] = lst.pop()
        f[t] = oc[s[t], 0] ^ nc[t, 0]
    return s, f


def embed(Do, Sub):
    """Find where unlabelled new records sit in the old copy, from distances alone."""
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


# ---- enrolment ----
x = rng.normal(size=(N + 1000, B)).astype(np.float32)
Ra, Rb = orth(B), orth(B)
vault_all = (x @ Ra) > 0
vault, extra = vault_all[:N], vault_all[N:]
vault_b = ((x @ Rb) > 0)[:N]  # second, independent 512 bits ("fresh slice")

# noisy probes tuned so the vault tier sits near the plan's 1.8% EER
sigma = 3.4
xp = x[:N] + sigma * rng.normal(size=(N, B)).astype(np.float32)
probe_a, probe_b = (xp @ Ra) > 0, (xp @ Rb) > 0

k1, k2 = key(), key()
old, new = shuf(vault, k1), shuf(vault, k2)
R1, R2 = orth(B), orth(B)
bb_old, bb_new = rebio(vault, R1), rebio(vault, R2)
sl_old, sl_new = shuf(vault, k1), shuf(vault_b, k2)

print("== accuracy on synthetic data (EER) ==")
for name, D in [
    ("vault tier", dm(vault, probe_a)),
    ("keyed shuffle", dm(old, shuf(probe_a, k1))),
    ("BioHash on BioHash", dm(bb_old, rebio(probe_a, R1))),
    ("fresh bit slice", dm(sl_new, shuf(probe_b, k2))),
]:
    print(f"  {name:20s} {eer(np.diag(D), offdiag(D)) * 100:5.2f}%")

Do, Dn = dm(old), dm(new)
print("\n== keyed shuffle: is the rotation working on its face? ==")
Dx = dm(old, new)
print(f"  stolen old copy vs rebuilt DB, rank-1 hit rate: {(Dx.argmin(1) == np.arange(N)).mean() * 100:.2f}%  (chance {100 / N:.2f}%)")
print(f"  mean distance same person across versions: {np.diag(Dx).mean():.1f} of 512")
print("  pairwise distances identical, old vs new:", np.array_equal(Do, Dn))

print("\n== planned metric: Gomez-Barrero D_sys (0 = unlinkable, 1 = fully linkable) ==")
edges = np.arange(0, B + 5, 4)
off = offdiag(Dx)
print(f"  shuffle, old vs new versions:   {dsys(np.diag(Dx), off, edges):.3f}")
fake = rng.choice(off, N, replace=False)
print(f"  noise floor (no real link):     {dsys(fake, off, edges):.3f}")
Dp = dm(old, shuf(probe_a, k1))
print(f"  sanity, same key (should be high): {dsys(np.diag(Dp), offdiag(Dp), edges):.3f}")

print("\n== attack 1: link the two full copies, no known people, record order hidden ==")
perm = rng.permutation(N)
Ds = dm(new[perm])
look = {r.tobytes(): i for i, r in enumerate(np.sort(Do, axis=1))}
pred = np.array([look.get(r.tobytes(), -1) for r in np.sort(Ds, axis=1)])
print(f"  keyed shuffle linked correctly: {(pred == perm).mean() * 100:.1f}%")
for t in (0.1, 0.3):
    keep = int((1 - t) * N)
    n2 = shuf(np.vstack([vault[:keep], extra[: N - keep]]), k2)
    print(f"  with {int(t * 100)}% of people changed between copies: {hist_link(Do, dm(n2), keep) * 100:.1f}%")

print("\n== attack 2: small slice of the new DB leaks; does the whole old copy work again? ==")
print("  M records leaked | records placed right | whole old copy matches rebuilt DB (rank-1) | mean true distance")
for M in (6, 8, 10, 12, 15, 20, 30):
    placed, hits, dist = [], [], []
    for trial in range(5):
        idx = rng.choice(N, M, replace=False)
        found = embed(Do, Dn[np.ix_(idx, idx)])
        if found is None:
            placed.append(0)
            hits.append(0)
            dist.append(np.nan)
            continue
        placed.append((found == idx).mean())
        s, f = recover(old[found], new[idx])
        T = dm(old[:, s] ^ f, new)
        hits.append((T.argmin(1) == np.arange(N)).mean())
        dist.append(np.diag(T).mean())
    print(f"  {M:16d} | {np.mean(placed) * 100:19.0f}% | {np.mean(hits) * 100:41.1f}% | {np.nanmean(dist):.1f}")

print("\n== attack 3: known people needed to link across versions ==")
Dbo, Dbn = dm(bb_old), dm(bb_new)
Dso, Dsn = dm(sl_old), dm(sl_new)
iu = np.triu_indices(N, 1)
print(
    f"  correlation of pairwise distances: shuffle {np.corrcoef(Do[iu], Dn[iu])[0, 1]:.3f}, "
    f"BioHash on BioHash {np.corrcoef(Dbo[iu], Dbn[iu])[0, 1]:.3f}, fresh slice {np.corrcoef(Dso[iu], Dsn[iu])[0, 1]:.3f}"
)
print(
    f"  no known people (histogram):       shuffle {hist_link(Do, Dn, N) * 100:.1f}%, "
    f"BioHash on BioHash {hist_link(Dbo, Dbn, N) * 100:.1f}%, fresh slice {hist_link(Dso, Dsn, N) * 100:.1f}%"
)
print("  k known | shuffle | BioHash on BioHash | fresh slice")
for k in (2, 5, 10, 25, 50, 100, 200, 400, 800):
    print(f"  {k:7d} | {seed_link(Do, Dn, k) * 100:6.1f}% | {seed_link(Dbo, Dbn, k) * 100:17.1f}% | {seed_link(Dso, Dsn, k) * 100:10.1f}%")
print(f"\nchance level for linking is about {100 / N:.2f}%.  ran in {time.time() - t0:.0f}s")
