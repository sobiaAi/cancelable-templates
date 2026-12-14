"""Second pass: harder synthetic data (raw EER of a few percent, like real fingerprint
embeddings), D=512 like a deep embedding, and three ways to build the online layer.

  single BH        : online = sign(R x)                  (vault would have to keep features)
  BH on BH         : vault c = sign(R0 x); online t = sign(R1 c)
  masked sampling  : vault c = sign(R0 x); online t = c[S] xor k   (S, k secret, rotatable)
"""
import numpy as np

rng = np.random.default_rng(11)
N_SUBJ, PER, D = 400, 5, 512


def make_data(noise_mu=1.15, noise_sd=0.30):
    mu = rng.standard_normal((N_SUBJ, D))
    mu /= np.linalg.norm(mu, axis=1, keepdims=True)
    sig = np.exp(rng.normal(np.log(noise_mu), noise_sd, size=(N_SUBJ, PER)))
    eps = rng.standard_normal((N_SUBJ, PER, D)) / np.sqrt(D)
    X = mu[:, None, :] + sig[..., None] * eps
    return X.reshape(-1, D), np.repeat(np.arange(N_SUBJ), PER)


def eer(gen, imp):
    s = np.concatenate([gen, imp])
    lab = np.concatenate([np.ones_like(gen), np.zeros_like(imp)])
    o = np.argsort(s, kind="stable")
    lab = lab[o]
    far = np.cumsum(1 - lab) / len(imp)          # impostors accepted at or below threshold
    frr = 1 - np.cumsum(lab) / len(gen)          # genuines rejected above threshold
    i = np.argmin(np.abs(far - frr))
    return 100 * (far[i] + frr[i]) / 2


def split(Dm, y):
    iu = np.triu_indices(len(y), 1)
    same = y[iu[0]] == y[iu[1]]
    return Dm[iu][same], Dm[iu][~same]


def rank1(Dm, y):
    g = np.arange(0, len(y), PER)
    p = np.setdiff1d(np.arange(len(y)), g)
    return 100 * (y[g[np.argmin(Dm[np.ix_(p, g)], 1)]] == y[p]).mean()


ham = lambda C: (C.shape[1] - C @ C.T) / (2 * C.shape[1])
bh = lambda X, R: np.where(X @ R.T >= 0, 1.0, -1.0)


def report(name, Dm, y, reps=None):
    g, i = split(Dm, y)
    return eer(g, i), rank1(Dm, y)


X, y = make_data()
Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
e, r = report("raw", 1 - Xn @ Xn.T, y)
print(f"{'raw cosine (unprotected)':34s} EER {e:5.2f}%  rank-1 {r:5.1f}%")

rows = {}
for rep in range(3):
    for m in (256, 512):
        rows.setdefault(f"single BH m={m}", []).append(report("", ham(bh(X, rng.standard_normal((m, D)))), y))
    for m0, m1 in ((512, 512), (512, 1024), (512, 2048)):
        C = bh(X, rng.standard_normal((m0, D)))
        T = bh(C, rng.standard_normal((m1, m0)))
        rows.setdefault(f"BH on BH m0={m0} m1={m1}", []).append(report("", ham(T), y))
    for m0, m1 in ((512, 256), (512, 512)):
        C = bh(X, rng.standard_normal((m0, D)))
        S = rng.choice(m0, m1, replace=False)
        k = np.where(rng.random(m1) < 0.5, 1.0, -1.0)
        T = C[:, S] * k
        rows.setdefault(f"masked sampling m0={m0} m1={m1}", []).append(report("", ham(T), y))

for name, vals in rows.items():
    v = np.array(vals)
    print(f"{name:34s} EER {v[:,0].mean():5.2f}%  rank-1 {v[:,1].mean():5.1f}%")
