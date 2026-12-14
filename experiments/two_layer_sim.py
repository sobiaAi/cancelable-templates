"""Quick check of the open question: do two stacked BioHash layers still match well?

Synthetic embeddings stand in for real fingerprint/iris features. Each subject has a
unit mean vector; each sample adds noise whose strength varies per sample (some captures
are poor, like a smudged or damaged print). We compare:
  raw      : cosine similarity on the float features (no protection)
  layer 1  : c = sign(R0 x), Hamming distance           (one system key)
  layer 2  : t = sign(R1 c), Hamming distance           (vault code -> online code)
and check whether rotating R1 makes leaked online templates useless.
"""
import numpy as np

rng = np.random.default_rng(7)
N_SUBJ, PER, D = 300, 5, 256


def make_data():
    mu = rng.standard_normal((N_SUBJ, D))
    mu /= np.linalg.norm(mu, axis=1, keepdims=True)
    # per-sample noise level: most captures fine, a tail of poor ones
    sig = np.exp(rng.normal(np.log(0.75), 0.35, size=(N_SUBJ, PER)))
    eps = rng.standard_normal((N_SUBJ, PER, D)) / np.sqrt(D)
    X = mu[:, None, :] + sig[..., None] * eps
    labels = np.repeat(np.arange(N_SUBJ), PER)
    return X.reshape(-1, D), labels


def eer(gen, imp):
    """gen/imp are distances (lower = more similar)."""
    thr = np.unique(np.concatenate([gen, imp]))
    thr = thr[:: max(1, len(thr) // 4000)]
    frr = np.array([(gen > t).mean() for t in thr])
    far = np.array([(imp <= t).mean() for t in thr])
    i = np.argmin(np.abs(frr - far))
    return 100 * (frr[i] + far[i]) / 2


def split_scores(Dm, labels):
    iu = np.triu_indices(len(labels), 1)
    same = labels[iu[0]] == labels[iu[1]]
    return Dm[iu][same], Dm[iu][~same]


def rank1(Dm, labels):
    # gallery = first sample of each subject, probes = the rest
    g = np.arange(0, len(labels), PER)
    p = np.setdiff1d(np.arange(len(labels)), g)
    best = g[np.argmin(Dm[np.ix_(p, g)], axis=1)]
    return 100 * (labels[best] == labels[p]).mean()


def hamming_matrix(C):
    m = C.shape[1]
    return (m - C @ C.T) / (2 * m)


def biohash(X, R):
    return np.where(X @ R.T >= 0, 1.0, -1.0)


X, y = make_data()
Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
D_raw = 1 - Xn @ Xn.T
g, i = split_scores(D_raw, y)
print(f"raw cosine        EER {eer(g, i):5.2f}%   rank-1 {rank1(D_raw, y):5.1f}%")

f = lambda d: np.arccos(1 - 2 * d) / np.pi  # predicted layer-2 distance from layer-1 distance

for m0 in (256, 512):
    for m1 in (128, 256, 512):
        e1s, e2s, r1s, r2s, pred, meas, stale = [], [], [], [], [], [], []
        for rep in range(5):
            R0 = rng.standard_normal((m0, D))
            R1 = rng.standard_normal((m1, m0))
            C = biohash(X, R0)
            T = biohash(C, R1)
            D1, D2 = hamming_matrix(C), hamming_matrix(T)
            g1, i1 = split_scores(D1, y)
            g2, i2 = split_scores(D2, y)
            e1s.append(eer(g1, i1)); e2s.append(eer(g2, i2))
            r1s.append(rank1(D1, y)); r2s.append(rank1(D2, y))
            pred.append(f(g1).mean()); meas.append(g2.mean())
            # revocation: rotate R1, compare old leaked template of a person with their new one
            R1b = rng.standard_normal((m1, m0))
            Tb = biohash(C, R1b)
            stale.append(((m1 - (T * Tb).sum(1)) / (2 * m1)).mean())
        print(f"m0={m0:4d} m1={m1:4d} | layer1 EER {np.mean(e1s):5.2f}% rank-1 {np.mean(r1s):5.1f}% "
              f"| layer2 EER {np.mean(e2s):5.2f}% rank-1 {np.mean(r2s):5.1f}% "
              f"| genuine dist predicted {np.mean(pred):.3f} measured {np.mean(meas):.3f} "
              f"| old-vs-new same person {np.mean(stale):.3f}")
