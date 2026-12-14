"""Unprotected iris baseline: all-vs-all masked Hamming distance with rotation shifts.

Usage (from the project folder):
    .venv-iris/Scripts/python -I src/iris_match.py cache/interval results/iris_interval [--shift 15]

Reads the .npz templates written by iris_extract.py. A class is subject + eye
(left and right eyes of one person are different classes). Every pair of
templates is scored once:
  genuine  = same class, impostor = different class.
Score = fractional Hamming distance over bits valid in both masks, minimised over
probe rotations of -shift..+shift columns (the angular direction).

Writes scores.npz, metrics.json and det.png to the results folder.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np


def load_templates(cache: Path):
    files = sorted((cache / "templates").glob("*.npz"))
    if not files:
        raise SystemExit(f"no templates in {cache / 'templates'}")
    codes, masks, labels, names = [], [], [], []
    for f in files:
        d = np.load(f)
        codes.append(d["codes"])
        masks.append(d["masks"])
        labels.append(f"{d['subject']}{d['side']}")
        names.append(f.stem)
    return np.stack(codes), np.stack(masks), np.array(labels), names


def to_matrix(x):
    """(N, F, H, W, 2) -> (N, H, W, F*2): angular axis W kept separate for rolling."""
    n, f, h, w, c = x.shape
    return np.ascontiguousarray(np.transpose(x, (0, 2, 3, 1, 4)).reshape(n, h, w, f * c))


def hamming_all_vs_all(codes, masks, shift, min_bits=1):
    """Return (N, N) min-over-shifts fractional Hamming distance (float32)."""
    a = to_matrix(codes).astype(np.float32)
    m = to_matrix(masks).astype(np.float32)
    n = a.shape[0]
    am = (a * m).reshape(n, -1)            # bit is 1 and valid
    nm = ((1 - a) * m).reshape(n, -1)      # bit is 0 and valid
    mm = m.reshape(n, -1)
    best = np.full((n, n), np.inf, dtype=np.float32)
    for s in range(-shift, shift + 1):
        a_s = np.roll(a, s, axis=2)
        m_s = np.roll(m, s, axis=2)
        bm = (a_s * m_s).reshape(n, -1)
        bn = ((1 - a_s) * m_s).reshape(n, -1)
        num = am @ bn.T + nm @ bm.T
        den = mm @ m_s.reshape(n, -1).T
        hd = np.where(den >= min_bits, num / np.maximum(den, 1), 1.0)
        np.minimum(best, hd, out=best)
    return best


def eer_and_det(gen, imp):
    """EER plus FMR/FNMR curves. Lower score = more similar."""
    thr = np.unique(np.concatenate([gen, imp]))
    gen_s, imp_s = np.sort(gen), np.sort(imp)
    fnmr = 1.0 - np.searchsorted(gen_s, thr, side="right") / len(gen_s)  # genuine rejected
    fmr = np.searchsorted(imp_s, thr, side="right") / len(imp_s)        # impostor accepted
    i = int(np.argmin(np.abs(fnmr - fmr)))
    return float((fnmr[i] + fmr[i]) / 2), float(thr[i]), fmr, fnmr, thr


def fnmr_at_fmr(fmr, fnmr, target):
    ok = np.where(fmr <= target)[0]
    return float(fnmr[ok[-1]]) if len(ok) else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("results")
    ap.add_argument("--shift", type=int, default=15)
    args = ap.parse_args()
    out = Path(args.results)
    out.mkdir(parents=True, exist_ok=True)

    codes, masks, labels, names = load_templates(Path(args.cache))
    n = len(labels)
    print(f"{n} templates, code shape {codes.shape[1:]}, {len(set(labels))} classes", flush=True)

    t0 = time.time()
    d = hamming_all_vs_all(codes, masks, args.shift)
    # Shifting the probe one way equals shifting the gallery the other way, so the
    # matrix should be symmetric; average to remove float noise.
    d = np.minimum(d, d.T)
    print(f"scored {n * (n - 1) // 2} pairs in {time.time() - t0:.0f} s", flush=True)

    iu = np.triu_indices(n, k=1)
    same = labels[iu[0]] == labels[iu[1]]
    scores = d[iu]
    gen, imp = scores[same], scores[~same]
    eer, thr, fmr, fnmr, thrs = eer_and_det(gen, imp)

    # Rank-1, leave-one-out: each image with at least one other image of its class
    # is a probe; everything else is the gallery.
    dd = d.copy()
    np.fill_diagonal(dd, np.inf)
    counts = {c: int((labels == c).sum()) for c in set(labels)}
    probes = np.array([counts[c] > 1 for c in labels])
    nearest = np.argmin(dd, axis=1)
    rank1 = float(np.mean(labels[nearest][probes] == labels[probes]))

    metrics = {
        "templates": n,
        "classes": len(counts),
        "genuine_pairs": int(len(gen)),
        "impostor_pairs": int(len(imp)),
        "rotation_shift_columns": args.shift,
        "eer": eer,
        "eer_threshold": thr,
        "fnmr_at_fmr_1e-3": fnmr_at_fmr(fmr, fnmr, 1e-3),
        "fnmr_at_fmr_1e-4": fnmr_at_fmr(fmr, fnmr, 1e-4),
        "rank1_leave_one_out": rank1,
        "rank1_probes": int(probes.sum()),
        "genuine_mean": float(gen.mean()),
        "impostor_mean": float(imp.mean()),
        "impostor_std": float(imp.std()),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    np.savez_compressed(out / "scores.npz", genuine=gen, impostor=imp)
    print(json.dumps(metrics, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import norm

    def probit(p):
        return norm.ppf(np.clip(p, 1e-6, 1 - 1e-6))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.plot(probit(fmr), probit(fnmr))
    ticks = [1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5]
    ax1.set_xticks(probit(np.array(ticks)))
    ax1.set_xticklabels([f"{t:g}" for t in ticks])
    ax1.set_yticks(probit(np.array(ticks)))
    ax1.set_yticklabels([f"{t:g}" for t in ticks])
    ax1.set_xlabel("False match rate")
    ax1.set_ylabel("False non-match rate")
    ax1.set_title(f"DET, unprotected (EER {eer * 100:.2f}%)")
    ax1.grid(alpha=0.3)
    bins = np.linspace(0, 0.6, 121)
    ax2.hist(imp, bins=bins, density=True, alpha=0.6, label="different eyes")
    ax2.hist(gen, bins=bins, density=True, alpha=0.6, label="same eye")
    ax2.axvline(thr, color="k", lw=0.8, ls="--")
    ax2.set_xlabel("Fractional Hamming distance")
    ax2.set_title("Score distributions")
    ax2.legend()
    fig.tight_layout()
    fig.savefig(out / "det.png", dpi=130)


if __name__ == "__main__":
    main()
