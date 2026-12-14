"""Vault tier (BioHash) on real iris codes: accuracy vs the frozen baseline, and revocation.

Usage (from the project folder):
    .venv-iris/Scripts/python -I src/iris_biohash_eval.py cache/interval results/iris_interval_biohash \
        --baseline results/frozen/2026-12-04_iris_interval_unprotected --bits 256 512 1024 --keys 5

Same templates and pairs as the baseline. One key for everyone (the system's root
key), which is the "attacker knows the key" setting Kong et al. (2006) ask for.
Scoring is done as deployed: the probe is BioHashed at 31 tilts, the gallery once.
Test keys are written to keys_TEST_ONLY.json so results can be reproduced.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import biohash as bh  # noqa: E402
from iris_match import eer_and_det, fnmr_at_fmr, load_templates  # noqa: E402


def dprime(g, i):
    return float(abs(i.mean() - g.mean()) / np.sqrt((g.var() + i.var()) / 2))


def pair_metrics(d, labels):
    """d[i, j] = probe i against enrolled j. Uses each unordered pair once (i < j)."""
    n = len(labels)
    iu = np.triu_indices(n, k=1)
    same = labels[iu[0]] == labels[iu[1]]
    s = d[iu]
    gen, imp = s[same], s[~same]
    eer, thr, fmr, fnmr, _ = eer_and_det(gen, imp)
    dd = d.copy()
    np.fill_diagonal(dd, np.inf)
    counts = {c: int((labels == c).sum()) for c in set(labels)}
    probes = np.array([counts[c] > 1 for c in labels])
    rank1 = float(np.mean(labels[np.argmin(dd, axis=1)][probes] == labels[probes]))
    return {
        "eer": eer,
        "fnmr_at_fmr_1e-4": fnmr_at_fmr(fmr, fnmr, 1e-4),
        "rank1": rank1,
        "dprime": dprime(gen, imp),
        "genuine_mean": float(gen.mean()),
        "impostor_mean": float(imp.mean()),
        "impostor_std": float(imp.std()),
        "threshold_at_fmr_1e-4": float(np.quantile(imp, 1e-4)),
    }, gen, imp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("results")
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--bits", type=int, nargs="+", default=[256, 512, 1024])
    ap.add_argument("--keys", type=int, default=5)
    ap.add_argument("--shift", type=int, default=15)
    args = ap.parse_args()
    out = Path(args.results)
    out.mkdir(parents=True, exist_ok=True)

    codes, masks, labels, _ = load_templates(Path(args.cache))
    n = len(labels)
    x0 = bh.iris_to_signed(codes, masks)
    dim = x0.shape[1]
    print(f"{n} templates, {dim} features each", flush=True)

    # Baseline, from the frozen scores, for the same table.
    b = np.load(Path(args.baseline) / "scores.npz")
    bg, bi = b["genuine"], b["impostor"]
    beer, _, bfmr, bfnmr, _ = eer_and_det(bg, bi)
    baseline = {
        "eer": beer, "fnmr_at_fmr_1e-4": fnmr_at_fmr(bfmr, bfnmr, 1e-4),
        "rank1": json.loads((Path(args.baseline) / "metrics.json").read_text())["rank1_leave_one_out"],
        "dprime": dprime(bg, bi), "genuine_mean": float(bg.mean()), "impostor_mean": float(bi.mean()),
    }

    keys = {}
    runs = []
    angle_check = None
    for bits in args.bits:
        for r in range(args.keys):
            key = bh.new_key()
            keys[f"{bits}_{r}"] = key.hex()
            t0 = time.time()
            m = bh.projection_matrix(key, dim, bits)
            gallery = bh.biohash(x0, m)
            d = bh.search_scores(codes, masks, gallery, m, shift=args.shift)
            met, gen, imp = pair_metrics(d, labels)
            met.update(bits=bits, key_run=r, seconds=round(time.time() - t0, 1))
            runs.append(met)
            print(f"bits {bits} key {r}: EER {met['eer']*100:.3f}%  FNMR@1e-4 {met['fnmr_at_fmr_1e-4']*100:.2f}%  "
                  f"rank-1 {met['rank1']*100:.2f}%  d' {met['dprime']:.2f}  ({met['seconds']} s)", flush=True)

            if bits == 512 and r == 0:
                # Angle-law check at shift 0: measured distance vs arccos(cosine)/pi.
                rng = np.random.default_rng(7)
                i = rng.integers(0, n, 3000)
                j = rng.integers(0, n, 3000)
                keep = i != j
                i, j = i[keep], j[keep]
                cos = np.sum(x0[i] * x0[j], 1) / (np.linalg.norm(x0[i], axis=1) * np.linalg.norm(x0[j], axis=1))
                pred = np.arccos(np.clip(cos, -1, 1)) / np.pi
                meas = np.mean(gallery[i] != gallery[j], axis=1)
                angle_check = {
                    "pairs": int(len(i)),
                    "mean_abs_error": float(np.mean(np.abs(meas - pred))),
                    "expected_sampling_error": float(np.sqrt(0.25 / bits)),
                    "mean_bias": float(np.mean(meas - pred)),
                }
                print("angle law:", angle_check, flush=True)
                np.savez_compressed(out / "scores_512_key0.npz", genuine=gen, impostor=imp)

                # Revocation: enrolled under key A, probe hashed under a new key B.
                key_b = bh.new_key()
                keys["512_revocation_B"] = key_b.hex()
                mb = bh.projection_matrix(key_b, dim, bits)
                d_ab = bh.search_scores(codes, masks, gallery, mb, shift=args.shift)
                iu = np.triu_indices(n, k=1)
                same = labels[iu[0]] == labels[iu[1]]
                cross_gen = np.concatenate([d_ab[iu][same], d_ab.T[iu][same], np.diag(d_ab)])
                thr = met["threshold_at_fmr_1e-4"]
                revocation = {
                    "what": "old template (key A) vs new probe (key B), same eye; includes the identical image",
                    "cross_key_same_eye_mean": float(cross_gen.mean()),
                    "cross_key_same_eye_min": float(cross_gen.min()),
                    "same_key_impostor_mean": float(imp.mean()),
                    "same_key_impostor_min": float(imp.min()),
                    "key_A_threshold_at_fmr_1e-4": thr,
                    "share_of_cross_key_same_eye_that_would_match": float(np.mean(cross_gen <= thr)),
                    "pairs": int(len(cross_gen)),
                }
                print("revocation:", revocation, flush=True)

    # Mean and spread over keys for each bit length.
    table = {"unprotected": baseline}
    for bits in args.bits:
        rs = [r for r in runs if r["bits"] == bits]
        table[f"biohash_{bits}"] = {
            k: {"mean": float(np.mean([r[k] for r in rs])), "min": float(np.min([r[k] for r in rs])),
                "max": float(np.max([r[k] for r in rs]))}
            for k in ("eer", "fnmr_at_fmr_1e-4", "rank1", "dprime", "genuine_mean", "impostor_mean")
        }

    report = {"templates": n, "keys_per_length": args.keys, "rotation_shift": args.shift,
              "table": table, "runs": runs, "angle_law_check": angle_check, "revocation": revocation}
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    (out / "keys_TEST_ONLY.json").write_text(json.dumps(keys, indent=2))

    print("\nsummary (mean over keys):")
    for name, row in table.items():
        def v(k):
            return row[k]["mean"] if isinstance(row[k], dict) else row[k]
        print(f"  {name:14s} EER {v('eer')*100:7.4f}%  FNMR@FMR1e-4 {v('fnmr_at_fmr_1e-4')*100:6.3f}%  "
              f"rank-1 {v('rank1')*100:6.2f}%  d' {v('dprime'):5.2f}  genuine {v('genuine_mean'):.3f}  "
              f"impostor {v('impostor_mean'):.3f}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = np.load(out / "scores_512_key0.npz")
    bins = np.linspace(0, 0.7, 141)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    for ax, (g, i, title) in zip(axes, [(bg, bi, "Unprotected iris code"),
                                         (s["genuine"], s["impostor"], "BioHash, 512 bits")]):
        ax.hist(i, bins=bins, density=True, alpha=0.6, label="different eyes")
        ax.hist(g, bins=bins, density=True, alpha=0.6, label="same eye")
        ax.set_title(title)
        ax.set_xlabel("Fractional Hamming distance")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "before_after.png", dpi=130)


if __name__ == "__main__":
    main()
