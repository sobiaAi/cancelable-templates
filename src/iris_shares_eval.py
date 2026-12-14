"""Online tier on real iris codes: Shamir 2-of-3 shares of the 1024-bit BioHash codes.

Usage (from the project folder):
    .venv-iris/Scripts/python -I src/iris_shares_eval.py cache/interval results/iris_interval_shares \
        --biohash results/frozen/2026-12-04_iris_interval_biohash --key 1024_0

Uses the same BioHash key as the frozen run, so the share scores can be checked
against it exactly. Measures:
  1. accuracy when searching on shares (must equal plain BioHash bit for bit),
  2. refresh: new shares still work; old + new shares mixed do not,
  3. one stolen server: its shares used as if they were codes,
  4. search speed.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import biohash as bh  # noqa: E402
import shares as sh  # noqa: E402
from iris_biohash_eval import pair_metrics  # noqa: E402
from iris_match import load_templates  # noqa: E402


def search_on_shares(codes, masks, matrix, store, x, y, k, shift):
    """Key box view: hash the probe at each tilt, ask servers x and y, combine, keep the best."""
    store = {i: v.astype(np.float64) for i, v in store.items() if i in (x, y)}  # servers keep this ready
    best = None
    for s in range(-shift, shift + 1):
        p = bh.biohash(bh.iris_to_signed(codes, masks, s), matrix)
        hd = sh.combine_scores(sh.server_score(p, store[x]), x, sh.server_score(p, store[y]), y, k)
        best = hd if best is None else np.minimum(best, hd)
    return best


def summary(met):
    return {k: met[k] for k in ("eer", "fnmr_at_fmr_1e-4", "rank1", "dprime", "genuine_mean", "impostor_mean")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("results")
    ap.add_argument("--biohash", required=True)
    ap.add_argument("--key", default="1024_0")
    ap.add_argument("--shift", type=int, default=15)
    args = ap.parse_args()
    out = Path(args.results)
    out.mkdir(parents=True, exist_ok=True)

    keys = json.loads((Path(args.biohash) / "keys_TEST_ONLY.json").read_text())
    key = bytes.fromhex(keys[args.key])
    k = int(args.key.split("_")[0])

    codes, masks, labels, _ = load_templates(Path(args.cache))
    n = len(labels)
    x0 = bh.iris_to_signed(codes, masks)
    m = bh.projection_matrix(key, x0.shape[1], k)
    gallery = bh.biohash(x0, m)
    report = {"templates": n, "bits": k, "key": args.key, "prime": sh.P}

    # Enrolment: split every code into 3 shares.
    t = time.time()
    store = sh.split(gallery)
    report["split_seconds"] = round(time.time() - t, 2)
    report["bytes_per_person_per_server"] = int(k * 4)  # each share < 2**31 fits 4 bytes

    # 1. Accuracy on shares vs plain BioHash (same key, same probe tilts).
    plain = bh.search_scores(codes, masks, gallery, m, shift=args.shift)
    d12 = search_on_shares(codes, masks, m, store, 1, 2, k, args.shift)
    report["max_difference_shares_vs_plain"] = float(np.abs(d12 - plain).max())
    p0 = bh.biohash(x0[:200], m)  # other server pairs, one tilt, 200 probes
    for x, y in ((1, 3), (2, 3)):
        d = sh.combine_scores(sh.server_score(p0, store[x]), x, sh.server_score(p0, store[y]), y, k)
        report[f"servers_{x}{y}_equal_plain"] = bool(np.allclose(d, bh.hamming_matrix(p0, gallery)))
    met, gen, imp = pair_metrics(d12, labels)
    thr = met["threshold_at_fmr_1e-4"]
    report["on_shares"] = summary(met)
    print("on shares:", report["on_shares"], flush=True)

    # 2. Refresh.
    t = time.time()
    new = sh.refresh(store)
    report["refresh_seconds_all_people"] = round(time.time() - t, 2)
    report["share_numbers_changed_by_refresh"] = float(np.mean([(new[x] != store[x]).mean() for x in sh.SERVERS]))
    d_new = search_on_shares(codes, masks, m, new, 2, 3, k, args.shift)
    report["after_refresh_equal_plain"] = bool(np.array_equal(d_new, plain))
    mixed = {1: store[1], 2: new[2]}  # thief kept server 1 from before; server 2 is current
    d_mix = search_on_shares(codes, masks, m, mixed, 1, 2, k, args.shift)
    mm, mg, mi = pair_metrics(d_mix, labels)
    p0 = bh.biohash(x0, m)
    flagged = sh.invalid_share(sh.server_score(p0, mixed[1]), 1, sh.server_score(p0, mixed[2]), 2, k)
    report["old_plus_new_mixed"] = {
        **summary(mm),
        "same_eye_pairs_under_threshold": float(np.mean(mg <= thr)),
        "all_pairs_under_threshold": float(np.mean(np.concatenate([mg, mi]) <= thr)),
        "answers_flagged_invalid_by_key_box": float(flagged.mean()),
    }
    print("old+new mixed:", report["old_plus_new_mixed"], flush=True)

    # 3. One stolen server, used as if its shares were codes.
    s1 = store[1]
    guesses = {"top_half": (s1 > sh.P // 2).astype(np.uint8), "parity": (s1 % 2).astype(np.uint8)}
    report["one_stolen_server"] = {}
    for name, g in guesses.items():
        bit_agreement = float((g == gallery).mean())
        d1 = bh.hamming_matrix(g, g)
        sm, _, _ = pair_metrics(d1, labels)
        report["one_stolen_server"][name] = {"bits_matching_true_code": bit_agreement,
                                             "eer_matching_stolen_shares_to_each_other": sm["eer"]}
    print("one stolen server:", report["one_stolen_server"], flush=True)

    # 4. Speed: one victim search (31 tilts, 2 servers, combine) against everyone.
    one = slice(0, 1)
    t = time.time()
    for _ in range(5):
        search_on_shares(codes[one], masks[one], m, store, 1, 2, k, args.shift)
    report["seconds_per_search_2614_people"] = round((time.time() - t) / 5, 4)
    print("search time:", report["seconds_per_search_2614_people"], "s", flush=True)

    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
