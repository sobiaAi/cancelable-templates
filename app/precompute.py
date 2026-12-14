"""Build the demo's local data pack (app/cache/demo.npz) from the extracted templates.

Inputs (never committed, they are biometric data):
  cache/interval/templates/*.npz          open-iris codes for CASIA-Iris-Interval
  cache/finger/fvc2004_db1a_v1/embeddings.npz   DeepPrint embeddings for FVC2004 DB1_A

Virtual subjects: eye class i is paired with finger i (standard practice for
multimodal tests when no dataset has both traits of the same person).
The first 100 eye classes are enrolled; the next ones stay unenrolled so the
system can be tested on people it has never seen.

Also calibrates the decision threshold on these probes with a throwaway key.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import biohash as bh  # noqa: E402

N_ENROL = 100
N_UNENROLLED = 24
BITS = 1024
SHIFT = 15


def main():
    tdir = ROOT / "cache" / "interval" / "templates"
    by_class = {}
    for p in sorted(tdir.glob("*.npz")):
        stem = p.stem  # S1001L01
        cls = stem[2:5] + stem[5]
        by_class.setdefault(cls, []).append(p)
    classes = [c for c in sorted(by_class) if len(by_class[c]) >= 3]
    classes = classes[: N_ENROL + N_UNENROLLED]
    print(f"{len(classes)} eye classes used")

    codes, masks, owner, names = [], [], [], []
    for i, c in enumerate(classes):
        for p in by_class[c]:
            d = np.load(p)
            codes.append(d["codes"])
            masks.append(d["masks"])
            owner.append(i)
            names.append(p.stem)
    codes = np.stack(codes)
    masks = np.stack(masks)
    owner = np.array(owner)
    names = np.array(names)

    f = np.load(ROOT / "cache" / "finger" / "fvc2004_db1a_v1" / "embeddings.npz")
    emb, flab, fnames = f["emb"], f["labels"], f["names"]

    # ---- calibration with a throwaway key -------------------------------------------
    key_i, key_f = bh.new_key(), bh.new_key()
    dim_i = bh.iris_to_signed(codes[:1], masks[:1]).shape[1]
    mi = bh.projection_matrix(key_i, dim_i, BITS, b"iris-biohash-v1")
    mf = bh.projection_matrix(key_f, emb.shape[1], BITS, b"finger-biohash-v1")

    first = {}
    for j, o in enumerate(owner):
        first.setdefault(o, j)
    enrol_idx = np.array([first[i] for i in range(N_ENROL)])
    gal_i = bh.biohash(bh.iris_to_signed(codes[enrol_idx], masks[enrol_idx]), mi)
    probes = np.array([j for j in range(len(owner)) if j not in set(enrol_idx.tolist())])
    di = bh.search_scores(codes[probes], masks[probes], gal_i, mi, shift=SHIFT)
    gen_i = di[np.arange(len(probes)), np.minimum(owner[probes], N_ENROL - 1)][owner[probes] < N_ENROL]
    imp_mask = np.ones_like(di, dtype=bool)
    enrolled_probe = owner[probes] < N_ENROL
    imp_mask[np.where(enrolled_probe)[0], owner[probes][enrolled_probe]] = False
    imp_i = di[imp_mask]

    fgal_idx = np.array([np.where((flab == i + 1))[0][0] for i in range(N_ENROL)])
    gal_f = bh.biohash(emb[fgal_idx], mf)
    fprobe = np.array([j for j in range(len(flab)) if j not in set(fgal_idx.tolist())])
    df = bh.hamming_matrix(bh.biohash(emb[fprobe], mf), gal_f)
    gen_f = df[np.arange(len(fprobe)), flab[fprobe] - 1]
    fm = np.ones_like(df, dtype=bool)
    fm[np.arange(len(fprobe)), flab[fprobe] - 1] = False
    imp_f = df[fm]

    stats = dict(
        iris_imp_mean=float(imp_i.mean()), iris_imp_std=float(imp_i.std()),
        iris_gen_mean=float(gen_i.mean()),
        finger_imp_mean=float(imp_f.mean()), finger_imp_std=float(imp_f.std()),
        finger_gen_mean=float(gen_f.mean()),
    )
    zi_imp = (stats["iris_imp_mean"] - imp_i) / stats["iris_imp_std"]
    zf_imp = (stats["finger_imp_mean"] - imp_f) / stats["finger_imp_std"]
    zi_gen = (stats["iris_imp_mean"] - gen_i) / stats["iris_imp_std"]
    zf_gen = (stats["finger_imp_mean"] - gen_f) / stats["finger_imp_std"]
    for name, imp, gen in (("iris", zi_imp, zi_gen), ("finger", zf_imp, zf_gen)):
        t = np.quantile(imp, 1 - 1e-4)
        print(f"{name}: impostor z at FMR 1e-4 = {t:.2f}; genuine above it = {np.mean(gen > t):.3f}; "
              f"gen mean d={stats[name + '_gen_mean']:.3f} imp mean d={stats[name + '_imp_mean']:.3f}")
        stats[name + "_z_thr"] = float(t)

    np.savez_compressed(
        ROOT / "app" / "cache" / "demo.npz",
        codes=codes, masks=masks, owner=owner, names=names,
        emb=emb, flab=flab, fnames=fnames, classes=np.array(classes),
        n_enrol=N_ENROL, **{k: np.float64(v) for k, v in stats.items()},
    )
    print("written app/cache/demo.npz")


if __name__ == "__main__":
    (ROOT / "app" / "cache").mkdir(parents=True, exist_ok=True)
    main()
