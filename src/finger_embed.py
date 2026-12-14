"""Embed every print in one FVC database with DeepPrint TexMinu (512-d), then score it.

Usage:
  .venv-finger/Scripts/python -I src/finger_embed.py <weights.pyt> <fvc_db_dir> <out_dir> [--ridge 1.8]

Writes <out_dir>/embeddings.npz (emb, labels, names), scores.npz, metrics.json.
Distance = 1 - cosine, so lower = more similar (same convention as the iris code).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cv2  # noqa: E402
import finger_smoke as fs  # noqa: E402  (also puts third_party/flx on the path)
from finger_tune import prep  # noqa: E402
from iris_biohash_eval import pair_metrics  # noqa: E402
from iris_match import eer_and_det  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights")
    ap.add_argument("db")
    ap.add_argument("out")
    ap.add_argument("--ridge", type=float, default=2.8,
                    help="flx binarizer ridge width at 299x299, chosen on the B (tuning) set")
    ap.add_argument("--crop", type=int, default=380,
                    help="square crop (pixels) around the print centre, chosen on the B set")
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    recipe = ("resize_then_bin", args.ridge, args.crop)

    paths = sorted(Path(args.db).glob("*.tif"),
                   key=lambda p: tuple(int(x) for x in p.stem.split("_")))
    labels = np.array([int(p.stem.split("_")[0]) for p in paths])
    print(f"{len(paths)} prints, {len(set(labels))} fingers", flush=True)

    model = fs.load_model(args.weights)
    t0 = time.time()
    chunks = []
    for i in range(0, len(paths), args.batch):
        imgs = [prep(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE), recipe)
                for p in paths[i:i + args.batch]]
        with torch.no_grad():
            o = model(torch.stack(imgs))
        e = np.concatenate([o.texture_embeddings.numpy(), o.minutia_embeddings.numpy()], 1)
        chunks.append(e / np.linalg.norm(e, axis=1, keepdims=True))
        done = i + len(chunks[-1])
        el = time.time() - t0
        print(f"{done}/{len(paths)}  {el:.0f}s  ~{el / done * (len(paths) - done) / 60:.1f} min left",
              flush=True)
    emb = np.concatenate(chunks).astype(np.float32)
    np.savez(out / "embeddings.npz", emb=emb, labels=labels,
             names=np.array([p.name for p in paths]))

    d = 1.0 - emb @ emb.T
    m, gen, imp = pair_metrics(d, labels)
    # Standard FVC protocol: genuine = all pairs of the same finger (2,800 for 100x8);
    # impostor = impression 1 of each finger vs impression 1 of every other finger (4,950).
    firsts = np.array([n.endswith("_1.tif") for n in (p.name for p in paths)])
    fi = np.where(firsts)[0]
    iu = np.triu_indices(len(fi), 1)
    fvc_imp = d[fi[iu[0]], fi[iu[1]]]
    fvc_eer, *_ = eer_and_det(gen, fvc_imp)
    m.update({"fvc_protocol_eer": fvc_eer, "fvc_protocol_genuine": int(gen.size),
              "fvc_protocol_impostor": int(fvc_imp.size)})
    m.update({"prints": len(paths), "fingers": int(len(set(labels))), "ridge_width": args.ridge, "crop": args.crop,
              "seconds_per_print": (time.time() - t0) / len(paths), "db": str(args.db)})
    np.savez(out / "scores.npz", genuine=gen, impostor=imp)
    (out / "metrics.json").write_text(json.dumps(m, indent=2))
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
