"""Pick fingerprint image preparation on a TUNING set only (e.g. FVC DB*_B), never on the test set.

Usage: .venv-finger/Scripts/python -I src/finger_tune.py <weights.pyt> <fvc_db_B_dir>
Prints d', EER and rank-1 for each preparation recipe.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as VTF

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import finger_smoke as fs  # noqa: E402
from flx.data.image_helpers import pad_and_resize_to_deepprint_input_size  # noqa: E402
from flx.image_processing.binarization import LazilyAllocatedBinarizer  # noqa: E402
from iris_biohash_eval import pair_metrics  # noqa: E402

_BIN = {}


def binarizer(r):
    if r not in _BIN:
        _BIN[r] = LazilyAllocatedBinarizer(r)
    return _BIN[r]


def fg_box(img, margin=16, thr=200):
    """Bounding box of the dark (ridge) area, with a margin."""
    blur = cv2.GaussianBlur(img, (0, 0), 8)
    ys, xs = np.where(blur < thr)
    if len(ys) == 0:
        return 0, img.shape[0], 0, img.shape[1]
    return (max(0, ys.min() - margin), min(img.shape[0], ys.max() + margin),
            max(0, xs.min() - margin), min(img.shape[1], xs.max() + margin))


def square_white(img):
    """Pad with white to a square, centred (flx's padder needs an even size difference)."""
    h, w = img.shape
    s = max(h, w)
    out = np.full((s, s), 255, dtype=img.dtype)
    y, x = (s - h) // 2, (s - w) // 2
    out[y:y + h, x:x + w] = img
    return out


def prep(img, recipe):
    kind, ridge, crop = recipe
    if crop is True:
        y0, y1, x0, x1 = fg_box(img)
        img = square_white(img[y0:y1, x0:x1])
    elif crop:  # int: fixed-size square around the print's centre, keeps native ridge scale
        y0, y1, x0, x1 = fg_box(img, margin=0)
        cy, cx, h = (y0 + y1) // 2, (x0 + x1) // 2, crop // 2
        pad = np.pad(img, h, constant_values=255)
        img = pad[cy:cy + 2 * h, cx:cx + 2 * h]
    if kind == "resize_then_bin":
        return binarizer(ridge)(pad_and_resize_to_deepprint_input_size(img, fill=1.0))
    # MCYT-style: binarize at native resolution, then pad and resize
    t = binarizer(ridge)(VTF.to_tensor(img))
    return pad_and_resize_to_deepprint_input_size(t, fill=1.0)


def run(model, paths, labels, recipe):
    imgs = [prep(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE), recipe) for p in paths]
    with torch.no_grad():
        out = model(torch.stack(imgs))
    e = np.concatenate([out.texture_embeddings.numpy(), out.minutia_embeddings.numpy()], 1)
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    m, _, _ = pair_metrics(1 - e @ e.T, labels)
    return m


def main():
    torch.set_num_threads(4)
    model = fs.load_model(sys.argv[1])
    paths = sorted(Path(sys.argv[2]).glob("*.tif"))
    labels = np.array([int(p.stem.split("_")[0]) for p in paths])
    recipes = [tuple(r) for r in eval(sys.argv[3])] if len(sys.argv) > 3 else [
        ("resize_then_bin", 1.8, True),
    ]
    for r in recipes:
        m = run(model, paths, labels, r)
        print(f"{str(r):38s} d'={m['dprime']:.2f}  EER={m['eer']:.3f}  rank1={m['rank1']:.3f}",
              flush=True)


if __name__ == "__main__":
    main()
