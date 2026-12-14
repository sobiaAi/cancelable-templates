"""Smoke test: DeepPrint TexMinu 512-d embeddings on a few FVC prints.

Usage: .venv-finger/Scripts/python -I src/finger_smoke.py <weights.pyt> <fvc_db_dir> [n_fingers]
Prints genuine vs impostor cosine similarities.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "flx"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from flx.data.image_helpers import pad_and_resize_to_deepprint_input_size  # noqa: E402
from flx.image_processing.binarization import LazilyAllocatedBinarizer  # noqa: E402
from flx.models.deep_print_arch import DeepPrint_TexMinu  # noqa: E402

N_TRAIN_SUBJECTS = 8000
DIMS = 256
# flx uses ridge width 1.8 for FVC2004 DB1A after resizing to 299x299
FVC_BINARIZE = LazilyAllocatedBinarizer(1.8)


def load_model(weights: str) -> torch.nn.Module:
    model = DeepPrint_TexMinu(N_TRAIN_SUBJECTS, DIMS, DIMS)
    ck = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()
    return model


def embed(model, paths) -> np.ndarray:
    imgs = []
    for p in paths:
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"cannot read {p}")
        imgs.append(FVC_BINARIZE(pad_and_resize_to_deepprint_input_size(img, fill=1.0)))
    with torch.no_grad():
        out = model(torch.stack(imgs))
    emb = np.concatenate(
        [out.texture_embeddings.numpy(), out.minutia_embeddings.numpy()], axis=1
    )
    return emb / np.linalg.norm(emb, axis=1, keepdims=True)


def main():
    weights, db = sys.argv[1], Path(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    torch.set_num_threads(4)
    model = load_model(weights)
    paths, labels = [], []
    for f in range(1, n + 1):
        for s in range(1, 5):
            p = db / f"{f}_{s}.tif"
            paths.append(p)
            labels.append(f)
    e = embed(model, paths)
    print("embedding shape", e.shape)
    sim = e @ e.T
    lab = np.array(labels)
    iu = np.triu_indices(len(lab), 1)
    same = lab[iu[0]] == lab[iu[1]]
    g, i = sim[iu][same], sim[iu][~same]
    print(f"genuine  cosine: mean {g.mean():.3f}  min {g.min():.3f}  (n={g.size})")
    print(f"impostor cosine: mean {i.mean():.3f}  max {i.max():.3f}  (n={i.size})")


if __name__ == "__main__":
    main()
