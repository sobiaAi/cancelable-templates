"""Checks for src/biohash.py. Run from the project folder:
    .venv-iris/Scripts/python -I tests/test_biohash.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import biohash as bh  # noqa: E402

rng = np.random.default_rng(0)  # seeded: tests only, never for keys
KEY = bytes(range(32))


def test_matrix_is_deterministic_and_balanced():
    m1 = bh.projection_matrix(KEY, 1000, 64)
    m2 = bh.projection_matrix(KEY, 1000, 64)
    assert np.array_equal(m1, m2)
    assert set(np.unique(m1)) == {-1.0, 1.0}
    assert abs(m1.mean()) < 0.02


def test_different_key_or_label_gives_different_matrix():
    m = bh.projection_matrix(KEY, 500, 32)
    other_key = bh.projection_matrix(bytes(32), 500, 32)
    other_label = bh.projection_matrix(KEY, 500, 32, label=b"fingerprint-biohash-v1")
    assert (m != other_key).mean() > 0.4
    assert (m != other_label).mean() > 0.4


def test_new_key_is_random():
    assert len(bh.new_key()) == 32 and bh.new_key() != bh.new_key()


def test_angle_law():
    """Expected bit difference = angle / pi, within sampling error sqrt(0.25/k)."""
    d, k = 4000, 2048
    m = bh.projection_matrix(KEY, d, k)
    x = rng.standard_normal(d)
    for target in (0.1, 0.25, 0.4):
        theta = target * np.pi
        y = rng.standard_normal(d)
        y -= y @ x / (x @ x) * x
        y = np.cos(theta) * x / np.linalg.norm(x) + np.sin(theta) * y / np.linalg.norm(y)
        hd = bh.hamming_matrix(bh.biohash(x[None], m), bh.biohash(y[None], m))[0, 0]
        assert abs(hd - target) < 4 * np.sqrt(0.25 / k), (target, hd)


def test_masked_bits_change_nothing():
    codes = rng.random((1, 2, 16, 256, 2)) < 0.5
    masks = np.ones_like(codes)
    masks[..., :4, :, :] = False
    flipped = codes.copy()
    flipped[..., :4, :, :] = ~flipped[..., :4, :, :]
    m = bh.projection_matrix(KEY, codes[0].size, 256)
    a = bh.biohash(bh.iris_to_signed(codes, masks), m)
    b = bh.biohash(bh.iris_to_signed(flipped, masks), m)
    assert np.array_equal(a, b)


def test_search_undoes_tilt():
    codes = rng.random((1, 2, 16, 256, 2)) < 0.5
    masks = np.ones_like(codes)
    tilted = np.roll(codes, -5, axis=3)
    m = bh.projection_matrix(KEY, codes[0].size, 512)
    gallery = bh.biohash(bh.iris_to_signed(codes, masks), m)
    assert bh.search_scores(tilted, masks, gallery, m, shift=0)[0, 0] > 0.3
    assert bh.search_scores(tilted, masks, gallery, m, shift=6)[0, 0] == 0.0


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for fn in tests:
        fn()
        print("ok ", fn.__name__)
    print(f"{len(tests)} passed")
