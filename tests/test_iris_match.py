"""Checks for src/iris_match.py. Run from the project folder:
    .venv-iris/Scripts/python -I tests/test_iris_match.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from iris_match import eer_and_det, hamming_all_vs_all  # noqa: E402

rng = np.random.default_rng(0)  # seeded: tests only
SHAPE = (2, 16, 256, 2)


def rand_codes(n):
    return rng.random((n,) + SHAPE) < 0.5


def test_identical_is_zero_and_complement_is_one():
    a = rand_codes(1)[0]
    codes = np.stack([a, a, ~a])
    masks = np.ones_like(codes)
    d = hamming_all_vs_all(codes, masks, shift=0)
    assert abs(d[0, 1]) < 1e-6
    assert abs(d[0, 2] - 1.0) < 1e-6


def test_rotation_is_undone_by_shift():
    a = rand_codes(1)[0]
    b = np.roll(a, 7, axis=2)  # 7 columns along the angular axis
    codes = np.stack([a, b])
    masks = np.ones_like(codes)
    assert hamming_all_vs_all(codes, masks, shift=6)[0, 1] > 0.4   # too small a window
    assert hamming_all_vs_all(codes, masks, shift=8)[0, 1] < 1e-6  # found


def test_masked_bits_are_ignored():
    a = rand_codes(1)[0]
    b = a.copy()
    b[:, :8] = ~b[:, :8]          # corrupt the top 8 rows
    m = np.ones_like(a)
    m[:, :8] = False               # ...and mask them out in one template
    d = hamming_all_vs_all(np.stack([a, b]), np.stack([np.ones_like(a), m]), shift=0)
    assert abs(d[0, 1]) < 1e-6


def test_random_codes_sit_near_half():
    codes = rand_codes(20)
    d = hamming_all_vs_all(codes, np.ones_like(codes), shift=3)
    off = d[~np.eye(20, dtype=bool)]
    assert 0.45 < off.mean() < 0.51


def test_eer_simple_case():
    gen = np.array([0.1, 0.2, 0.3, 0.4])
    imp = np.array([0.35, 0.5, 0.6, 0.7])
    eer, thr, *_ = eer_and_det(gen, imp)
    assert abs(eer - 0.25) < 1e-9


def test_matches_open_iris():
    try:
        import iris
    except ImportError:
        print("  (open-iris not installed, skipped)")
        return
    codes = rand_codes(3)
    masks = rng.random((3,) + SHAPE) < 0.8
    mine = hamming_all_vs_all(codes, masks, shift=15)
    mt = iris.HammingDistanceMatcher(rotation_shift=15, normalise=False, separate_half_matching=False)

    def t(i):
        return iris.IrisTemplate(iris_codes=list(codes[i]), mask_codes=list(masks[i]), iris_code_version="v0.1")

    for i, j in [(0, 1), (0, 2), (1, 2)]:
        assert abs(mine[i, j] - mt.run(t(i), t(j))) < 1e-5


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for fn in tests:
        fn()
        print("ok ", fn.__name__)
    print(f"{len(tests)} passed")
