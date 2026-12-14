"""Checks for src/shares.py. Run from the project folder:
    .venv-iris/Scripts/python -I tests/test_shares.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import shares as sh  # noqa: E402
from biohash import hamming_matrix  # noqa: E402

rng = np.random.default_rng(0)  # seeded: test data only, never for shares
K = 1024


def bits(n):
    return (rng.random((n, K)) < 0.5).astype(np.uint8)


def test_any_two_servers_rebuild_the_code():
    b = bits(5)
    s = sh.split(b)
    for x, y in ((1, 2), (1, 3), (2, 3)):
        assert np.array_equal(sh.combine(s[x], x, s[y], y), b)


def test_one_share_looks_random():
    b = np.zeros((200, K), dtype=np.uint8)  # all-zero code: worst case for leaks
    s1 = sh.split(b)[1]
    assert abs(s1.mean() / sh.P - 0.5) < 0.01          # uniform over [0, P)
    assert abs((s1 % 2).mean() - 0.5) < 0.01           # parity carries nothing


def test_scores_from_shares_equal_plain_biohash():
    gallery, probe = bits(30), bits(7)
    s = sh.split(gallery)
    plain = hamming_matrix(probe, gallery)
    for x, y in ((1, 2), (1, 3), (2, 3)):
        hd = sh.combine_scores(sh.server_score(probe, s[x]), x, sh.server_score(probe, s[y]), y, K)
        assert np.allclose(hd, plain)


def test_refresh_keeps_code_and_breaks_mixing():
    gallery, probe = bits(30), bits(7)
    old = sh.split(gallery)
    new = sh.refresh(old)
    plain = hamming_matrix(probe, gallery)
    assert all((old[x] != new[x]).mean() > 0.99 for x in sh.SERVERS)  # every number changed
    hd_new = sh.combine_scores(sh.server_score(probe, new[1]), 1, sh.server_score(probe, new[2]), 2, K)
    assert np.allclose(hd_new, plain)
    s_old1, s_new2 = sh.server_score(probe, old[1]), sh.server_score(probe, new[2])
    hd_mix = sh.combine_scores(s_old1, 1, s_new2, 2, K)
    assert np.all(hd_mix == 1.0)                       # mixed periods never match
    assert np.all(sh.invalid_share(s_old1, 1, s_new2, 2, K))
    assert np.array_equal(sh.combine(new[1], 1, new[3], 3), gallery)


def test_float64_is_exact_at_worst_case():
    """Largest possible sum: every share P-1 and every probe bit +1."""
    shares_ = np.full((1, K), sh.P - 1, dtype=np.int64)
    probe = np.ones((1, K), dtype=np.uint8)
    assert sh.server_score(probe, shares_)[0, 0] == (K * (sh.P - 1)) % sh.P


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for fn in tests:
        fn()
        print("ok ", fn.__name__)
    print(f"{len(tests)} passed")
