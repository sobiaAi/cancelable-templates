"""Online tier: Shamir 2-of-3 shares of BioHash codes, scoring on shares, and refresh.

Each BioHash bit b becomes c = +1 or -1 (as a number mod P). For every bit of every
person a random slope a is drawn and server x (x = 1, 2, 3) stores f(x) = c + a*x mod P.

  * One share alone is a uniformly random number: it says nothing about c.
  * Matching is linear. For a probe q (+1/-1 per bit), server x returns
        s_x = sum_j q_j * f_j(x) = (q . c) + (q . a) * x        (mod P)
    and any two servers' answers give q . c exactly (Lagrange at 0).
    The Hamming distance is then (k - q.c) / (2k): identical to plain BioHash.
  * Refresh adds r*x with a fresh random r: every stored number changes, the code
    inside does not, and old and new shares no longer combine.

All randomness comes from `secrets` (via os.urandom), never numpy's generators.
"""
import secrets

import numpy as np

P = 2**31 - 1  # prime. Scores stay exact in float64: 1024 * P < 2**53.
SERVERS = (1, 2, 3)


def random_mod_p(shape) -> np.ndarray:
    """Uniform integers in [0, P) from the OS's secure generator (bias below 2**-33)."""
    n = int(np.prod(shape))
    raw = np.frombuffer(secrets.token_bytes(8 * n), dtype=np.uint64)
    return (raw % np.uint64(P)).astype(np.int64).reshape(shape)


def split(bits: np.ndarray) -> dict:
    """BioHash bits (N, k) of 0/1 -> {server x: shares (N, k) int64}."""
    c = np.where(np.asarray(bits) > 0, 1, P - 1).astype(np.int64)  # +1 or -1 mod P
    a = random_mod_p(c.shape)
    return {x: (c + a * x) % P for x in SERVERS}


def refresh(shares: dict) -> dict:
    """New shares of the same codes: add r*x with a fresh random r for every number."""
    some = next(iter(shares.values()))
    r = random_mod_p(some.shape)
    return {x: (s + r * x) % P for x, s in shares.items()}


def combine(shares_x: np.ndarray, x: int, shares_y: np.ndarray, y: int) -> np.ndarray:
    """Rebuild c from two servers' shares (used only in tests: real servers never do this)."""
    inv = pow(y - x, -1, P)
    v = ((y * shares_x - x * shares_y) % P) * inv % P
    return (v == 1).astype(np.uint8)  # +1 -> bit 1, P-1 (= -1) -> bit 0


def server_score(probe_bits: np.ndarray, server_shares: np.ndarray) -> np.ndarray:
    """What one server computes: probe (M, k) 0/1 against its shares (N, k) -> (M, N) mod P.
    float64 is exact here because every partial sum stays below 2**53."""
    q = np.asarray(probe_bits, dtype=np.float64) * 2 - 1
    g = server_shares if server_shares.dtype == np.float64 else server_shares.astype(np.float64)
    s = q @ g.T
    return np.mod(s, P).astype(np.int64)


def combine_scores(s_x: np.ndarray, x: int, s_y: np.ndarray, y: int, k: int) -> np.ndarray:
    """Two servers' scores -> fractional Hamming distance (what the key box computes).

    A genuine inner product of two k-bit +-1 codes always lies in [-k, k]. Anything
    outside means the two answers don't belong together (shares from different refresh
    periods, a corrupted or lying server). Those get distance 1.0, so they never match.
    A random wrong answer lands inside the range by chance with probability (2k+1)/P,
    about 1 in a million at k = 1024."""
    inv = pow(y - x, -1, P)
    ip = ((y * s_x - x * s_y) % P) * inv % P
    ip = np.where(ip > P // 2, ip - P, ip)  # back to a signed inner product
    valid = np.abs(ip) <= k
    return np.where(valid, (k - ip) / (2.0 * k), 1.0)


def invalid_share(s_x: np.ndarray, x: int, s_y: np.ndarray, y: int, k: int) -> np.ndarray:
    """True where two servers' scores can't come from one code (see combine_scores)."""
    inv = pow(y - x, -1, P)
    ip = ((y * s_x - x * s_y) % P) * inv % P
    ip = np.where(ip > P // 2, ip - P, ip)
    return np.abs(ip) > k
