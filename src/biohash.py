"""BioHash-style sign random projection (the vault tier).

A secret key is expanded with SHAKE-256 into a fixed +-1 projection matrix.
A feature vector x (length D) becomes k bits:  bit_i = 1 if (x . r_i) > 0 else 0.
The same key always gives the same matrix, on any machine and numpy version,
because the matrix comes from a standard hash function, not numpy's random generator.

For two vectors at angle theta, the expected fraction of differing bits is theta/pi,
so BioHash keeps "how similar" while hiding the original features.
"""
import hashlib
import secrets

import numpy as np

KEY_BYTES = 32  # 256-bit keys


def new_key() -> bytes:
    """A fresh random key. Uses `secrets`, never numpy's predictable generators."""
    return secrets.token_bytes(KEY_BYTES)


def projection_matrix(key: bytes, dim: int, bits: int, label: bytes = b"iris-biohash-v1") -> np.ndarray:
    """Expand `key` into a (dim, bits) matrix of +-1 (float32), deterministically.

    `label` separates uses of one key (for example iris vs fingerprint), so the
    same key never gives the same matrix for two different purposes.
    """
    if len(key) < 16:
        raise ValueError("key too short")
    n = dim * bits
    shake = hashlib.shake_256()
    shake.update(label + b"|" + dim.to_bytes(4, "big") + bits.to_bytes(4, "big") + b"|" + key)
    raw = np.frombuffer(shake.digest((n + 7) // 8), dtype=np.uint8)
    signs = np.unpackbits(raw)[:n].astype(np.float32) * 2.0 - 1.0
    return signs.reshape(dim, bits)


def biohash(x: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Real vectors (N, D) -> bits (N, k) as uint8. A dot product of exactly 0 gives bit 0."""
    return (np.asarray(x, dtype=np.float32) @ matrix > 0).astype(np.uint8)


def iris_to_signed(codes: np.ndarray, masks: np.ndarray, shift: int = 0) -> np.ndarray:
    """open-iris codes/masks (N, F, H, W, 2) -> (N, D) float32: bit 1 -> +1, bit 0 -> -1,
    masked (eyelid, lash, reflection) -> 0, so hidden bits add nothing.
    `shift` rolls code and mask together along the angular axis (head tilt)."""
    x = (codes.astype(np.float32) * 2.0 - 1.0) * masks.astype(np.float32)
    if shift:
        x = np.roll(x, shift, axis=3)
    return x.reshape(x.shape[0], -1)


def hamming_matrix(a_bits: np.ndarray, b_bits: np.ndarray) -> np.ndarray:
    """Fractional Hamming distance between every row of a and every row of b."""
    a = a_bits.astype(np.float32) * 2 - 1
    b = b_bits.astype(np.float32) * 2 - 1
    k = a.shape[1]
    return (k - a @ b.T) / (2.0 * k)


def search_scores(probe_codes, probe_masks, gallery_bits, matrix, shift=15):
    """Score probes against an enrolled BioHash gallery, as deployed:
    each probe is BioHashed at every tilt -shift..+shift, the gallery is not shifted,
    and the best (lowest) distance is kept. Returns (n_probe, n_gallery)."""
    best = None
    for s in range(-shift, shift + 1):
        p = biohash(iris_to_signed(probe_codes, probe_masks, s), matrix)
        d = hamming_matrix(p, gallery_bits)
        best = d if best is None else np.minimum(best, d)
    return best
