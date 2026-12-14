"""Sanity checks for the 'steal one server at a time' answer (16 Nov 2026). Synthetic data only."""
import numpy as np

rng = np.random.default_rng(1)
D, N = 512, 50

# 1. The p = 11 example: secret 5, shares 8, 0, 3; after refresh r = 4: 1, 8, 4.
p = 11
f = lambda c, a, x: (c + a * x) % p
assert [f(5, 3, x) for x in (1, 2, 3)] == [8, 0, 3]
assert [f(5, 7, x) for x in (1, 2, 3)] == [1, 8, 4]
# same period: server 1 = 8, server 2 = 0 -> slope 0 - 8, secret = 8 - slope
print("same night, servers 1+2 -> secret", (8 - (0 - 8)) % p)
# different periods: server 1 before refresh = 8, server 2 after = 8. Which secrets fit?
inv2 = pow(2, -1, p)
fits = [c for c in range(p) if f(c, (8 - c) % p, 1) == 8 and f(c, (8 - c) * inv2 % p, 2) == 8]
print("different nights, every secret that fits:", fits)

# 2. Illustration only: each server 1-in-10 chance of a break-in per year, independent, no hiding.
q = 0.1
print("one database: 1 in", round(1 / q), "per year")
print("3 servers, nobody notices, no refresh all year: 1 in", round(1 / (3 * q**2 * (1 - q) + q**3)))
print("3 servers, refreshed nightly: 1 in", round(1 / (365 * 3 * (q / 365) ** 2)))

# 3. Backend sees the search codes and the combined scores: solve for every enrolled code.
codes = rng.choice([-1, 1], size=(N, D))
P = rng.choice([-1, 1], size=(D, D)).astype(float)   # 512 fake searches
S = P @ codes.T                                       # scores sent from the key box to module D
est = np.sign(np.linalg.solve(P, S)).T
print("search codes visible, 512 fake searches: share of bits recovered", np.mean(est == codes))

# 4. Backend sees only the features it injects and the scores (search codes hidden).
R = np.linalg.qr(rng.standard_normal((D, D)))[0]      # the secret BioHash key
U = rng.standard_normal((N, D)); U /= np.linalg.norm(U, axis=1, keepdims=True)
C = np.sign(U @ R.T)
for Q in (1000, 3000, 10000):
    Uq = rng.standard_normal((Q, D)); Uq /= np.linalg.norm(Uq, axis=1, keepdims=True)
    s = np.sign(Uq @ R.T) @ C.T
    cos_est = np.cos(np.pi * (D - s) / (2 * D))       # BioHash keeps angles
    Uhat = np.linalg.lstsq(Uq, cos_est, rcond=None)[0].T
    Uhat /= np.linalg.norm(Uhat, axis=1, keepdims=True)
    print(f"{Q} fake searches, codes hidden: cosine to true features {np.sum(Uhat * U, 1).mean():.2f}, "
          f"code bits wrong {np.mean(np.sign(Uhat @ R.T) != C):.3f} (random guess 0.5)")
