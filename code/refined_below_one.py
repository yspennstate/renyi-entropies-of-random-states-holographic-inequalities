"""Refined entropies for 0 < p <= 1 at large dimension.

With M_p(y) = 2F1(1-p, -p; 2; e^{-2y}) and psi(p, y) = d^3/dy^3 ln M_p, the refined curve has a concave slope
exactly when psi/p is nonincreasing in p. Concavity of psi in p (with psi(0, y) = psi(1, y) = 0) would imply it.
This checks both on a grid."""
import numpy as np


def psi(p, y):
    c = np.exp(-2 * y)
    term, k = 1.0, 0
    m = np.array([1.0, 0.0, 0.0, 0.0])
    while True:
        term *= (1 - p + k) * (-p + k) / ((2 + k) * (k + 1)) * c
        k += 1
        d = term * np.array([1.0, -2 * k, 4 * k * k, -8 * k ** 3])
        m += d
        if np.abs(d).max() < 1e-15 * max(1.0, np.abs(m).max()) or term == 0:
            break
        assert k < 4_000_000
    a, b, e = m[1] / m[0], m[2] / m[0], m[3] / m[0]
    return e - 3 * a * b + 2 * a ** 3


ps = np.linspace(0.02, 1.0, 50)
ys = [0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0]
worst_ratio, worst_conc = -np.inf, -np.inf
for y in ys:
    v = np.array([psi(p, y) for p in ps])
    r = v / ps
    d1 = np.diff(r)
    full = np.concatenate([[0.0], v])
    d2 = np.diff(full[1:], 2)
    i = int(np.argmax(d2))
    print('y=%-5g max psi %.3e  max step of psi/p %.3e  max second difference of psi %.3e at p=%.2f'
          % (y, v.max(), d1.max(), d2.max(), ps[i + 1]))
    worst_ratio = max(worst_ratio, d1.max() / np.abs(r).max())
    worst_conc = max(worst_conc, d2.max() / np.abs(v).max())
print('largest relative increase of psi/p: %.2e; largest relative second difference of psi: %.2e'
      % (worst_ratio, worst_conc))
