"""Monogamy of mutual information for refined Renyi entropies of random states.

Four systems: A, B of dimension d, C of dimension sqrt(D)/d, the rest of dimension sqrt(D)/d. At large D
MMI = S_AB + S_AC + S_BC - S_A - S_B - S_C - S_ABC tends to 2 int_0^{ln d} gt_p(y) dy."""
import numpy as np
from scipy.optimize import brentq

from renyi_figs import series


def gt(p, y, h=1e-4):
    if y == 0:
        return 0.0
    return series(p, y)[0] + p * (p - 1) * (series(p + h, y)[0] - series(p - h, y)[0]) / (2 * h)


nodes, weights = np.polynomial.legendre.leggauss(24)


def integral(p, d):
    a = np.log(d)
    ys = a * (nodes + 1) / 2
    return a / 2 * sum(w * gt(p, y) for w, y in zip(weights, ys))


print('slope of gt at 0: series %.5f, formula %.5f (p=6)' % (gt(6, 1e-3) / 1e-3, (-36 + 24 - 1) / 121))
for d in (2, 3, 4):
    p = brentq(lambda q: integral(q, d), 3.8, 60)
    print('d=%d: MMI limit changes sign at p = %.5f' % (d, p))
for p in (1, 2, 3, 5, 8, 10, 20):
    print('p=%-3d limit of MMI for d=2: %+.5f' % (p, 2 * integral(p + (1e-3 if p == 1 else 0), 2)))


def refined(psi, dims, region, p):
    n = len(dims)
    rest = [i for i in range(n) if i not in region]
    m = np.transpose(psi.reshape(dims), list(region) + rest).reshape(int(np.prod([dims[i] for i in region])), -1)
    s = np.linalg.svd(m, compute_uv=False) ** 2
    s = s[s > 1e-300]
    q = (s / s.max()) ** p
    q /= q.sum()
    q = q[q > 0]
    return float(-np.sum(q * np.log(q)))


rng = np.random.default_rng(5)
for k in (8, 10, 12):
    dims = (2, 2, 2 ** (k // 2 - 1), 2 ** (k // 2 - 1))
    D = 2 ** k
    vals = {p: [] for p in (3, 10, 20)}
    for _ in range(60 if k < 12 else 25):
        psi = rng.standard_normal(D) + 1j * rng.standard_normal(D)
        psi /= np.linalg.norm(psi)
        for p in vals:
            S = lambda *r: refined(psi, dims, r, p)
            vals[p].append(S(0, 1) + S(0, 2) + S(1, 2) - S(0) - S(1) - S(2) - S(0, 1, 2))
    print('D=2^%-2d sampled MMI ' % k + '  '.join('p=%d %+.4f(%.4f)' % (p, np.mean(v), np.std(v) / np.sqrt(len(v))) for p, v in vals.items()))
