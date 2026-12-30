"""Which Renyi orders of the average moment are holographic for all dimensions?

S_n = -ln E Tr rho^n / (n - 1). In y = ln(D)/2 - x (x the log dimension of the smaller side) the test of the
paper asks: F'(x) >= 0, nonincreasing and concave for y >= 0.

Large dimensions (Marchenko-Pastur): E Tr rho^n is proportional to sum_k N(n,k) t^k with t = e^{2y} and
Narayana numbers N(n,k), so (n-1) F' = 2 E[k] - n - 1 and (n-1) F''' = 8 kappa_3(k) under the tilted law.
So the test is: the third cumulant of the tilted Narayana law is <= 0 for t >= 1."""
from math import comb

import numpy as np


def narayana(n):
    return np.array([float(comb(n, k) * comb(n, k - 1)) / n for k in range(1, n + 1)])


def third_cumulant(n, y):
    logw = np.log(narayana(n)) + 2 * y * np.arange(1, n + 1)
    p = np.exp(logw - logw.max())
    p /= p.sum()
    k = np.arange(1, n + 1)
    mean = (p * k).sum()
    return float((p * (k - mean) ** 3).sum()), float((p * (k - mean) ** 2).sum())


if __name__ == '__main__':
    ys = np.concatenate([np.linspace(1e-4, 1, 3000), np.linspace(1, 8, 1000)])
    worst = []
    for n in range(2, 401):
        top = max(third_cumulant(n, y)[0] / third_cumulant(n, y)[1] for y in (ys if n <= 60 else ys[::20]))
        worst.append((top, n))
    print('planar, orders 2..400: largest kappa_3 / variance for y > 0: %.3e at n=%d' % max(worst))
    # exact finite-dimension third order: E Tr rho^3 = (a^2 + b^2 + 3ab + 1) / ((ab+1)(ab+2))
    bad = 0.0
    for D in (4, 6, 9, 16, 100, 10000):
        x = np.linspace(0, np.log(D) / 2, 4000)
        a = np.exp(x)
        F = -0.5 * np.log((a * a + (D / a) ** 2 + 3 * D + 1) / ((D + 1) * (D + 2)))
        d3 = np.diff(F, 3) / (x[1] - x[0]) ** 3
        bad = max(bad, float(d3.max()))
        assert abs(F[0]) < 1e-12
    print('third order, finite dimension: largest third derivative found %.3e' % bad)
