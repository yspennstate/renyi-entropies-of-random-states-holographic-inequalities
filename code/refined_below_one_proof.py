"""Two checks behind the proof for 0 < p < 1.

r_n(p): coefficients of R = -(1/p) d/dz ln 2F1(1-p, -p; 2; z), from
(n+2) r_n = (n+1-2p) r_{n-1} + p (s_{n-1} - s_{n-2}),  s = coefficients of R^2,  r_0 = (1-p)/2.
theta_p(w): minus the argument of 2F1 on the cut, divided by p, at z = 1/(1-w)."""
from fractions import Fraction as Fr
from math import gamma, atan2, sin, cos, pi

import numpy as np


def coeffs(p, N):
    r = [(1 - p) / 2]
    s = []
    for n in range(1, N):
        s.append(sum(r[i] * r[n - 1 - i] for i in range(n)))
        r.append(((n + 1 - 2 * p) * r[n - 1] + p * (s[n - 1] - (s[n - 2] if n > 1 else 0))) / (n + 2))
    return r


grid = [Fr(i, 40) for i in range(41)]
table = [coeffs(p, 40) for p in grid]
bad = sum(1 for n in range(40) for i in range(40) if table[i + 1][n] > table[i][n])
neg = sum(1 for row in table for v in row if v < 0)
print('exact rationals, 40 coefficients, p = 0..1 in steps of 1/40: increases', bad, 'negative', neg)


def hyp(a, b, c, z):
    term, total, k = 1.0, 1.0, 0
    while abs(term) > 1e-16 * abs(total):
        term *= (a + k) * (b + k) / ((c + k) * (k + 1)) * z
        k += 1
        total += term
        assert k < 10 ** 7
    return total


def rho(p, w):
    top = w ** (2 * p + 1) * gamma(p + 1) ** 2 / gamma(2 * p + 2) * hyp(p, p + 1, 2 * p + 2, w)
    bottom = (1 - w) * gamma(1 - p) * gamma(1 + p) * hyp(-p, 1 - p, 2, 1 - w)
    return top / bottom


ps = np.linspace(0.005, 0.995, 199)
worst_theta, worst_rho, biggest = -np.inf, -np.inf, 0.0
for w in [0.001, 0.01, 0.05] + list(np.linspace(0.1, 0.9, 17)) + [0.95, 0.99, 0.999]:
    rr = np.array([rho(p, w) for p in ps])
    th = np.array([atan2(x * sin(pi * p), 1 + x * cos(pi * p)) / p for p, x in zip(ps, rr)])
    worst_theta = max(worst_theta, np.diff(th).max())
    worst_rho = max(worst_rho, np.diff(rr).max())
    biggest = max(biggest, rr.max())
print('cut: largest step of theta in p %.3e; largest step of rho %.3e; largest rho %.1f'
      % (worst_theta, worst_rho, biggest))
