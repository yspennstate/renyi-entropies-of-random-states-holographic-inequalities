"""(1) Exact finite dimension, orders 4..30: moments from the Haagerup-Thorbjornsen recursion
(p+2) C(p+1) = (2p+1)(a+b) C(p) + (p-1)(p^2 - (a-b)^2) C(p-1), as exact polynomials in a, b.
With ab = D, a = sqrt(D) e^-y, the test is g >= 0, g' >= 0, g'' <= 0 for y >= 0, g = d/dy ln C / (p-1).
(2) Large dimensions, non-integer order n > 0: the moment as 2F1(1-n, -n; 2; e^-2y)."""
from fractions import Fraction

import numpy as np


def mul(p, q):
    out = {}
    for (i, j), u in p.items():
        for (k, l), v in q.items():
            out[i + k, j + l] = out.get((i + k, j + l), 0) + u * v
    return out


def add(*ps):
    out = {}
    for p in ps:
        for key, v in p.items():
            out[key] = out.get(key, 0) + v
    return out


def moments(top):
    s = {(1, 0): 1, (0, 1): 1}
    d2 = {(2, 0): 1, (1, 1): -2, (0, 2): 1}
    C = {1: {(1, 1): 1}, 2: {(2, 1): 1, (1, 2): 1}}
    for p in range(2, top):
        first = mul({(0, 0): 2 * p + 1}, mul(s, C[p]))
        second = mul({(0, 0): p - 1}, mul(add({(0, 0): p * p}, {k: -v for k, v in d2.items()}), C[p - 1]))
        total = add(first, second)
        C[p + 1] = {}
        for key, v in total.items():
            q = Fraction(v, p + 2)
            assert q.denominator == 1
            if q:
                C[p + 1][key] = int(q)
    return C


def finite(top=30, dims=(2, 4, 6, 9, 16, 36, 100, 1000, 10 ** 6)):
    C = moments(top)
    assert C[3] == {(3, 1): 1, (1, 3): 1, (2, 2): 3, (1, 1): 1}
    ys = np.concatenate([np.linspace(1e-3, 1, 400), np.linspace(1, 12, 300)])
    worst = -np.inf
    low = np.inf
    for p in range(2, top + 1):
        for D in dims:
            terms = {}
            for (i, j), v in C[p].items():
                assert v > 0
                terms.setdefault(j - i, []).append(np.log(float(v)) + (i + j) / 2 * np.log(D))
            m = np.array(sorted(terms), float)
            lw = np.array([np.logaddexp.reduce(np.array(terms[k])) for k in sorted(terms)])
            w = lw + np.outer(ys, m)
            pr = np.exp(w - w.max(axis=1, keepdims=True))
            pr /= pr.sum(axis=1, keepdims=True)
            mu = pr @ m
            var = (pr * (m - mu[:, None]) ** 2).sum(axis=1)
            third = (pr * (m - mu[:, None]) ** 3).sum(axis=1)
            assert mu.min() > 0 and var.min() > 0
            worst = max(worst, float((third / var).max()))
            low = min(low, float(mu.min()))
    print('finite dimension, orders 2..%d, D up to 1e6: largest g\'\'/g\' = %.3e (negative means concave)' % (top, worst))


def real_order(n, ys, terms=200000):
    """g, g', and the cubic psi for the large-dimension moment of real order n."""
    out = []
    for y in ys:
        t = np.exp(-2 * y)
        k = np.arange(int(min(terms, 60 / (2 * y) + 10 * n + 50)))
        ratio = (1 - n + k[:-1]) * (-n + k[:-1]) / ((2 + k[:-1]) * (k[:-1] + 1)) * t
        c = np.concatenate([[1.0], np.cumprod(ratio)])
        F = c.sum()
        m1, m2 = (c * k).sum() / F, (c * k * k).sum() / F
        # P = e^{(n-1) y} F(t), t = e^{-2y}
        g = 1 - 2 * m1 / (n - 1)
        gp = 4 * (m2 - m1 * m1) / (n - 1)
        out.append((y, g, gp))
    return out


if __name__ == '__main__':
    finite()
    for n in (0.25, 0.5, 0.9, 1.1, 1.5, 2.5, 3.7, 11.3):
        rows = real_order(n, np.linspace(0.05, 6, 120))
        res, hi, low = 0.0, -np.inf, np.inf
        for y, g, gp in rows:
            C = 1 / np.tanh(y)
            res = max(res, abs(gp - (2 * n * g * C - (n - 1) * g * g - (n + 1))) / (1 + n))
            gpp = 2 * n * (gp * (C - (n - 1) * g / n) - g * (C * C - 1))
            hi = max(hi, gpp / gp)
            low = min(low, gp)
        print('order %5.2f: equation holds to %.1e, smallest g\' %.2e, largest g\'\'/g\' %.2e' % (n, res, low, hi))
