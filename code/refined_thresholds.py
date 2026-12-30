"""First order at which the refined large dimension curve fails the size only test for n equal qudits."""
from math import lgamma, log

import numpy as np

from refined_above_one import phi_and_derivs


def value(p, y):
    if y > 0.004:
        return phi_and_derivs(p, [y])[0, 0]
    lz = lambda q: lgamma(2 * q + 1) - lgamma(q + 1) - lgamma(q + 2)
    h = 1e-5
    return lz(p) - p * (lz(p + h) - lz(p - h)) / (2 * h)


def test(p, d, n):
    a, k = log(d), n // 2
    top = n * a / 2
    x = np.array([min(v, n - v) * a for v in range(k + 2)])
    s = x + np.array([value(p, top - xx) for xx in x]) - value(p, top)
    u = s[1:] / np.arange(1, k + 2)
    return min([u[0] - u[1]] + [2 * u[j - 1] - u[j - 2] - u[j] for j in range(2, k + 1)])


if __name__ == '__main__':
    for d, n in ((2, 4), (2, 5), (2, 6), (3, 4)):
        lo, hi = 1.0, 4.0
        for _ in range(40):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if test(m, d, n) >= 0 else (lo, m)
        print('d=%d, %d parties: the test fails from p=%.4f' % (d, n, lo))
