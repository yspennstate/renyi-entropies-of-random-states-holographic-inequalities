"""Check every step of the proof that g = P'/((n-1) P) is concave for y >= 0, where
P(y) = sum_k N(n,k) exp((2k - n - 1) y) and N(n,k) are Narayana numbers."""
from fractions import Fraction
from math import comb

import numpy as np

# (1) the differential equation, exactly: c_k [(m-n)^2 - 1] = c_{k+1} [(m+n+2)^2 - 1], m = 2k - n - 1
for n in range(2, 80):
    N = [0] + [Fraction(comb(n, k) * comb(n, k - 1), n) for k in range(1, n + 1)] + [0]
    for k in range(0, n + 1):
        m = 2 * k - n - 1
        assert N[k] * ((m - n) ** 2 - 1) == N[k + 1] * ((m + n + 2) ** 2 - 1), (n, k)
print('recurrence behind the differential equation: exact for n = 2..79')

# (2) the algebra on the curve q(w) = 0 and the signs
C = 1 + np.logspace(-6, 4, 20000)
wm = ((3 * C ** 2 + 1) - np.sqrt((9 * C ** 2 - 1) * (C ** 2 - 1))) / (4 * C)
wm = 4 * C / ((3 * C ** 2 + 1) + np.sqrt((9 * C ** 2 - 1) * (C ** 2 - 1)))   # same root, stable form
S = C ** 2 - 1
w0 = 2 * C * (C ** 2 + 1) / (3 * C ** 4 + 1)
assert np.all(wm > 0) and np.all(wm < 1) and np.all(wm <= w0) and np.all(wm < 2 * C / (C ** 2 + 1))
for n in (2, 3, 4, 7, 20, 100, 1000):
    psi = lambda w: (n * n * w * (2 * C - w) * (C - w) - (n * n - 1) * (C - w) - n * w * S)
    al = (n - 1) / n
    assert np.all(psi(0 * C) < 0)
    assert np.all(psi(wm) > 0), n
    assert np.allclose(psi(al + 0 * C), (n - 1) * (C - 1) ** 2 * (2 * n - 1), rtol=1e-6, atol=1e-6), n
print('signs of the cubic at 0, at the root of q and at (n-1)/n: as stated')


# (3) the conclusion itself
def g_and_h(n, y):
    k = np.arange(1, n + 1)
    logc = np.array([np.log(float(comb(n, j))) + np.log(float(comb(n, j - 1))) for j in k])
    m = 2 * k - n - 1
    lw = logc + m * y
    p = np.exp(lw - lw.max())
    p /= p.sum()
    mu = (p * m).sum()
    var = (p * (m - mu) ** 2).sum()
    third = (p * (m - mu) ** 3).sum()
    return mu / (n - 1), var / (n - 1), third / (n - 1)


for n in (2, 3, 4, 7, 20, 100, 400):
    worst, ode = -np.inf, 0.0
    for y in np.linspace(0.05, 6, 400):
        g, gp, h = g_and_h(n, y)
        cth = 1 / np.tanh(y)
        ode = max(ode, abs(gp - (2 * n * g * cth - (n - 1) * g * g - (n + 1))) / (1 + n))
        w = (n - 1) * g / n
        S1 = cth ** 2 - 1
        # h equals 2n [g'(C - w) - g (C^2 - 1)]
        ode = max(ode, abs(h - 2 * n * (gp * (cth - w) - g * S1)) / (1 + n * n))
        worst = max(worst, h / gp)
    print('n=%3d  largest g\'\'/g\' = %.2e   identities hold to %.1e' % (n, worst, ode))
