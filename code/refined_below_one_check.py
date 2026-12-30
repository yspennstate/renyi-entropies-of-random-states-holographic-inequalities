"""Independent numerical checks of each step for the refined entropies with 0 < p < 1.

1. M_p(z) from the Euler integral equals the hypergeometric series.
2. The coefficients of -ln M_p / p equal (1/pi) int_0^1 theta_p(1/t) t^(k-1) dt.
3. tau = (1-w) M_p(1-w) / (w^(2p+1) I_p) gives cot(p theta_p) = cot(pi p) + pi p tau / sin^2(pi p), and tau increases.
4. The refined curve x - phi: all coefficients of -phi_p(c) are non-negative and sum of 2k beta_k tends to 1."""
import numpy as np
from math import gamma, pi, sin, atan2, tan

P = np.polynomial.legendre.leggauss(400)


def quad01(f):
    # tanh-sinh substitution on (0, 1), good for end point singularities
    h = 1 / 64
    k = np.arange(-260, 261) * h
    u = pi / 2 * np.sinh(k)
    t = 1 / (1 + np.exp(-2 * u))
    tc = 1 / (1 + np.exp(2 * u))
    wt = h * pi / 4 * np.cosh(k) / np.cosh(u) ** 2
    ok = (t > 0) & (tc > 0)
    return float(np.sum(f(t[ok], tc[ok]) * wt[ok]))


def series(p, c, N=200000):
    term, out = 1.0, 1.0
    for k in range(N):
        term *= (1 - p + k) * (-p + k) / ((2 + k) * (k + 1)) * c
        out += term
        if abs(term) < 1e-18:
            break
    return out


def integral(p, z):
    return quad01(lambda t, tc: t ** (-p) * tc ** p * (1 - z * t) ** p) / (gamma(1 - p) * gamma(1 + p))


def I_p(p, w):
    return quad01(lambda u, uc: (u * uc / (uc + (1 - w) * u)) ** p)


def parts(p, x):
    w = 1 - 1 / x
    c = 1 - w
    A = c ** (1 - p) * series(p, c) * pi * p / sin(pi * p)
    B = w ** (2 * p + 1) * c ** (-p) * I_p(p, w)
    return A, B, w


def theta(p, x):
    A, B, _ = parts(p, x)
    return atan2(B * sin(pi * p), A + B * np.cos(pi * p)) / p


def log_coeffs(a):
    """coefficients of ln(a0 + a1 z + ...) with a0 = 1."""
    out = np.zeros(len(a))
    for n in range(1, len(a)):
        out[n] = a[n] - sum(k * out[k] * a[n - k] for k in range(1, n)) / n
    return out


def coeffs(p, N):
    a = [1.0]
    for k in range(N):
        a.append(a[-1] * (1 - p + k) * (-p + k) / ((2 + k) * (k + 1)))
    return np.array(a)


err1 = max(abs(integral(p, z) - series(p, z)) for p in (0.2, 0.5, 0.8) for z in (0.1, 0.5, 0.9))
print('1. Euler integral minus series: %.1e' % err1)

err2 = 0.0
for p in (0.3, 0.5, 0.7):
    f = -log_coeffs(coeffs(p, 8)) / p
    g, weights = np.polynomial.legendre.leggauss(200)
    t = (g + 1) / 2
    th = np.array([theta(p, 1 / s) for s in t])
    for k in range(1, 7):
        m = np.sum(weights / 2 * th * t ** (k - 1)) / pi
        err2 = max(err2, abs(m - f[k]) / f[k])
print('2. moment representation, largest relative error for k <= 6: %.1e' % err2)

err3, step = 0.0, np.inf
for w in (0.02, 0.2, 0.5, 0.8, 0.98):
    taus = []
    for p in np.linspace(0.02, 0.98, 49):
        tau = (1 - w) * series(p, 1 - w) / (w ** (2 * p + 1) * I_p(p, w))
        a = pi * p
        lhs = 1 / tan(p * theta(p, 1 / (1 - w)))
        rhs = 1 / tan(a) + a * tau / sin(a) ** 2
        err3 = max(err3, abs(lhs - rhs) / (1 + abs(rhs)))
        taus.append(tau)
    step = min(step, np.diff(np.log(taus)).min())
print('3. cotangent formula error %.1e; smallest step of ln tau in p %.3e' % (err3, step))

h = 1e-5
worst, sums = np.inf, []
for p in (0.1, 0.3, 0.5, 0.7, 0.9, 0.99):
    N = 60
    L = log_coeffs(coeffs(p, N))
    dL = (log_coeffs(coeffs(p + h, N)) - log_coeffs(coeffs(p - h, N))) / (2 * h)
    beta = -(L - p * dL)
    worst = min(worst, beta[1:].min())
    # sum of 2 k beta_k c^k near c = 1, from the closed series
    vals = []
    for c in (0.99, 0.999, 0.9999):
        def phi(cc):
            return np.log(series(p, cc)) - p * (np.log(series(p + h, cc)) - np.log(series(p - h, cc))) / (2 * h)
        d = c * 1e-6
        vals.append(-2 * c * (phi(c + d) - phi(c - d)) / (2 * d))
    sums.append((p, ['%.3f' % v for v in vals]))
print('4. smallest beta_k for k < 60: %.3e' % worst)
for p, v in sums:
    print('   p=%.2f  Phi\'(y) at c = .99, .999, .9999:' % p, ' '.join(v))
