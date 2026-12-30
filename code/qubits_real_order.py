"""Four qubits at real order p. E Tr W^p for an a x b complex Gaussian matrix, continued in p:
(1/p) sum_{j=1}^{a} (-1)^(j-1) G(a-j+1+p) G(b-j+1+p) / (G(a-j+1) G(b-j+1) (j-1)! G(p-j+1)),  E Tr rho^p = that * G(ab) / G(ab+p).
Checked against sampled states, then monogamy and subadditivity are scanned over p."""
from math import lgamma, factorial

import numpy as np


def rgamma(x):
    """1 / Gamma(x), zero at the poles."""
    if x <= 0 and abs(x - round(x)) < 1e-12:
        return 0.0
    if x > 0:
        return np.exp(-lgamma(x))
    return np.sin(np.pi * x) * np.exp(lgamma(1 - x)) / np.pi


def moment(p, a, b):
    s = 0.0
    for j in range(1, a + 1):
        g = lgamma(a - j + 1 + p) + lgamma(b - j + 1 + p) - lgamma(a - j + 1) - lgamma(b - j + 1) + lgamma(a * b) - lgamma(a * b + p)
        s += (-1) ** (j - 1) * np.exp(g) * rgamma(p - j + 1) / factorial(j - 1)
    return s / p


def mono(p):
    """sign-corrected 3 s2 - 4 s1 and 2 s1 - s2 with s = -ln moment / (p - 1)."""
    t1, t2 = moment(p, 2, 8), moment(p, 4, 4)
    s1, s2 = -np.log(t1) / (p - 1), -np.log(t2) / (p - 1)
    return 3 * s2 - 4 * s1, 2 * s1 - s2


rng = np.random.default_rng(7)
for p in (0.5, 2.5, 7.3):
    for a, b in ((2, 8), (4, 4)):
        g = rng.standard_normal((100000, a, b)) + 1j * rng.standard_normal((100000, a, b))
        w = np.linalg.eigvalsh(g @ g.conj().transpose(0, 2, 1))
        rho = w / w.sum(1, keepdims=True)
        v = (rho ** p).sum(1)
        print('p=%-4g %dx%d formula %.6f  sampled %.6f +- %.6f' % (p, a, b, moment(p, a, b), v.mean(), v.std() / np.sqrt(len(v))))

ps = np.concatenate([np.linspace(0.02, 0.98, 49), np.linspace(1.02, 44, 2150), np.linspace(44.002, 46, 1000)])
v = np.array([mono(p) for p in ps])
neg = ps[v[:, 0] < 0]
print('monogamy negative first at p=%.3f; subadditivity smallest value %.3e' % (neg[0], v[:, 1].min()))
lo, hi = 44.0, 45.0
for _ in range(50):
    m = (lo + hi) / 2
    lo, hi = (m, hi) if mono(m)[0] >= 0 else (lo, m)
print('boundary p* = %.6f; monogamy at p = 0.02, 1.02, 10, 44: %s' % (lo, ['%.4f' % mono(p)[0] for p in (0.02, 1.02, 10, 44)]))
