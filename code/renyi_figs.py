"""Figures of the paper on the Renyi entropies of random states. Run: python renyi_figs.py [name ...]"""
import os
import sys
from math import comb, log

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from renyi_qubits import moments, biglog

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'fig')
os.makedirs(OUT, exist_ok=True)
PREVIEW = os.environ.get('PREVIEW', OUT)
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False, 'lines.linewidth': 1.0})
BLUE, ORANGE, GREEN, RED, PURPLE, GREY = '#1f5fa8', '#d9822b', '#2e8b57', '#b33a3a', '#6f4a9e', '#999999'
COLS = [BLUE, ORANGE, GREEN, RED, PURPLE, GREY]
FIGS = {}


def figure(fn):
    FIGS[fn.__name__] = fn
    return fn


def new(w=5, h=2.8, n=1):
    return plt.subplots(1, n, figsize=(w, h))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name + '.pdf'), bbox_inches='tight')
    fig.savefig(os.path.join(PREVIEW, 'p4_' + name + '.png'), dpi=80, bbox_inches='tight')
    plt.close(fig)


# ---------------------------------------------------------------- large dimension, real order p
def series(p, y):
    """g, g' for the large-dimension moment of order p at y >= 0 (hypergeometric series)."""
    t = np.exp(-2 * y)
    k = np.arange(int(60 / (2 * max(y, 2e-3)) + 10 * p + 60))
    ratio = (1 - p + k[:-1]) * (-p + k[:-1]) / ((2 + k[:-1]) * (k[:-1] + 1)) * t
    c = np.concatenate([[1.0], np.cumprod(ratio)])
    F = c.sum()
    m1, m2 = (c * k).sum() / F, (c * k * k).sum() / F
    return 1 - 2 * m1 / (p - 1), 4 * (m2 - m1 * m1) / (p - 1)


def g_arrays(p, ys):
    if p == np.inf:
        return np.tanh(ys / 2), 0.5 / np.cosh(ys / 2) ** 2
    out = np.array([series(p, y) for y in ys])
    return out[:, 0], out[:, 1]


def gpp(p, y, g, gp):
    C = 1 / np.tanh(y)
    return 2 * p * (gp * (C - (p - 1) * g / p) - g * (C * C - 1))


def F_large(p, L, xs):
    """F(x) = int_0^x g(L/2 - s) ds on a fine grid."""
    s = np.linspace(0, L / 2, 1201)
    g, _ = g_arrays(p, np.maximum(L / 2 - s, 2e-3))
    F = np.concatenate([[0], np.cumsum((g[1:] + g[:-1]) / 2 * np.diff(s))])
    return np.interp(xs, s, F)


def roots(p, C):
    """the three roots of psi"""
    # psi(w) = (p^2 w (2C - w) - (p^2 - 1)) (C - w) - p w (C^2 - 1)
    return np.sort(np.roots([p * p, -3 * p * p * C, 2 * p * p * C * C + p * p - 1 - p * (C * C - 1),
                             -(p * p - 1) * C]).real)


def rho(C):
    return 4 * C / ((3 * C ** 2 + 1) + np.sqrt((9 * C ** 2 - 1) * (C ** 2 - 1)))


ORDERS = ((2, BLUE), (3, ORANGE), (5, GREEN), (10, RED), (np.inf, PURPLE))


def name_of(p):
    return r'$p=\infty$' if p == np.inf else '$p=%g$' % p


@figure
def curves():
    fig, a = new()
    N = 12
    L = N * log(2)
    xs = np.linspace(0, L, 301)
    a.plot(xs / log(2), np.minimum(xs, L - xs), ':', color=GREY, label=r'$\min(x,L-x)$')
    g, _ = None, None
    for p, col in ORDERS:
        F = F_large(p, L, np.minimum(xs, L - xs))
        a.plot(xs / log(2), F, color=col, label=name_of(p))
    a.set_xlabel('qubits in the region (of 12)')
    a.set_ylabel('entropy (nats)')
    a.legend(ncol=2, fontsize=7)
    save(fig, 'curves')


@figure
def slopes():
    fig, a = new()
    ys = np.linspace(0.01, 5, 250)
    for p, col in ((0.5, 'black'), (1.2, GREY)) + ORDERS:
        a.plot(ys, g_arrays(p, ys)[0], color=col, label=name_of(p))
    a.set_xlabel('$y$')
    a.set_ylabel('$g_p(y)$')
    a.legend(ncol=2)
    save(fig, 'slopes')


@figure
def second():
    fig, a = new()
    ys = np.linspace(0.02, 5, 250)
    for p, col in ((1.2, GREY),) + ORDERS[:-1]:
        g, gp = g_arrays(p, ys)
        a.plot(ys, gpp(p, ys, g, gp), color=col, label=name_of(p))
    a.axhline(0, color='k', lw=0.6)
    a.set_xlabel('$y$')
    a.set_ylabel("$g_p''(y)$")
    a.legend(ncol=2)
    save(fig, 'second')


@figure
def phase():
    fig, a = new(5, 3.2)
    p = 5
    ys = np.linspace(0.06, 4, 200)
    C = 1 / np.tanh(ys)
    r1 = np.array([roots(p, c)[0] for c in C])
    w = (p - 1) / p * g_arrays(p, ys)[0]
    assert np.all(w <= r1 + 1e-12)
    a.plot(ys, r1, color=RED, label='$r_1$: where $g\'\'=0$')
    a.plot(ys, w, color=BLUE, label='the solution $w=(p-1)g/p$')
    a.plot(ys, rho(C), '--', color=GREEN, label=r'$\rho$: root of $q$')
    a.axhline((p - 1) / p, color=GREY, ls=':', label='$(p-1)/p$')
    a.set_xlabel('$y$')
    a.set_ylabel('$w$')
    a.legend(loc='lower right')
    save(fig, 'phase')


@figure
def cubic():
    fig, a = new()
    p = 5
    w = np.linspace(-0.1, 1.5, 400)
    for y, col in ((0.5, BLUE), (1, ORANGE), (2, GREEN)):
        C = 1 / np.tanh(y)
        psi = (p * p * w * (2 * C - w) - (p * p - 1)) * (C - w) - p * w * (C * C - 1)
        a.plot(w, psi, color=col, label='$y=%g$' % y)
        r = roots(p, C)[:2]
        r = r[r < 1.5]
        a.plot(r, 0 * r, 'o', ms=4, color=col)
    a.axhline(0, color='k', lw=0.6)
    a.axvline((p - 1) / p, color=GREY, ls=':')
    a.set_ylim(-35, 25)
    a.set_xlabel('$w$')
    a.set_ylabel(r'$\psi(w)$, $p=5$')
    a.legend()
    save(fig, 'cubic')


@figure
def quadratic():
    fig, a = new()
    for y, col in ((0.3, BLUE), (0.6, ORANGE), (1.2, GREEN)):
        C = 1 / np.tanh(y)
        r = rho(C)
        u, S = C - r, C * C - 1
        ps = np.linspace(1, 3 / (1 - r), 200)
        a.plot(ps * (1 - r), ps ** 2 * u * (S - u * u) - ps * S * (C - u) + u, color=col, label='$y=%g$' % y)
        p0 = 1 / (1 - r)
        val = (p0 - 1) * (2 * p0 - 1) * (C - 1) ** 2
        assert abs(p0 ** 2 * u * (S - u * u) - p0 * S * (C - u) + u - val) < 1e-8 * (1 + val)
        a.plot(1, val, 'o', color=col, ms=4)
    a.axvline(1, color=GREY, ls=':')
    a.axhline(0, color='k', lw=0.6)
    a.set_yscale('log')
    a.set_xlabel(r'$p\,(1-\rho)$')
    a.set_ylabel(r'$\psi(\rho)$ as a function of $p$')
    a.legend()
    save(fig, 'quadratic')


@figure
def ratio():
    L = 16 * log(2)
    xs = np.linspace(0.05, L / 2, 120)
    fig, a = new()
    for p, col in ORDERS:
        a.plot(xs, F_large(p, L, xs) / xs, color=col, label=name_of(p))
    a.set_xlabel(r'$x=\ln d_R$  ($L=16\ln2$)')
    a.set_ylabel('$F(x)/x$')
    a.legend(ncol=2, fontsize=7)
    save(fig, 'ratio')


@figure
def flower_weights():
    """the density -u'' of the measure on flower cuts, u = F/x"""
    fig, a = new()
    L = 16 * log(2)
    h = L / 2
    l = np.linspace(0, h, 1501)
    for p, col in ORDERS:
        g, gp = g_arrays(p, np.maximum(h - l, 2e-3))
        g[-1] = 0.0
        F = np.concatenate([[0], np.cumsum((g[1:] + g[:-1]) / 2 * np.diff(l))])
        u = F[1:] / l[1:]
        du = (g[1:] - u) / l[1:]
        d2 = (-gp[1:] - 2 * du) / l[1:]
        assert np.all(-d2[99:] >= -1e-9)
        a.plot(l[100:], -d2[99:], color=col, label=name_of(p))
    a.set_xlabel(r'$\ell$')
    a.set_ylabel(r"density $-u''(\ell)$")
    a.legend(ncol=2, fontsize=7)
    save(fig, 'flower_weights')


@figure
def flower():
    """the flower cuts x (L - max(x, l))"""
    fig, a = new()
    L = 10.0
    x = np.linspace(0, L / 2, 300)
    for l, col in zip((0, 1.25, 2.5, 3.75, 5), COLS):
        a.plot(x, x * (L - np.maximum(x, l)), color=col, label=r'$\ell=%g$' % l)
    a.set_xlabel('$x$  ($L=10$)')
    a.set_ylabel(r'$f_\ell(x)$')
    a.legend()
    save(fig, 'flower')


@figure
def rebuild():
    """F as a sum of flower cuts x (L - max(x, l)) with the measure of the proof."""
    fig, ax = new(6.6, 2.6, 2)
    L, p = 10.0, 3
    h = L / 2
    l = np.linspace(0, h, 2001)
    g, gp = g_arrays(p, np.maximum(h - l, 1e-3))
    g[-1] = 0.0
    F = np.concatenate([[0], np.cumsum((g[1:] + g[:-1]) / 2 * np.diff(l))])
    u = np.concatenate([[g[0]], F[1:] / l[1:]])
    du = np.concatenate([[-gp[0] / 2], (g[1:] - u[1:]) / l[1:]])
    d2 = np.concatenate([[0], (-gp[1:] - 2 * du[1:]) / l[1:]])
    d2[0] = d2[1]
    xi = np.arange(4, len(l), 10)
    xs = l[xi]
    total = np.array([-du[0] * (L - x) - np.trapezoid(d2 * (L - np.maximum(x, l)), l) for x in xs]) * xs
    print('rebuild: largest difference', float(np.abs(total - F[xi]).max()))
    ax[0].plot(xs, F[xi], color=BLUE, label='$F$')
    ax[0].plot(xs, total, '--', color=RED, label='sum of flower cuts')
    ax[0].legend()
    ax[0].set_xlabel('$x$')
    ax[1].semilogy(xs, np.abs(total - F[xi]) + 1e-16, color=GREY)
    ax[1].set_xlabel('$x$')
    ax[1].set_ylabel('difference')
    save(fig, 'rebuild')


# ---------------------------------------------------------------- finite dimension, orders 2 and 3
def S_exact(D, a, p):
    a = int(a)
    C = moments(a, D // a, p)
    rising = D
    for k in range(2, p + 1):
        rising *= D + k - 1
    return -(biglog(C[p]) - biglog(rising)) / (p - 1)


@figure
def finite_two():
    fig, ax = new(6.6, 2.7, 2)
    for a, p in zip(ax, (2, 3)):
        for n, col in ((4, BLUE), (8, ORANGE), (12, GREEN)):
            D = 2 ** n
            ks = np.arange(n + 1)
            vals = [S_exact(D, 2 ** k, p) if 0 < k < n else 0.0 for k in ks]
            a.plot(ks / n, np.array(vals) / (n * log(2)), 'o', ms=3, color=col, label='$n=%d$' % n)
            L = n * log(2)
            x = np.linspace(0, L, 201)
            a.plot(x / L, F_large(p, L, np.minimum(x, L - x)) / L, color=col, lw=0.7)
        a.set_title('order %d' % p, fontsize=9)
        a.set_xlabel('fraction of qubits')
    ax[0].set_ylabel(r'$S_p/(n\ln 2)$')
    ax[0].legend()
    save(fig, 'finite_two')


@figure
def three_h():
    fig, a = new()
    ys = np.linspace(0, 3.5, 200)
    for D, col in ((2, BLUE), (4, ORANGE), (16, GREEN), (10 ** 6, RED)):
        k = 3 + 1 / D
        a.plot(ys, 2 * np.sinh(2 * ys) / (2 * np.cosh(2 * ys) + k), color=col,
               label=r'$D=%d$' % D if D < 100 else r'$D\to\infty$')
    a.plot(ys, np.tanh(ys), ':', color=GREY, label='order 2')
    a.set_xlabel('$y$')
    a.set_ylabel("$F'$ for order 3")
    a.legend()
    save(fig, 'three_h')


@figure
def finite_fail():
    """(order, dimension) where the sufficient condition F''' <= 0 fails somewhere on 0 < y <= ln(D)/2."""
    from renyi_finite import moments as poly_moments
    top = 45
    C = poly_moments(top)
    dims = [2, 3, 4, 5, 6, 7, 8, 9, 12, 16]
    grid = np.zeros((len(dims), top - 1))
    ys = np.concatenate([np.linspace(1e-3, 1, 250), np.linspace(1, 3, 100)])
    for i, D in enumerate(dims):
        half = ys[ys <= np.log(D) / 2]
        for p in range(2, top + 1):
            terms = {}
            for (s, t), v in C[p].items():
                terms.setdefault(t - s, []).append(log(v) + (s + t) / 2 * log(D))
            m = np.array(sorted(terms), float)
            lw = np.array([np.logaddexp.reduce(np.array(terms[k])) for k in sorted(terms)])
            w = lw + np.outer(half, m)
            pr = np.exp(w - w.max(axis=1, keepdims=True))
            pr /= pr.sum(axis=1, keepdims=True)
            mu = pr @ m
            third = (pr * (m - mu[:, None]) ** 3).sum(axis=1)
            var = (pr * (m - mu[:, None]) ** 2).sum(axis=1)
            grid[i, p - 2] = (third / var).max() > 1e-9
    fig, a = new(6, 2.6)
    a.imshow(grid, aspect='auto', origin='lower', cmap='Blues', extent=(1.5, top + 0.5, -0.5, len(dims) - 0.5))
    a.set_yticks(range(len(dims)), [str(d) for d in dims])
    a.set_xlabel('order $p$')
    a.set_ylabel('dimension $D$')
    save(fig, 'finite_fail')


# ---------------------------------------------------------------- four systems, large order
PS = sorted(set(list(range(2, 61)) + [int(round(v)) for v in np.geomspace(60, 3000, 60)]))


def four_qubits():
    if not hasattr(four_qubits, 'cache'):
        top = 3000
        C2, C4 = moments(2, 8, top), moments(4, 4, top)
        rising, r = {}, 16
        for p in range(2, top + 1):
            r *= 16 + p - 1
            rising[p] = biglog(r)
        s1 = np.array([-(biglog(C2[p]) - rising[p]) / (p - 1) for p in PS])
        s2 = np.array([-(biglog(C4[p]) - rising[p]) / (p - 1) for p in PS])
        four_qubits.cache = np.array(PS), s1, s2
    return four_qubits.cache


@figure
def qubit_entropies():
    p, s1, s2 = four_qubits()
    fig, a = new()
    a.semilogx(p, s1, color=BLUE, label='one qubit')
    a.semilogx(p, s2, color=ORANGE, label='two qubits')
    a.set_xlabel('order $p$')
    a.set_ylabel(r'$S_p$')
    a.legend()
    save(fig, 'qubit_entropies')


@figure
def qubit_mmi():
    p, s1, s2 = four_qubits()
    v = 3 * s2 - 4 * s1
    fig, a = new()
    a.semilogx(p, v, 'o-', ms=2.5, color=BLUE)
    a.axhline(0, color='k', lw=0.6)
    a.axvline(44.5, color=RED, ls='--', lw=0.8)
    a.set_xlabel('order $p$')
    a.set_ylabel(r'$3S_p(2)-4S_p(1)$')
    a.set_ylim(-0.01, 0.145)
    save(fig, 'qubit_mmi')


@figure
def qubit_ratio():
    p, s1, s2 = four_qubits()
    fig, a = new()
    a.semilogx(p, s2 / s1, color=BLUE)
    a.axhline(4 / 3, color=RED, ls='--', lw=0.8, label='monogamy: $4/3$')
    a.axhline(9 / 7, color=GREY, ls=':', label='limit $9/7$')
    a.set_xlabel('order $p$')
    a.set_ylabel('$S_p(2)/S_p(1)$')
    a.legend()
    save(fig, 'qubit_ratio')


@figure
def qubit_limit():
    p, s1, s2 = four_qubits()
    fig, a = new()
    m = p >= 10
    a.semilogx(p[m], ((p - 1) * (3 * s2 - 4 * s1) / np.log(p))[m], color=BLUE)
    a.axhline(-1, color=GREY, ls=':', label=r'limit $-\prod(d_i-1)=-1$')
    a.axhline(0, color='k', lw=0.6)
    a.set_xlabel('order $p$')
    a.set_ylabel(r'$(p-1)\,(3S_p(2)-4S_p(1))/\ln p$')
    a.legend()
    save(fig, 'qubit_limit')


def first_failure(n, top=6000):
    """first order at which the size-only exact test fails for n random qubits"""
    D = 2 ** n
    K = n // 2
    Cs = {k: [None, D, D * (2 ** k + 2 ** (n - k))] for k in range(1, K + 1)}
    r = D * (D + 1)
    for p in range(2, top):
        if p > 2:
            r *= D + p - 1
            for k in Cs:
                a, b = 2 ** k, 2 ** (n - k)
                C = Cs[k]
                C.append(((2 * p - 1) * (a + b) * C[p - 1]
                          + (p - 2) * ((p - 1) ** 2 - (a - b) ** 2) * C[p - 2]) // (p + 1))
        lr = biglog(r)
        v = [0.0] + [-(biglog(Cs[k][p]) - lr) / (p - 1) for k in range(1, K + 1)]
        v += [v[n - k] for k in range(K + 1, n + 1)]
        u = [None] + [v[k] / k for k in range(1, K + 2)]
        if v[1] < v[2] / 2 - 1e-12 or any(2 * u[k] < u[k - 1] + u[k + 1] - 1e-12 for k in range(2, K + 1)):
            return p
    return None


@figure
def thresholds():
    ns = list(range(4, 13))
    ps = [first_failure(n) for n in ns]
    print('first failing order for n qubits:', dict(zip(ns, ps)))
    fig, a = new()
    a.semilogy(ns, ps, 'o-', color=BLUE)
    a.set_xlabel('number of qubits $n$')
    a.set_ylabel('first order that fails')
    save(fig, 'thresholds')


def mmi_dims(a_, b_, c_, d_, p, cache):
    D = a_ * b_ * c_ * d_

    def S(m):
        key = (min(m, D // m), D)
        if key not in cache:
            cache[key] = moments(key[0], D // key[0], 4000)
        return -biglog(cache[key][p])

    const = 0.0
    for k in range(p):
        const += log(D + k)
    one = sum(S(m) + const for m in (a_, b_, c_, d_))
    two = sum(S(m) + const for m in (a_ * b_, a_ * c_, b_ * c_))
    return (two - one) / (p - 1)


@figure
def dims_thresholds():
    fig, a = new()
    cache = {}
    rows = {}
    for label, fn, col in (('$(d,d,d,d)$', lambda d: (d, d, d, d), BLUE),
                           ('$(2,2,2,d)$', lambda d: (2, 2, 2, d), ORANGE),
                           ('$(2,2,d,d)$', lambda d: (2, 2, d, d), GREEN)):
        out = []
        for d in (2, 3, 4, 5):
            p = 2
            while p < 3999 and mmi_dims(*fn(d), p, cache) >= -1e-12:
                p += 1
            out.append(p)
        rows[label] = out
        a.semilogy((2, 3, 4, 5), out, 'o-', color=col, label=label)
    print('first failing order, four systems:', rows)
    a.set_xlabel('$d$')
    a.set_ylabel('first order that fails')
    a.legend()
    save(fig, 'dims_thresholds')


@figure
def limit_exponents():
    """u = F/x for the large-order shape (2^k - 1)(2^(n-k) - 1)"""
    fig, a = new()
    for N, col in ((4, BLUE), (6, ORANGE), (8, GREEN), (10, RED)):
        k = np.arange(1, N // 2 + 1)
        u = (2.0 ** k - 1) * (2.0 ** (N - k) - 1) / k
        a.plot(k / N, u / u[0], 'o-', ms=3, color=col, label='$n=%d$' % N)
    a.set_xlabel('fraction of qubits $k/n$')
    a.set_ylabel(r'$u(k)/u(1)$')
    a.legend()
    save(fig, 'limit_exponents')


# ---------------------------------------------------------------- single random states
def samples(M=20000, seed=7):
    """squared Schmidt values of M Haar states of four qubits across the 4 one-qubit and 3 two-qubit cuts"""
    if not hasattr(samples, 'cache'):
        rng = np.random.default_rng(seed)
        psi = rng.standard_normal((M, 16)) + 1j * rng.standard_normal((M, 16))
        psi /= np.linalg.norm(psi, axis=1, keepdims=True)
        T = psi.reshape(M, 2, 2, 2, 2)

        def spec(keep):
            rest = [i for i in range(4) if i not in keep]
            A = T.transpose([0] + [i + 1 for i in keep] + [i + 1 for i in rest]).reshape(M, 2 ** len(keep), -1)
            return np.clip(np.linalg.eigvalsh(A @ A.conj().transpose(0, 2, 1)), 1e-300, 1)

        samples.cache = [spec([i]) for i in range(4)], [spec([0, 1]), spec([0, 2]), spec([0, 3])]
    return samples.cache


def mmi_samples(p):
    ones, twos = samples()

    def S(w):
        if p == 1:
            return -(w * np.log(w)).sum(axis=1)
        if p == np.inf:
            return -np.log(w[:, -1])
        return -np.log((w ** p).sum(axis=1)) / (p - 1)

    return sum(S(w) for w in twos) - sum(S(w) for w in ones)


@figure
def state_hist():
    fig, a = new()
    for p, col in ((1, BLUE), (2, ORANGE), (10, GREEN), (np.inf, RED)):
        a.hist(mmi_samples(p), bins=90, histtype='step', color=col, density=True,
               label=name_of(p) if p != 1 else 'von Neumann')
    a.axvline(0, color='k', lw=0.6)
    a.set_xlabel('monogamy combination of one random state')
    a.set_ylabel('density')
    a.legend()
    save(fig, 'state_hist')


@figure
def state_fraction():
    fig, a = new()
    ps = [1, 1.5, 2, 3, 4, 6, 10, 20, 44, 100, 300]
    frac = [float((mmi_samples(p) < 0).mean()) for p in ps]
    print('fraction of single four-qubit states violating MMI:', dict(zip(ps, [round(f, 4) for f in frac])))
    a.semilogx(ps, frac, 'o-', color=BLUE)
    a.axvline(44.5, color=RED, ls='--', lw=0.8)
    a.set_xlabel('order $p$')
    a.set_ylabel('fraction of states violating monogamy')
    save(fig, 'state_fraction')


@figure
def moment_decay():
    """p^k E Tr rho^p for the two cuts of four qubits, k = (m-1)(n-1)"""
    top = 3000
    fig, ax = new(6.4, 2.6, 2)
    # one qubit: E Tr rho^p = 2 E x^p, density x^6 (1-x)^6 (2x-1)^2 / Z
    x = np.linspace(0, 1, 200001)
    Z = np.trapezoid(x ** 6 * (1 - x) ** 6 * (2 * x - 1) ** 2, x)
    for a, side, k, title, limit in ((ax[0], 2, 7, 'one qubit of four', 2 * 720 / Z),
                                     (ax[1], 4, 9, 'two qubits of four', None)):
        C = moments(side, 16 // side, top)
        r, vals = 16, {}
        for p in range(2, top + 1):
            r *= 16 + p - 1
            vals[p] = biglog(C[p]) - biglog(r)
        ps = [p for p in PS if p >= 10]
        a.loglog(ps, [np.exp(vals[p] + k * log(p)) for p in ps], color=BLUE, label=r'$p^{%d}\,$E tr$\,\rho^p$' % k)
        if limit:
            a.axhline(limit, color=RED, ls='--', lw=0.8, label='limit from the density')
        a.set_title(title, fontsize=9)
        a.set_xlabel('order $p$')
        a.legend()
    save(fig, 'moment_decay')


@figure
def circuits():
    """average purities after brickwork circuits of Haar two-qubit gates: MMI of the order-2 entropy"""
    rng = np.random.default_rng(11)
    M = 3000
    psi = np.zeros((M, 16), complex)
    psi[:, 0] = 1
    depths = range(1, 9)
    means = []
    target = 3 * S_exact(16, 4, 2) - 4 * S_exact(16, 2, 2)
    for layer in depths:
        pairs = ((0, 1), (2, 3)) if layer % 2 else ((1, 2), (3, 0))
        for i, j in pairs:
            G = rng.standard_normal((M, 4, 4)) + 1j * rng.standard_normal((M, 4, 4))
            Q, R = np.linalg.qr(G)
            Q = Q * (np.diagonal(R, axis1=1, axis2=2) / np.abs(np.diagonal(R, axis1=1, axis2=2)))[:, None, :]
            T = np.moveaxis(psi.reshape(M, 2, 2, 2, 2), (i + 1, j + 1), (1, 2))
            shape = T.shape
            T = (Q @ T.reshape(M, 4, 4)).reshape(shape)
            psi = np.moveaxis(T, (1, 2), (i + 1, j + 1)).reshape(M, 16)
        T = psi.reshape(M, 2, 2, 2, 2)

        def S2(keep):
            rest = [k for k in range(4) if k not in keep]
            A = T.transpose([0] + [k + 1 for k in keep] + [k + 1 for k in rest]).reshape(M, 2 ** len(keep), -1)
            rho_ = A @ A.conj().transpose(0, 2, 1)
            return -log(float(np.mean(np.sum(np.abs(rho_) ** 2, axis=(1, 2)))))

        value = sum(S2([0, k]) for k in (1, 2, 3)) - sum(S2([k]) for k in range(4))
        means.append(value)
    fig, a = new()
    a.plot(list(depths), means, 'o-', color=BLUE, label='circuits, %d samples' % M)
    a.axhline(target, color=RED, ls='--', lw=0.8, label='Haar state')
    a.axhline(0, color='k', lw=0.6)
    a.set_xlabel('layers of two-qubit gates')
    a.set_ylabel('monogamy combination, order 2')
    a.legend()
    save(fig, 'circuits')
    print('order-2 combination by depth:', [round(v, 4) for v in means], 'Haar', round(target, 4))


@figure
def shots():
    """standard error of the order-2 and order-3 combinations estimated from M random states"""
    ones, twos = samples()
    Ms = [30, 100, 300, 1000]
    rng = np.random.default_rng(3)
    fig, a = new()
    for p, col in ((2, BLUE), (3, ORANGE)):
        m1 = [(w ** p).sum(axis=1) for w in ones]
        m2 = [(w ** p).sum(axis=1) for w in twos]
        err = []
        for M in Ms:
            vals = []
            for _ in range(400):
                idx = rng.integers(0, len(m1[0]), M)
                vals.append((-sum(log(m[idx].mean()) for m in m2) + sum(log(m[idx].mean()) for m in m1)) / (p - 1))
            err.append(np.std(vals))
        a.loglog(Ms, err, 'o-', color=col, label='order %d' % p)
        exact = (3 * S_exact(16, 4, p) - 4 * S_exact(16, 2, p))
        a.axhline(exact, color=col, ls='--', lw=0.7)
    a.set_xlabel('number of random states $M$')
    a.set_ylabel('standard error (dashed: the value)')
    a.legend()
    save(fig, 'shots')


if __name__ == '__main__':
    for name in sys.argv[1:] or list(FIGS):
        FIGS[name]()
        print('figure', name, flush=True)
    print(len(FIGS), 'figures defined')
