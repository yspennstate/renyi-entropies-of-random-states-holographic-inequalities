"""Orders 0 < p < 1: check each step of the barrier argument.

With w = (p-1) g / p < 0 and C = coth y the claims are: g > 0 and g <= 1 for y > 0; psi has exactly one
negative root r0; psi(w) >= 0 (that is w >= r0, that is g'' <= 0); and on w = r0 the derivative of psi along
the solution is p w S q(w) / (C - w)^2 < 0."""
import numpy as np

from renyi_figs import series


def psi(p, C, w):
    return (p * p * w * (2 * C - w) - p * p + 1) * (C - w) - p * w * (C * C - 1)


for p in (0.02, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 0.98):
    worst, barrier = np.inf, 0.0
    for y in np.linspace(0.02, 6, 300):
        g, gp = series(p, y)
        C = 1 / np.tanh(y)
        S = C * C - 1
        w = (p - 1) * g / p
        assert 0 < g <= 1 and w < 0 and gp > 0, (p, y, g, gp)
        roots = np.roots([p * p, -3 * p * p * C, 2 * p * p * C * C + p * p - 1 - p * S, -(p * p - 1) * C])
        neg = [r.real for r in roots if abs(r.imag) < 1e-9 and r.real < 0]
        assert len(neg) == 1
        r0 = neg[0]
        worst = min(worst, (w - r0) / abs(r0))
        # derivative of psi on w = r0, with w' = w S/(C - w) and C' = -S
        h = 1e-6 * min(1, abs(r0))
        dw, dC = r0 * S / (C - r0), -S
        step = h / max(1.0, abs(dw), abs(dC))
        numeric = (psi(p, C + step * dC, r0 + step * dw) - psi(p, C - step * dC, r0 - step * dw)) / (2 * step)
        formula = p * r0 * S * (2 * C * r0 ** 2 - (3 * C * C + 1) * r0 + 2 * C) / (C - r0) ** 2
        assert formula < 0
        barrier = max(barrier, abs(numeric - formula) / abs(formula))
    print('p=%.2f  smallest (w - r0)/|r0| = %.3e  barrier formula off by at most %.1e' % (p, worst, barrier))
