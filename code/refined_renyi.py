"""Refined Renyi entropy p^2 d/dp ((p-1) S_p / p) of a random state at large dimension.

With g_p the slope of F_p, the slope of the refined curve is gt = g + p (p-1) dg/dp. The criterion holds if
gt >= 0 and gt is nondecreasing and concave on y >= 0."""
import numpy as np

from renyi_figs import series


def gt(p, y, h=1e-4):
    return series(p, y)[0] + p * (p - 1) * (series(p + h, y)[0] - series(p - h, y)[0]) / (2 * h)


ys = np.linspace(0.05, 5.0, 100)
for p in (0.3, 0.6, 0.9, 1.001, 1.5, 2.0, 3.0, 5.0, 10.0, 30.0):
    v = np.array([gt(p, y) for y in ys])
    d1, d2 = np.diff(v), np.diff(v, 2)
    print('p=%-6g min gt %.3e  max gt %.4f  min d1 %.2e  max d2 %.2e' % (p, v.min(), v.max(), d1.min(), d2.max()))
