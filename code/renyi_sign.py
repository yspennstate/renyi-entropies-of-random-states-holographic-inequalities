"""Mixed differences of the Renyi entropy of eigenstates in two momentum occupations, all states."""
import itertools

import numpy as np


def renyi(p, a):
    # eigenvalues that are 0 or 1 come out with round-off, which a small order magnifies
    p = np.where(p < 1e-12, 0.0, np.where(p > 1 - 1e-12, 1.0, p))
    return np.log(p ** a + (1 - p) ** a) / (1 - a)


for N, L in ((10, 5), (12, 4), (11, 8)):
    states = list(itertools.product((0, 1), repeat=N))
    d = np.arange(L)[:, None] - np.arange(L)[None, :]
    spec = {s: np.linalg.eigvalsh(np.fft.ifft(np.array(s, float))[d % N]) for s in states}
    for a in (0.1, 0.5, 0.9, 1.5, 2.0, 5.0, 20.0):
        F = {s: renyi(w, a).sum() for s, w in spec.items()}
        worst = -1e9
        for i, j in itertools.combinations(range(N), 2):
            for s in states:
                if s[i] == 0 and s[j] == 0:
                    t = list(s)
                    t[i] = 1
                    t = tuple(t)
                    u = list(s)
                    u[j] = 1
                    u = tuple(u)
                    v = list(t)
                    v[j] = 1
                    v = tuple(v)
                    worst = max(worst, F[v] - F[t] - F[u] + F[s])
        x = np.array(list(F.values()))
        print('N %d L %d order %5.1f  largest mixed difference %+.6f  var/N %.5f' % (N, L, a, worst, x.var() / N), flush=True)
