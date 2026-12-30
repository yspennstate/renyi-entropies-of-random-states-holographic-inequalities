"""Monogamy of mutual information for the order-p Renyi entropy of the average moment of n random qubits.

Four qubits with a pure state: MMI reads 3 s(2) - 4 s(1) >= 0, where s(k) = -ln E Tr rho_k^p / (p - 1).
Moments are exact integers from the Haagerup-Thorbjornsen recursion (a, b the two dimensions):
(p+2) C(p+1) = (2p+1)(a+b) C(p) + (p-1)(p^2 - (a-b)^2) C(p-1),   E Tr rho^p = C(p) / (D (D+1) ... (D+p-1))."""
from math import log


def moments(a, b, top):
    C = [None, a * b, a * b * (a + b)]
    for p in range(2, top):
        num = (2 * p + 1) * (a + b) * C[p] + (p - 1) * (p * p - (a - b) ** 2) * C[p - 1]
        q, r = divmod(num, p + 2)
        assert r == 0
        C.append(q)
    return C


def biglog(x):
    b = x.bit_length()
    return log(x) if b < 900 else log(x >> (b - 60)) + (b - 60) * log(2)


def entropies(D, sides, top):
    rising = [None, D]
    for p in range(2, top + 1):
        rising.append(rising[-1] * (D + p - 1))
    out = {}
    for a in sides:
        C = moments(a, D // a, top)
        out[a] = [None, None] + [-(biglog(C[p]) - biglog(rising[p])) / (p - 1) for p in range(2, top + 1)]
    return out


if __name__ == '__main__':
    top = 3000
    s = entropies(16, (2, 4), top)
    value = {p: 3 * s[4][p] - 4 * s[2][p] for p in range(2, top + 1)}
    first = next((p for p in sorted(value) if value[p] < 0), None)
    print('four qubits: first order with MMI violated:', first)
    for p in (2, 3, 4, 8, 16, 30, 60, 100, 300, 1000, 3000):
        print('  p=%5d  s1=%.6f  s2=%.6f  3 s2 - 4 s1 = %+.3e  s2/s1=%.5f' % (p, s[2][p], s[4][p], value[p], s[4][p] / s[2][p]))
    for n in (5, 6, 7, 8):
        D = 2 ** n
        t = entropies(D, [2 ** k for k in range(1, n // 2 + 1)], 3000)
        row = []
        for p in range(2, 3001):
            v = [0.0] + [t[2 ** k][p] for k in range(1, n // 2 + 1)]
            v += [v[n - k] for k in range(len(v), n + 1) if n - k > 0] + [0.0]
            # size-only exact test: s(1) >= s(2)/2 and u(k) = s(k)/k concave up to n//2
            u = [None] + [v[k] / k for k in range(1, n // 2 + 2)]
            ok = v[1] >= v[2] / 2 - 1e-13 and all(2 * u[k] >= u[k - 1] + u[k + 1] - 1e-13 for k in range(2, n // 2 + 1))
            if not ok:
                row.append(p)
        print('n=%d qubits: orders <= 3000 that are not holographic: %s' % (n, row[:3] + ['...', len(row)] if row else 'none'))
