"""Direct exact test of orders 2..44: monogamy and subadditivity for four systems of many dimensions.

No certificate is used: E Tr rho^p is computed from the sum (a b)/p * sum_j (-1)^(j-1) [a-j+1]_p [b-j+1]_p /
((j-1)! (p-j)!) with [z]_p the rising factorial, which is independent of the recursion in finite_orders.py."""
from fractions import Fraction as Fr
from functools import lru_cache
from itertools import combinations_with_replacement, permutations
from math import factorial


def rising(z, p):
    out = 1
    for i in range(p):
        out *= z + i
    return out


@lru_cache(maxsize=None)
def trW(p, a, b):
    s = Fr(0)
    for j in range(1, min(a, p) + 1):
        s += Fr((-1) ** (j - 1) * rising(a - j + 1, p) * rising(b - j + 1, p), factorial(j - 1) * factorial(p - j))
    return s / p


def moment(p, d, D):
    a = min(d, D // d)
    return trW(p, a, D // a) / rising(D, p) if a > 1 else Fr(1)


dims = [t for t in combinations_with_replacement(range(2, 9), 4) if t[0] * t[1] * t[2] * t[3] <= 160]
worst = []
for t in dims:
    D = t[0] * t[1] * t[2] * t[3]
    for p in range(2, 45):
        m = lambda d: moment(p, d, D)
        for perm in set(permutations(t)):
            a, b, c, o = perm
            assert m(a) * m(b) * m(c) * m(a * b * c) >= m(a * b) * m(a * c) * m(b * c), (t, p, perm)
            assert m(a * b) >= m(a) * m(b), (t, p, perm)
print(len(dims), 'four-system dimension lists with D <= 160: monogamy and subadditivity hold for p = 2..44')
print('largest D tested', max(t[0] * t[1] * t[2] * t[3] for t in dims))
p = 45
m = lambda d: moment(p, d, 16)
print('control, p = 45 on four qubits: monogamy', 'holds' if m(2) ** 3 * m(8) >= m(4) ** 3 else 'fails')
