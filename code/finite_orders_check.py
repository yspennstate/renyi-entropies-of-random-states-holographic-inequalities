"""Independent checks for finite_orders.py, and the cases it does not cover.

(1) moments against the sum over permutations, for general m and n;
(2) three systems with total dimension below 24: subadditivity, exactly, for p = 2..44;
(3) four qubits (D = 16): every inequality for size-only entropies, exactly, for p = 2..44, and failure at 45."""
from fractions import Fraction as Fr
from itertools import permutations

from finite_orders import moments

c = moments(46)


def trW(p, m, n):
    return m * n * sum(v * (m + n) ** k * (m * n) ** j for (k, j), v in c[p].items())


def cycles(s):
    seen, out = set(), 0
    for i in range(len(s)):
        if i not in seen:
            out += 1
            while i not in seen:
                seen.add(i)
                i = s[i]
    return out


for p in (3, 4, 5, 6, 7):
    pairs = [(cycles(s), cycles(tuple(s[(i + 1) % p] for i in range(p)))) for s in permutations(range(p))]
    for m, n in ((2, 3), (4, 4), (3, 7)):
        assert trW(p, m, n) == sum(m ** a * n ** b for a, b in pairs), (p, m, n)
print('moments agree with the sum over permutations for p = 3..7')


def moment(p, d, D):
    # E Tr rho^p for a part of dimension d in a random state of dimension D
    norm = 1
    for i in range(p):
        norm *= D + i
    return Fr(trW(p, d, D // d), norm) if d > 1 else Fr(1)


dims = [(a, b, x) for a in range(2, 24) for b in range(a, 24) for x in range(b, 24) if a * b * x < 24]
for p in range(2, 45):
    for t in dims:
        D = t[0] * t[1] * t[2]
        M = [moment(p, d, D) for d in t]
        # the reduced state of two of the systems has the spectrum of the third, so S(k) <= S(i) + S(j)
        for i, j, k in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
            assert M[k] >= M[i] * M[j], (p, t)
print('three systems below dimension 24:', dims, 'subadditivity holds for p = 2..44')

# four qubits: entropies depend on the size only; extreme rays give the exact test s(1) >= s(2)/2 and s(k)/k concave.
# With n = 3 parties plus the purifier the condition is monogamy, -I3 >= 0, and subadditivity.
for p in range(2, 46):
    M1, M2 = moment(p, 2, 16), moment(p, 4, 16)
    # s(k) = -ln M_k/(p-1); monogamy 3 s(2) >= 3 s(1) + s(3) with s(3) = s(1); subadditivity 2 s(1) >= s(2)
    mono = M1 ** 4 >= M2 ** 3
    sub = M2 >= M1 ** 2
    if p <= 44:
        assert mono and sub, p
    else:
        assert not mono
print('four qubits: monogamy and subadditivity hold for p = 2..44, monogamy fails at p = 45')
