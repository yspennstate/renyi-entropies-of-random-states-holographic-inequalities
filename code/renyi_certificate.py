"""Exact proof that four random qubits satisfy monogamy of mutual information for the order-p entropies of the
average moment exactly when p <= 44. Integer and rational arithmetic only.

For an a x (D/a) split, E Tr rho^p = C_p / (D (D+1) ... (D+p-1)) with
  C_p = (1/p) sum_{j=1}^{a} (-1)^(j-1) [a-j+1]_p [b-j+1]_p / ((j-1)! (p-j)!),   [x]_p = x (x+1) ... (x+p-1),
a rational function N(p)/Den(p) of p. MMI reads 3 s(2) - 4 s(1) >= 0, i.e. R_{2x8}(p)^4 >= R_{4x4}(p)^3."""
from fractions import Fraction
from math import factorial

from renyi_qubits import moments


def pmul(p, q):
    out = [0] * (len(p) + len(q) - 1)
    for i, u in enumerate(p):
        for j, v in enumerate(q):
            out[i + j] += u * v
    return out


def padd(p, q):
    if len(p) < len(q):
        p, q = q, p
    return [u + (q[i] if i < len(q) else 0) for i, u in enumerate(p)]


def linear(lo, hi):
    """product of (p + i) for lo <= i <= hi"""
    out = [1]
    for i in range(lo, hi + 1):
        out = pmul(out, [i, 1])
    return out


def rational(a, D):
    b = D // a
    num = [0]
    for j in range(1, a + 1):
        coef = Fraction((-1) ** (j - 1) * factorial(D - 1), factorial(a - j) * factorial(b - j) * factorial(j - 1))
        term = pmul(linear(1 - j, a - j), linear(b - a + 1, b - j))
        num = padd(num, [coef * t for t in term])
    den = pmul([0, 1], linear(b - a + 1, D - 1))
    return num, den


def value(poly, x):
    out = 0
    for c in reversed(poly):
        out = out * x + c
    return out


def shift(poly, s):
    """coefficients of poly(s + q) in q"""
    out = [0]
    for c in reversed(poly):
        out = padd(pmul(out, [s, 1]), [c])
    return out


if __name__ == '__main__':
    N28, E28 = rational(2, 16)
    N44, E44 = rational(4, 16)
    # the closed formula against the recursion
    for a, num, den in ((2, N28, E28), (4, N44, E44)):
        C = moments(a, 16 // a, 60)
        rising = 16
        for p in range(2, 61):
            rising *= 16 + p - 1
            assert value(num, p) / value(den, p) == Fraction(C[p], rising), (a, p)
    print('closed formula equals the recursion for p = 2..60')

    def R(num, den, p):
        return value(num, p) / value(den, p)

    holds = [p for p in range(2, 45) if R(N28, E28, p) ** 4 >= R(N44, E44, p) ** 3]
    assert holds == list(range(2, 45))
    assert all(R(N44, E44, p) >= R(N28, E28, p) ** 2 for p in range(2, 45))
    print('MMI holds exactly for p = 2..44')
    print('and subadditivity s(2) <= 2 s(1) holds for p = 2..44')

    def power(q, k):
        out = [1]
        for _ in range(k):
            out = pmul(out, q)
        return out

    # positive polynomial  <=>  R_44^3 > R_28^4  <=>  MMI violated (both denominators are positive for p >= 1)
    diff = padd(pmul(power(N44, 3), power(E28, 4)), [-c for c in pmul(power(N28, 4), power(E44, 3))])
    while diff and diff[-1] == 0:
        diff.pop()
    shifted = shift(diff, 45)
    bad = [i for i, c in enumerate(shifted) if c < 0]
    print('degree %d; coefficients of the difference at p = 45 + q that are negative: %d' % (len(diff) - 1, len(bad)))
    if not bad:
        assert shifted[0] > 0
        print('so MMI is violated for every p >= 45')
    else:
        for s in (60, 100, 200, 500, 1000):
            if all(c >= 0 for c in shift(diff, s)):
                assert all(value(diff, p) > 0 for p in range(45, s))
                print('all coefficients nonnegative at p = %d + q, and direct check below: violated for every p >= 45' % s)
                break
        else:
            print('no certificate found')
