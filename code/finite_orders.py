"""Which integer orders p have a concave slope for every dimension D >= 1/dmax?

E Tr W^p of the complex Wishart matrix is D times a polynomial in s = m + n and D (Haagerup-Thorbjornsen
recursion). With s^2 = 2 D (C + 1), C = cosh t, the slope is sinh t f(C), f = d/dC ln R(C), and it is concave
when N = f + 3 C f' + (C^2 - 1) f'' <= 0 for C >= 1. Exact certificate: N times the cube of the denominator
has no positive coefficient in w = C - 1 >= 0 and r >= 0, where 1/D = dmax r / (1 + r)."""
from collections import defaultdict
from fractions import Fraction as Fr
from math import comb


def add(*ps):
    out = defaultdict(int)
    for c, p in ps:
        for k, v in p.items():
            out[k] += c * v
    return {k: v for k, v in out.items() if v}


def mul(a, b):
    out = defaultdict(int)
    for (i, j), u in a.items():
        for (k, l), v in b.items():
            out[i + k, j + l] += u * v
    return {k: v for k, v in out.items() if v}


def moments(pmax):
    # c[p] = E Tr W^p / D as {(power of s, power of D): coefficient}
    c = {1: {(0, 0): Fr(1)}, 2: {(1, 0): Fr(1)}}
    for p in range(2, pmax):
        a = mul({(1, 0): 2 * p + 1}, c[p])
        b = mul({(0, 0): p * p, (2, 0): -1, (0, 1): 4}, c[p - 1])
        c[p + 1] = add((Fr(1, p + 2), a), (Fr(p - 1, p + 2), b))
    return c


def certificate(p, cp, dmax):
    # Q as polynomial {(power of C, power of delta = 1/D)}
    q = defaultdict(Fr)
    for (k, j), v in cp.items():
        h, e = k // 2, p - 1 - 2 * j - k
        assert k % 2 == (p - 1) % 2 and e >= 0 and e % 2 == 0
        for i in range(h + 1):
            q[i, e // 2] += v * 2 ** h * comb(h, i)
    q = {k: v for k, v in q.items() if v}
    dc = lambda a: {(i - 1, j): i * v for (i, j), v in a.items() if i}
    cplus1 = {(0, 0): 1, (1, 0): 1}
    if p % 2 == 0:
        b = mul(q, cplus1)
        a = add((1, mul(dc(q), cplus1)), (Fr(1, 2), q))
    else:
        b, a = q, dc(q)
    a1, b1 = dc(a), dc(b)
    first = add((1, mul(a1, b)), (-1, mul(a, b1)))
    second = add((1, mul(add((1, mul(dc(a1), b)), (-1, mul(a, dc(b1)))), b)), (-2, mul(b1, first)))
    n = add((1, mul(a, mul(b, b))), (3, mul({(1, 0): 1}, mul(first, b))), (1, mul({(2, 0): 1, (0, 0): -1}, second)))
    # C = 1 + w, delta = dmax r / (1 + r)
    top = max((j for _, j in n), default=0)
    out = defaultdict(Fr)
    for (i, j), v in n.items():
        for i2 in range(i + 1):
            u = v * comb(i, i2) * dmax ** j
            for m in range(top - j + 1):
                out[i2, j + m] += u * comb(top - j, m)
    bad = sum(1 for v in out.values() if v > 0)
    return bad, len(out), max((i for i, _ in out), default=0)


if __name__ == '__main__':
    c = moments(40)
    # check against m = 1, n = D: E Tr W^p = D (D+1) ... (D+p-1)
    for p in (4, 7, 12):
        for D in (3, 10):
            lhs = D * sum(v * (1 + D) ** k * D ** j for (k, j), v in c[p].items())
            rhs = 1
            for i in range(p):
                rhs *= D + i
            assert lhs == rhs, (p, D)
    print('recursion agrees with the one dimensional case')
    for dmax in (Fr(1, 2), Fr(1, 4), Fr(1, 8), Fr(1, 16)):
        ok = []
        for p in range(2, 40):
            bad, total, deg = certificate(p, c[p], dmax)
            if bad:
                print('D >= %d: certificate holds for p = 2..%d, first failure p = %d (%d of %d coefficients positive)'
                      % (1 / dmax, ok[-1] if ok else 1, p, bad, total))
                break
            ok.append(p)
        else:
            print('D >= %d: certificate holds for every p up to %d' % (1 / dmax, ok[-1]))
