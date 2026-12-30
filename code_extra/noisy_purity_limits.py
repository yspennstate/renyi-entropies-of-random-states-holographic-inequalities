"""Where the noise theorem stops: correlated noise, and a non unital channel on large sites.

(1) Collective dephasing exp(i theta sum Z) with theta uniform: unital but not a product; E Tr rho_A^2 =
    (D + C(2v, v)) / (2^v (D + 1)).
(2) On V sites of dimension d, the channel (1-g) id + g (reset to |0>).

usage: python noisy_purity_limits.py
"""
from math import comb, log


def smallest_slacks(S, V):
    """smallest slack of subadditivity and of monogamy of mutual information over all sizes of three parties"""
    sa = mmi = 10.0
    for a in range(1, V + 1):
        for b in range(1, V - a + 1):
            sa = min(sa, S(a) + S(b) - S(a + b))
            for c in range(1, V - a - b + 1):
                mmi = min(mmi, S(a + b) + S(b + c) + S(a + c) - S(a) - S(b) - S(c) - S(a + b + c))
    return sa, mmi


print('collective dephasing')
for V in (3, 4, 6, 10, 20, 40):
    D = 2**V
    sa, mmi = smallest_slacks(lambda v: v * log(2) - log((D + comb(2 * v, v)) / (D + 1)), V)
    print('  V %2d: subadditivity %.4f, monogamy %.4f' % (V, sa, mmi))

print('half reset on large sites')
for d in (2, 10, 100, 1000):
    for V in (2, 3, 6):
        worst = (10.0, 10.0, 0.0)
        for step in range(1, 100):
            g = step / 100
            alpha = ((1 - g) / d + g)**2 + (d - 1) * ((1 - g) / d)**2
            c = d**2 * ((1 - g)**2 + g**2 / d + 2 * g * (1 - g) / d**2)
            r, D = c / (d * alpha), d**V
            sa, mmi = smallest_slacks(lambda v: -v * log(alpha) - log((D + r**v) / (D + 1)), V)
            sa, mmi = min(sa, worst[0]), min(mmi, worst[1])
            worst = (sa, mmi, g)
        print('  d %4d V %d: subadditivity %.4f, monogamy %.4f, largest a c / d^3 seen below' % (d, V, *worst[:2]))
    top = max((d * d * (((1 - g) / d + g)**2 + (d - 1) * ((1 - g) / d)**2))
              * (d**2 * ((1 - g)**2 + g**2 / d + 2 * g * (1 - g) / d**2)) / d**3
              for g in (s / 100 for s in range(101)))
    print('  d %4d: largest a c / d^3 = %.3f' % (d, top))
