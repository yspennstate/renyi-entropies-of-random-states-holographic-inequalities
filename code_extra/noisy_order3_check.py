"""Order three behind product noise: E Tr rho_A^3 exactly, from the third moment of a Haar state.

E psi^{x3} = (sum of the six permutation operators) / (D(D+1)(D+2)), so
E Tr rho_A^3 = sum_pi prod_{i in A} g_i(pi) prod_{i not in A} 2^{cycles(pi)} / (D(D+1)(D+2)),
g_i(pi) = Tr[ Phi_i^{x3}(P_pi) P_cycle ].  Tests monogamy of mutual information and the five party cyclic
inequality on -ln(...)/2.

usage: python noisy_order3_check.py
"""
import itertools

import numpy as np

from noisy_purity_check import joined, random_channel

rng = np.random.default_rng(1226)
PERMS = list(itertools.permutations(range(3)))
CYCLES = [{3: 3, 1: 2, 0: 1}[sum(p[k] == k for k in range(3))] for p in PERMS]


def operator(p):
    out = np.zeros((8, 8))
    for bits in itertools.product(range(2), repeat=3):
        row = bits[p[0]] * 4 + bits[p[1]] * 2 + bits[p[2]]
        out[row, bits[0] * 4 + bits[1] * 2 + bits[2]] = 1
    return out


OPS = [operator(p) for p in PERMS]
CYCLE = operator((1, 2, 0))


def site_data(kraus):
    triples = [np.kron(np.kron(a, b), c) for a in kraus for b in kraus for c in kraus]
    return np.array([np.trace(sum(k @ x @ k.conj().T for k in triples) @ CYCLE).real for x in OPS])


def amplitude_damping(g):
    return [np.array([[1, 0], [0, (1 - g)**0.5]]), np.array([[0, g**0.5], [0, 0]])]


def moment(sites, region):
    V = len(sites)
    D = 2**V
    total = np.ones(6)
    for i in range(V):
        total *= sites[i] if i in region else 2.0**np.array(CYCLES)
    return total.sum() / (D * (D + 1) * (D + 2))


low = {'monogamy': 10.0, 'cyclic': 10.0}
for trial in range(20000):
    V = 3 + trial % 6
    kind = trial % 3
    if kind == 0:
        sites = [site_data(random_channel(int(rng.integers(1, 5)))) for _ in range(V)]
    elif kind == 1:
        sites = [site_data(amplitude_damping(float(rng.uniform()))) for _ in range(V)]
    else:
        quiet = site_data([np.eye(2)])
        loud = site_data(amplitude_damping(float(rng.uniform(0.8, 1.0))))
        sites = [loud if rng.uniform() < 0.5 else quiet for _ in range(V)]

    def S(region):
        return -np.log(moment(sites, set(region))) / 2

    owner = rng.integers(0, 6, size=V)
    P = [tuple(int(i) for i in np.flatnonzero(owner == k)) for k in range(5)]
    A, B, C = P[0], P[1], joined(P[2], P[3])
    mmi = S(joined(A, B)) + S(joined(B, C)) + S(joined(A, C)) - S(A) - S(B) - S(C) - S(joined(A, B, C))
    cyc = sum(S(joined(P[i], P[(i + 1) % 5], P[(i + 2) % 5])) - S(joined(P[i], P[(i + 1) % 5])) for i in range(5)) \
        - S(joined(*P))
    low['monogamy'] = min(low['monogamy'], mmi)
    low['cyclic'] = min(low['cyclic'], cyc)
one = site_data([np.eye(2)])
print('noiseless, two qubits, one of them: mean Tr rho^3 = %.12f, (a^2 + 3ab + b^2 + 1)/((ab+1)(ab+2)) = %.12f' % (moment([one, one], {0}), (4 + 12 + 4 + 1) / (5 * 6)))
print('smallest slack: monogamy %.3e, five party cyclic %.3e' % (low['monogamy'], low['cyclic']))
