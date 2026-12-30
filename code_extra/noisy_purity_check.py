"""Average purities of a Haar state behind noise: E Tr rho_A^2 = alpha_A (D* + r_A) / (D* + 1).

rho = (Phi_1 x ... x Phi_V)((1-p) psi + p I/D), psi Haar in C^D, D = 2^V, lambda = (1-p)^2, D* = (D+1-lambda)/lambda,
alpha_i = Tr Phi_i(I)^2 / 4, c_i = sum_ab Tr Phi_i(|a><b|) Phi_i(|b><a|), r_i = c_i / (2 alpha_i).

Checks: (1) the formula against the exact second moment E psi x psi = (I + SWAP)/(D(D+1)) with random channels;
(2) Tr Phi(I)^2 c <= 8 and ||T||^2 <= (1-|t|)(3-|t|) on random qubit channels; (3) monogamy of mutual information
and the five party cyclic inequality on -ln of the average purity.

usage: python noisy_purity_check.py
"""
import itertools

import numpy as np

rng = np.random.default_rng(1225)


def random_channel(rank):
    g = rng.normal(size=(2 * rank, 2)) + 1j * rng.normal(size=(2 * rank, 2))
    q, _ = np.linalg.qr(g)                                  # an isometry C^2 -> C^rank x C^2
    return [q[2 * k:2 * k + 2, :] for k in range(rank)]


def data(kraus):
    def phi(x):
        return sum(k @ x @ k.conj().T for k in kraus)
    units = [[np.outer(np.eye(2)[a], np.eye(2)[b]) for b in range(2)] for a in range(2)]
    image = phi(np.eye(2))
    a = np.trace(image @ image).real
    c = sum(np.trace(phi(units[i][j]) @ phi(units[j][i])).real for i in range(2) for j in range(2))
    paulis = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]])]
    t = np.array([np.trace(s @ image).real / 2 for s in paulis])
    T = np.array([[np.trace(u @ phi(v)).real / 2 for v in paulis] for u in paulis])
    return a, c, np.linalg.norm(t), np.sum(T**2)


def exact_purity(channels, p, region, V):
    D = 2**V
    swap = np.zeros((D * D, D * D))
    for i in range(D):
        for j in range(D):
            swap[i * D + j, j * D + i] = 1
    lam = (1 - p)**2
    moment = lam * (np.eye(D * D) + swap) / (D * (D + 1)) + (1 - lam) * np.eye(D * D) / D**2
    x = moment.reshape([2] * (4 * V))                        # axes: copy 1 and 2 rows, then copy 1 and 2 columns
    for copy in range(2):
        for site in range(V):
            row, col = copy * V + site, 2 * V + copy * V + site
            new = 0
            for k in channels[site]:
                y = np.moveaxis(np.tensordot(k, x, axes=(1, row)), 0, row)
                new = new + np.moveaxis(np.tensordot(k.conj(), y, axes=(1, col)), 0, col)
            x = new
    x = x.reshape(D * D, D * D)
    mask = sum(1 << (V - 1 - k) for k in region)
    s = np.zeros((D * D, D * D))
    for i in range(D):
        for j in range(D):
            i2, j2 = (i & ~mask) | (j & mask), (j & ~mask) | (i & mask)
            s[i2 * D + j2, i * D + j] = 1
    return np.trace(x @ s).real


def site_data(channel):
    a, c, _, _ = data(channel)
    return a / 4, c / (a / 2)


def formula(sites, p, region, V):
    lam = (1 - p)**2
    Dstar = (2**V + 1 - lam) / lam
    alpha = r = 1.0
    for k in region:
        alpha *= sites[k][0]
        r *= sites[k][1]
    return alpha * (Dstar + r) / (Dstar + 1)


def joined(*sets):
    return tuple(sorted(set().union(*map(set, sets))))


# (1)
V, worst = 3, 0.0
for trial in range(4):
    channels = [random_channel(int(rng.integers(1, 5))) for _ in range(V)]
    sites = [site_data(c) for c in channels]
    p = float(rng.uniform(0, 0.6))
    for size in range(V + 1):
        for region in itertools.combinations(range(V), size):
            worst = max(worst, abs(exact_purity(channels, p, region, V) - formula(sites, p, region, V)))
print('formula against the exact second moment, largest difference %.1e' % worst)

# (2)
high, slack = 0.0, 10.0
for trial in range(40000):
    a, c, t, T2 = data(random_channel(1 + trial % 4))
    high = max(high, a * c / 8)
    slack = min(slack, (1 - t) * (3 - t) - T2)
print('random qubit channels: largest a c / 8 = %.9f, smallest (1-t)(3-t) - |T|^2 = %.2e' % (high, slack))

# (3)
low_mmi = low_cyc = 10.0
for trial in range(3000):
    V = 7
    sites = [site_data(random_channel(int(rng.integers(1, 5)))) for _ in range(V)]
    p = float(rng.uniform(0, 0.9))

    def S(region):
        return -np.log(formula(sites, p, region, V))

    owner = rng.integers(0, 6, size=V)                       # parties 0..4 and a rest
    P = [tuple(int(i) for i in np.flatnonzero(owner == k)) for k in range(5)]
    A, B, C = P[0], P[1], joined(P[2], P[3])
    low_mmi = min(low_mmi, S(joined(A, B)) + S(joined(B, C)) + S(joined(A, C)) - S(A) - S(B) - S(C)
                  - S(joined(A, B, C)))
    left = sum(S(joined(P[i], P[(i + 1) % 5], P[(i + 2) % 5])) for i in range(5))
    right = sum(S(joined(P[i], P[(i + 1) % 5])) for i in range(5)) + S(joined(*P))
    low_cyc = min(low_cyc, left - right + 0.0)
print('smallest slack: monogamy of mutual information %.2e, five party cyclic %.2e' % (low_mmi, low_cyc))
