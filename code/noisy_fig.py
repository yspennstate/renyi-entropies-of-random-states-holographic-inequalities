"""Figure: monogamy of mutual information of four noisy qubits, and what the pure state shortcut gives.

Every qubit is depolarised keeping a fraction eta of its Bloch vector, after global depolarising with t = 1:
s_k = k ln 2 - ln((D + r^k) / (D + 1)), r = 1 + 3 eta^2, D = 16.

usage: python noisy_fig.py
"""
import os
from math import log

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'fig')
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'legend.frameon': False, 'lines.linewidth': 1.0})


def s(k, eta, D=16):
    r = 1 + 3 * eta**2
    return k * log(2) - log((D + r**k) / (D + 1))


etas = [i / 400 for i in range(401)]
right = [3 * s(2, x) - 3 * s(1, x) - s(3, x) for x in etas]
closed = [log((16 + 1 + 3 * x * x)**3 * (16 + (1 + 3 * x * x)**3) / ((16 + (1 + 3 * x * x)**2)**3 * 17)) for x in etas]
assert max(abs(a - b) for a, b in zip(right, closed)) < 1e-12
assert min(right) > -1e-12 and min(right[40:]) > 0 and abs(right[-1] - log(10000 / 8704)) < 1e-12
short = [3 * s(2, x) - 4 * s(1, x) for x in etas]
print('at eta = 0.9: %.4f against %.4f; at eta = 0: %.4f against %.4f; largest of the first %.4f'
      % (right[360], short[360], right[0], short[0], max(right)))

fig, ax = plt.subplots(figsize=(5, 2.8))
ax.plot(etas, right, color='#1f5fa8', label=r'$3s_2-3s_1-s_3$')
ax.plot(etas, short, color='#d9822b', linestyle='--', label=r'$3s_2-4s_1$')
ax.axhline(0, color='#999999', linewidth=0.6)
ax.set_xlabel(r'$\eta$, fraction of the Bloch vector kept')
ax.set_ylabel('nats')
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'noisy.pdf'), bbox_inches='tight')
fig.savefig(os.path.join(os.environ.get('PREVIEW', OUT), 'p4_noisy.png'), dpi=110, bbox_inches='tight')
