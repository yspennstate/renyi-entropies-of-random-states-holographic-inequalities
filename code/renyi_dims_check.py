"""-ln of the average purity of a random state, parties of any dimensions: S(a) = ln((D+1)/(a+D/a)).
In x = ln a its derivative is tanh(ln D / 2 - x), concave up to the middle, so it should be holographic.
Check monogamy over many dimension choices."""
import itertools
import random
from math import log, prod

rng = random.Random(3)
worst, bad = None, 0
for trial in range(200000):
    kind = rng.randrange(3)
    dims = [rng.randint(2, 6) if kind == 0 else rng.randint(2, 60) if kind == 1 else int(10 ** rng.uniform(0.31, 5))
            for _ in range(4)]
    D = prod(dims)

    def S(*ix):
        a = prod(dims[i] for i in ix)
        return log((D + 1) / (a + D / a))
    for a, b, c in itertools.combinations(range(4), 3):
        v = S(a, b) + S(a, c) + S(b, c) - S(a) - S(b) - S(c) - S(a, b, c)
        bad += v < -1e-11
        if worst is None or v < worst[0]:
            worst = (v, dims)
print('monogamy, 200000 choices of four dimensions: violations %d, smallest %.3e at %s' % (bad, worst[0], worst[1]))
