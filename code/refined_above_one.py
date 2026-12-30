"""Does F(x)/x stay concave for the refined curve when p > 1?

With Phi(y) = phi_p(e^{-2y}) the refined curve is F(x) = x + Phi(Y - x) - Phi(Y), Y = L/2. F(x)/x is concave on
(0, Y] iff W = x^2 Phi''(y) + 2 x Phi'(y) + 2 (Phi(y) - Phi(Y)) <= 0, x = Y - y.
It is nonincreasing iff it is concave and F(x)/x has slope <= 0 at 0."""
import numpy as np

K = np.arange(0, 6000)


def coeffs(p):
    a = np.empty(len(K), dtype=complex)
    a[0] = 1.0
    k = K[:-1]
    a[1:] = np.cumprod((1 - p + k) * (-p + k) / ((2 + k) * (k + 1)))
    return a


def phi_and_derivs(p, ys):
    h = 1e-30
    a = coeffs(p + 1j * h)
    out = []
    for y in ys:
        t = a * np.exp(-2 * K * y)
        z0, z1, z2 = t.sum(), (-2 * K * t).sum(), (4 * K * K * t).sum()
        l0, l1, l2 = np.log(z0), z1 / z0, z2 / z0 - (z1 / z0) ** 2
        out.append([l.real - p * l.imag / h for l in (l0, l1, l2)])
    return np.array(out)


if __name__ == '__main__':
    ys = np.concatenate([np.linspace(0.006, 0.3, 150), np.linspace(0.31, 3, 140), np.linspace(3.1, 14, 60)])
    for p in (1.1, 1.5, 2.0, 2.5, 3.0, 3.5, 3.73, 4.0, 4.5):
        v = phi_and_derivs(p, ys)
        phi, d1, d2 = v[:, 0], v[:, 1], v[:, 2]
        worst, where = -np.inf, None
        for j in range(len(ys)):
            x = ys[j] - ys[:j]                       # Y = ys[j], y = ys[:j]
            if not j:
                continue
            w = x * x * d2[:j] + 2 * x * d1[:j] + 2 * (phi[:j] - phi[j])
            w = w / np.maximum(x ** 3, 1e-9)         # u'' itself
            i = int(np.argmax(w))
            if w[i] > worst:
                worst, where = w[i], (ys[i], ys[j])
        print('p=%-5g largest u\'\' = %+.3e at y=%.3f, L/2=%.3f;  min F\' = %+.3e, max F\'\' = %+.3e'
              % (p, worst, where[0], where[1], (1 - d1).min(), d2.max()))
