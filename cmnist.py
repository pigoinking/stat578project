import gzip
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, 'data')
PALETTE = np.array([
    [0.12, 0.47, 0.71], [1.00, 0.50, 0.05], [0.17, 0.63, 0.17], [0.84, 0.15, 0.16],
    [0.58, 0.40, 0.74], [0.55, 0.34, 0.29], [0.89, 0.47, 0.76], [0.50, 0.50, 0.50],
    [0.74, 0.74, 0.13], [0.09, 0.75, 0.81],
])


def load_mnist(split='train'):
    pre = 'train' if split == 'train' else 't10k'
    with gzip.open(os.path.join(DATA_DIR, f'{pre}-images-idx3-ubyte.gz')) as f:
        X = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28) / 255.0
    with gzip.open(os.path.join(DATA_DIR, f'{pre}-labels-idx1-ubyte.gz')) as f:
        y = np.frombuffer(f.read(), np.uint8, offset=8).astype(int)
    return X, y


def shifts(a):
    return [(dx, dy) for dx in range(-a, a + 1) for dy in range(-a, a + 1)]


def shifted(D, a):
    n = len(D)
    Dp = np.zeros((n, 28 + 2 * a, 28 + 2 * a))
    Dp[:, a:a + 28, a:a + 28] = D
    out = np.stack([Dp[:, a - dx:a - dx + 28, a - dy:a - dy + 28] for dx, dy in shifts(a)], 1)
    return out.reshape(n, -1, 784)


def pixels(Dflat, c):
    # Composite white digit ink on RGB background c, pixel-major then channel.
    return (Dflat[:, :, None] + (1 - Dflat[:, :, None]) * c[:, None, :]).reshape(len(c), -1)


def colors(y, p, rng):
    c = rng.uniform(0, 1, (len(y), 3))
    spur = rng.uniform(size=len(y)) < p
    c[spur] = PALETTE[y[spur]]
    return c, spur


class Rep:
    """PCA projection of shifted colored MNIST pixels to d dimensions."""

    def __init__(self, D, rng, d=64, a=2):
        t = rng.integers(0, (2 * a + 1) ** 2, len(D))
        Dt = shifted(D, a)[np.arange(len(D)), t]
        X = pixels(Dt, rng.uniform(0, 1, (len(D), 3)))
        self.mu = X.mean(0)
        self.Q = np.linalg.svd(X - self.mu, full_matrices=False)[2][:d].T
        self.Qsum = self.Q.reshape(784, 3, d).sum(1)
        self.Qch = [self.Q.reshape(784, 3, d)[:, ch] for ch in range(3)]
        self.d = d

    def basis(self, D, a):
        # Affine coefficients (alpha, beta) with x = alpha_t + beta_t @ c for each shift t.
        Dt = shifted(D, a)
        alpha = Dt @ self.Qsum - self.mu @ self.Q
        beta = np.stack([(1 - Dt) @ Qc for Qc in self.Qch], -1)
        return alpha, beta

    def clean(self, D, c):
        return (pixels(D.reshape(len(D), -1), c) - self.mu) @ self.Q


def exact_moments(alpha, beta, c, s, split=False):
    # Exact per-image view mean m_i and covariance Gamma_i via law of total variance.
    s = np.broadcast_to(np.asarray(s, float), (len(c),))
    muc = (1 - s)[:, None] * c + s[:, None] * 0.5
    xm = alpha + np.einsum('itdc,ic->itd', beta, muc)
    m = xm.mean(1)
    G_shift = np.einsum('itd,ite->ide', xm, xm) / xm.shape[1] - np.einsum('id,ie->ide', m, m)
    G_col = (s ** 2 / 12)[:, None, None] * np.einsum('itdc,itec->ide', beta, beta) / xm.shape[1]
    return (m, G_shift, G_col) if split else (m, G_shift + G_col)
