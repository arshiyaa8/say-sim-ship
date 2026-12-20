"""Our own tiny neural network, written with plain numpy (no PyTorch needed).

It runs on a laptop, a Raspberry Pi, or anything that has Python + numpy.
"""
import numpy as np
from core import config as C


class Policy:
    def __init__(self, sizes=None, seed=0):
        self.sizes = sizes or [C.OBS_SIZE, *C.HIDDEN, C.ACT_SIZE]
        rng = np.random.default_rng(seed)
        self.shapes = []
        for a, b in zip(self.sizes[:-1], self.sizes[1:]):
            self.shapes += [(a, b), (b,)]
        params = []
        for a, b in zip(self.sizes[:-1], self.sizes[1:]):
            params.append(rng.normal(0, 1 / np.sqrt(a), (a, b)).ravel())
            params.append(np.zeros(b))
        self.theta = np.concatenate(params).astype(np.float32)

    @property
    def num_params(self):
        return self.theta.size

    def _unflatten(self, theta):
        out, i = [], 0
        for s in self.shapes:
            n = int(np.prod(s))
            out.append(theta[i:i + n].reshape(s))
            i += n
        return out

    def act(self, obs, theta=None):
        """obs (N, OBS_SIZE) -> actions (N, 2) in [-1, 1]."""
        layers = self._unflatten(self.theta if theta is None else theta)
        h = obs
        for k in range(0, len(layers), 2):
            h = np.tanh(h @ layers[k] + layers[k + 1])
        return h

    def act_population(self, obs, thetas):
        """Many different networks at once.
        obs (P, K, OBS) and thetas (P, D) -> (P, K, 2)."""
        i, h = 0, obs
        for a, b in zip(self.sizes[:-1], self.sizes[1:]):
            W = thetas[:, i:i + a * b].reshape(-1, a, b); i += a * b
            bias = thetas[:, i:i + b]; i += b
            h = np.tanh(np.einsum("pka,pab->pkb", h, W) + bias[:, None, :])
        return h

    def save(self, path, **meta):
        np.savez(path, theta=self.theta, sizes=np.array(self.sizes), **meta)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        p = cls(sizes=[int(s) for s in d["sizes"]])
        p.theta = d["theta"].astype(np.float32)
        return p
